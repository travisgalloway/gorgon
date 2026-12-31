"""Zero-cost synthetic 0.1.0 E2E pipeline seam verification (#576).

Drives a tiny 0.1.0-schema model (`paired` Mamba-2/MoE + `use_block_attn_res: true` +
`use_engram: true`) sequentially through:
  mvp_pretrain -> mvp_sft -> mvp_dpo -> mvp_rlvr
    -> scripts/quantize_checkpoint.py (W4A16 + INT8 Engram)
    -> Rust/Candle `gorgon-serve` (fp32 <= 1e-4 rel parity + quantized parity + live HTTP)
    -> native `gorgon` CLI

Verifies:
  - 0 missing and 0 unexpected keys across every checkpoint handoff
  - <= 1e-4 relative fp32 logit parity between Python and Rust/Candle `gorgon-serve`
  - W4A16 + INT8 Engram quantized serving via `gorgon-serve` + native `gorgon` CLI
  - Clean server shutdown with zero leaked background processes
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
safetensors_np = pytest.importorskip("safetensors.numpy")

from src.eval.quantize import dequantize_portable_state_dict
from src.model.blocks import MambaConfig
from src.model.cuda_backend import CUDAMambaModel
from src.model.cuda_train_step import (
    make_dpo_train_step,
    make_grpo_train_step,
    make_sft_train_step,
    make_train_step,
)
from src.train.checkpoint import load_weights, save_weights
from src.train.grpo import group_advantages

REPO_ROOT = Path(__file__).resolve().parent.parent
HARNESS_DIR = REPO_ROOT / "harness"
HAS_CARGO = shutil.which("cargo") is not None


def _tiny_010_config() -> MambaConfig:
    """Tiny 0.1.0-schema config matching `config/gorgon-0.1.0.yaml` architectural flags."""
    cfg = MambaConfig(
        d_model=64,
        n_layers=4,
        d_state=8,
        expand=2,
        d_conv=4,
        head_dim=16,
        vocab_size=256,
        seq_len=32,
        tie_embeddings=True,
        precision="fp32",
        chunk_size=4,
        block_mode="paired",
        recurrent_mixer="mamba2",
        attn_layers=[3],
        n_attn_heads=4,
        n_kv_heads=2,
        attn_qk_norm=True,
        attn_output_gate=True,
        rope_base=1_000_000.0,
        n_experts=4,
        top_k=2,
        moe_d_ff=64,
        n_shared_experts=1,
        use_block_attn_res=True,
        attn_res_block_size=2,
        attn_res_granularity="layer",
        use_engram=True,
        engram_layers=[1],
        engram_orders=[2, 3],
        engram_n_heads=2,
        engram_head_dim=8,
        engram_table_size=61,
        engram_conv_width=4,
        fused_cross_entropy=True,
    )
    cfg.validate()
    return cfg


def _assert_zero_key_drift(model: CUDAMambaModel, weights_path: Path) -> None:
    """Load portable safetensors into `model` and assert 0 missing and 0 unexpected keys."""
    loaded_sd = safetensors_np.load_file(str(weights_path))
    expected_keys = set(model._portable_state_dict().keys())
    loaded_keys = set(loaded_sd.keys())
    missing = expected_keys - loaded_keys
    unexpected = loaded_keys - expected_keys
    assert not missing, f"Missing keys loading {weights_path.name}: {sorted(missing)}"
    assert not unexpected, f"Unexpected keys loading {weights_path.name}: {sorted(unexpected)}"
    model._load_portable(loaded_sd)


def _write_minimal_hf_tokenizer(path: Path, vocab_size: int = 256) -> None:
    """Write a minimal valid HuggingFace WordLevel `tokenizer.json` with `vocab_size` entries."""
    vocab = {"<unk>": 0, "<eos>": 1, "def": 2, "add": 3, "return": 4, "hello": 5}
    for i in range(len(vocab), vocab_size):
        vocab[f"tok_{i}"] = i
    tok_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": 0,
                "content": "<unk>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
            {
                "id": 1,
                "content": "<eos>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None,
        "decoder": None,
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "<unk>",
        },
    }
    path.write_text(json.dumps(tok_json), encoding="utf-8")


def _write_parity_fixture(
    fixture_dir: Path,
    weights_src: Path,
    ref_model: CUDAMambaModel,
    *,
    tol: float = 1e-4,
) -> None:
    """Export deterministic reference logits for `gorgon-serve --parity-fixture`."""
    fixture_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(weights_src, fixture_dir / "model.safetensors")
    cfg_sidecar = Path(str(weights_src) + ".config.json")
    if cfg_sidecar.is_file():
        shutil.copy2(cfg_sidecar, fixture_dir / "model.safetensors.config.json")

    tokens = [2, 3, 4, 5, 17, 42, 11, 29, 7]
    split_at = 4
    draft_tokens = [23, 9, 55, 14]
    accept_count = 2
    probe_tok = tokens[0]

    ref_model.eval()
    with torch.no_grad():
        ids = np.array([tokens], dtype=np.int64)
        ref_prefill = ref_model.forward(ids).detach().cpu().numpy().astype(np.float32)

        st = ref_model.init_state(1)
        step_outs = []
        for t in tokens:
            l, st = ref_model.step(np.array([t], dtype=np.int64), st)
            step_outs.append(l.detach().cpu().numpy().astype(np.float32))
        ref_step = np.stack(step_outs, axis=1)

        _, pre_st = ref_model.prefill(np.array([tokens[:split_at]], dtype=np.int64))
        ref_suffix, _ = ref_model.prefill_with_state(
            np.array([tokens[split_at:]], dtype=np.int64), pre_st
        )
        ref_suffix_np = ref_suffix.detach().cpu().numpy().astype(np.float32)

        _, rb_st = ref_model.prefill(np.array([tokens], dtype=np.int64))
        for dt in draft_tokens[:accept_count]:
            _, rb_st = ref_model.step(np.array([dt], dtype=np.int64), rb_st)
        rb_next, _ = ref_model.step(np.array([probe_tok], dtype=np.int64), rb_st)
        ref_rollback_np = rb_next.detach().cpu().numpy().astype(np.float32)

    safetensors_np.save_file(
        {
            "prefill": ref_prefill,
            "step": ref_step,
            "suffix_prefill": ref_suffix_np,
            "rollback_next": ref_rollback_np,
        },
        str(fixture_dir / "ref_logits.safetensors"),
    )
    (fixture_dir / "fixture.json").write_text(
        json.dumps(
            {
                "tokens": tokens,
                "split_at": split_at,
                "draft_tokens": draft_tokens,
                "accept_count": accept_count,
                "tol": tol,
            }
        ),
        encoding="utf-8",
    )


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.mark.skipif(not HAS_CARGO, reason="cargo toolchain not installed")
def test_e2e_synthetic_010_pipeline_pretrain_to_gorgon_cli(tmp_path: Path) -> None:
    """Full 0.1.0 synthetic seam: pretrain -> sft -> dpo -> rlvr -> quant -> gorgon-serve -> gorgon CLI."""
    rng = np.random.default_rng(2026)
    cfg = _tiny_010_config()

    # ── 1. Synthetic Pretrain (with fused_cross_entropy=True) ─────────────────
    torch.manual_seed(100)
    pretrain_model = CUDAMambaModel(cfg, device="cpu")
    with torch.no_grad():
        for eb in pretrain_model.engram_blocks:
            torch.nn.init.normal_(eb.w_v.weight, mean=0.0, std=0.05)

    opt_pt = torch.optim.AdamW(pretrain_model.parameters(), lr=1e-3)
    pt_step = make_train_step(pretrain_model, opt_pt, grad_clip=1.0)
    pt_in = rng.integers(0, cfg.vocab_size, size=(2, 16), dtype=np.int64)
    pt_tgt = rng.integers(0, cfg.vocab_size, size=(2, 16), dtype=np.int64)
    pt_metrics = pt_step(pretrain_model, [(pt_in, pt_tgt)], 1e-3)
    assert np.isfinite(pt_metrics["loss"])

    pretrain_ckpt = tmp_path / "01_pretrain.safetensors"
    save_weights(pretrain_model._portable_state_dict(), str(pretrain_ckpt), config=cfg)

    # ── 2. Synthetic SFT ──────────────────────────────────────────────────────
    sft_model = CUDAMambaModel(cfg, device="cpu")
    _assert_zero_key_drift(sft_model, pretrain_ckpt)
    opt_sft = torch.optim.AdamW(sft_model.parameters(), lr=5e-4)
    sft_step = make_sft_train_step(sft_model, opt_sft, grad_clip=1.0)
    sft_mask = np.ones((2, 16), dtype=np.float32)
    sft_mask[:, :4] = 0.0
    sft_metrics = sft_step(sft_model, [(pt_in, pt_tgt, sft_mask)], 5e-4)
    assert np.isfinite(sft_metrics["loss"])

    sft_ckpt = tmp_path / "02_sft.safetensors"
    save_weights(sft_model._portable_state_dict(), str(sft_ckpt), config=cfg)

    # ── 3. Synthetic DPO ──────────────────────────────────────────────────────
    dpo_model = CUDAMambaModel(cfg, device="cpu")
    _assert_zero_key_drift(dpo_model, sft_ckpt)
    ref_model = CUDAMambaModel(cfg, device="cpu")
    _assert_zero_key_drift(ref_model, sft_ckpt)
    ref_model.eval()
    opt_dpo = torch.optim.AdamW(dpo_model.parameters(), lr=1e-4)
    dpo_step = make_dpo_train_step(dpo_model, ref_model, opt_dpo, beta=0.1, grad_clip=1.0)
    dpo_rej_in = rng.integers(0, cfg.vocab_size, size=(2, 16), dtype=np.int64)
    dpo_rej_tgt = rng.integers(0, cfg.vocab_size, size=(2, 16), dtype=np.int64)
    dpo_metrics = dpo_step(
        dpo_model,
        [(pt_in, pt_tgt, sft_mask, dpo_rej_in, dpo_rej_tgt, sft_mask)],
        1e-4,
    )
    assert np.isfinite(dpo_metrics["loss"])

    dpo_ckpt = tmp_path / "03_dpo.safetensors"
    save_weights(dpo_model._portable_state_dict(), str(dpo_ckpt), config=cfg)

    # ── 4. Synthetic RLVR (Dr. GRPO advantages) ───────────────────────────────
    rlvr_model = CUDAMambaModel(cfg, device="cpu")
    _assert_zero_key_drift(rlvr_model, dpo_ckpt)
    opt_rlvr = torch.optim.AdamW(rlvr_model.parameters(), lr=1e-4)
    rlvr_step = make_grpo_train_step(rlvr_model, opt_rlvr, grad_clip=1.0)
    adv = group_advantages([[1.0, 0.0]], normalize_std=False)[0].astype(np.float32)
    rlvr_metrics = rlvr_step(rlvr_model, [(pt_in, pt_tgt, sft_mask, adv)], 1e-4)
    assert np.isfinite(rlvr_metrics["loss"])

    rlvr_ckpt = tmp_path / "04_rlvr.safetensors"
    save_weights(rlvr_model._portable_state_dict(), str(rlvr_ckpt), config=cfg)

    # Verify reload of final RLVR checkpoint has 0 missing/unexpected keys
    rlvr_verify = CUDAMambaModel(cfg, device="cpu")
    _assert_zero_key_drift(rlvr_verify, rlvr_ckpt)

    # ── 5. Quantize (W4A16 + INT8 Engram) via scripts/quantize_checkpoint.py ─
    quant_ckpt = tmp_path / "05_quant_w4_engram_int8.safetensors"
    q_env = dict(os.environ)
    existing_pp = q_env.get("PYTHONPATH", "")
    q_env["PYTHONPATH"] = (
        f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)
    )
    q_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "quantize_checkpoint.py"),
            "--weights",
            str(rlvr_ckpt),
            "--out",
            str(quant_ckpt),
            "--w4-kv8-policy",
            "--group-size",
            "32",
            "--engram-int8",
        ],
        cwd=str(REPO_ROOT),
        env=q_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert q_proc.returncode == 0, f"quantize_checkpoint.py failed:\n{q_proc.stdout}\n{q_proc.stderr}"
    assert quant_ckpt.is_file()
    quant_cfg_path = Path(str(quant_ckpt) + ".config.json")
    assert quant_cfg_path.is_file()
    quant_meta = json.loads(quant_cfg_path.read_text(encoding="utf-8"))
    assert "quant" in quant_meta and "engram_int8" in quant_meta["quant"]

    # Build Rust `gorgon-serve` and `gorgon` CLI binaries once
    build_proc = subprocess.run(
        ["cargo", "build", "-p", "gorgon-serve", "-p", "gorgon-cli"],
        cwd=str(HARNESS_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert build_proc.returncode == 0, f"cargo build failed:\n{build_proc.stdout}\n{build_proc.stderr}"
    serve_bin = HARNESS_DIR / "target" / "debug" / "gorgon-serve"
    cli_bin = HARNESS_DIR / "target" / "debug" / "gorgon"
    assert serve_bin.is_file(), f"gorgon-serve binary not found at {serve_bin}"
    assert cli_bin.is_file(), f"gorgon binary not found at {cli_bin}"

    # ── 6a. Rust/Candle `gorgon-serve` fp32 logit parity (<= 1e-4 rel) ───────
    fp32_fixture = tmp_path / "fixture_fp32"
    _write_parity_fixture(fp32_fixture, rlvr_ckpt, rlvr_verify, tol=1e-4)
    p_fp32 = subprocess.run(
        [str(serve_bin), "--parity-fixture", str(fp32_fixture)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_fp32.returncode == 0, f"gorgon-serve fp32 parity failed:\n{p_fp32.stdout}\n{p_fp32.stderr}"
    assert "PARITY OK" in p_fp32.stdout

    # ── 6b. Rust/Candle `gorgon-serve` W4A16 + INT8 Engram parity ─────────────
    sd_q = safetensors_np.load_file(str(quant_ckpt))
    deq_sd = dequantize_portable_state_dict(sd_q, quant_meta["quant"], dequantize_engram_int8=True)
    deq_model = CUDAMambaModel(cfg, device="cpu")
    deq_model._load_portable(deq_sd)
    quant_fixture = tmp_path / "fixture_quant"
    _write_parity_fixture(quant_fixture, quant_ckpt, deq_model, tol=1e-4)
    p_quant = subprocess.run(
        [str(serve_bin), "--parity-fixture", str(quant_fixture)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_quant.returncode == 0, f"gorgon-serve W4+INT8 parity failed:\n{p_quant.stdout}\n{p_quant.stderr}"
    assert "PARITY OK" in p_quant.stdout

    # ── 7. Live `gorgon-serve` HTTP server + native `gorgon` CLI ──────────────
    tok_path = tmp_path / "tokenizer.json"
    _write_minimal_hf_tokenizer(tok_path, vocab_size=cfg.vocab_size)
    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    server_proc = subprocess.Popen(
        [
            str(serve_bin),
            "--weights",
            str(quant_ckpt),
            "--tokenizer",
            str(tok_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--device",
            "cpu",
            "--model-id",
            "gorgon-010-synth",
            "--spec-max-k",
            "0",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        ready = False
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            if server_proc.poll() is not None:
                out, err = server_proc.communicate(timeout=2)
                pytest.fail(f"gorgon-serve exited early ({server_proc.returncode}):\n{out}\n{err}")
            try:
                with urllib.request.urlopen(f"{base_url}/v1/models", timeout=1.0) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.1)
        assert ready, "gorgon-serve did not become ready on /v1/models within 20s"

        ws = tmp_path / "cli_workspace"
        ws.mkdir()
        # Verify OpenAI-compatible completion directly against the W4A16+INT8 Engram server
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=json.dumps(
                {
                    "model": "gorgon-010-synth",
                    "messages": [{"role": "user", "content": "def add return hello"}],
                    "max_tokens": 8,
                    "temperature": 0.0,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            assert resp.status == 200
            comp_payload = json.loads(resp.read().decode("utf-8"))
        assert comp_payload["choices"][0]["message"]["content"]

        cli_proc = subprocess.run(
            [
                str(cli_bin),
                "run",
                "--prompt",
                "def add return hello",
                "--workspace",
                str(ws),
                "--serve-url",
                base_url,
                "--model",
                "gorgon-010-synth",
                "--max-turns",
                "1",
                "--planning",
                "none",
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert cli_proc.returncode == 0, f"gorgon CLI failed:\n{cli_proc.stdout}\n{cli_proc.stderr}"
        assert (cli_proc.stdout.strip() or cli_proc.stderr.strip()), "Expected non-empty gorgon CLI output"
    finally:
        server_proc.terminate()
        try:
            server_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server_proc.kill()
            server_proc.wait(timeout=5)
        assert server_proc.poll() is not None

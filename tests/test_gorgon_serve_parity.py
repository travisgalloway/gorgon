"""Cross-language Python -> Rust fp32 parity tests for `gorgon-serve` (#552).

Exports deterministic tiny Gorgon v2 checkpoints (dense fp32 and W4A16 + INT8 Engram)
from Python `src/model/cuda_backend.py` and invokes `gorgon-serve --parity-fixture`
to verify fp32 logits match within 1e-4 relative tolerance across:
  - full prefill
  - incremental step
  - turn-boundary prefix snapshot + `prefill_with_state` suffix prefill
  - ReplaySSM `verify_block` + partial rollback + subsequent step
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
safetensors_np = pytest.importorskip("safetensors.numpy")

from src.eval.quantize import (
    dequantize_portable_state_dict,
    quantize_engram_int8_state_dict,
    quantize_portable_state_dict,
    w4_kv8_quant_targets,
)
from src.model.blocks import MambaConfig
from src.model.cuda_backend import CUDAMambaModel
from src.train.checkpoint import save_weights

HARNESS_DIR = Path(__file__).resolve().parent.parent / "harness"
HAS_CARGO = shutil.which("cargo") is not None


def _tiny_v2_config() -> MambaConfig:
    return MambaConfig(
        d_model=64,
        n_layers=4,
        d_state=8,
        expand=2,
        d_conv=4,
        head_dim=16,
        vocab_size=128,
        seq_len=64,
        tie_embeddings=True,
        precision="fp32",
        chunk_size=4,
        block_mode="paired",
        attn_layers=[3],
        n_attn_heads=4,
        n_kv_heads=2,
        attn_qk_norm=True,
        attn_output_gate=True,
        rope_base=1000000.0,
        n_experts=4,
        top_k=2,
        moe_d_ff=64,
        n_shared_experts=1,
        use_engram=True,
        engram_layers=[1],
        engram_orders=[2, 3],
        engram_n_heads=2,
        engram_head_dim=8,
        engram_table_size=61,
        engram_conv_width=4,
    )


def _export_and_verify(
    tmp_path: Path,
    *,
    quantize: bool,
    engine: str = "candle",
    group_size: int = 32,
    f16_scales: bool = False,
) -> None:
    torch.manual_seed(42)
    cfg = _tiny_v2_config()
    model = CUDAMambaModel(cfg, device="cpu")
    model.eval()
    # Non-zero w_v so Engram contributes actively to logits.
    with torch.no_grad():
        for eb in model.engram_blocks:
            torch.nn.init.normal_(eb.w_v.weight, mean=0.0, std=0.05)

    sd = model._portable_state_dict()
    quant_block = None
    ref_model = model

    if quantize:
        targets = w4_kv8_quant_targets(sd, group_size=group_size)
        sd_q, quant_block = quantize_portable_state_dict(sd, targets, group_size=group_size)
        if f16_scales:
            for k in list(sd_q.keys()):
                if k.endswith(".scales") or k.endswith(".biases"):
                    sd_q[k] = sd_q[k].astype(np.float16)
        sd_q, engram_q = quantize_engram_int8_state_dict(sd_q, scale_dtype="float16")
        quant_block["engram_int8"] = engram_q
        save_weights(sd_q, str(tmp_path / "model.safetensors"), config=cfg, quant=quant_block)

        # Fake-quant reference model with dequantized weights for exact numerical oracle.
        deq_sd = dequantize_portable_state_dict(sd_q, quant_block, dequantize_engram_int8=True)
        ref_model = CUDAMambaModel(cfg, device="cpu")
        ref_model.eval()
        ref_model._load_portable(deq_sd)
    else:
        save_weights(sd, str(tmp_path / "model.safetensors"), config=cfg)

    tokens = [5, 17, 42, 3, 88, 19, 7, 64, 11]
    split_at = 4
    draft_tokens = [23, 9, 55, 14]
    accept_count = 2
    probe_tok = tokens[0]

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

        # Reference for ReplaySSM rollback: sequential decode of tokens + draft_tokens[:accept_count] + probe_tok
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
        str(tmp_path / "ref_logits.safetensors"),
    )
    (tmp_path / "fixture.json").write_text(
        json.dumps(
            {
                "tokens": tokens,
                "split_at": split_at,
                "draft_tokens": draft_tokens,
                "accept_count": accept_count,
                "tol": 1e-4,
            }
        ),
        encoding="utf-8",
    )

    proc = subprocess.run(
        [
            "cargo",
            "run",
            "-q",
            "--bin",
            "gorgon-serve",
            "--",
            "--engine",
            engine,
            "--parity-fixture",
            str(tmp_path),
        ],
        cwd=str(HARNESS_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"gorgon-serve ({engine}) parity check failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


@pytest.mark.skipif(not HAS_CARGO, reason="cargo not available in PATH")
def test_gorgon_serve_fp32_python_parity(tmp_path: Path) -> None:
    _export_and_verify(tmp_path, quantize=False, engine="candle")


@pytest.mark.skipif(not HAS_CARGO, reason="cargo not available in PATH")
def test_gorgon_serve_w4_engram_int8_python_parity(tmp_path: Path) -> None:
    _export_and_verify(tmp_path, quantize=True, engine="candle", group_size=32)


@pytest.mark.skipif(not HAS_CARGO, reason="cargo not available in PATH")
def test_gorgon_serve_burn_fp32_python_parity(tmp_path: Path) -> None:
    _export_and_verify(tmp_path, quantize=False, engine="burn")


@pytest.mark.skipif(not HAS_CARGO, reason="cargo not available in PATH")
def test_gorgon_serve_burn_w4_engram_int8_python_parity(tmp_path: Path) -> None:
    _export_and_verify(tmp_path, quantize=True, engine="burn", group_size=64, f16_scales=True)

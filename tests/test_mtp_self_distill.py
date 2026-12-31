"""Unit and integration tests for Stage 6 post-RLVR Soft-MTP on-policy self-distillation (#595)."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from typing import Dict, List

import numpy as np
import pytest

from src.eval.mtp_code_bench import (
    CodePrompt,
    _spec_sampled_verify_decode,
    evaluate_mtp_code_benchmark,
)
from src.model.backend import get_backend
from src.model.blocks import MambaConfig
from src.train.checkpoint import (
    list_weight_keys,
    load_config_sidecar,
    load_weights,
    load_weights_dict,
    save_weights,
)
from src.train.mtp_distill import (
    RolloutCollectorConfig,
    builtin_clean_prompts,
    collect_on_policy_rollouts,
    load_clean_prompts,
    load_rollout_records,
    snapshot_trunk_hashes,
    verify_trunk_invariance,
)

try:
    import mlx.core as mx
    import mlx.nn as mx_nn
    from mlx.utils import tree_flatten as mx_tree_flatten

    HAVE_MLX = True
except ImportError:
    HAVE_MLX = False

try:
    import torch
    import torch.nn.functional as F

    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


AVAILABLE_BACKENDS: List[str] = []
if HAVE_TORCH:
    AVAILABLE_BACKENDS.append("cuda")
if HAVE_MLX:
    AVAILABLE_BACKENDS.append("mlx")


def _tiny_moe_mtp_config(*, mtp_depth: int = 2, mtp_soft_kl_weight: float = 1.0) -> MambaConfig:
    cfg = MambaConfig(
        d_model=32,
        n_layers=2,
        d_state=8,
        expand=2,
        d_conv=4,
        head_dim=16,
        vocab_size=64,
        seq_len=32,
        chunk_size=8,
        block_mode="paired",
        n_experts=4,
        top_k=2,
        n_shared_experts=1,
        moe_seq_aux_loss_alpha=0.01,
        mtp_depth=mtp_depth,
        mtp_loss_weight=1.0,
        mtp_soft_kl_weight=mtp_soft_kl_weight,
        precision="fp32",
    )
    cfg.validate()
    return cfg


class _TinyByteTokenizer:
    vocab_size = 64
    eos_token_id = None

    def encode(self, text: str) -> List[int]:
        return [b % self.vocab_size for b in text.encode("utf-8")]

    def decode(self, ids) -> str:
        return bytes(int(i) & 0xFF for i in ids).decode("utf-8", "replace")


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_freeze_trunk_bit_exact_trunk_invariance_and_moe_bias(backend_name: str):
    """Frozen-trunk distillation updates only mtp_blocks.* and keeps trunk + MoE biases bit-identical."""
    backend = get_backend(backend_name)
    backend.seed(11)
    cfg = _tiny_moe_mtp_config(mtp_depth=2, mtp_soft_kl_weight=1.0)
    model = backend.model_cls(cfg)

    # Activate MoE routing bias on layer 0 so bias invariance is explicitly tested.
    model.set_moe_biases([[0.15, -0.05, 0.02, -0.12], [-0.1, 0.05, 0.05, 0.0]])
    before_state = model._portable_state_dict()
    before_trunk = snapshot_trunk_hashes(before_state)
    before_mtp = {k: np.array(v, copy=True) for k, v in before_state.items() if k.startswith("mtp_blocks.")}
    assert before_mtp, "expected mtp_blocks.* parameters"
    assert any(k.startswith("moe_route_bias.") for k in before_trunk), "expected active moe_route_bias.* keys"

    opt = backend.make_optimizer(model, 1e-2)
    step_fn = backend.make_sft_train_step(model, opt, grad_clip=1.0, freeze_trunk=True)

    rng = np.random.default_rng(7)
    inputs = rng.integers(0, cfg.vocab_size, size=(2, 16), dtype=np.int32)
    targets = rng.integers(0, cfg.vocab_size, size=(2, 16), dtype=np.int32)
    mask = np.zeros((2, 16), dtype=np.float32)
    mask[:, 4:] = 1.0

    for _ in range(3):
        out = step_fn(model, [(inputs, targets, mask)], 1e-2)
        assert np.isfinite(out["loss"])
        assert np.isfinite(out["grad_norm"])
        assert out["grad_norm"] > 0.0

    after_state = model._portable_state_dict()
    inv = verify_trunk_invariance(before_trunk, after_state)
    assert inv["verified"] is True

    # Confirm MTP weights actually updated.
    changed_mtp = [
        k for k, v in before_mtp.items()
        if not np.array_equal(v, np.asarray(after_state[k]))
    ]
    assert len(changed_mtp) == len(before_mtp), "expected all mtp_blocks.* params to update"


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_freeze_trunk_fails_fast_when_mtp_depth_zero(backend_name: str):
    backend = get_backend(backend_name)
    backend.seed(3)
    cfg = _tiny_moe_mtp_config(mtp_depth=0, mtp_soft_kl_weight=0.0)
    model = backend.model_cls(cfg)
    opt = backend.make_optimizer(model, 1e-3)

    with pytest.raises(ValueError, match="mtp_depth >= 1"):
        backend.make_sft_train_step(model, opt, freeze_trunk=True)
    with pytest.raises(ValueError, match="mtp_depth >= 1"):
        backend.make_train_step(model, opt, freeze_trunk=True)


def _compute_torch_mtp_grads(
    model,
    inputs: np.ndarray,
    targets: np.ndarray,
    mask: np.ndarray,
    *,
    detach_trunk: bool,
    mtp_ce_weight: float | None = None,
) -> Dict[str, np.ndarray]:
    model.zero_grad(set_to_none=True)
    alpha = float(model.config.mtp_soft_kl_weight)
    lam = float(model.config.mtp_loss_weight)
    mask_np = np.asarray(mask, dtype=np.float32)
    m0 = max(float(mask_np.sum()), 1.0)
    L = mask_np.shape[1]
    soft_kl_scales = [
        alpha * lam * (m0 / m_k) if (m_k := float(mask_np[:, k:].sum())) > 0.0 else 0.0
        for k in range(1, int(model.config.mtp_depth) + 1)
        if L > k
    ]
    logits, aux_logits = model.forward_with_mtp(
        inputs, soft_kl_scales=soft_kl_scales, detach_trunk=detach_trunk
    )
    V = logits.shape[-1]
    t = torch.as_tensor(targets, dtype=torch.long).reshape(-1)
    m = torch.as_tensor(mask_np, dtype=torch.float32).reshape(-1)
    loss_next = (F.cross_entropy(logits.reshape(-1, V).float(), t, reduction="none") * m).sum() / torch.clamp(m.sum(), min=1.0)
    mtp_loss = torch.tensor(0.0)
    targets_t = torch.as_tensor(targets, dtype=torch.long)
    mask_t = torch.as_tensor(mask_np, dtype=torch.float32)
    for k, aux_logit in enumerate(aux_logits, start=1):
        t_k = targets_t[:, k:].reshape(-1)
        m_k = mask_t[:, k:].reshape(-1)
        ce_k = F.cross_entropy(aux_logit.reshape(-1, V).float(), t_k, reduction="none")
        mtp_loss = mtp_loss + (ce_k * m_k).sum() / torch.clamp(m_k.sum(), min=1.0)
    mtp_aux_scale = (alpha * lam + float(mtp_ce_weight)) if mtp_ce_weight is not None else lam
    loss = loss_next + mtp_aux_scale * mtp_loss
    loss.backward()
    out: Dict[str, np.ndarray] = {}
    for name, p in model.named_parameters():
        if name.startswith("mtp_blocks."):
            assert p.grad is not None, f"missing grad on {name}"
            out[name] = p.grad.detach().cpu().numpy().copy()
        elif detach_trunk:
            assert p.grad is None, f"unexpected trunk grad on {name} when detach_trunk=True"
    return out


@pytest.mark.skipif(not HAVE_TORCH, reason="PyTorch backend not installed")
def test_freeze_trunk_kl_gradients_match_unfrozen_and_explicit_kl_plus_ce():
    """Frozen-trunk Soft-MTP gradients match unfrozen Soft-MTP and explicit KL + mtp_ce_weight*CE in fp32."""
    cfg = _tiny_moe_mtp_config(mtp_depth=2, mtp_soft_kl_weight=1.0)
    cuda_backend = get_backend("cuda")
    cuda_backend.seed(21)
    model = cuda_backend.model_cls(cfg)

    rng = np.random.default_rng(19)
    inputs = rng.integers(0, cfg.vocab_size, size=(2, 12), dtype=np.int32)
    targets = rng.integers(0, cfg.vocab_size, size=(2, 12), dtype=np.int32)
    mask = np.zeros((2, 12), dtype=np.float32)
    mask[:, 3:] = 1.0

    # 1. Frozen-trunk vs unfrozen Soft-MTP KL gradients agree within 1e-4 rel.
    g_frozen = _compute_torch_mtp_grads(model, inputs, targets, mask, detach_trunk=True)
    g_unfrozen = _compute_torch_mtp_grads(model, inputs, targets, mask, detach_trunk=False)
    for name in g_frozen:
        np.testing.assert_allclose(g_frozen[name], g_unfrozen[name], rtol=1e-4, atol=1e-5)

    # 2. Configurable mtp_ce_weight=0.25 matches explicit lam * KL(sg(q) || p_k) + 0.25 * CE(y, p_k).
    ce_w = 0.25
    g_st = _compute_torch_mtp_grads(model, inputs, targets, mask, detach_trunk=True, mtp_ce_weight=ce_w)

    model.zero_grad(set_to_none=True)
    logits_ref, aux_ref = model.forward_with_mtp(inputs, soft_kl_scales=[0.0, 0.0], detach_trunk=True)
    V = logits_ref.shape[-1]
    q_prob = F.softmax(logits_ref.detach().float(), dim=-1)
    targets_t = torch.as_tensor(targets, dtype=torch.long)
    mask_t = torch.as_tensor(mask, dtype=torch.float32)
    explicit_loss = torch.tensor(0.0)
    for k, aux_logit in enumerate(aux_ref, start=1):
        m_k = mask_t[:, k:].reshape(-1)
        denom = torch.clamp(m_k.sum(), min=1.0)
        log_p = F.log_softmax(aux_logit.float(), dim=-1).reshape(-1, V)
        q_k = q_prob[:, k:, :].reshape(-1, V)
        kl_tok = -(q_k * log_p).sum(dim=-1)
        ce_tok = F.cross_entropy(aux_logit.reshape(-1, V).float(), targets_t[:, k:].reshape(-1), reduction="none")
        explicit_loss = explicit_loss + (
            float(cfg.mtp_loss_weight) * (kl_tok * m_k).sum() / denom
            + ce_w * (ce_tok * m_k).sum() / denom
        )
    explicit_loss.backward()
    for name, p in model.named_parameters():
        if name.startswith("mtp_blocks."):
            np.testing.assert_allclose(
                g_st[name], p.grad.detach().cpu().numpy(), rtol=1e-4, atol=1e-5
            )


@pytest.mark.skipif(not (HAVE_TORCH and HAVE_MLX), reason="Both PyTorch and MLX backends required")
def test_freeze_trunk_cross_backend_mlx_cuda_gradient_parity(tmp_path: Path):
    """MLX and CUDA/PyTorch frozen-trunk Soft-MTP gradients agree within 1e-4 rel in fp32."""
    cfg = _tiny_moe_mtp_config(mtp_depth=2, mtp_soft_kl_weight=1.0)
    cuda_backend = get_backend("cuda")
    mlx_backend = get_backend("mlx")

    cuda_backend.seed(33)
    m_cuda = cuda_backend.model_cls(cfg)
    ckpt = tmp_path / "parity.safetensors"
    save_weights(m_cuda._portable_state_dict(), str(ckpt), config=cfg)

    m_mlx = mlx_backend.model_cls(cfg)
    load_weights(m_mlx, str(ckpt))

    rng = np.random.default_rng(41)
    inputs = rng.integers(0, cfg.vocab_size, size=(2, 12), dtype=np.int32)
    targets = rng.integers(0, cfg.vocab_size, size=(2, 12), dtype=np.int32)
    mask = np.zeros((2, 12), dtype=np.float32)
    mask[:, 3:] = 1.0

    g_cuda = _compute_torch_mtp_grads(m_cuda, inputs, targets, mask, detach_trunk=True, mtp_ce_weight=0.2)

    m_mlx.freeze(recurse=True)
    for blk in m_mlx.mtp_blocks:
        blk.unfreeze(recurse=True)

    def _mlx_loss(model):
        alpha = float(model.config.mtp_soft_kl_weight)
        lam = float(model.config.mtp_loss_weight)
        m0 = max(float(mask.sum()), 1.0)
        L = mask.shape[1]
        scales = [
            alpha * lam * (m0 / m_k) if (m_k := float(mask[:, k:].sum())) > 0.0 else 0.0
            for k in range(1, int(model.config.mtp_depth) + 1)
            if L > k
        ]
        logits, aux_logits = model.forward_with_mtp(inputs, soft_kl_scales=scales, detach_trunk=True)
        V = logits.shape[-1]
        t = mx.array(targets).reshape(-1).astype(mx.int32)
        m = mx.array(mask).reshape(-1).astype(mx.float32)
        ce = mx_nn.losses.cross_entropy(logits.reshape(-1, V).astype(mx.float32), t, reduction="none")
        loss_next = (ce * m).sum() / mx.maximum(m.sum(), 1.0)
        mtp_loss = mx.zeros(())
        targets_arr = mx.array(targets)
        mask_arr = mx.array(mask)
        for k, aux_logit in enumerate(aux_logits, start=1):
            t_k = targets_arr[:, k:].reshape(-1).astype(mx.int32)
            m_k = mask_arr[:, k:].reshape(-1).astype(mx.float32)
            ce_k = mx_nn.losses.cross_entropy(aux_logit.reshape(-1, V).astype(mx.float32), t_k, reduction="none")
            mtp_loss = mtp_loss + (ce_k * m_k).sum() / mx.maximum(m_k.sum(), 1.0)
        return loss_next + (alpha * lam + 0.2) * mtp_loss

    _, grads_tree = mx_nn.value_and_grad(m_mlx, _mlx_loss)(m_mlx)
    g_mlx = {k: np.asarray(v) for k, v in mx_tree_flatten(grads_tree)}
    assert set(g_mlx.keys()) == set(g_cuda.keys())
    for k in g_cuda:
        expected = g_cuda[k]
        actual = g_mlx[k]
        if k.endswith(".conv.weight") and expected.shape != actual.shape:
            expected = np.transpose(expected, (0, 2, 1))
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5, err_msg=f"grad mismatch on {k}")


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_allow_missing_mtp_attaches_fresh_head_and_rejects_trunk_mismatch(
    backend_name: str, tmp_path: Path
):
    backend = get_backend(backend_name)
    backend.seed(5)
    cfg_trunk = _tiny_moe_mtp_config(mtp_depth=0, mtp_soft_kl_weight=0.0)
    trunk_model = backend.model_cls(cfg_trunk)
    trunk_ckpt = tmp_path / "trunk.safetensors"
    trunk_state = trunk_model._portable_state_dict()
    save_weights(trunk_state, str(trunk_ckpt), config=cfg_trunk)

    cfg_mtp = _tiny_moe_mtp_config(mtp_depth=2, mtp_soft_kl_weight=1.0)
    backend.seed(99)
    mtp_model = backend.model_cls(cfg_mtp)
    fresh_mtp = {
        k: np.array(v, copy=True)
        for k, v in mtp_model._portable_state_dict().items()
        if k.startswith("mtp_blocks.")
    }

    load_weights(mtp_model, str(trunk_ckpt), allow_missing_mtp=True)
    loaded = mtp_model._portable_state_dict()
    for k, v in trunk_state.items():
        np.testing.assert_array_equal(np.asarray(loaded[k]), np.asarray(v))
    for k, v in fresh_mtp.items():
        np.testing.assert_array_equal(np.asarray(loaded[k]), v)

    # Missing trunk key must fail fast.
    bad_missing = {k: v for k, v in trunk_state.items() if k != "norm_f.weight"}
    bad_missing_path = tmp_path / "missing_trunk.safetensors"
    save_weights(bad_missing, str(bad_missing_path), config=cfg_trunk)
    with pytest.raises(RuntimeError):
        load_weights(mtp_model, str(bad_missing_path), allow_missing_mtp=True)

    # Unexpected key must fail fast.
    bad_extra = dict(trunk_state)
    bad_extra["rogue_param.weight"] = np.zeros((4,), dtype=np.float32)
    bad_extra_path = tmp_path / "unexpected.safetensors"
    save_weights(bad_extra, str(bad_extra_path), config=cfg_trunk)
    with pytest.raises(RuntimeError):
        load_weights(mtp_model, str(bad_extra_path), allow_missing_mtp=True)


@pytest.mark.skipif(not AVAILABLE_BACKENDS, reason="requires mlx or torch backend")
def test_collector_in_process_respects_token_budget_and_mask(tmp_path: Path):
    backend = get_backend(AVAILABLE_BACKENDS[0])
    backend.seed(12)
    cfg = _tiny_moe_mtp_config(mtp_depth=1, mtp_soft_kl_weight=1.0)
    model = backend.model_cls(cfg)
    tok = _TinyByteTokenizer()

    out_jsonl = tmp_path / "rollouts.jsonl"
    manifest = collect_on_policy_rollouts(
        builtin_clean_prompts(),
        tok,
        out_jsonl,
        RolloutCollectorConfig(target_tokens=48, max_new_tokens=16, temperature=0.8, seed=13),
        model=model,
        to_numpy=backend.to_numpy,
    )
    assert manifest["on_policy"] is True
    assert manifest["source"] == "in-process"
    assert manifest["total_completion_tokens"] >= 48
    assert (tmp_path / "rollout_manifest.json").exists()

    records = load_rollout_records(out_jsonl)
    assert len(records) >= 3
    for rec in records:
        p_len = len(rec["prompt_ids"])
        c_len = len(rec["completion_ids"])
        assert rec["mask"][: p_len - 1] == [0] * (p_len - 1)
        assert rec["mask"][p_len - 1 :] == [1] * c_len


def test_collector_rollout_client_offload_delegates_to_gorgon_serve(tmp_path: Path):
    calls: List[dict] = []

    class _MockHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            calls.append(body)
            g = int(body["group_size"])
            n = int(body["max_new_tokens"])
            lanes = [
                {
                    "token_ids": [(i + j + 1) % 64 for j in range(n)],
                    "token_logps": [],
                    "seq_logp": 0.0,
                    "finish_reason": "length",
                }
                for i in range(g)
            ]
            payload = json.dumps({
                "policy_version": 1,
                "prompt_prefill_count": 1,
                "lanes": lanes,
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        out_jsonl = tmp_path / "serve_rollouts.jsonl"
        manifest = collect_on_policy_rollouts(
            builtin_clean_prompts(),
            _TinyByteTokenizer(),
            out_jsonl,
            RolloutCollectorConfig(target_tokens=40, max_new_tokens=10, group_size=2, seed=9),
            rollout_server=f"http://127.0.0.1:{port}",
        )
        assert manifest["on_policy"] is True
        assert manifest["source"] == "gorgon-serve"
        assert manifest["total_completion_tokens"] >= 40
        assert len(calls) >= 2
        assert all(c["return_logprobs"] is False for c in calls)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_collector_rejects_excluded_datasets_and_external_teachers(tmp_path: Path):
    # 1. Hard-excluded dataset ID
    with pytest.raises(ValueError, match="hard-excluded"):
        load_clean_prompts(None, dataset_id="swe-bench/swe-smith-trajectories")

    # 2. Pre-baked external teacher completion field
    bad_teacher = tmp_path / "bad_teacher.jsonl"
    bad_teacher.write_text(
        json.dumps({"id": "1", "prompt": "def f():", "teacher_completion": "return 1"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="External/proprietary teacher fields"):
        load_clean_prompts(bad_teacher)

    # 3. Pre-baked assistant turn inside ChatML messages
    bad_chat = tmp_path / "bad_chat.jsonl"
    bad_chat.write_text(
        json.dumps({
            "id": "2",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "pre-baked answer"},
            ],
        }) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="pre-baked 'assistant'"):
        load_clean_prompts(bad_chat)


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_cli_e2e_detached_attachment_and_pretrain_continuation(backend_name: str, tmp_path: Path):
    from scripts.train_mtp_draft import run_cli

    backend = get_backend(backend_name)
    backend.seed(7)
    cfg_trunk = _tiny_moe_mtp_config(mtp_depth=0, mtp_soft_kl_weight=0.0)
    trunk_model = backend.model_cls(cfg_trunk)
    trunk_ckpt = tmp_path / "trunk_stage4.safetensors"
    trunk_state = trunk_model._portable_state_dict()
    save_weights(trunk_state, str(trunk_ckpt), config=cfg_trunk)

    # Pass 1: detached MTP attachment on mtp_depth=0 trunk (0.1.0 path)
    rollout_path = tmp_path / "rollouts.jsonl"
    distilled_path = tmp_path / "distilled_v1.safetensors"
    summary1 = run_cli([
        "--mode", "all",
        "--checkpoint", str(trunk_ckpt),
        "--mtp-depth", "1",
        "--mtp-soft-kl-weight", "1.0",
        "--mtp-ce-weight", "0.1",
        "--tokenizer", "byte",
        "--rollout-out", str(rollout_path),
        "--target-tokens", "48",
        "--max-new-tokens", "12",
        "--backend", backend_name,
        "--steps", "2",
        "--batch-size", "2",
        "--seq-len", "24",
        "--lr", "5e-3",
        "--output", str(distilled_path),
    ])
    assert summary1["detached_init"] is True
    assert summary1["trunk_invariance"]["verified"] is True
    assert summary1["stage_meta"]["stage"] == "stage6_mtp_self_distill"
    assert summary1["initial_loss"] > 0.0
    assert summary1["mean_grad_norm"] > 0.0
    assert distilled_path.exists()
    assert Path(f"{distilled_path}.config.json").exists()

    # Reload exported checkpoint cleanly into a fresh model and verify trunk bit-identity.
    reloaded_cfg = load_config_sidecar(str(distilled_path))
    assert reloaded_cfg is not None and reloaded_cfg.mtp_depth == 1
    fresh_model = backend.model_cls(reloaded_cfg)
    load_weights(fresh_model, str(distilled_path))
    reloaded_state = fresh_model._portable_state_dict()
    for k, v in trunk_state.items():
        np.testing.assert_array_equal(np.asarray(reloaded_state[k]), np.asarray(v))

    # Pass 2: pretrain-initialized MTP continuation (0.5.0 #605 path)
    distilled_v2 = tmp_path / "distilled_v2.safetensors"
    summary2 = run_cli([
        "--mode", "train",
        "--checkpoint", str(distilled_path),
        "--rollout-out", str(rollout_path),
        "--backend", backend_name,
        "--steps", "2",
        "--batch-size", "2",
        "--seq-len", "24",
        "--lr", "5e-3",
        "--output", str(distilled_v2),
    ])
    assert summary2["detached_init"] is False
    assert summary2["trunk_invariance"]["verified"] is True
    v2_keys = load_weights_dict(str(distilled_v2))
    assert any(k.startswith("mtp_blocks.0.") for k in v2_keys)
    # Metadata-only key listing matches full load_weights_dict key set on both trunk and MTP checkpoints.
    assert set(list_weight_keys(str(trunk_ckpt))) == set(trunk_state.keys())
    assert set(list_weight_keys(str(distilled_v2))) == set(v2_keys.keys())


@pytest.mark.skipif(not AVAILABLE_BACKENDS, reason="requires mlx or torch backend")
def test_stage6_code_bench_cascade_telemetry_and_sampled_lossless():
    backend = get_backend(AVAILABLE_BACKENDS[0])
    backend.seed(15)
    cfg = _tiny_moe_mtp_config(mtp_depth=1, mtp_soft_kl_weight=1.0)
    model = backend.model_cls(cfg)
    tok = _TinyByteTokenizer()
    prompts = [CodePrompt(prompt_id="p0", text="export function add(a: number, b: number)", source="test")]

    # Confirm _spec_sampled_verify_decode actually invokes step_mtp and drafts > 0 tokens.
    orig_step_mtp = model.step_mtp
    sampled_mtp_calls = 0

    def _counting_step_mtp(*args, **kwargs):
        nonlocal sampled_mtp_calls
        sampled_mtp_calls += 1
        return orig_step_mtp(*args, **kwargs)

    model.step_mtp = _counting_step_mtp
    prompt_ids = tok.encode(prompts[0].text)
    _, sampled_stats = _spec_sampled_verify_decode(
        model, prompt_ids, max_new=8, temperature=0.8, seed=42
    )
    assert sampled_stats["drafted"] > 0
    assert sampled_mtp_calls == sampled_stats["drafted"]

    sampled_mtp_calls = 0
    report = evaluate_mtp_code_benchmark(
        model,
        prompts,
        tok.encode,
        max_new=8,
        gamma=1,
        verify_greedy=True,
        verify_sampled=True,
        sample_temperature=0.8,
        seed=42,
    )
    assert report["tau"] >= 1.0
    assert report["cascade"]["greedy_lossless_verified"] is True
    assert report["cascade"]["sampled_lossless_verified"] is True
    assert report["cascade"]["mtp_drafted"] == report["total_drafted"]
    # Both spec_decode and _spec_sampled_verify_decode must have invoked step_mtp.
    assert sampled_mtp_calls > report["total_drafted"]


@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_freeze_trunk_disables_moe_balancer_and_handles_ce_weights(backend_name: str):
    """freeze_trunk=True keeps moe_route_bias bit-identical even with an active MoEBalancer,
    supports mtp_ce_weight=0.0 vs >0.0, and rejects negative mtp_ce_weight."""
    from src.train.moe_balance import MoEBalancer

    backend = get_backend(backend_name)
    backend.seed(17)
    cfg = _tiny_moe_mtp_config(mtp_depth=1, mtp_soft_kl_weight=1.0)
    model = backend.model_cls(cfg)
    model.set_moe_biases([[0.25, -0.1, 0.05, -0.2], [0.1, 0.0, -0.05, -0.05]])
    before_trunk = snapshot_trunk_hashes(model._portable_state_dict())

    opt = backend.make_optimizer(model, 1e-2)
    with pytest.raises(ValueError, match="mtp_ce_weight"):
        backend.make_sft_train_step(model, opt, freeze_trunk=True, mtp_ce_weight=-0.1)

    balancer = MoEBalancer(n_layers=2, n_experts=4, rate=0.5)
    rng = np.random.default_rng(29)
    inputs = rng.integers(0, cfg.vocab_size, size=(2, 12), dtype=np.int32)
    targets = rng.integers(0, cfg.vocab_size, size=(2, 12), dtype=np.int32)
    mask = np.zeros((2, 12), dtype=np.float32)
    mask[:, 3:] = 1.0

    for ce_w in (0.0, 0.25):
        step_fn = backend.make_sft_train_step(
            model, opt, grad_clip=1.0, balancer=balancer, freeze_trunk=True, mtp_ce_weight=ce_w
        )
        out = step_fn(model, [(inputs, targets, mask)], 1e-2)
        assert np.isfinite(out["loss"])
        assert np.isfinite(out["grad_norm"]) and out["grad_norm"] > 0.0

    assert verify_trunk_invariance(before_trunk, model._portable_state_dict())["verified"] is True


def test_collector_adversarial_exclusions_corrupt_jsonl_and_zero_completion_rows(tmp_path: Path):
    """Adversarial checks: case-insensitive claude/anthropic exclusions, case-insensitive
    teacher fields, prompt+messages assistant bypass, empty/corrupt JSONL, and zero-completion skip."""
    # Case-insensitive substring exclusion for claude / anthropic
    for bad_ds in ("my-org/Claude-Code-Prompts", "Anthropic/custom-eval", "local_CLAUDE_traces"):
        with pytest.raises(ValueError, match="clean-license exclusion marker"):
            load_clean_prompts(None, dataset_id=bad_ds)

    # Case-insensitive external teacher field
    bad_case = tmp_path / "bad_case.jsonl"
    bad_case.write_text(
        json.dumps({"prompt": "def f():", "Teacher_Completion": "pass"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="External/proprietary teacher fields"):
        load_clean_prompts(bad_case)

    # Prompt + messages assistant bypass attempt
    bad_bypass = tmp_path / "bad_bypass.jsonl"
    bad_bypass.write_text(
        json.dumps({
            "prompt": "def f():",
            "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "x"}],
        }) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="pre-baked 'assistant'"):
        load_clean_prompts(bad_bypass)

    # Empty prompt JSONL
    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text("\n   \n", encoding="utf-8")
    with pytest.raises(ValueError, match="zero valid prompt records"):
        load_clean_prompts(empty_file)

    # Corrupt prompt JSONL
    corrupt_file = tmp_path / "corrupt.jsonl"
    corrupt_file.write_text("{not valid json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        load_clean_prompts(corrupt_file)

    # Zero-completion rows in rollout JSONL are skipped safely while valid rows load
    rollout_file = tmp_path / "mixed_rollouts.jsonl"
    zero_row = {"input_ids": [1, 2, 3], "target_ids": [2, 3, 4], "mask": [0, 0, 0], "on_policy": True}
    good_row = {"input_ids": [1, 2, 3], "target_ids": [2, 3, 4], "mask": [0, 1, 1], "on_policy": True}
    rollout_file.write_text(json.dumps(zero_row) + "\n" + json.dumps(good_row) + "\n", encoding="utf-8")
    loaded = load_rollout_records(rollout_file)
    assert len(loaded) == 1
    assert loaded[0]["mask"] == [0, 1, 1]

    # Strict on_policy is True check: missing, False, string, or int values must be rejected
    for bad_idx, bad_row in enumerate([
        {"input_ids": [1, 2, 3], "target_ids": [2, 3, 4], "mask": [0, 1, 1]},
        {"input_ids": [1, 2, 3], "target_ids": [2, 3, 4], "mask": [0, 1, 1], "on_policy": False},
        {"input_ids": [1, 2, 3], "target_ids": [2, 3, 4], "mask": [0, 1, 1], "on_policy": "true"},
        {"input_ids": [1, 2, 3], "target_ids": [2, 3, 4], "mask": [0, 1, 1], "on_policy": 1},
    ]):
        bad_rollout = tmp_path / f"bad_on_policy_{bad_idx}.jsonl"
        bad_rollout.write_text(json.dumps(bad_row) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="on_policy=True"):
            load_rollout_records(bad_rollout)


def test_collector_rollout_client_mixed_empty_lanes_and_error_handling(tmp_path: Path):
    """RolloutClient offload skips empty lanes safely, fails fast when all lanes are empty,
    and propagates HTTP server errors cleanly."""
    mode = {"behavior": "mixed"}

    class _EdgeHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if mode["behavior"] == "error":
                self.send_response(500)
                self.end_headers()
                self.wfile.write(b"internal error")
                return
            if mode["behavior"] == "all_empty":
                lanes = [
                    {"token_ids": [], "token_logps": [], "seq_logp": 0.0, "finish_reason": "eos"}
                    for _ in range(int(body["group_size"]))
                ]
            else:
                # Lane 0 empty, lane 1 non-empty
                lanes = [
                    {"token_ids": [], "token_logps": [], "seq_logp": 0.0, "finish_reason": "eos"},
                    {"token_ids": [1, 2, 3, 4], "token_logps": [], "seq_logp": 0.0, "finish_reason": "length"},
                ]
            payload = json.dumps({
                "policy_version": 1,
                "prompt_prefill_count": 1,
                "lanes": lanes,
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _EdgeHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{port}"
        # 1. Mixed empty + non-empty lanes skips empty lane safely
        manifest = collect_on_policy_rollouts(
            builtin_clean_prompts(),
            _TinyByteTokenizer(),
            tmp_path / "mixed.jsonl",
            RolloutCollectorConfig(target_tokens=8, max_new_tokens=4, group_size=2, seed=1),
            rollout_server=url,
        )
        assert manifest["total_completion_tokens"] >= 8
        assert manifest["total_records"] >= 2

        # 2. All empty lanes fails fast instead of hanging (and leaves no temp shard behind)
        mode["behavior"] = "all_empty"
        empty_target = tmp_path / "empty_lanes.jsonl"
        with pytest.raises(RuntimeError, match="empty completion"):
            collect_on_policy_rollouts(
                builtin_clean_prompts(),
                _TinyByteTokenizer(),
                empty_target,
                RolloutCollectorConfig(target_tokens=8, max_new_tokens=4, group_size=2, seed=1),
                rollout_server=url,
            )
        assert not empty_target.exists()
        assert not list(tmp_path.glob(".tmp-*.jsonl"))

        # 3. HTTP 500 error propagates cleanly
        mode["behavior"] = "error"
        with pytest.raises(RuntimeError):
            collect_on_policy_rollouts(
                builtin_clean_prompts(),
                _TinyByteTokenizer(),
                tmp_path / "err.jsonl",
                RolloutCollectorConfig(target_tokens=8, max_new_tokens=4, group_size=2, seed=1),
                rollout_server=url,
            )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


@pytest.mark.skipif(not AVAILABLE_BACKENDS, reason="requires mlx or torch backend")
def test_cli_collect_mode_and_invalid_flag_combinations(tmp_path: Path):
    """CLI validates invalid flag combinations upfront and supports --mode collect cleanly."""
    from scripts.train_mtp_draft import run_cli

    backend = get_backend(AVAILABLE_BACKENDS[0])
    backend.seed(4)
    cfg = _tiny_moe_mtp_config(mtp_depth=1, mtp_soft_kl_weight=1.0)
    model = backend.model_cls(cfg)
    ckpt = tmp_path / "ckpt.safetensors"
    save_weights(model._portable_state_dict(), str(ckpt), config=cfg)

    # Invalid flag combinations
    with pytest.raises(ValueError, match="--steps"):
        run_cli(["--mode", "train", "--checkpoint", str(ckpt), "--steps", "0"])
    with pytest.raises(ValueError, match="mtp_depth >= 1"):
        run_cli(["--mode", "collect", "--checkpoint", str(ckpt), "--mtp-depth", "0"])
    with pytest.raises(ValueError, match="--mtp-ce-weight"):
        run_cli(["--mode", "train", "--checkpoint", str(ckpt), "--mtp-ce-weight", "-0.5"])
    with pytest.raises(ValueError, match="Must pass --config"):
        run_cli(["--mode", "collect"])

    # --mode collect writes rollouts + manifest without training/exporting
    rollout_out = tmp_path / "collect_only.jsonl"
    summary = run_cli([
        "--mode", "collect",
        "--checkpoint", str(ckpt),
        "--tokenizer", "byte",
        "--rollout-out", str(rollout_out),
        "--target-tokens", "24",
        "--max-new-tokens", "8",
        "--backend", AVAILABLE_BACKENDS[0],
    ])
    assert summary["mode"] == "collect"
    assert summary["rollout_manifest"]["total_completion_tokens"] >= 24
    assert rollout_out.exists()
    assert (tmp_path / "rollout_manifest.json").exists()

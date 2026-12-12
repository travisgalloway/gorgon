"""Backward Jacobian causality, packed-seg_ids cross-doc isolation, and grad_checkpoint
per-parameter exactness (#481; docs/design/23-model-verification-strategy.md §3 Stage 1).

Covers:
  1. Harness unit self-tests (`-k harness`) proving `src/conformance/grad_parity.py`
     catches injected future-token leaks, cross-doc leaks, vacuous zeroed graphs,
     missing parameter keys, and out-of-tolerance parameter gradient diffs.
  2. Backward Jacobian causality (`-k causality`): `||dL_t / dX_{>t}||_inf == 0` and
     `||dL_t / dX_{<=t}||_inf > 0` across Mamba-2 SSD, Option C GDN-2, MLA, Engram,
     and MoE (interleaved + paired) with `grad_checkpoint=False` and `True`.
  3. Packed-`seg_ids` cross-document backward isolation (`-k cross_doc`):
     `||dL_{doc A} / dX_{doc B}||_inf == 0` and `||dL_{doc A} / dX_{doc A}||_inf > 0`
     across all 5 architecture families with `grad_checkpoint=False` and `True`.
  4. Per-parameter `grad_checkpoint` exactness (`-k grad_checkpoint`):
     `grad_checkpoint=True` vs. `grad_checkpoint=False` agrees elementwise across every
     trainable parameter in fp32 (`rtol=1e-4, atol=1e-5`) on both CUDA (CPU torch) and MLX.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

try:
    import mlx.core as mx
    import mlx.nn as mx_nn
    from mlx.utils import tree_flatten
    HAVE_MLX = True
except ImportError:
    HAVE_MLX = False

try:
    import torch
    import torch.nn.functional as F
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

from src.conformance.grad_parity import (
    check_cross_doc_grad_isolation,
    check_jacobian_causality,
    compare_param_grads,
)
from src.model.blocks import MambaConfig


# ── 1. Portable harness unit self-tests ──────────────────────────────────────


def test_harness_jacobian_causality_passes_and_catches_leaks():
    rng = np.random.default_rng(0)
    grad_ok = np.zeros((2, 8, 16), dtype=np.float32)
    grad_ok[:, :4, :] = rng.normal(size=(2, 4, 16)).astype(np.float32)

    res = check_jacobian_causality(grad_ok, t=3, context="self-test")
    assert res["ok"] is True
    assert res["max_leak"] == 0.0
    assert res["max_causal"] > 0.0

    # Injected future-token leak at position t + 1
    grad_leak = grad_ok.copy()
    grad_leak[0, 4, 0] = 1e-7
    with pytest.raises(AssertionError, match="jacobian causality FAILED"):
        check_jacobian_causality(grad_leak, t=3)

    # Vacuous all-zero gradient graph
    grad_zero = np.zeros((2, 8, 16), dtype=np.float32)
    with pytest.raises(AssertionError, match="VACUOUS"):
        check_jacobian_causality(grad_zero, t=3)

    # Non-finite gradient
    grad_nan = grad_ok.copy()
    grad_nan[0, 0, 0] = np.nan
    with pytest.raises(AssertionError, match="non-finite"):
        check_jacobian_causality(grad_nan, t=3)

    # Probe at last position leaves no future tokens (invalid / vacuous)
    with pytest.raises(AssertionError, match="0 <= t < L-1"):
        check_jacobian_causality(grad_ok, t=7)

    # Out-of-range time_axis raises instead of silently wrapping
    with pytest.raises(AssertionError, match="time_axis"):
        check_jacobian_causality(grad_ok, t=3, time_axis=3)
    with pytest.raises(AssertionError, match="time_axis"):
        check_jacobian_causality(grad_ok, t=3, time_axis=-4)


def test_harness_cross_doc_isolation_passes_and_catches_leaks():
    rng = np.random.default_rng(1)
    seg = np.array([[0] * 4 + [1] * 4, [0] * 4 + [1] * 4], dtype=np.int32)
    grad_ok = np.zeros((2, 8, 16), dtype=np.float32)
    grad_ok[seg == 1] = rng.normal(size=(8, 16)).astype(np.float32)

    res = check_cross_doc_grad_isolation(grad_ok, seg, target_doc=1, context="self-test")
    assert res["ok"] is True
    assert res["max_leak"] == 0.0
    assert res["max_in_doc"] > 0.0

    # Injected cross-doc leak into doc 0
    grad_leak = grad_ok.copy()
    grad_leak[1, 3, 2] = 1e-7
    with pytest.raises(AssertionError, match="cross-doc grad isolation FAILED"):
        check_cross_doc_grad_isolation(grad_leak, seg, target_doc=1)

    # Vacuous zero gradient on target doc
    grad_zero = np.zeros((2, 8, 16), dtype=np.float32)
    with pytest.raises(AssertionError, match="VACUOUS"):
        check_cross_doc_grad_isolation(grad_zero, seg, target_doc=1)

    # Vacuous seg_ids containing only one document
    seg_single = np.zeros((2, 8), dtype=np.int32)
    with pytest.raises(AssertionError, match="VACUOUS"):
        check_cross_doc_grad_isolation(grad_ok, seg_single, target_doc=0)


def test_harness_compare_param_grads_passes_and_catches_errors():
    rng = np.random.default_rng(2)
    a = {
        "embedding.weight": rng.normal(size=(16, 8)).astype(np.float32),
        "layers.0.norm.weight": rng.normal(size=(8,)).astype(np.float32),
    }
    b = {k: v + 1e-7 for k, v in a.items()}

    res = compare_param_grads(a, b, context="self-test")
    assert res["ok"] is True
    assert res["n_params"] == 2
    assert res["n_nonzero"] == 2

    # Missing parameter key
    with pytest.raises(AssertionError, match="key mismatch"):
        compare_param_grads(a, {"embedding.weight": b["embedding.weight"]})

    # Shape mismatch
    b_shape = dict(b)
    b_shape["layers.0.norm.weight"] = np.zeros((4,), dtype=np.float32)
    with pytest.raises(AssertionError, match="shape mismatch"):
        compare_param_grads(a, b_shape)

    # Out-of-tolerance diff
    b_drift = {k: v.copy() for k, v in a.items()}
    b_drift["layers.0.norm.weight"][0] += 1e-2
    with pytest.raises(AssertionError, match="param grad parity FAILED"):
        compare_param_grads(a, b_drift)

    # Vacuous all-zero grads
    zeros = {k: np.zeros_like(v) for k, v in a.items()}
    with pytest.raises(AssertionError, match="VACUOUS"):
        compare_param_grads(zeros, zeros)

    # Non-finite value
    b_nan = {k: v.copy() for k, v in a.items()}
    b_nan["embedding.weight"][0, 0] = np.inf
    with pytest.raises(AssertionError, match="non-finite"):
        compare_param_grads(a, b_nan)

    # atol=0.0 with exact zeros in b emits no RuntimeWarning during failure formatting
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(AssertionError, match="param grad parity FAILED"):
            compare_param_grads(
                {"w": np.array([1.0, 0.0], dtype=np.float32)},
                {"w": np.array([0.0, 0.0], dtype=np.float32)},
                rtol=1e-4,
                atol=0.0,
            )


# ── Shared architecture configs & backend helpers ────────────────────────────

ARCH_NAMES = (
    "mamba2",
    "gdn2",
    "mla",
    "engram",
    "moe_interleaved",
    "moe_paired",
)


def _make_config(arch: str, *, grad_checkpoint: bool = False) -> MambaConfig:
    common = dict(
        d_model=64,
        n_layers=2,
        d_state=16,
        expand=2,
        d_conv=4,
        head_dim=16,
        chunk_size=8,
        vocab_size=64,
        seq_len=32,
        precision="fp32",
        grad_checkpoint=grad_checkpoint,
    )
    if arch == "mamba2":
        cfg = MambaConfig(**common)
    elif arch == "gdn2":
        cfg = MambaConfig(
            **common,
            recurrent_mixer="gdn2",
            gdn_n_heads=4,
            gdn_head_dim=16,
            gdn_use_rope_phase=True,
            gdn_use_trapezoidal=True,
            gdn_conv_width=4,
        )
    elif arch == "mla":
        cfg = MambaConfig(
            **common,
            attn_every=2,
            n_attn_heads=4,
            use_mla=True,
        )
    elif arch == "engram":
        cfg = MambaConfig(
            **common,
            attn_every=2,
            n_attn_heads=4,
            use_engram=True,
            engram_layers=[1],
            engram_orders=[2, 3],
            engram_n_heads=4,
            engram_head_dim=8,
            engram_table_size=67,
            engram_conv_width=4,
        )
    elif arch == "moe_interleaved":
        cfg = MambaConfig(
            **common,
            moe_every=2,
            n_experts=4,
            top_k=2,
            n_shared_experts=1,
            moe_d_ff=64,
        )
    elif arch == "moe_paired":
        cfg = MambaConfig(
            **common,
            block_mode="paired",
            recurrent_mixer="gdn2",
            gdn_n_heads=4,
            gdn_head_dim=16,
            gdn_use_rope_phase=True,
            gdn_use_trapezoidal=True,
            gdn_conv_width=4,
            attn_every=2,
            n_attn_heads=4,
            n_kv_heads=2,
            attn_qk_norm=True,
            attn_output_gate=True,
            n_experts=4,
            top_k=2,
            n_shared_experts=1,
            moe_d_ff=64,
        )
    else:
        raise ValueError(f"Unknown arch: {arch}")
    cfg.validate()
    return cfg


def _skip_if_missing_backend(backend: str) -> None:
    if backend == "cuda" and not HAVE_TORCH:
        pytest.skip("torch unavailable")
    if backend == "mlx" and not HAVE_MLX:
        pytest.skip("mlx unavailable")


def _build_model(backend: str, cfg: MambaConfig, seed: int = 7):
    if backend == "cuda":
        from src.model.cuda_backend import CUDAMambaModel

        torch.manual_seed(seed)
        model = CUDAMambaModel(cfg)
        if cfg.use_engram:
            with torch.no_grad():
                for blk in model.engram_blocks:
                    blk.w_v.weight.normal_(0.0, 0.1)
                    blk.conv.bias.normal_(0.0, 0.05)
        return model
    if backend == "mlx":
        from src.model.mlx_backend import MLXMambaModel

        mx.random.seed(seed)
        model = MLXMambaModel(cfg)
        if cfg.use_engram:
            for blk in model.engram_blocks:
                blk.w_v.weight = mx.random.normal(blk.w_v.weight.shape) * 0.1
                blk.conv.bias = mx.random.normal(blk.conv.bias.shape) * 0.05
            mx.eval(model.parameters())
        return model
    raise ValueError(f"Unknown backend: {backend}")


def _sample_batch(cfg: MambaConfig, B: int = 2, L: int = 16, seed: int = 13):
    rng = np.random.default_rng(seed)
    tokens = rng.integers(0, cfg.vocab_size, size=(B, L)).astype(np.int32)
    targets = rng.integers(0, cfg.vocab_size, size=(B, L)).astype(np.int32)
    return tokens, targets


def _grad_wrt_h_at_pos(
    backend: str,
    model,
    tokens: np.ndarray,
    targets: np.ndarray,
    t: int,
    seg_ids: np.ndarray | None = None,
) -> np.ndarray:
    """Compute dL_t / dh where L_t is cross-entropy at sequence position `t`."""
    if backend == "cuda":
        ids = torch.as_tensor(tokens, dtype=torch.long)
        tgt = torch.as_tensor(targets[:, t], dtype=torch.long)
        seg = torch.as_tensor(seg_ids, dtype=torch.long) if seg_ids is not None else None
        h = model.embedding(ids).detach().clone().requires_grad_(True)
        h_out = model._run_layers(ids, h, seg)
        logits = model._head(model.norm_f(h_out))
        loss = F.cross_entropy(logits[:, t, :], tgt)
        (grad_h,) = torch.autograd.grad(loss, h)
        return grad_h.detach().cpu().numpy()

    if backend == "mlx":
        ids = mx.array(tokens)
        tgt = mx.array(targets[:, t])
        seg = mx.array(seg_ids) if seg_ids is not None else None
        h0 = mx.stop_gradient(model.embedding(ids))

        def loss_fn(h_in):
            h_out = model._run_layers(ids, h_in, seg)
            logits = model._head(model.norm_f(h_out))
            return mx_nn.losses.cross_entropy(logits[:, t, :], tgt, reduction="mean")

        grad_h = mx.grad(loss_fn)(h0)
        mx.eval(grad_h)
        return np.array(grad_h)

    raise ValueError(f"Unknown backend: {backend}")


def _grad_wrt_h_for_doc(
    backend: str,
    model,
    tokens: np.ndarray,
    targets: np.ndarray,
    seg_ids: np.ndarray,
    target_doc: int,
) -> np.ndarray:
    """Compute dL_{doc A} / dh where L_{doc A} averages CE solely over tokens in `target_doc`."""
    mask_np = (seg_ids == target_doc).astype(np.float32)
    denom = float(mask_np.sum())
    assert denom > 0.0

    if backend == "cuda":
        ids = torch.as_tensor(tokens, dtype=torch.long)
        tgt = torch.as_tensor(targets, dtype=torch.long)
        seg = torch.as_tensor(seg_ids, dtype=torch.long)
        mask = torch.as_tensor(mask_np, dtype=torch.float32)
        h = model.embedding(ids).detach().clone().requires_grad_(True)
        h_out = model._run_layers(ids, h, seg)
        logits = model._head(model.norm_f(h_out))
        per_tok = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            tgt.reshape(-1),
            reduction="none",
        ).reshape(tokens.shape)
        loss = (per_tok * mask).sum() / denom
        (grad_h,) = torch.autograd.grad(loss, h)
        return grad_h.detach().cpu().numpy()

    if backend == "mlx":
        ids = mx.array(tokens)
        tgt = mx.array(targets)
        seg = mx.array(seg_ids)
        mask = mx.array(mask_np)
        h0 = mx.stop_gradient(model.embedding(ids))

        def loss_fn(h_in):
            h_out = model._run_layers(ids, h_in, seg)
            logits = model._head(model.norm_f(h_out))
            per_tok = mx_nn.losses.cross_entropy(logits, tgt, reduction="none")
            return mx.sum(per_tok * mask) / denom

        grad_h = mx.grad(loss_fn)(h0)
        mx.eval(grad_h)
        return np.array(grad_h)

    raise ValueError(f"Unknown backend: {backend}")


def _param_grads(
    backend: str,
    model,
    tokens: np.ndarray,
    seg_ids: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute per-parameter gradients for next-token CE loss in fp32."""
    if backend == "cuda":
        model.zero_grad(set_to_none=True)
        logits = model.forward(tokens, seg_ids)
        tgt = torch.as_tensor(tokens[:, 1:], dtype=torch.long)
        loss = F.cross_entropy(
            logits[:, :-1, :].reshape(-1, logits.shape[-1]),
            tgt.reshape(-1),
        )
        loss.backward()
        out: dict[str, np.ndarray] = {}
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            g = (
                p.grad.detach().cpu().numpy()
                if p.grad is not None
                else np.zeros_like(p.detach().cpu().numpy())
            )
            out[name] = g
        return out

    if backend == "mlx":
        ids = mx.array(tokens)
        tgt = mx.array(tokens[:, 1:])
        seg = mx.array(seg_ids) if seg_ids is not None else None

        def loss_fn(m):
            logits = m.forward(ids, seg)
            return mx_nn.losses.cross_entropy(logits[:, :-1, :], tgt, reduction="mean")

        loss, grads = mx_nn.value_and_grad(model, loss_fn)(model)
        mx.eval(loss, grads)
        return {k: np.array(v) for k, v in tree_flatten(grads)}

    raise ValueError(f"Unknown backend: {backend}")


# ── 2. Backward Jacobian causality tests ─────────────────────────────────────


@pytest.mark.parametrize("backend", ["cuda", "mlx"])
@pytest.mark.parametrize("arch", ARCH_NAMES)
@pytest.mark.parametrize("grad_checkpoint", [False, True])
def test_backward_jacobian_causality(backend: str, arch: str, grad_checkpoint: bool):
    """||dL_t / dX_{>t}||_inf == 0 and ||dL_t / dX_{<=t}||_inf > 0 across all core blocks."""
    _skip_if_missing_backend(backend)
    cfg = _make_config(arch, grad_checkpoint=grad_checkpoint)
    model = _build_model(backend, cfg, seed=11)
    tokens, targets = _sample_batch(cfg, B=2, L=16, seed=19)

    # Probe both intra-chunk (t=5) and second-chunk (t=10) positions (chunk_size=8).
    for t in (5, 10):
        grad_h = _grad_wrt_h_at_pos(backend, model, tokens, targets, t=t)
        res = check_jacobian_causality(
            grad_h,
            t=t,
            atol=0.0,
            context=f"{backend}/{arch}/ckpt={grad_checkpoint}/t={t}",
        )
        assert res["ok"] and res["max_leak"] == 0.0 and res["max_causal"] > 0.0


# ── 3. Packed-seg_ids cross-document backward isolation tests ────────────────


@pytest.mark.parametrize("backend", ["cuda", "mlx"])
@pytest.mark.parametrize("arch", ARCH_NAMES)
@pytest.mark.parametrize("grad_checkpoint", [False, True])
def test_backward_cross_doc_isolation(backend: str, arch: str, grad_checkpoint: bool):
    """||dL_{doc A} / dX_{doc B}||_inf == 0 and ||dL_{doc A} / dX_{doc A}||_inf > 0."""
    _skip_if_missing_backend(backend)
    cfg = _make_config(arch, grad_checkpoint=grad_checkpoint)
    model = _build_model(backend, cfg, seed=23)
    Q = cfg.chunk_size or 8
    assert Q > 3
    # GDN-2 supports arbitrary intra-chunk doc splits (tests/test_gdn2.py); Mamba-2 SSD's
    # contract (src/model/interface.py) requires chunk-aligned doc boundaries. In both cases
    # use heterogeneous batch rows so batch-axis broadcast bugs are caught.
    if cfg.recurrent_mixer == "gdn2":
        L = 2 * Q
        seg = np.array(
            [[0] * Q + [1] * Q, [0] * (Q - 3) + [1] * (Q + 3)],
            dtype=np.int32,
        )
    else:
        L = 3 * Q
        seg = np.array(
            [[0] * Q + [1] * (2 * Q), [0] * (2 * Q) + [1] * Q],
            dtype=np.int32,
        )
    tokens, targets = _sample_batch(cfg, B=2, L=L, seed=29)

    # Check BOTH directions: doc 0 loss must not leak into doc 1 (future), and
    # doc 1 loss must not leak back into doc 0 (across the packed boundary).
    for target_doc in (0, 1):
        grad_h = _grad_wrt_h_for_doc(backend, model, tokens, targets, seg, target_doc=target_doc)
        res = check_cross_doc_grad_isolation(
            grad_h,
            seg,
            target_doc=target_doc,
            atol=0.0,
            context=f"{backend}/{arch}/ckpt={grad_checkpoint}/doc={target_doc}",
        )
        assert res["ok"] and res["max_leak"] == 0.0 and res["max_in_doc"] > 0.0


# ── 4. Per-parameter grad_checkpoint exactness tests ─────────────────────────


@pytest.mark.parametrize("backend", ["cuda", "mlx"])
@pytest.mark.parametrize("arch", ARCH_NAMES)
@pytest.mark.parametrize("use_seg_ids", [False, True])
def test_grad_checkpoint_param_grad_exactness(
    backend: str,
    arch: str,
    use_seg_ids: bool,
    tmp_path,
):
    """grad_checkpoint=True matches grad_checkpoint=False on EVERY trainable parameter."""
    _skip_if_missing_backend(backend)
    cfg_plain = _make_config(arch, grad_checkpoint=False)
    cfg_ckpt = dataclasses.replace(cfg_plain, grad_checkpoint=True)

    m_plain = _build_model(backend, cfg_plain, seed=31)
    weights_path = str(tmp_path / f"{backend}_{arch}.safetensors")
    m_plain.save(weights_path)

    m_ckpt = _build_model(backend, cfg_ckpt, seed=99)
    m_ckpt.load(weights_path)

    Q = cfg_plain.chunk_size or 8
    assert Q > 3
    L = 2 * Q
    tokens, _ = _sample_batch(cfg_plain, B=2, L=L, seed=37)
    seg = (
        np.array(
            [[0] * Q + [1] * Q, [0] * (Q - 3) + [1] * (Q + 3)],
            dtype=np.int32,
        )
        if use_seg_ids
        else None
    )

    grads_plain = _param_grads(backend, m_plain, tokens, seg_ids=seg)
    grads_ckpt = _param_grads(backend, m_ckpt, tokens, seg_ids=seg)

    res = compare_param_grads(
        grads_plain,
        grads_ckpt,
        context=f"{backend}/{arch}/seg={use_seg_ids}",
    )
    assert res["ok"] and res["n_nonzero"] > 0

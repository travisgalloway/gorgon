"""Tests and benchmarks for fused Metal kernels (Issue #171).

Acceptance criteria verification:
  1. Kernel output == SelectiveSSM.parallel / recurrence at fp32 ~1e-4
     (same conformance style as the seam).
  2. Measured tok/s / prefill-latency improvement in the bench (#170).
"""

from __future__ import annotations

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from src.conformance.grad_parity import compare_param_grads
from src.model.blocks import load_config
from src.model.mlx_backend import MLXMambaModel, SelectiveSSM, MambaBlock, _silu, _cast, _DTYPES
from src.model.metal_kernels import (
    is_metal_fast_available,
    fused_conv_step,
    fused_ssm_recurrence,
    fused_chunked_ssd_scan,
)


@pytest.fixture(autouse=True)
def require_metal_gpu():
    if not is_metal_fast_available():
        pytest.skip("Test requires Apple Silicon GPU with Metal kernel support")


def _np(a):
    return np.array(a)


def test_metal_fast_availability_and_toggle(monkeypatch):
    assert is_metal_fast_available() is True
    monkeypatch.setenv("MONICA_DISABLE_METAL_FAST", "1")
    from src.model import metal_kernels
    # Re-read disabled flag
    old_disabled = metal_kernels._METAL_FAST_DISABLED
    try:
        metal_kernels._METAL_FAST_DISABLED = True
        assert metal_kernels.is_metal_fast_available() is False
    finally:
        metal_kernels._METAL_FAST_DISABLED = old_disabled


@pytest.mark.parametrize("L", [16, 32, 64, 128, 256, 512])
def test_fused_chunked_scan_matches_generic_parallel_fp32(L):
    """AC: Kernel output == SelectiveSSM.parallel at fp32 ~1e-4."""
    mx.random.seed(0)
    cfg = load_config("config/toy.yaml")
    ssm = SelectiveSSM(cfg)
    B, di = 2, cfg.d_inner
    x = mx.random.normal((B, L, di)) * 0.1

    y_fused = _np(ssm.parallel(x, fused=True))
    y_gen = _np(ssm.parallel(x, fused=False))

    max_diff = float(np.abs(y_fused - y_gen).max())
    assert np.allclose(y_fused, y_gen, rtol=1e-4, atol=1e-5), (
        f"L={L}: max|y_fused - y_gen| = {max_diff:.3e} exceeds fp32 ~1e-4"
    )


def test_fused_chunked_scan_return_state():
    """Carry-out state from fused scan matches generic carry-out state."""
    mx.random.seed(0)
    cfg = load_config("config/toy.yaml")
    ssm = SelectiveSSM(cfg)
    B, L, di = 2, 192, cfg.d_inner  # Forces multiple chunks (Q=64)
    x = mx.random.normal((B, L, di)) * 0.1

    y_fused, carry_fused = ssm.parallel(x, return_state=True, fused=True)
    y_gen, carry_gen = ssm.parallel(x, return_state=True, fused=False)

    diff_y = float(np.abs(_np(y_fused) - _np(y_gen)).max())
    diff_c = float(np.abs(_np(carry_fused) - _np(carry_gen)).max())

    assert np.allclose(_np(y_fused), _np(y_gen), rtol=1e-4, atol=1e-5), f"diff_y={diff_y:.3e}"
    assert np.allclose(_np(carry_fused), _np(carry_gen), rtol=1e-4, atol=1e-5), f"diff_c={diff_c:.3e}"


@pytest.mark.parametrize(
    "seg_rows",
    [
        [[0] * 64 + [1] * 64, [0] * 64 + [1] * 64],
        [[0] * 37 + [1] * 91, [0] * 25 + [1] * 40 + [2] * 63],
    ],
    ids=["chunk-aligned", "unaligned"],
)
def test_fused_chunked_scan_with_seg_ids(seg_rows):
    """Packing-aware document boundaries: cross-document state reset holds under fused=True."""
    mx.random.seed(0)
    cfg = load_config("config/toy.yaml")
    ssm = SelectiveSSM(cfg)
    B, L, di = 2, 128, cfg.d_inner
    x = mx.random.normal((B, L, di)) * 0.1
    seg_ids = mx.array(seg_rows, dtype=mx.int32)

    y_fused = _np(ssm.parallel(x, seg_ids=seg_ids, fused=True))
    y_gen = _np(ssm.parallel(x, seg_ids=seg_ids, fused=False))

    diff = float(np.abs(y_fused - y_gen).max())
    assert np.allclose(y_fused, y_gen, rtol=1e-4, atol=1e-5), f"diff with seg_ids = {diff:.3e}"


def test_fused_conv_step_parity():
    """Fused conv step matches generic conv sum + SiLU."""
    mx.random.seed(0)
    cfg = load_config("config/toy.yaml")
    block = MambaBlock(cfg)
    B, di, k = 2, cfg.d_inner, cfg.d_conv

    conv_st = mx.random.normal((B, k - 1, di))
    x_main = mx.random.normal((B, di))
    wk = block.conv.weight[:, :, 0].T
    bias = block.conv.bias

    # Fused
    xc_fused, new_st_fused = fused_conv_step(conv_st, x_main, wk, bias, B, di, k)

    # Generic
    window = mx.concatenate([conv_st, x_main[:, None, :]], axis=1)
    conv_out = mx.sum(window * wk[None], axis=1) + bias
    xc_gen = _silu(conv_out)
    new_st_gen = window[:, 1:]

    diff_xc = float(np.abs(_np(xc_fused) - _np(xc_gen)).max())
    diff_st = float(np.abs(_np(new_st_fused) - _np(new_st_gen)).max())

    assert np.allclose(_np(xc_fused), _np(xc_gen), rtol=1e-4, atol=1e-5), f"diff_xc={diff_xc:.3e}"
    assert np.allclose(_np(new_st_fused), _np(new_st_gen), rtol=1e-4, atol=1e-5), f"diff_st={diff_st:.3e}"


def test_fused_ssm_recurrence_parity():
    """AC: Kernel output == SelectiveSSM.recurrence at fp32 ~1e-4."""
    mx.random.seed(0)
    cfg = load_config("config/toy.yaml")
    ssm = SelectiveSSM(cfg)
    B, H, P, N = 2, cfg.n_heads, cfg.head_dim, cfg.d_state
    x = mx.random.normal((B, cfg.d_inner)) * 0.1
    state = mx.random.normal((B, H, P, N)) * 0.1

    y_fused, st_fused = ssm.recurrence(x, state, fused=True)
    y_gen, st_gen = ssm.recurrence(x, state, fused=False)

    diff_y = float(np.abs(_np(y_fused) - _np(y_gen)).max())
    diff_st = float(np.abs(_np(st_fused) - _np(st_gen)).max())

    assert np.allclose(_np(y_fused), _np(y_gen), rtol=1e-4, atol=1e-5), f"diff_y={diff_y:.3e}"
    assert np.allclose(_np(st_fused), _np(st_gen), rtol=1e-4, atol=1e-5), f"diff_st={diff_st:.3e}"


def test_mamba_block_step_parity():
    """MambaBlock.step with fused kernels matches generic step."""
    mx.random.seed(0)
    cfg = load_config("config/toy.yaml")
    block = MambaBlock(cfg)
    B, di, k = 2, cfg.d_inner, cfg.d_conv
    H, P, N = cfg.n_heads, cfg.head_dim, cfg.d_state

    x = mx.random.normal((B, cfg.d_model))
    conv_st = mx.random.normal((B, k - 1, di))
    ssm_st = mx.random.normal((B, H, P, N))
    st = (conv_st, ssm_st)

    out_fused, next_st_fused = block.step(x, st, fused=True)
    out_gen, next_st_gen = block.step(x, st, fused=False)

    diff_out = float(np.abs(_np(out_fused) - _np(out_gen)).max())
    diff_conv = float(np.abs(_np(next_st_fused[0]) - _np(next_st_gen[0])).max())
    diff_ssm = float(np.abs(_np(next_st_fused[1]) - _np(next_st_gen[1])).max())

    assert np.allclose(_np(out_fused), _np(out_gen), rtol=1e-4, atol=1e-5), f"diff_out={diff_out:.3e}"
    assert np.allclose(_np(next_st_fused[0]), _np(next_st_gen[0]), rtol=1e-4, atol=1e-5), f"diff_conv={diff_conv:.3e}"
    assert np.allclose(_np(next_st_fused[1]), _np(next_st_gen[1]), rtol=1e-4, atol=1e-5), f"diff_ssm={diff_ssm:.3e}"


def test_model_prefill_and_step_parity():
    """End-to-end model.prefill vs sequential model.step parity with fused kernels."""
    mx.random.seed(0)
    cfg = load_config("config/toy.yaml")
    model = MLXMambaModel(cfg)

    B, L = 2, 64
    tokens = np.random.default_rng(0).integers(0, cfg.vocab_size, size=(B, L)).astype(np.int32)
    logits_prefill, state_prefill = model.prefill(tokens)

    # Step token by token
    state = model.init_state(B)
    logits_step = []
    for t in range(L):
        tok = mx.array(tokens[:, t:t + 1])
        logit, state = model.step(tok.squeeze(1), state)
        logits_step.append(_np(logit))
    logits_step = np.stack(logits_step, axis=1)

    diff = float(np.abs(_np(logits_prefill) - logits_step).max())
    assert np.allclose(_np(logits_prefill), logits_step, rtol=1e-4, atol=1e-5), f"max diff={diff:.3e}"


def test_metal_fast_toggle_preserves_mlx_backward_grads(monkeypatch):
    """#481: Toggling MONICA_DISABLE_METAL_FAST preserves MLX training backward p.grad
    within fp32 conformance tolerance (guards inference-only Metal boundary)."""
    import mlx.nn as mx_nn
    from mlx.utils import tree_flatten
    from src.model import metal_kernels

    mx.random.seed(0)
    cfg = load_config("config/toy.yaml")
    model = MLXMambaModel(cfg)
    tokens = np.random.default_rng(7).integers(0, cfg.vocab_size, size=(2, 32)).astype(np.int32)
    ids = mx.array(tokens)
    tgt = mx.array(tokens[:, 1:])

    def _run_grads():
        def loss_fn(m):
            logits = m.forward(ids)
            return mx_nn.losses.cross_entropy(logits[:, :-1, :], tgt, reduction="mean")

        loss, grads = mx_nn.value_and_grad(model, loss_fn)(model)
        mx.eval(loss, grads)
        return {k: np.array(v) for k, v in tree_flatten(grads)}

    assert metal_kernels.is_metal_fast_available() is True
    grads_enabled = _run_grads()

    monkeypatch.setenv("MONICA_DISABLE_METAL_FAST", "1")
    monkeypatch.setattr(metal_kernels, "_METAL_FAST_DISABLED", True)
    assert metal_kernels.is_metal_fast_available() is False
    grads_disabled = _run_grads()

    res = compare_param_grads(
        grads_enabled,
        grads_disabled,
        context="metal-fast-toggle-backward",
    )
    assert res["ok"] and res["n_nonzero"] > 0


def test_selective_ssm_parallel_backward_matches_cuda(tmp_path):
    """#481: SelectiveSSM.parallel backward (input grad + every parameter p.grad) on
    Apple Silicon MLX matches CUDA/torch within fp32 tolerance."""
    torch = pytest.importorskip("torch")
    import mlx.nn as mx_nn
    from mlx.utils import tree_flatten
    from src.model.cuda_backend import CUDAMambaModel

    cfg = load_config("config/toy.yaml")
    torch.manual_seed(0)
    cuda_m = CUDAMambaModel(cfg)
    weights_path = str(tmp_path / "ssm_bw.safetensors")
    cuda_m.save(weights_path)
    mlx_m = MLXMambaModel(cfg)
    mlx_m.load(weights_path)

    cuda_ssm = cuda_m.layers[0].ssm
    mlx_ssm = mlx_m.layers[0].ssm

    rng = np.random.default_rng(11)
    B, L, di = 2, 32, cfg.d_inner
    x_np = (rng.normal(size=(B, L, di)) * 0.1).astype(np.float32)
    w_np = rng.normal(size=(B, L, di)).astype(np.float32)

    # CUDA/torch backward
    cuda_ssm.zero_grad(set_to_none=True)
    x_th = torch.tensor(x_np, dtype=torch.float32, requires_grad=True)
    w_th = torch.tensor(w_np, dtype=torch.float32)
    y_th = cuda_ssm.parallel(x_th)
    loss_th = (y_th * w_th).mean()
    loss_th.backward()
    dx_th = x_th.grad.detach().cpu().numpy()
    pgrads_th = {
        name: p.grad.detach().cpu().numpy()
        for name, p in cuda_ssm.named_parameters()
        if p.requires_grad
    }

    # MLX backward (both parameter grads and input grad)
    x_mx = mx.array(x_np)
    w_mx = mx.array(w_np)

    def _loss_params(ssm):
        return mx.mean(ssm.parallel(x_mx) * w_mx)

    def _loss_input(x_in):
        return mx.mean(mlx_ssm.parallel(x_in) * w_mx)

    loss_mx, grads_mx = mx_nn.value_and_grad(mlx_ssm, _loss_params)(mlx_ssm)
    dx_mx = mx.grad(_loss_input)(x_mx)
    mx.eval(loss_mx, grads_mx, dx_mx)
    pgrads_mx = {k: np.array(v) for k, v in tree_flatten(grads_mx)}
    dx_mx_np = np.array(dx_mx)

    assert float(np.max(np.abs(dx_mx_np))) > 0.0
    assert np.allclose(dx_mx_np, dx_th, rtol=1e-4, atol=1e-5), (
        f"SelectiveSSM.parallel dL/dx drift: max|diff|={np.max(np.abs(dx_mx_np - dx_th)):.3e}"
    )
    res = compare_param_grads(
        pgrads_mx,
        pgrads_th,
        context="SelectiveSSM.parallel/mlx-vs-cuda",
    )
    assert res["ok"] and res["n_nonzero"] > 0



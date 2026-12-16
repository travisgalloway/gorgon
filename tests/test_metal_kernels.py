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
from src.model.blocks import MambaConfig, load_config
from src.model.mlx_backend import (
    GDN2Block,
    MLXMambaModel,
    MoEBlock,
    SelectiveSSM,
    MambaBlock,
    _silu,
    _cast,
    _DTYPES,
)
from src.model.metal_kernels import (
    is_metal_fast_available,
    is_switch_glu_available,
    fused_conv_step,
    fused_ssm_recurrence,
    fused_gdn2_recurrence,
    fused_chunked_ssd_scan,
)


@pytest.fixture(autouse=True)
def require_metal_gpu():
    if not is_metal_fast_available():
        pytest.skip("Test requires Apple Silicon GPU with Metal kernel support")


def _np(a):
    return np.array(a)


def test_metal_fast_availability_and_toggle(monkeypatch):
    import importlib
    from src.model import metal_kernels

    assert is_metal_fast_available() is True
    assert is_switch_glu_available() is True

    # Dynamic env kill-switches disable both Metal fast kernels and SwitchGLU,
    # and unsetting them re-enables fast kernels cleanly (even if set at import time).
    monkeypatch.setenv("GORGON_DISABLE_METAL_FAST", "1")
    importlib.reload(metal_kernels)
    assert metal_kernels._METAL_FAST_DISABLED is False
    assert metal_kernels.is_metal_fast_available() is False
    assert metal_kernels.is_switch_glu_available() is False
    monkeypatch.delenv("GORGON_DISABLE_METAL_FAST")
    assert metal_kernels.is_metal_fast_available() is True
    assert metal_kernels.is_switch_glu_available() is True

    monkeypatch.setenv("GORGON_DISABLE_MLX_FAST_KERNELS", "1")
    assert metal_kernels.is_metal_fast_available() is False
    assert metal_kernels.is_switch_glu_available() is False
    monkeypatch.delenv("GORGON_DISABLE_MLX_FAST_KERNELS")
    assert metal_kernels.is_metal_fast_available() is True
    assert metal_kernels.is_switch_glu_available() is True

    # Module-level flag compatibility preserved.
    old_disabled = metal_kernels._METAL_FAST_DISABLED
    try:
        metal_kernels._METAL_FAST_DISABLED = True
        assert metal_kernels.is_metal_fast_available() is False
        assert metal_kernels.is_switch_glu_available() is False
    finally:
        metal_kernels._METAL_FAST_DISABLED = old_disabled
    assert metal_kernels.is_metal_fast_available() is True
    assert metal_kernels.is_switch_glu_available() is True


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
    """#481: Toggling GORGON_DISABLE_METAL_FAST preserves MLX training backward p.grad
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

    monkeypatch.setenv("GORGON_DISABLE_METAL_FAST", "1")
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


# --------------------------------------------------------------------------- #
# #535: Fused GDN-2 Metal Decode Kernel & SwitchGLU (mx.gather_mm) Tests
# --------------------------------------------------------------------------- #

def _make_gdn2_block_cfg(
    *,
    d_model: int = 32,
    gdn_n_heads: int = 4,
    gdn_head_dim: int = 8,
    gdn_use_rope_phase: bool = True,
    gdn_use_trapezoidal: bool = True,
    gdn_conv_width: int = 4,
) -> MambaConfig:
    cfg = MambaConfig(
        d_model=d_model,
        n_layers=2,
        d_state=8,
        expand=2,
        d_conv=4,
        head_dim=8,
        vocab_size=64,
        seq_len=64,
        precision="fp32",
        chunk_size=8,
        recurrent_mixer="gdn2",
        gdn_n_heads=gdn_n_heads,
        gdn_head_dim=gdn_head_dim,
        gdn_use_rope_phase=gdn_use_rope_phase,
        gdn_use_trapezoidal=gdn_use_trapezoidal,
        gdn_conv_width=gdn_conv_width,
    )
    cfg.validate()
    return cfg


def test_fused_gdn2_recurrence_matches_reference_fp32():
    """Direct kernel parity for decoupled erase/write GDN-2 recurrence."""
    mx.random.seed(12)
    B, H, D = 2, 4, 32
    S_state = mx.random.normal((B, H, D, D)) * 0.1
    q = mx.random.normal((B, H, D)) * 0.2
    k = mx.random.normal((B, H, D)) * 0.2
    v_bar = mx.random.normal((B, H, D)) * 0.2
    alpha = mx.sigmoid(mx.random.normal((B, H)))
    b_gate = 2.0 * mx.sigmoid(mx.random.normal((B, H)))
    w_gate = 2.0 * mx.sigmoid(mx.random.normal((B, H)))

    y_fused, S_fused = fused_gdn2_recurrence(S_state, q, k, v_bar, alpha, b_gate, w_gate, B, H, D)

    S_hat = alpha[..., None, None] * S_state
    Sk = mx.sum(S_hat * k[..., :, None], axis=-2)
    u = w_gate[..., None] * v_bar - b_gate[..., None] * Sk
    S_ref = S_hat + k[..., :, None] * u[..., None, :]
    y_ref = mx.sum(S_ref * q[..., :, None], axis=-2)

    assert np.allclose(_np(y_fused), _np(y_ref), rtol=1e-4, atol=1e-5)
    assert np.allclose(_np(S_fused), _np(S_ref), rtol=1e-4, atol=1e-5)

    with pytest.raises(ValueError, match="head_dim <= 256"):
        fused_gdn2_recurrence(S_state, q, k, v_bar, alpha, b_gate, w_gate, B, H, 260)


@pytest.mark.parametrize("use_rope", [True, False])
@pytest.mark.parametrize("use_trap", [True, False])
@pytest.mark.parametrize("conv_width", [1, 4])
def test_gdn2_block_step_fused_vs_generic_parity(use_rope, use_trap, conv_width):
    """GDN2Block.step fused Metal path matches pure-MLX across RoPE, trapezoidal, conv_width, and reset_mask."""
    mx.random.seed(42)
    cfg = _make_gdn2_block_cfg(
        gdn_use_rope_phase=use_rope,
        gdn_use_trapezoidal=use_trap,
        gdn_conv_width=conv_width,
    )
    block = GDN2Block(cfg)
    B, H, D = 2, cfg.gdn_n_heads_resolved, cfg.gdn_head_dim
    x = mx.random.normal((B, cfg.d_model)) * 0.2
    conv_st = mx.random.normal((B, conv_width - 1, 3 * cfg.gdn_d_inner)) * 0.1
    S_st = mx.random.normal((B, H, D, D)) * 0.1
    prev_v = mx.random.normal((B, H, D)) * 0.1 if use_trap else mx.zeros((B, 0))
    pos = mx.array([5, 11], dtype=mx.int32)
    st = (conv_st, S_st, prev_v, pos)

    for reset_mask in (None, np.array([True, False])):
        out_f, st_f = block.step(x, st, reset_mask=reset_mask, fused=True)
        out_g, st_g = block.step(x, st, reset_mask=reset_mask, fused=False)
        assert np.allclose(_np(out_f), _np(out_g), rtol=1e-4, atol=1e-5)
        for a, b_arr in zip(st_f, st_g):
            assert np.allclose(_np(a), _np(b_arr), rtol=1e-4, atol=1e-5)


def test_gdn2_block_step_head_dim_gt_256_falls_back_cleanly():
    """GDN2Block.step falls back to pure MLX without error when gdn_head_dim > 256."""
    mx.random.seed(5)
    cfg = _make_gdn2_block_cfg(
        d_model=16,
        gdn_n_heads=1,
        gdn_head_dim=260,
        gdn_use_rope_phase=False,
        gdn_use_trapezoidal=False,
        gdn_conv_width=2,
    )
    block = GDN2Block(cfg)
    B = 1
    x = mx.random.normal((B, cfg.d_model)) * 0.1
    st = (
        mx.zeros((B, 1, 3 * cfg.gdn_d_inner)),
        mx.zeros((B, 1, 260, 260)),
        mx.zeros((B, 0)),
        mx.zeros((B,), dtype=mx.int32),
    )
    out_auto, st_auto = block.step(x, st)
    out_gen, st_gen = block.step(x, st, fused=False)
    assert np.allclose(_np(out_auto), _np(out_gen), rtol=1e-5, atol=1e-6)
    assert np.allclose(_np(st_auto[1]), _np(st_gen[1]), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("block_mode", ["sequential", "paired"])
def test_switch_glu_moe_inference_parity_and_param_preservation(block_mode, monkeypatch):
    """SwitchGLU (mx.gather_mm) matches unfused gather and dense MoE in fp32 for both
    small decode batches (N*k < 64) and large prefill batches (N*k >= 64), with shared
    experts and active route bias, while preserving portable parameter counts."""
    mx.random.seed(7)
    cfg_kwargs = dict(
        d_model=32,
        n_layers=4 if block_mode == "sequential" else 2,
        d_state=8,
        expand=2,
        d_conv=4,
        head_dim=8,
        vocab_size=64,
        seq_len=64,
        precision="fp32",
        chunk_size=8,
        n_experts=6,
        top_k=2,
        n_shared_experts=1,
        moe_d_ff=24,
        moe_impl="gather",
        block_mode=block_mode,
        recurrent_mixer="gdn2" if block_mode == "paired" else "mamba2",
        gdn_n_heads=4,
        gdn_head_dim=8,
    )
    if block_mode == "sequential":
        cfg_kwargs["moe_every"] = 2
    cfg = MambaConfig(**cfg_kwargs)
    cfg.validate()
    model = MLXMambaModel(cfg)

    # Activate Loss-Free-Balancing route bias to verify biased routing + unbiased gate.
    biases = [[0.1 * (e - 2.5) for e in range(cfg.n_experts)] for _ in model.moe_blocks()]
    model.set_moe_biases(biases)

    rng = np.random.default_rng(13)
    # B=2, L=24 -> N*k = 48*2 = 96 >= 64 (exercises sorted gather_mm path in prefill)
    # step() uses B=2, N*k = 4 < 64 (exercises direct unsorted gather_mm path in decode)
    prompt = rng.integers(0, cfg.vocab_size, size=(2, 24), dtype=np.int32)
    next_tok = rng.integers(0, cfg.vocab_size, size=(2,), dtype=np.int32)

    assert is_switch_glu_available() is True
    logits_pre_sw, st_sw = model.prefill(prompt)
    logits_step_sw, _ = model.step(next_tok, st_sw)

    # Verify _switch_* caches were populated and are EXCLUDED from parameters / portable state dict.
    from mlx.utils import tree_flatten
    for blk in model.moe_blocks():
        assert blk._switch_gate_w is not None
    param_keys = {k for k, _ in tree_flatten(model.parameters())}
    assert not any("_switch" in k for k in param_keys)
    sd = model._portable_state_dict()
    assert not any("_switch" in k for k in sd)
    # Subtract active moe_route_bias keys (which are non-parameter routing state) when checking num_parameters().
    param_elems = sum(int(v.size) for k, v in sd.items() if not k.startswith("moe_route_bias."))
    assert param_elems == cfg.num_parameters()

    # Compare against unfused gather (fast kernels disabled).
    monkeypatch.setenv("GORGON_DISABLE_MLX_FAST_KERNELS", "1")
    assert is_switch_glu_available() is False
    logits_pre_unfused, st_unfused = model.prefill(prompt)
    logits_step_unfused, _ = model.step(next_tok, st_unfused)
    monkeypatch.delenv("GORGON_DISABLE_MLX_FAST_KERNELS")

    assert np.allclose(_np(logits_pre_sw), _np(logits_pre_unfused), rtol=1e-4, atol=1e-5)
    assert np.allclose(_np(logits_step_sw), _np(logits_step_unfused), rtol=1e-4, atol=1e-5)

    # Also compare against dense MoE reference on the same weights.
    for blk in model.moe_blocks():
        blk._use_gather = False
    logits_pre_dense, st_dense = model.prefill(prompt)
    logits_step_dense, _ = model.step(next_tok, st_dense)
    assert np.allclose(_np(logits_pre_sw), _np(logits_pre_dense), rtol=1e-4, atol=1e-5)
    assert np.allclose(_np(logits_step_sw), _np(logits_step_dense), rtol=1e-4, atol=1e-5)


def test_switch_glu_weight_reload_invalidates_cache(tmp_path):
    """Reloading weights via load() or update() invalidates cached _switch_* weights."""
    from mlx.utils import tree_map

    cfg = MambaConfig(
        d_model=32,
        n_layers=2,
        d_state=8,
        expand=2,
        d_conv=4,
        head_dim=8,
        vocab_size=64,
        seq_len=32,
        precision="fp32",
        chunk_size=8,
        moe_every=2,
        n_experts=4,
        top_k=2,
        moe_d_ff=24,
        moe_impl="gather",
    )
    cfg.validate()

    mx.random.seed(1)
    model_a = MLXMambaModel(cfg)
    mx.random.seed(2)
    model_b = MLXMambaModel(cfg)
    ckpt_b = str(tmp_path / "model_b.safetensors")
    model_b.save(ckpt_b)

    tokens = np.random.default_rng(3).integers(0, cfg.vocab_size, size=(1, 8), dtype=np.int32)
    tok_next = np.array([5], dtype=np.int32)

    # Populate SwitchGLU cache on model_a.
    logits_a, st_a = model_a.prefill(tokens)
    model_a.step(tok_next, st_a)
    old_refs = [blk._switch_gate_w for blk in model_a.moe_blocks()]
    assert all(r is not None for r in old_refs)

    # Reload model_b checkpoint into model_a via load().
    model_a.load(ckpt_b)
    logits_a_reloaded, st_a2 = model_a.prefill(tokens)
    step_a_reloaded, _ = model_a.step(tok_next, st_a2)
    logits_b_fresh, st_b = model_b.prefill(tokens)
    step_b_fresh, _ = model_b.step(tok_next, st_b)

    assert not np.allclose(_np(logits_a), _np(logits_a_reloaded), rtol=1e-3, atol=1e-3)
    assert np.allclose(_np(logits_a_reloaded), _np(logits_b_fresh), rtol=1e-5, atol=1e-6)
    assert np.allclose(_np(step_a_reloaded), _np(step_b_fresh), rtol=1e-5, atol=1e-6)

    # Mutate weights via update() (e.g. optimizer step / weight replacement) and confirm invalidation.
    scaled = tree_map(lambda x: x * 0.5, model_a.parameters())
    model_a.update(scaled)
    model_b.update(tree_map(lambda x: x * 0.5, model_b.parameters()))
    logits_a_upd, _ = model_a.prefill(tokens)
    logits_b_upd, _ = model_b.prefill(tokens)
    assert np.allclose(_np(logits_a_upd), _np(logits_b_upd), rtol=1e-5, atol=1e-6)


def test_mlx_fast_kernels_toggle_preserves_paired_gdn2_moe_backward_grads(monkeypatch):
    """Toggling GORGON_DISABLE_MLX_FAST_KERNELS preserves finite, identical training
    backward gradients on a paired GDN-2 + MoE model."""
    import mlx.nn as mx_nn
    from mlx.utils import tree_flatten

    mx.random.seed(9)
    cfg = MambaConfig(
        d_model=32,
        n_layers=2,
        d_state=8,
        expand=2,
        d_conv=4,
        head_dim=8,
        vocab_size=64,
        seq_len=32,
        precision="fp32",
        chunk_size=8,
        block_mode="paired",
        recurrent_mixer="gdn2",
        gdn_n_heads=4,
        gdn_head_dim=8,
        n_experts=4,
        top_k=2,
        moe_d_ff=24,
        moe_impl="gather",
    )
    cfg.validate()
    model = MLXMambaModel(cfg)
    tokens = np.random.default_rng(17).integers(0, cfg.vocab_size, size=(2, 16), dtype=np.int32)
    ids = mx.array(tokens)
    tgt = mx.array(tokens[:, 1:])

    def _run_grads():
        def loss_fn(m):
            logits = m.forward(ids)
            return mx_nn.losses.cross_entropy(logits[:, :-1, :], tgt, reduction="mean")

        loss, grads = mx_nn.value_and_grad(model, loss_fn)(model)
        mx.eval(loss, grads)
        return {k: np.array(v) for k, v in tree_flatten(grads)}

    grads_on = _run_grads()
    monkeypatch.setenv("GORGON_DISABLE_MLX_FAST_KERNELS", "1")
    grads_off = _run_grads()
    monkeypatch.delenv("GORGON_DISABLE_MLX_FAST_KERNELS")

    res = compare_param_grads(grads_on, grads_off, context="paired-gdn2-moe-fast-toggle")
    assert res["ok"] and res["n_nonzero"] > 0
    # Training forward/backward must never populate inference-only SwitchGLU caches.
    assert all(blk._switch_weight_refs is None for blk in model.moe_blocks())


def test_fused_gdn2_edge_shapes_dtypes_and_non_contiguous():
    """Adversarial coverage for fused_gdn2_recurrence & GDN2Block.step:
    non-contiguous S_state views, non-power-of-two head_dim (including D=256),
    and bf16/fp16 precision with B=3 mixed reset_mask."""
    mx.random.seed(21)
    B, H, D = 2, 3, 24
    S_orig = mx.random.normal((B, H, D, D)) * 0.1
    S_big = mx.random.normal((B, H, D * 2, D * 2)) * 0.1
    q = mx.random.normal((B, H, D)) * 0.2
    k = mx.random.normal((B, H, D)) * 0.2
    v = mx.random.normal((B, H, D)) * 0.2
    alpha = mx.sigmoid(mx.random.normal((B, H)))
    b_gate = 2.0 * mx.sigmoid(mx.random.normal((B, H)))
    w_gate = 2.0 * mx.sigmoid(mx.random.normal((B, H)))

    for S_view in (mx.swapaxes(S_orig, -1, -2), S_big[:, :, ::2, ::2]):
        y_f, S_f = fused_gdn2_recurrence(S_view, q, k, v, alpha, b_gate, w_gate, B, H, D)
        S_hat = alpha[..., None, None] * S_view
        Sk = mx.sum(S_hat * k[..., :, None], axis=-2)
        u = w_gate[..., None] * v - b_gate[..., None] * Sk
        S_ref = S_hat + k[..., :, None] * u[..., None, :]
        y_ref = mx.sum(S_ref * q[..., :, None], axis=-2)
        assert np.allclose(_np(y_f), _np(y_ref), rtol=1e-4, atol=1e-5)
        assert np.allclose(_np(S_f), _np(S_ref), rtol=1e-4, atol=1e-5)

    for head_dim in (24, 48, 256):
        cfg = _make_gdn2_block_cfg(
            d_model=32,
            gdn_n_heads=2,
            gdn_head_dim=head_dim,
            gdn_conv_width=4,
        )
        m = MLXMambaModel(cfg)
        blk = m.layers[0]
        st = m.init_state(batch_size=2)[0]
        x = mx.random.normal((2, cfg.d_model)) * 0.2
        y_f, st_f = blk.step(x, st, fused=True)
        y_u, st_u = blk.step(x, st, fused=False)
        assert np.allclose(_np(y_f), _np(y_u), rtol=1e-4, atol=1e-5)
        assert np.allclose(_np(st_f[1]), _np(st_u[1]), rtol=1e-4, atol=1e-5)

    for prec, dtype, atol in (("bf16", mx.bfloat16, 2e-2), ("fp16", mx.float16, 3e-3)):
        cfg = _make_gdn2_block_cfg(d_model=32, gdn_n_heads=2, gdn_head_dim=24)
        cfg.precision = prec
        m = MLXMambaModel(cfg)
        blk = m.layers[0]
        st0 = m.init_state(batch_size=3)[0]
        x = (mx.random.normal((3, cfg.d_model)) * 0.2).astype(dtype)
        _, st_f1 = blk.step(x, st0, fused=True)
        _, st_u1 = blk.step(x, st0, fused=False)
        rm = np.array([True, False, True])
        y_f2, st_f2 = blk.step(x, st_f1, reset_mask=rm, fused=True)
        y_u2, st_u2 = blk.step(x, st_u1, reset_mask=rm, fused=False)
        assert y_f2.dtype == dtype
        assert bool(mx.all(mx.isfinite(y_f2)))
        assert np.allclose(_np(y_f2.astype(mx.float32)), _np(y_u2.astype(mx.float32)), rtol=2e-2, atol=atol)
        assert np.allclose(_np(st_f2[1]), _np(st_u2[1]), rtol=2e-2, atol=atol)


def test_switch_glu_quantized_moe_falls_back_cleanly(monkeypatch):
    """Quantized MoE experts (`nn.QuantizedLinear`) bypass `mx.gather_mm` SwitchGLU
    cleanly without crashing and match the unfused gather path."""
    import mlx.nn as mx_nn

    mx.random.seed(15)
    cfg = MambaConfig(
        d_model=64,
        n_layers=2,
        d_state=8,
        expand=2,
        d_conv=4,
        head_dim=8,
        vocab_size=64,
        seq_len=32,
        precision="fp32",
        chunk_size=8,
        moe_every=2,
        n_experts=4,
        top_k=2,
        moe_d_ff=128,
        moe_impl="gather",
    )
    cfg.validate()
    model = MLXMambaModel(cfg)
    mx.eval(model.parameters())

    prompt = np.array([[1, 2, 3, 4]], dtype=np.int32)
    next_tok = np.array([5], dtype=np.int32)

    # Populate SwitchGLU caches via fp32 inference before quantizing.
    model.prefill(prompt)
    assert all(
        blk._switch_gate_w is not None and blk._switch_weight_refs is not None
        for blk in model.moe_blocks()
    )

    mx_nn.quantize(
        model,
        group_size=32,
        bits=4,
        class_predicate=lambda p, m: (
            isinstance(m, mx_nn.Linear)
            and m.weight.shape[-1] % 32 == 0
            and not p.endswith("router")
        ),
    )
    mx.eval(model.parameters())

    logits_pre_on, st_on = model.prefill(prompt)
    logits_step_on, _ = model.step(next_tok, st_on)
    assert all(
        blk._switch_gate_w is None
        and blk._switch_up_w is None
        and blk._switch_down_w is None
        and blk._switch_weight_refs is None
        and blk._switch_cache_dtype is None
        for blk in model.moe_blocks()
    )

    monkeypatch.setenv("GORGON_DISABLE_MLX_FAST_KERNELS", "1")
    logits_pre_off, st_off = model.prefill(prompt)
    logits_step_off, _ = model.step(next_tok, st_off)
    monkeypatch.delenv("GORGON_DISABLE_MLX_FAST_KERNELS")

    assert np.allclose(_np(logits_pre_on), _np(logits_pre_off), rtol=1e-5, atol=1e-6)
    assert np.allclose(_np(logits_step_on), _np(logits_step_off), rtol=1e-5, atol=1e-6)


def test_switch_glu_threshold_boundaries_top_k_lowp_and_post_infer_autodiff(monkeypatch):
    """SwitchGLU matches unfused gather across k in (1, 2, 4) at the exact N*k=63/64/65
    sorted/unsorted dispatch boundary, under bf16/fp16 (preserving fp32 master weights),
    and preserves exact value_and_grad parity after shared-view inference packing."""
    import mlx.nn as mx_nn
    from mlx.utils import tree_flatten
    from src.model.mlx_backend import MoEBlock

    mx.random.seed(19)
    for k_val in (1, 2, 4):
        cfg = MambaConfig(
            d_model=32,
            n_layers=1,
            d_state=8,
            expand=2,
            d_conv=4,
            head_dim=8,
            vocab_size=64,
            seq_len=128,
            precision="fp32",
            chunk_size=8,
            moe_every=1,
            n_experts=6,
            top_k=k_val,
            moe_d_ff=32,
            moe_impl="gather",
        )
        cfg.validate()
        blk = MoEBlock(cfg)
        for nk_target in (63, 64, 65):
            N = (nk_target + k_val - 1) // k_val
            x = mx.random.normal((1, N, 32)) * 0.2
            y_sw, _ = blk.forward_prefill(x)
            monkeypatch.setenv("GORGON_DISABLE_MLX_FAST_KERNELS", "1")
            y_ga, _ = blk.forward_prefill(x)
            monkeypatch.delenv("GORGON_DISABLE_MLX_FAST_KERNELS")
            assert np.allclose(_np(y_sw), _np(y_ga), rtol=1e-4, atol=1e-5)

    for prec, dtype in (("bf16", mx.bfloat16), ("fp16", mx.float16)):
        cfg_lp = MambaConfig(
            d_model=32,
            n_layers=1,
            d_state=8,
            expand=2,
            d_conv=4,
            head_dim=8,
            vocab_size=64,
            seq_len=64,
            precision=prec,
            chunk_size=8,
            moe_every=1,
            n_experts=4,
            top_k=2,
            moe_d_ff=32,
            moe_impl="gather",
        )
        cfg_lp.validate()
        blk = MoEBlock(cfg_lp)
        for N in (1, 32, 33):
            x = (mx.random.normal((1, N, 32)) * 0.2).astype(dtype)
            y_sw, _ = blk.forward_prefill(x)
            monkeypatch.setenv("GORGON_DISABLE_MLX_FAST_KERNELS", "1")
            y_ga, _ = blk.forward_prefill(x)
            monkeypatch.delenv("GORGON_DISABLE_MLX_FAST_KERNELS")
            assert y_sw.dtype == dtype and bool(mx.all(mx.isfinite(y_sw)))
            assert np.allclose(_np(y_sw.astype(mx.float32)), _np(y_ga.astype(mx.float32)), rtol=1e-3, atol=1e-3)
        # Master weights must stay fp32 under mixed precision.
        assert all(e.gate.weight.dtype == mx.float32 for e in blk.experts)

    # Verify shared-view packing during fp32 inference preserves subsequent autodiff grads.
    cfg_ad = MambaConfig(
        d_model=32,
        n_layers=2,
        d_state=8,
        expand=2,
        d_conv=4,
        head_dim=8,
        vocab_size=64,
        seq_len=32,
        precision="fp32",
        chunk_size=8,
        moe_every=2,
        n_experts=4,
        top_k=2,
        moe_d_ff=24,
        moe_impl="gather",
    )
    cfg_ad.validate()
    model = MLXMambaModel(cfg_ad)
    ids = mx.array([[1, 2, 3, 4, 5, 6]], dtype=mx.int32)
    tgt = mx.array([[2, 3, 4, 5, 6, 7]], dtype=mx.int32)

    def _loss(m):
        return mx_nn.losses.cross_entropy(m.forward(ids), tgt, reduction="mean")

    vg = mx_nn.value_and_grad(model, _loss)
    l_before, g_before = vg(model)
    mx.eval(l_before, g_before)
    g_before_np = {k: np.array(v) for k, v in tree_flatten(g_before)}

    # Trigger SwitchGLU shared-view packing via inference, then re-run value_and_grad.
    model.prefill(np.array(ids))
    l_after, g_after = vg(model)
    mx.eval(l_after, g_after)
    g_after_np = {k: np.array(v) for k, v in tree_flatten(g_after)}

    res = compare_param_grads(g_before_np, g_after_np, context="switch-glu-post-infer-autodiff")
    assert res["ok"] and res["n_nonzero"] > 0





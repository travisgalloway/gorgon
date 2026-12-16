"""Conformance and unit tests for Phase-Rotated Trapezoidal GDN-2 (#464, Option C)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from src.conformance.doc_boundary_parity import check_doc_boundary_parity
from src.conformance.forward_step_parity import check_forward_step_parity
from src.conformance.prefill_decode_parity import check_prefill_decode_parity
from src.model.backend import get_backend
from src.model.blocks import MambaConfig, is_muon_param, load_config
from src.serve.sessions import per_session_state_floats


def _make_gdn2_cfg(
    *,
    d_model: int = 32,
    n_layers: int = 2,
    gdn_n_heads: int = 4,
    gdn_head_dim: int = 8,
    gdn_use_rope_phase: bool = True,
    gdn_use_trapezoidal: bool = True,
    gdn_conv_width: int = 4,
    chunk_size: int = 8,
    attn_every: int | None = None,
    moe_every: int | None = None,
    n_experts: int = 0,
    top_k: int = 2,
    vocab_size: int = 64,
    precision: str = "fp32",
) -> MambaConfig:
    cfg = MambaConfig(
        d_model=d_model,
        n_layers=n_layers,
        d_state=8,
        expand=2,
        d_conv=4,
        head_dim=8,
        vocab_size=vocab_size,
        seq_len=64,
        precision=precision,
        chunk_size=chunk_size,
        attn_every=attn_every,
        moe_every=moe_every,
        n_experts=n_experts,
        top_k=top_k,
        recurrent_mixer="gdn2",
        gdn_n_heads=gdn_n_heads,
        gdn_head_dim=gdn_head_dim,
        gdn_use_rope_phase=gdn_use_rope_phase,
        gdn_use_trapezoidal=gdn_use_trapezoidal,
        gdn_conv_width=gdn_conv_width,
    )
    cfg.validate()
    return cfg


# --------------------------------------------------------------------------- #
# 1. Config validation, sizing, and Muon taxonomy
# --------------------------------------------------------------------------- #
def test_config_default_mamba2_unchanged():
    cfg = load_config("config/code-small-dense.yaml")
    assert cfg.recurrent_mixer == "mamba2"
    assert cfg.gdn_n_heads_resolved == 12
    assert cfg.gdn_head_dim == 64
    assert cfg.gdn_d_inner == 768
    assert cfg.num_parameters() > 0


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"recurrent_mixer": "mamba3"}, "unknown recurrent_mixer"),
        ({"recurrent_mixer": "gdn2", "gdn_head_dim": 0}, "gdn_head_dim"),
        ({"recurrent_mixer": "gdn2", "gdn_head_dim": 7, "gdn_use_rope_phase": True}, "must be even"),
        ({"recurrent_mixer": "gdn2", "gdn_n_heads": 0}, "gdn_n_heads"),
        ({"recurrent_mixer": "gdn2", "gdn_conv_width": 0}, "gdn_conv_width"),
        ({"recurrent_mixer": "gdn2", "gdn_use_rope_phase": "yes"}, "gdn_use_rope_phase"),
        ({"recurrent_mixer": "gdn2", "gdn_use_trapezoidal": 1}, "gdn_use_trapezoidal"),
    ],
)
def test_config_validation_rejects_invalid_gdn2(kwargs, match):
    base = dict(d_model=32, n_layers=2, d_state=8, head_dim=8, vocab_size=64)
    base.update(kwargs)
    cfg = MambaConfig(**base)
    with pytest.raises(ValueError, match=match):
        cfg.validate()


def test_config_allows_odd_head_dim_when_rope_disabled():
    cfg = _make_gdn2_cfg(gdn_head_dim=7, gdn_use_rope_phase=False)
    assert cfg.gdn_d_inner == 28


def test_session_state_sizing_gdn2():
    cfg_trap = _make_gdn2_cfg(n_layers=4, attn_every=4, gdn_use_trapezoidal=True)
    cfg_notrap = _make_gdn2_cfg(n_layers=4, attn_every=4, gdn_use_trapezoidal=False)
    # 3 recurrent layers (layer 3 is attention).
    expected_diff = 3 * cfg_trap.gdn_d_inner
    assert per_session_state_floats(cfg_trap) - per_session_state_floats(cfg_notrap) == expected_diff


def test_muon_param_taxonomy_for_gdn2():
    assert is_muon_param("layers.0.qkv_proj.weight", 2)
    assert is_muon_param("layers.0.g_proj.weight", 2)
    assert is_muon_param("layers.0.out_proj.weight", 2)
    assert is_muon_param("layers.0.alpha_proj.weight", 2)
    assert not is_muon_param("layers.0.conv.weight", 3)
    assert not is_muon_param("layers.0.out_norm.weight", 1)
    assert not is_muon_param("layers.0.alpha_proj.bias", 1)


# --------------------------------------------------------------------------- #
# 2. MLX backend conformance (parameter count, parity, reset_mask, seg_ids)
# --------------------------------------------------------------------------- #
def _require_mlx_backend():
    if os.environ.get("GORGON_REQUIRE_BOTH_BACKENDS") == "1":
        return get_backend("mlx")
    pytest.importorskip("mlx")
    return get_backend("mlx")


@pytest.mark.parametrize("use_trap", [True, False])
@pytest.mark.parametrize("hybrid", [False, True])
def test_mlx_gdn2_parameter_breakdown_exact(use_trap, hybrid):
    backend = _require_mlx_backend()
    cfg = _make_gdn2_cfg(
        n_layers=4,
        gdn_use_trapezoidal=use_trap,
        attn_every=4 if hybrid else None,
        moe_every=2 if hybrid else None,
        n_experts=2 if hybrid else 0,
        top_k=1 if hybrid else 2,
    )
    model = backend.model_cls(cfg)
    sd = model._portable_state_dict()
    realized = sum(int(v.size) for v in sd.values())
    assert realized == cfg.num_parameters()


@pytest.mark.parametrize("use_rope", [True, False])
@pytest.mark.parametrize("use_trap", [True, False])
@pytest.mark.parametrize("seq_len", [5, 16, 21])
def test_mlx_gdn2_forward_step_and_prefill_decode_parity(use_rope, use_trap, seq_len):
    backend = _require_mlx_backend()
    backend.seed(42)
    cfg = _make_gdn2_cfg(
        n_layers=2,
        gdn_use_rope_phase=use_rope,
        gdn_use_trapezoidal=use_trap,
        chunk_size=8,
    )
    model = backend.model_cls(cfg)
    rng = np.random.default_rng(123)
    tokens = rng.integers(0, cfg.vocab_size, size=(2, seq_len), dtype=np.int32)

    fs_res = check_forward_step_parity(model, tokens, to_numpy=backend.to_numpy)
    assert fs_res["ok"], f"forward==step failed: {fs_res}"

    if seq_len >= 6:
        pd_res = check_prefill_decode_parity(model, tokens, to_numpy=backend.to_numpy, n_decode=3)
        assert pd_res["ok"], f"prefill==decode failed: {pd_res}"


def test_mlx_gdn2_hybrid_parity():
    backend = _require_mlx_backend()
    backend.seed(7)
    cfg = _make_gdn2_cfg(
        n_layers=4,
        attn_every=4,
        moe_every=2,
        n_experts=2,
        top_k=1,
        chunk_size=8,
    )
    model = backend.model_cls(cfg)
    rng = np.random.default_rng(99)
    tokens = rng.integers(0, cfg.vocab_size, size=(2, 19), dtype=np.int32)
    assert check_forward_step_parity(model, tokens, to_numpy=backend.to_numpy)["ok"]
    assert check_prefill_decode_parity(model, tokens, to_numpy=backend.to_numpy, n_decode=4)["ok"]


@pytest.mark.parametrize("doc_lens", [[8, 8], [5, 7, 6]])
def test_mlx_gdn2_doc_boundary_isolation(doc_lens):
    backend = _require_mlx_backend()
    backend.seed(11)
    cfg = _make_gdn2_cfg(n_layers=2, chunk_size=8, gdn_use_rope_phase=True, gdn_use_trapezoidal=True)
    model = backend.model_cls(cfg)
    rng = np.random.default_rng(77)
    docs = [rng.integers(0, cfg.vocab_size, size=(dl,), dtype=np.int32).tolist() for dl in doc_lens]
    res = check_doc_boundary_parity(model, docs, cfg.chunk_size, to_numpy=backend.to_numpy)
    assert res["ok"], f"doc_boundary parity failed for {doc_lens}: {res}"

    # Also verify non-chunk-aligned mid-chunk packing isolation directly.
    packed = np.concatenate([np.asarray(d, dtype=np.int32) for d in docs])[None, :]
    seg = np.concatenate([np.full(len(d), i, dtype=np.int32) for i, d in enumerate(docs)])[None, :]
    packed_logits = backend.to_numpy(model.forward(packed, seg_ids=seg))
    off = 0
    for d in docs:
        standalone = backend.to_numpy(model.forward(np.asarray(d, dtype=np.int32)[None, :]))
        np.testing.assert_allclose(
            packed_logits[:, off : off + len(d)], standalone, rtol=1e-4, atol=1e-5
        )
        off += len(d)


def test_mlx_gdn2_step_reset_mask_and_clone_state():
    backend = _require_mlx_backend()
    backend.seed(19)
    cfg = _make_gdn2_cfg(n_layers=2, chunk_size=8, gdn_use_rope_phase=True, gdn_use_trapezoidal=True)
    model = backend.model_cls(cfg)
    rng = np.random.default_rng(55)
    prefix = rng.integers(0, cfg.vocab_size, size=(2, 6), dtype=np.int32)
    suffix = rng.integers(0, cfg.vocab_size, size=(2, 5), dtype=np.int32)

    # Advance both batch elements through prefix.
    st_live = model.init_state(2)
    for t in range(prefix.shape[1]):
        _, st_live = model.step(prefix[:, t], st_live)

    # Snapshot before reset.
    st_snap = model.clone_state(st_live)

    # Reset batch element 0 only on suffix[:, 0]; keep batch element 1 continuing.
    st_fresh = model.init_state(1)
    st_cont = model.clone_state(st_snap)
    for t in range(suffix.shape[1]):
        rm = np.array([True, False]) if t == 0 else None
        logits_live, st_live = model.step(suffix[:, t], st_live, reset_mask=rm)
        logits_fresh, st_fresh = model.step(suffix[:1, t], st_fresh)
        logits_cont, st_cont = model.step(suffix[:, t], st_cont)

        live_np = backend.to_numpy(logits_live)
        fresh_np = backend.to_numpy(logits_fresh)
        cont_np = backend.to_numpy(logits_cont)
        np.testing.assert_allclose(live_np[0], fresh_np[0], rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(live_np[1], cont_np[1], rtol=1e-4, atol=1e-5)


def test_mlx_gdn2_conv_width_1_and_prefill_seg_ids_guard():
    backend = _require_mlx_backend()
    backend.seed(29)
    cfg = _make_gdn2_cfg(n_layers=2, gdn_conv_width=1, chunk_size=8)
    model = backend.model_cls(cfg)
    rng = np.random.default_rng(202)
    tokens = rng.integers(0, cfg.vocab_size, size=(2, 13), dtype=np.int32)
    assert check_forward_step_parity(model, tokens, to_numpy=backend.to_numpy)["ok"]
    assert check_prefill_decode_parity(model, tokens, to_numpy=backend.to_numpy, n_decode=3)["ok"]

    import mlx.core as mx
    x_dummy = mx.zeros((1, 8, cfg.d_model), dtype=mx.float32)
    seg_dummy = mx.zeros((1, 8), dtype=mx.int32)
    with pytest.raises(NotImplementedError, match="seg_ids"):
        model.layers[0].forward_prefill(x_dummy, seg_ids=seg_dummy)


def test_mlx_gdn2_portable_checkpoint_roundtrip_and_train_step(tmp_path: Path):
    backend = _require_mlx_backend()
    backend.seed(23)
    cfg = _make_gdn2_cfg(n_layers=2, chunk_size=8)
    model = backend.model_cls(cfg)
    rng = np.random.default_rng(101)
    x = rng.integers(0, cfg.vocab_size, size=(2, 16), dtype=np.int32)
    y = rng.integers(0, cfg.vocab_size, size=(2, 16), dtype=np.int32)

    # Verify gradients & optimizer step produce finite loss.
    opt = backend.make_optimizer(model, base_lr=1e-3)
    step_fn = backend.make_train_step(model, opt, grad_clip=1.0)
    metrics = step_fn(model, [(x, y)], lr=1e-3)
    loss_val = metrics["loss"] if isinstance(metrics, dict) else metrics
    assert np.isfinite(float(loss_val))

    # Save and reload into a fresh model.
    ckpt = tmp_path / "gdn2.safetensors"
    model.save(str(ckpt))
    model2 = backend.model_cls(cfg)
    model2.load(str(ckpt))

    l1 = backend.to_numpy(model.forward(x))
    l2 = backend.to_numpy(model2.forward(x))
    np.testing.assert_allclose(l1, l2, rtol=1e-5, atol=1e-6)


# --------------------------------------------------------------------------- #
# 3. CUDA backend & MLX-vs-CUDA cross-backend parity
# --------------------------------------------------------------------------- #
def _require_cuda_backend():
    if os.environ.get("GORGON_REQUIRE_BOTH_BACKENDS") == "1":
        return get_backend("cuda")
    pytest.importorskip("torch")
    return get_backend("cuda")


def test_cuda_gdn2_conformance_and_mlx_parity(tmp_path: Path):
    cuda = _require_cuda_backend()
    mlx = _require_mlx_backend()

    cfg = _make_gdn2_cfg(
        n_layers=3,
        attn_every=3,
        chunk_size=8,
        gdn_use_rope_phase=True,
        gdn_use_trapezoidal=True,
    )
    mlx.seed(31)
    m_mlx = mlx.model_cls(cfg)
    ckpt = tmp_path / "shared_gdn2.safetensors"
    m_mlx.save(str(ckpt))

    m_cuda = cuda.model_cls(cfg)
    m_cuda.load(str(ckpt))

    # Parameter count exactness on CUDA.
    sd_cuda = m_cuda._portable_state_dict()
    assert sum(int(v.size) for v in sd_cuda.values()) == cfg.num_parameters()

    rng = np.random.default_rng(314)
    tokens = rng.integers(0, cfg.vocab_size, size=(2, 19), dtype=np.int32)
    seg_ids = np.array([[0] * 8 + [1] * 11, [0] * 10 + [1] * 9], dtype=np.int32)

    # CUDA single-backend parity.
    assert check_forward_step_parity(m_cuda, tokens, to_numpy=cuda.to_numpy)["ok"]
    assert check_prefill_decode_parity(m_cuda, tokens, to_numpy=cuda.to_numpy, n_decode=4)["ok"]

    # MLX == CUDA forward, seg_ids forward, prefill, step.
    np.testing.assert_allclose(
        mlx.to_numpy(m_mlx.forward(tokens)),
        cuda.to_numpy(m_cuda.forward(tokens)),
        rtol=1e-4,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        mlx.to_numpy(m_mlx.forward(tokens, seg_ids=seg_ids)),
        cuda.to_numpy(m_cuda.forward(tokens, seg_ids=seg_ids)),
        rtol=1e-4,
        atol=1e-5,
    )
    lp_mlx, st_mlx = m_mlx.prefill(tokens[:, :12])
    lp_cuda, st_cuda = m_cuda.prefill(tokens[:, :12])
    np.testing.assert_allclose(mlx.to_numpy(lp_mlx), cuda.to_numpy(lp_cuda), rtol=1e-4, atol=1e-5)

    for t in range(12, tokens.shape[1]):
        rm = np.array([True, False]) if t == 14 else None
        ls_mlx, st_mlx = m_mlx.step(tokens[:, t], st_mlx, reset_mask=rm)
        ls_cuda, st_cuda = m_cuda.step(tokens[:, t], st_cuda, reset_mask=rm)
        np.testing.assert_allclose(mlx.to_numpy(ls_mlx), cuda.to_numpy(ls_cuda), rtol=1e-4, atol=1e-5)

    # Reverse round-trip CUDA -> MLX.
    ckpt_rev = tmp_path / "cuda_to_mlx.safetensors"
    m_cuda.save(str(ckpt_rev))
    m_mlx2 = mlx.model_cls(cfg)
    m_mlx2.load(str(ckpt_rev))
    np.testing.assert_allclose(
        mlx.to_numpy(m_mlx.forward(tokens)),
        mlx.to_numpy(m_mlx2.forward(tokens)),
        rtol=1e-5,
        atol=1e-6,
    )


def test_mlx_gdn2_fast_kernel_toggle_parity(monkeypatch):
    """#535: Toggling GORGON_DISABLE_MLX_FAST_KERNELS keeps GDN-2 step (with reset_mask)
    consistent with pure MLX within fp32 tolerance."""
    mlx = _require_mlx_backend()
    mlx.seed(41)
    cfg = _make_gdn2_cfg(
        n_layers=2,
        chunk_size=8,
        gdn_use_rope_phase=True,
        gdn_use_trapezoidal=True,
    )
    model = mlx.model_cls(cfg)
    rng = np.random.default_rng(41)
    tokens = rng.integers(0, cfg.vocab_size, size=(2, 10), dtype=np.int32)

    def _run_steps():
        st = model.init_state(2)
        outs = []
        for t in range(tokens.shape[1]):
            rm = np.array([True, False]) if t == 5 else None
            logits, st = model.step(tokens[:, t], st, reset_mask=rm)
            outs.append(mlx.to_numpy(logits))
        return np.stack(outs, axis=1)

    out_on = _run_steps()
    monkeypatch.setenv("GORGON_DISABLE_MLX_FAST_KERNELS", "1")
    out_off = _run_steps()
    monkeypatch.delenv("GORGON_DISABLE_MLX_FAST_KERNELS")
    np.testing.assert_allclose(out_on, out_off, rtol=1e-4, atol=1e-5)

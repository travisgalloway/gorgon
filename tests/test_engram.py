"""Engram conditional N-gram memory tests (#461, docs/design/19-engram-conditional-memory.md).

Covers:
  - MambaConfig schema validation, parameter_breakdown / active_parameter_breakdown,
    and is_muon_param / is_engram_table_param routing.
  - Portable uint64 multi-head prime hashing, boundary-safe seg_ids / reset_mask
    extraction, step-vs-seq index parity, and int64 unsigned-mod bit-exactness.
  - MLX backend EngramBlock & MLXMambaModel fp32 parity (use_engram=False byte-identical,
    step-0 identity, parameter count match, forward==step, prefill==decode, doc_boundary,
    reset_mask step isolation, conv_width=0 vs conv_width=4, optimizer routing).
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from src.model.blocks import (
    MambaConfig,
    is_engram_table_param,
    is_muon_param,
    load_config,
)
from src.model.engram import (
    compute_engram_indices_np,
    compute_engram_step_indices_np,
    engram_hash_multipliers,
    reset_mask_to_seg_ids,
    uint64_mod_via_int64_np,
)


def _toy_engram_cfg(**overrides) -> MambaConfig:
    base = load_config("config/toy.yaml")
    defaults = dict(
        n_layers=4,
        use_engram=True,
        engram_layers=[1, 3],
        engram_orders=[2, 3],
        engram_n_heads=4,
        engram_head_dim=8,
        engram_table_size=257,
        engram_conv_width=4,
        engram_lr_scale=4.0,
    )
    defaults.update(overrides)
    cfg = dataclasses.replace(base, **defaults)
    cfg.validate()
    return cfg


# --------------------------------------------------------------------------- #
# 1. Config schema, parameter accounting, and Muon/AdamW taxonomy
# --------------------------------------------------------------------------- #
def test_engram_config_default_disabled_unchanged():
    cfg = load_config("config/toy.yaml")
    assert cfg.use_engram is False
    bd = cfg.parameter_breakdown()
    assert "engram" not in bd
    assert cfg.active_parameter_breakdown() == bd


def test_engram_config_parameter_breakdown_and_active_params():
    cfg_off = dataclasses.replace(load_config("config/toy.yaml"), n_layers=4)
    cfg_on = _toy_engram_cfg(engram_conv_width=4)
    bd = cfg_on.parameter_breakdown()
    abd = cfg_on.active_parameter_breakdown()

    d_engram = 2 * 4 * 8  # orders=2, heads=4, head_dim=8 -> 64
    d_model = cfg_on.d_model
    expected_tables = 2 * 4 * 257 * 8
    expected_proj = 2 * d_model * d_engram
    expected_norms = 2 * d_model
    expected_conv = d_model + d_model * (4 + 1)
    assert bd["engram"] == 2 * (expected_tables + expected_proj + expected_norms + expected_conv)
    assert abd["engram"] == 2 * (d_engram + expected_proj + expected_norms + expected_conv)
    assert cfg_on.num_parameters() - cfg_off.num_parameters() == bd["engram"]

    cfg_noconv = _toy_engram_cfg(engram_conv_width=0)
    assert cfg_noconv.parameter_breakdown()["engram"] == 2 * (
        expected_tables + expected_proj + expected_norms
    )


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"engram_layers": None},
        {"engram_layers": []},
        {"engram_layers": [3, 1]},          # unsorted
        {"engram_layers": [1, 1]},          # duplicate
        {"engram_layers": [-1]},            # out of range
        {"engram_layers": [99]},            # out of range
        {"engram_orders": []},
        {"engram_orders": [1, 2]},          # order < 2
        {"engram_orders": [2, 2]},          # duplicate order
        {"engram_n_heads": 0},
        {"engram_head_dim": 0},
        {"engram_table_size": 0},
        {"engram_table_size": 1 << 31},     # >= 2**31
        {"engram_conv_width": 1},           # must be 0 or >= 2
        {"engram_conv_width": -1},
        {"engram_lr_scale": 0.0},
        {"engram_lr_scale": -2.0},
        {"engram_lr_scale": float("nan")},
        {"engram_lr_scale": float("inf")},
    ],
)
def test_engram_config_validation_rejects_invalid(bad_kwargs):
    base = load_config("config/toy.yaml")
    defaults = dict(
        use_engram=True,
        engram_layers=[1],
        engram_orders=[2, 3],
        engram_n_heads=4,
        engram_head_dim=8,
        engram_table_size=257,
        engram_conv_width=4,
        engram_lr_scale=4.0,
    )
    defaults.update(bad_kwargs)
    cfg = dataclasses.replace(base, **defaults)
    with pytest.raises(ValueError):
        cfg.validate()


def test_engram_muon_and_table_param_routing():
    assert is_engram_table_param("engram_blocks.1.engram_tables.0.weight") is True
    assert is_engram_table_param("engram_blocks.1.w_k.weight") is False
    assert is_engram_table_param("engram_blocks.1.w_v.weight") is False

    # Sparse tables must NEVER route to Muon; w_k/w_v (2D) MUST route to Muon.
    assert is_muon_param("engram_blocks.1.engram_tables.0.weight", 2) is False
    assert is_muon_param("engram_blocks.1.w_k.weight", 2) is True
    assert is_muon_param("engram_blocks.1.w_v.weight", 2) is True
    # 1D norms/biases and 3D conv weights stay on AdamW.
    assert is_muon_param("engram_blocks.1.norm_h.weight", 1) is False
    assert is_muon_param("engram_blocks.1.conv.weight", 3) is False
    assert is_muon_param("engram_blocks.1.conv.bias", 1) is False


# --------------------------------------------------------------------------- #
# 2. Portable uint64 hashing & boundary-safe N-gram extraction
# --------------------------------------------------------------------------- #
def test_engram_hash_multipliers_deterministic_and_odd():
    m1 = engram_hash_multipliers(8, 3)
    m2 = engram_hash_multipliers(8, 3)
    assert m1.dtype == np.uint64
    assert m1.shape == (8, 3)
    np.testing.assert_array_equal(m1, m2)
    assert np.all((m1 & np.uint64(1)) == np.uint64(1))
    assert len(set(int(v) for v in m1.ravel())) == 24


def test_engram_hash_int64_mod_bit_exact_against_uint64():
    rng = np.random.default_rng(42)
    # Include extreme unsigned 64-bit values (MSB set -> negative in int64).
    edge = np.array(
        [0, 1, (1 << 32) - 1, 1 << 32, (1 << 63) - 1, 1 << 63, (1 << 64) - 1],
        dtype=np.uint64,
    )
    rand = rng.integers(0, 1 << 64, size=1024, dtype=np.uint64)
    vals = np.concatenate([edge, rand])
    for prime in (17, 257, 131071, 262139, 2147483647):
        expected = (vals % np.uint64(prime)).astype(np.int64)
        got = uint64_mod_via_int64_np(vals.view(np.int64), prime)
        np.testing.assert_array_equal(got, expected)


def test_engram_hash_boundary_and_step_equivalence():
    doc_a = [10, 20, 30, 40, 50]
    doc_b = [7, 8, 9, 11]
    packed = np.array([doc_a + doc_b], dtype=np.int64)
    seg = np.array([[0] * len(doc_a) + [1] * len(doc_b)], dtype=np.int64)
    rmask = np.zeros_like(seg, dtype=bool)
    rmask[0, 0] = True
    rmask[0, len(doc_a)] = True
    np.testing.assert_array_equal(reset_mask_to_seg_ids(rmask) - 1, seg)

    idx_seg = compute_engram_indices_np(packed, (2, 3), 4, 257, seg_ids=seg)
    idx_rm = compute_engram_indices_np(packed, (2, 3), 4, 257, reset_mask=rmask)
    np.testing.assert_array_equal(idx_seg, idx_rm)

    idx_a = compute_engram_indices_np(np.array([doc_a]), (2, 3), 4, 257)
    idx_b = compute_engram_indices_np(np.array([doc_b]), (2, 3), 4, 257)
    np.testing.assert_array_equal(idx_seg[:, :, : len(doc_a)], idx_a)
    np.testing.assert_array_equal(idx_seg[:, :, len(doc_a) :], idx_b)

    # Step-by-step with reset_mask must match seq-level packed indices bit-for-bit.
    hist = np.zeros((1, 2), dtype=np.int64)
    step_cols = []
    for t in range(packed.shape[1]):
        idx_t, hist = compute_engram_step_indices_np(
            packed[:, t], hist, (2, 3), 4, 257, reset_mask=rmask[:, t]
        )
        step_cols.append(idx_t)
    step_all = np.stack(step_cols, axis=-1)
    np.testing.assert_array_equal(step_all, idx_seg)


# --------------------------------------------------------------------------- #
# 3. MLX backend conformance & fp32 parity
# --------------------------------------------------------------------------- #
try:
    import mlx.core as mx
    HAVE_MLX = True
except ImportError:
    HAVE_MLX = False

try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


def _activate_engram_weights_mlx(model, seed: int = 123):
    """Populate non-zero w_v and conv.bias so Engram actively perturbs hidden states."""
    mx.random.seed(seed)
    for blk in model.engram_blocks:
        blk.w_v.weight = mx.random.normal(blk.w_v.weight.shape) * 0.1
        if blk.conv_width > 0:
            blk.conv.bias = mx.random.normal(blk.conv.bias.shape) * 0.05
    mx.eval(model.parameters())


@pytest.mark.skipif(not HAVE_MLX, reason="MLX backend not installed")
def test_engram_mlx_off_byte_identical():
    from src.model.mlx_backend import MLXMambaModel

    cfg = load_config("config/toy.yaml")
    mx.random.seed(7)
    m1 = MLXMambaModel(cfg)
    mx.random.seed(7)
    m2 = MLXMambaModel(dataclasses.replace(cfg, use_engram=False, engram_layers=[1]))

    sd1 = m1._portable_state_dict()
    sd2 = m2._portable_state_dict()
    assert list(sd1.keys()) == list(sd2.keys())
    assert not any("engram" in k for k in sd2.keys())

    toks = np.random.default_rng(0).integers(0, cfg.vocab_size, size=(2, 16)).astype(np.int32)
    y1 = np.array(m1.forward(toks))
    y2 = np.array(m2.forward(toks))
    np.testing.assert_array_equal(y1, y2)


@pytest.mark.skipif(not HAVE_MLX, reason="MLX backend not installed")
def test_engram_mlx_hash_matches_portable_numpy():
    from src.model.mlx_backend import MLXMambaModel

    cfg = _toy_engram_cfg()
    m = MLXMambaModel(cfg)
    rng = np.random.default_rng(11)
    toks = rng.integers(0, cfg.vocab_size, size=(2, 17)).astype(np.int64)
    seg = np.array([[0] * 6 + [1] * 6 + [2] * 5, [0] * 10 + [1] * 7], dtype=np.int64)

    got_noseg = np.array(m._engram_indices_seq(mx.array(toks), None))
    ref_noseg = compute_engram_indices_np(
        toks, cfg.engram_orders, cfg.engram_n_heads, cfg.engram_table_size
    )
    np.testing.assert_array_equal(got_noseg, ref_noseg)

    got_seg = np.array(m._engram_indices_seq(mx.array(toks), mx.array(seg)))
    ref_seg = compute_engram_indices_np(
        toks, cfg.engram_orders, cfg.engram_n_heads, cfg.engram_table_size, seg_ids=seg
    )
    np.testing.assert_array_equal(got_seg, ref_seg)


@pytest.mark.skipif(not HAVE_MLX, reason="MLX backend not installed")
@pytest.mark.parametrize("conv_width", [4, 0])
def test_engram_mlx_param_count_and_step0_identity(conv_width, tmp_path):
    from src.model.mlx_backend import MLXMambaModel

    cfg_off = dataclasses.replace(load_config("config/toy.yaml"), n_layers=4)
    cfg_on = _toy_engram_cfg(engram_conv_width=conv_width)

    mx.random.seed(5)
    m_off = MLXMambaModel(cfg_off)
    mx.random.seed(5)
    m_on = MLXMambaModel(cfg_on)

    # Exact parameter count match against config.num_parameters()
    sd = m_on._portable_state_dict()
    assert sum(v.size for v in sd.values()) == cfg_on.num_parameters()

    # Copy base weights into m_on (keeping step-0 zero-init w_v and conv.bias)
    base_sd = m_off._portable_state_dict()
    merged = dict(sd)
    merged.update(base_sd)
    m_on._load_portable(merged)

    toks = np.random.default_rng(3).integers(0, cfg_on.vocab_size, size=(2, 16)).astype(np.int32)
    np.testing.assert_allclose(
        np.array(m_on.forward(toks)), np.array(m_off.forward(toks)), rtol=1e-6, atol=1e-6
    )

    # Portable checkpoint save/load round-trip
    _activate_engram_weights_mlx(m_on)
    expected = np.array(m_on.forward(toks))
    ckpt = str(tmp_path / "engram.safetensors")
    m_on.save(ckpt)
    m_reloaded = MLXMambaModel(cfg_on)
    m_reloaded.load(ckpt)
    np.testing.assert_array_equal(np.array(m_reloaded.forward(toks)), expected)


@pytest.mark.skipif(not HAVE_MLX, reason="MLX backend not installed")
@pytest.mark.parametrize("conv_width", [4, 0])
def test_engram_mlx_forward_step_prefill_and_doc_boundary_parity(conv_width):
    from src.conformance.doc_boundary_parity import check_doc_boundary_parity
    from src.conformance.forward_step_parity import check_forward_step_parity
    from src.conformance.prefill_decode_parity import check_prefill_decode_parity
    from src.model.mlx_backend import MLXMambaModel

    cfg = _toy_engram_cfg(
        engram_conv_width=conv_width,
        attn_every=2,
        chunk_size=8,
    )
    mx.random.seed(19)
    m = MLXMambaModel(cfg)
    _activate_engram_weights_mlx(m, seed=29)

    toks = np.random.default_rng(7).integers(0, cfg.vocab_size, size=(2, 16)).astype(np.int32)
    fs = check_forward_step_parity(m, toks, to_numpy=np.array, rtol=1e-4, atol=1e-5)
    assert fs["ok"], fs

    pd = check_prefill_decode_parity(m, toks, to_numpy=np.array, rtol=1e-4, atol=1e-5, n_decode=4)
    assert pd["ok"], pd

    # Short prompt edge case (L=1 < max_order - 1)
    short_toks = toks[:, :5]
    pd_short = check_prefill_decode_parity(m, short_toks, to_numpy=np.array, rtol=1e-4, atol=1e-5, n_decode=4)
    assert pd_short["ok"], pd_short

    docs = [
        [3, 14, 15, 92, 65, 35],
        [27, 18, 28, 18, 28, 45, 90],
        [1, 2, 3, 4],
    ]
    db = check_doc_boundary_parity(m, docs, chunk_size=8, to_numpy=np.array, rtol=1e-4, atol=1e-5)
    assert db["ok"], db


@pytest.mark.skipif(not HAVE_MLX, reason="MLX backend not installed")
def test_engram_mlx_step_reset_mask_isolation():
    from src.model.mlx_backend import MLXMambaModel

    cfg = _toy_engram_cfg(engram_conv_width=4, engram_layers=[1])
    mx.random.seed(31)
    m = MLXMambaModel(cfg)
    _activate_engram_weights_mlx(m, seed=37)

    # Warm up batch=2 for 3 steps so history and conv_state are non-zero.
    st = m.init_state(2)
    for t in range(3):
        _, st = m.step(np.array([10 + t, 20 + t], dtype=np.int32), st)

    # Reset ONLY batch item 0 on next Engram step.
    blk = m.engram_blocks[0]
    h_in = mx.random.normal((2, cfg.d_model))
    idx_reset, new_hist = m._engram_indices_step(
        mx.array([99, 88], dtype=mx.int32), st[1], reset_mask=np.array([True, False])
    )
    out_mixed, new_conv = blk.step(h_in, idx_reset, st[2][0], reset_mask=np.array([True, False]))

    # Compare item 0 against a fresh zero-state Engram step.
    fresh_st = m.init_state(1)
    idx_fresh, fresh_hist = m._engram_indices_step(mx.array([99], dtype=mx.int32), fresh_st[1])
    out_fresh, fresh_conv = blk.step(h_in[:1], idx_fresh, fresh_st[2][0])

    np.testing.assert_array_equal(np.array(new_hist[:1]), np.array(fresh_hist))
    np.testing.assert_allclose(np.array(out_mixed[:1]), np.array(out_fresh), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.array(new_conv[:1]), np.array(fresh_conv), rtol=1e-5, atol=1e-6)
    # Item 1's history must retain its previous token (22), not zeroed.
    assert int(np.array(new_hist)[1, 0]) == 22


# --------------------------------------------------------------------------- #
# 4. Optimizer routing & training step verification
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not HAVE_MLX, reason="MLX backend not installed")
def test_engram_mlx_optimizer_routing_and_train_step():
    import mlx.optimizers as optim
    from src.model.backend import get_backend

    backend = get_backend("mlx")
    cfg = _toy_engram_cfg(engram_lr_scale=4.0)
    backend.seed(41)
    model = backend.model_cls(cfg)
    opt = backend.make_optimizer(model, base_lr=1e-3)

    assert isinstance(opt, optim.MultiOptimizer)
    assert len(opt.optimizers) == 2
    assert opt.optimizers[0].weight_decay == 0.0
    assert float(opt.optimizers[0].learning_rate.item()) == pytest.approx(4e-3)
    assert float(opt.optimizers[1].learning_rate.item()) == pytest.approx(1e-3)

    # Verify a real train step updates learning rates with _lr_scales and produces finite loss/grads.
    train_step = backend.make_train_step(model, opt, grad_clip=1.0)
    rng = np.random.default_rng(42)
    x = rng.integers(0, cfg.vocab_size, size=(2, 16)).astype(np.int32)
    y = rng.integers(0, cfg.vocab_size, size=(2, 16)).astype(np.int32)
    res = train_step(model, [(x, y)], lr=2e-3)
    assert np.isfinite(res["loss"])
    assert np.isfinite(res["grad_norm"])
    assert float(opt.optimizers[0].learning_rate.item()) == pytest.approx(8e-3)
    assert float(opt.optimizers[1].learning_rate.item()) == pytest.approx(2e-3)

    # Disabled Engram must still return a plain AdamW (unchanged).
    cfg_off = load_config("config/toy.yaml")
    opt_off = backend.make_optimizer(backend.model_cls(cfg_off), base_lr=1e-3)
    assert isinstance(opt_off, optim.AdamW)
    assert not isinstance(opt_off, optim.MultiOptimizer)


@pytest.mark.skipif(not HAVE_MLX, reason="MLX backend not installed")
def test_engram_mlx_hidden_states_and_grad_checkpoint():
    from src.model.backend import get_backend
    from src.model.mlx_backend import MLXMambaModel

    cfg = _toy_engram_cfg(grad_checkpoint=True)
    mx.random.seed(51)
    m = MLXMambaModel(cfg)
    _activate_engram_weights_mlx(m, seed=53)

    toks = np.random.default_rng(5).integers(0, cfg.vocab_size, size=(2, 12)).astype(np.int32)
    hs = m.hidden_states(toks)
    assert len(hs) == cfg.n_layers + 1
    np.testing.assert_allclose(
        np.array(m.norm_f(hs[-1])),
        np.array(m.forward_hidden(toks)),
        rtol=1e-5,
        atol=1e-6,
    )

    backend = get_backend("mlx")
    opt = backend.make_optimizer(m, base_lr=1e-3)
    step_fn = backend.make_train_step(m, opt, grad_clip=1.0)
    res = step_fn(m, [(toks, toks)], lr=1e-3)
    assert np.isfinite(res["loss"])
    assert np.isfinite(res["grad_norm"])


# --------------------------------------------------------------------------- #
# 5. Hypothesis PBT: MLX uint64 prime hashing wraparound & seq/step parity
# --------------------------------------------------------------------------- #
_MLX_ENGRAM_PBT_MODEL = None


def _get_mlx_engram_pbt_model():
    global _MLX_ENGRAM_PBT_MODEL
    if _MLX_ENGRAM_PBT_MODEL is None:
        from src.model.mlx_backend import MLXMambaModel

        cfg = _toy_engram_cfg(
            n_layers=2,
            engram_layers=[0],
            engram_orders=[2, 3],
            engram_n_heads=3,
            engram_head_dim=4,
            engram_table_size=262139,
            engram_conv_width=2,
        )
        mx.random.seed(61)
        _MLX_ENGRAM_PBT_MODEL = MLXMambaModel(cfg)
    return _MLX_ENGRAM_PBT_MODEL


@pytest.mark.skipif(not HAVE_MLX, reason="MLX backend not installed")
def test_engram_mlx_uint64_wraparound_pbt():
    from hypothesis import given, settings, strategies as st

    u64_st = st.one_of(
        st.sampled_from([
            0,
            1,
            (1 << 31) - 1,
            (1 << 32) - 1,
            1 << 32,
            (1 << 63) - 2,
            (1 << 63) - 1,
            1 << 63,
            (1 << 63) + 1,
            (1 << 64) - 2,
            (1 << 64) - 1,
        ]),
        st.integers(min_value=0, max_value=(1 << 64) - 1),
    )
    prime_st = st.one_of(
        st.sampled_from([2, 17, 257, 262139, (1 << 31) - 1]),
        st.integers(min_value=2, max_value=(1 << 31) - 1),
    )

    @settings(max_examples=100, deadline=None)
    @given(values=st.lists(u64_st, min_size=1, max_size=12), prime=prime_st)
    def _check_mod(values: list[int], prime: int):
        u64_np = np.array(values, dtype=np.uint64)
        expected = (u64_np % np.uint64(prime)).astype(np.int64)
        mlx_mod = np.array(
            (mx.array(u64_np, dtype=mx.uint64) % mx.array(prime, dtype=mx.uint64)).astype(mx.int64)
        )
        np.testing.assert_array_equal(mlx_mod, expected)
        np.testing.assert_array_equal(uint64_mod_via_int64_np(u64_np.view(np.int64), prime), expected)

    _check_mod()


@pytest.mark.skipif(not HAVE_MLX, reason="MLX backend not installed")
def test_engram_mlx_indices_seq_and_step_large_tokens_pbt():
    from hypothesis import given, settings, strategies as st

    m = _get_mlx_engram_pbt_model()
    cfg = m.config

    @settings(max_examples=50, deadline=None)
    @given(
        B=st.integers(min_value=1, max_value=3),
        L=st.integers(min_value=1, max_value=6),
        seed=st.integers(min_value=0, max_value=10_000),
    )
    def _check_indices(B: int, L: int, seed: int):
        rng = np.random.default_rng(seed)
        toks = rng.integers(0, 1 << 32, size=(B, L), dtype=np.int64)
        toks[0, 0] = (1 << 32) - 1
        reset_mask = rng.integers(0, 2, size=(B, L)).astype(bool)
        seg_ids = reset_mask_to_seg_ids(reset_mask)

        expected = compute_engram_indices_np(
            toks, cfg.engram_orders, cfg.engram_n_heads, cfg.engram_table_size, seg_ids=seg_ids
        )
        got_seq = np.array(
            m._engram_indices_seq(mx.array(toks, dtype=mx.int64), mx.array(seg_ids, dtype=mx.int64))
        )
        np.testing.assert_array_equal(got_seq, expected)

        hist = mx.zeros((B, cfg.engram_max_order - 1), dtype=mx.int64)
        step_cols = []
        for t in range(L):
            idx_t, hist = m._engram_indices_step(
                mx.array(toks[:, t], dtype=mx.int64), hist, reset_mask=reset_mask[:, t]
            )
            step_cols.append(np.array(idx_t))
        got_step = np.stack(step_cols, axis=-1)
        np.testing.assert_array_equal(got_step, expected)

    _check_indices()


# --------------------------------------------------------------------------- #
# 3. Scaled prime Engram tables (1,048,573), INT8 quantization & mmap store (#550)
# --------------------------------------------------------------------------- #
def test_engram_1048573_parameter_breakdown_and_prod_default_unchanged():
    base_v2 = load_config("config/code-large-v2.yaml")
    # Production config MUST stay at baseline 262,139 until Stage 2 gate passes.
    assert base_v2.engram_table_size == 262139

    scaled = dataclasses.replace(base_v2, engram_table_size=1048573)
    scaled.validate()

    # 2 layers * 16 tables * 1,048,573 rows * 32 head_dim = 1,073,738,752 table params
    expected_table_params = len(scaled.engram_layers) * len(scaled.engram_orders) * scaled.engram_n_heads * 1048573 * scaled.engram_head_dim
    assert expected_table_params == 1_073_738_752
    bd_base = base_v2.parameter_breakdown()
    bd_scaled = scaled.parameter_breakdown()
    base_table_params = len(base_v2.engram_layers) * len(base_v2.engram_orders) * base_v2.engram_n_heads * 262139 * base_v2.engram_head_dim
    assert bd_scaled["engram"] - bd_base["engram"] == expected_table_params - base_table_params
    assert bd_scaled["engram"] >= expected_table_params
    # Active parameters per token MUST remain unchanged when scaling table size.
    assert scaled.active_num_parameters() == base_v2.active_num_parameters()


def test_engram_1048573_splitmix64_hashing_and_int64_mod():
    prime = 1_048_573
    rng = np.random.default_rng(123)
    toks = rng.integers(0, 50_000, size=(2, 24), dtype=np.int64)
    reset_mask = np.zeros((2, 24), dtype=bool)
    reset_mask[0, 11] = True
    reset_mask[1, 7] = True
    seg_ids = reset_mask_to_seg_ids(reset_mask)

    seq_idx = compute_engram_indices_np(toks, [2, 3], 8, prime, seg_ids=seg_ids)
    assert seq_idx.shape == (16, 2, 24)
    assert seq_idx.min() >= 0 and seq_idx.max() < prime

    # Step-vs-seq parity at prime=1,048,573
    hist = np.zeros((2, 2), dtype=np.int64)
    step_cols = []
    for t in range(24):
        idx_t, hist = compute_engram_step_indices_np(
            toks[:, t], hist, [2, 3], 8, prime, reset_mask=reset_mask[:, t]
        )
        step_cols.append(idx_t)
    np.testing.assert_array_equal(np.stack(step_cols, axis=-1), seq_idx)

    # Signed int64 unsigned-mod bit-exactness at 1,048,573
    u64_vals = rng.integers(0, np.iinfo(np.uint64).max, size=1024, dtype=np.uint64)
    expected = (u64_vals % np.uint64(prime)).astype(np.int64)
    got = uint64_mod_via_int64_np(u64_vals.view(np.int64), prime)
    np.testing.assert_array_equal(got, expected)


def test_engram_int8_rowwise_compression_error_and_bytes_per_token():
    from src.eval.quantize import (
        dequantize_engram_int8_rowwise,
        quant_error,
        quantize_engram_int8_rowwise,
    )
    from src.model.engram import MmapEngramTableStore

    rng = np.random.default_rng(77)
    w = (rng.standard_normal((1031, 32)) * 0.02).astype(np.float32)
    w[0] = 0.0  # all-zero row safety

    q, scales = quantize_engram_int8_rowwise(w, scale_dtype="float16")
    assert q.dtype == np.int8 and q.shape == (1031, 32)
    assert scales.dtype == np.float16 and scales.shape == (1031,)
    assert np.isfinite(scales).all()

    deq = dequantize_engram_int8_rowwise(q, scales)
    assert deq.dtype == np.float32 and deq.shape == w.shape
    np.testing.assert_array_equal(deq[0], np.zeros(32, dtype=np.float32))
    err = quant_error(w, deq)
    assert err["rel_rms"] < 0.01, f"INT8 Engram rel_rms too high: {err}"

    # Extreme outlier rows (float16 overflow and underflow) must stay finite (zero NaN/Inf).
    w_ext = np.zeros((3, 32), dtype=np.float32)
    w_ext[0, 0] = 1e9      # absmax / 127 > float16.max -> clamped finite scale, saturated int8
    w_ext[0, 1] = -1e9
    w_ext[1, 0] = 1e-10    # underflows float16 scale to 0.0 -> zero dequant, no div-by-zero
    w_ext[2, :] = 0.0
    q_ext, s_ext = quantize_engram_int8_rowwise(w_ext, scale_dtype="float16")
    deq_ext = dequantize_engram_int8_rowwise(q_ext, s_ext)
    assert np.isfinite(s_ext).all() and np.isfinite(deq_ext).all()
    assert q_ext[0, 0] == 127 and q_ext[0, 1] == -127
    np.testing.assert_array_equal(deq_ext[2], np.zeros(32, dtype=np.float32))

    # Footprint: ~2x vs BF16 (2 B/elem) and ~4x vs FP32 (4 B/elem)
    int8_bytes = q.nbytes + scales.nbytes
    bf16_bytes = w.size * 2
    fp32_bytes = w.size * 4
    assert bf16_bytes / int8_bytes > 1.85
    assert fp32_bytes / int8_bytes > 3.70

    # Constant 1.0 KB/token INT8 read contract for Gorgon v2 (2 layers * 16 tables * 32B)
    assert MmapEngramTableStore.int8_bytes_per_token(16, 32, n_layers=2) == 1024
    assert MmapEngramTableStore.int8_bytes_per_token(16, 32, n_layers=2, include_scales=True) == 1088


def test_engram_int8_mmap_store_and_cli_checkpoint_roundtrip(tmp_path):
    from scripts.quantize_checkpoint import main as quant_cli
    from src.eval.quantize import (
        dequantize_engram_int8_state_dict,
        dequantize_portable_state_dict,
        engram_int8_targets,
        quantize_engram_int8_state_dict,
    )
    from src.model.engram import MmapEngramTableStore
    from src.train.checkpoint import load_quant_sidecar, load_weights_dict, save_weights

    cfg = _toy_engram_cfg(engram_table_size=101, engram_head_dim=32, engram_n_heads=4, engram_orders=[2, 3])
    rng = np.random.default_rng(99)
    sd = {
        "embedding.weight": (rng.standard_normal((cfg.vocab_size, 64)) * 0.02).astype(np.float32),
        "layers.0.mamba.in_proj.weight": (rng.standard_normal((128, 64)) * 0.02).astype(np.float32),
    }
    for e_idx in range(len(cfg.engram_layers)):
        for t in range(len(cfg.engram_orders) * cfg.engram_n_heads):
            sd[f"engram_blocks.{e_idx}.engram_tables.{t}.weight"] = (
                rng.standard_normal((cfg.engram_table_size, cfg.engram_head_dim)) * 0.02
            ).astype(np.float32)

    fp_path = tmp_path / "engram_fp.safetensors"
    save_weights(sd, str(fp_path), config=cfg)

    # 1. --engram-int8-only CLI export
    i8_only_path = tmp_path / "engram_i8_only.safetensors"
    quant_cli(["--weights", str(fp_path), "--engram-int8-only", "--out", str(i8_only_path)])
    qblock = load_quant_sidecar(str(i8_only_path))
    assert qblock is not None
    assert qblock["targets"] == {}
    assert qblock["engram_int8"]["mode"] == "symmetric_row_int8"
    assert len(qblock["engram_int8"]["targets"]) == len(engram_int8_targets(sd))

    qsd = load_weights_dict(str(i8_only_path))
    full_deq = dequantize_engram_int8_state_dict(qsd, qblock["engram_int8"])

    # Verify MmapEngramTableStore gathers exact dequantized rows on demand
    toks = rng.integers(0, cfg.vocab_size, size=(2, 12), dtype=np.int64)
    indices = compute_engram_indices_np(
        toks, cfg.engram_orders, cfg.engram_n_heads, cfg.engram_table_size
    )
    with MmapEngramTableStore(str(i8_only_path)) as store:
        assert store.is_int8_table("engram_blocks.0.engram_tables.0")
        got_block = store.gather_block("engram_blocks.0", indices)
        # Empty index array returns empty float32 array with matching trailing head_dim.
        empty_rows = store.gather_table_rows(
            "engram_blocks.0.engram_tables.0", np.empty((2, 0), dtype=np.int64)
        )
        assert empty_rows.shape == (2, 0, cfg.engram_head_dim)
        assert empty_rows.dtype == np.float32
        # Missing table key raises KeyError cleanly.
        with pytest.raises(KeyError, match="not found"):
            store.gather_table_rows("engram_blocks.0.engram_tables.99", np.array([0]))
    # Reading after context exit raises RuntimeError.
    with pytest.raises(RuntimeError, match="closed"):
        store.gather_table_rows("engram_blocks.0.engram_tables.0", np.array([0]))
    ref_parts = [
        full_deq[f"engram_blocks.0.engram_tables.{t}.weight"][indices[t]]
        for t in range(indices.shape[0])
    ]
    ref_block = np.concatenate(ref_parts, axis=-1)
    np.testing.assert_allclose(got_block, ref_block, rtol=1e-6, atol=1e-6)

    # 2. Combined --w4-kv8-policy --engram-int8 CLI export
    combo_path = tmp_path / "engram_combo.safetensors"
    quant_cli(["--weights", str(fp_path), "--w4-kv8-policy", "--engram-int8", "--out", str(combo_path)])
    combo_qb = load_quant_sidecar(str(combo_path))
    assert combo_qb["targets"] and combo_qb["engram_int8"]["targets"]
    combo_deq = dequantize_portable_state_dict(load_weights_dict(str(combo_path)), combo_qb)
    assert set(combo_deq.keys()) == set(sd.keys())
    for k, v in combo_deq.items():
        assert v.shape == sd[k].shape and v.dtype == np.float32


@pytest.mark.skipif(not (HAVE_MLX or HAVE_TORCH), reason="no backend available")
@pytest.mark.parametrize(
    "backend_name",
    [b for b, ok in (("mlx", HAVE_MLX), ("cuda", HAVE_TORCH)) if ok],
)
def test_engram_int8_checkpoint_load_and_keep_int8_serving(backend_name, tmp_path):
    from scripts.quantize_checkpoint import main as quant_cli
    from src.model.backend import get_backend
    from src.train.checkpoint import load_weights

    backend = get_backend(backend_name)
    cfg = _toy_engram_cfg(engram_table_size=101, engram_head_dim=32, engram_n_heads=4, engram_orders=[2, 3])
    src = backend.model_cls(cfg)
    # Give w_v non-zero weights so Engram residual is active (not step-0 zero-init identity).
    sd = src._portable_state_dict()
    rng = np.random.default_rng(31)
    for k in list(sd.keys()):
        if k.endswith(".w_v.weight"):
            sd[k] = (rng.standard_normal(sd[k].shape) * 0.05).astype(np.float32)
    src._load_portable(sd)

    fp_path = tmp_path / f"engram_{backend_name}.safetensors"
    src.save(str(fp_path))

    i8_path = tmp_path / f"engram_{backend_name}_i8.safetensors"
    quant_cli(["--weights", str(fp_path), "--engram-int8-only", "--out", str(i8_path)])

    m_deq = backend.model_cls(cfg)
    load_weights(m_deq, str(i8_path), keep_engram_int8=False)

    m_i8 = backend.model_cls(cfg)
    load_weights(m_i8, str(i8_path), keep_engram_int8=True)
    assert all(blk._use_int8_tables for blk in m_i8.engram_blocks)

    toks = rng.integers(0, cfg.vocab_size, size=(2, 12), dtype=np.int32)
    out_deq = backend.to_numpy(m_deq.forward(toks))
    out_i8 = backend.to_numpy(m_i8.forward(toks))
    np.testing.assert_allclose(out_i8, out_deq, rtol=1e-5, atol=1e-5)

    # Also verify prefill + step match between dequantized and live INT8 serving.
    pf_deq, st_deq = m_deq.prefill(toks[:, :-1], last_only=True)
    pf_i8, st_i8 = m_i8.prefill(toks[:, :-1], last_only=True)
    np.testing.assert_allclose(backend.to_numpy(pf_i8), backend.to_numpy(pf_deq), rtol=1e-5, atol=1e-5)
    step_deq, _ = m_deq.step(toks[:, -1], st_deq)
    step_i8, _ = m_i8.step(toks[:, -1], st_i8)
    np.testing.assert_allclose(backend.to_numpy(step_i8), backend.to_numpy(step_deq), rtol=1e-5, atol=1e-5)


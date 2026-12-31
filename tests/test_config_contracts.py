"""Portable contract and property-based tests for MambaConfig, Engram uint64, and ModelInterface.

Runs in the `portable` CI job (no torch, no mlx required).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from src.model.blocks import MambaConfig, load_config
from src.model.engram import (
    compute_engram_indices_np,
    compute_engram_step_indices_np,
    reset_mask_to_seg_ids,
    uint64_mod_via_int64_np,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_YAMLS = sorted((REPO_ROOT / "config").rglob("*.yaml"))


@st.composite
def valid_mamba_configs(draw) -> MambaConfig:
    """Generate valid MambaConfig instances spanning all major architectural toggles."""
    n_layers = draw(st.integers(min_value=1, max_value=8))
    # Pick d_model divisible by 8 and >= 16 so attention/MLA/GDN/head_dim divisors exist
    d_model = draw(st.sampled_from([16, 32, 64, 128]))
    expand = draw(st.sampled_from([1, 2, 3]))
    d_inner = expand * d_model
    divisors_inner = [h for h in (8, 16, 32, 64) if d_inner % h == 0]
    head_dim = draw(st.sampled_from(divisors_inner))
    d_state = draw(st.sampled_from([4, 8, 16, 32, 64]))
    d_conv = draw(st.integers(min_value=1, max_value=6))
    dt_rank = draw(st.one_of(st.just("auto"), st.integers(min_value=1, max_value=32)))
    vocab_size = draw(st.sampled_from([32, 256, 50280, 151669, 1 << 32]))
    seq_len = draw(st.sampled_from([8, 32, 128, 1024]))
    chunk_size = draw(st.sampled_from([None, 4, 8, 16, 64]))
    precision = draw(st.sampled_from(["fp32", "fp16", "bf16"]))
    optimizer = draw(st.sampled_from(["adamw", "muon"]))

    dt_init_floor = draw(st.floats(min_value=1e-6, max_value=1e-3, allow_nan=False, allow_infinity=False))
    dt_min = draw(st.floats(min_value=dt_init_floor, max_value=1e-2, allow_nan=False, allow_infinity=False))
    dt_max = draw(st.floats(min_value=dt_min, max_value=1.0, allow_nan=False, allow_infinity=False))
    long_ctx_factor = draw(st.floats(min_value=1.0, max_value=8.0, allow_nan=False, allow_infinity=False))

    # Recurrent mixer: Mamba-2 or GDN-2
    recurrent_mixer = draw(st.sampled_from(["mamba2", "gdn2"]))
    gdn_use_rope_phase = draw(st.booleans())
    gdn_use_trapezoidal = draw(st.booleans())
    gdn_head_dim = draw(st.sampled_from([8, 16, 32]))
    gdn_n_heads = draw(st.sampled_from([None, 1, 2, 4]))
    gdn_conv_width = draw(st.integers(min_value=1, max_value=4))

    # Hybrid attention / MLA / GQA
    attn_mode = draw(st.sampled_from(["none", "every", "layers"]))
    attn_every = None
    attn_layers = None
    n_attn_heads = None
    n_kv_heads = None
    use_mla = False
    mla_latent_dim = None
    mla_rope_dim = None
    attn_qk_norm = False
    attn_output_gate = draw(st.booleans())

    if attn_mode != "none":
        if attn_mode == "every":
            attn_every = draw(st.integers(min_value=1, max_value=n_layers))
        else:
            attn_layers = sorted(
                draw(st.lists(st.integers(0, n_layers - 1), min_size=1, max_size=n_layers, unique=True))
            )
        divisors_model = [h for h in (1, 2, 4, 8) if d_model % h == 0]
        n_attn_heads = draw(st.sampled_from(divisors_model))
        use_mla = draw(st.booleans())
        if use_mla:
            mla_latent_dim = draw(st.sampled_from([8, 16, 32]))
            rope_choices = [r for r in (8, 16, 32) if r <= d_model]
            mla_rope_dim = draw(st.sampled_from(rope_choices))
        else:
            kv_divisors = [k for k in (1, 2, 4, 8) if n_attn_heads % k == 0]
            n_kv_heads = draw(st.sampled_from([None] + kv_divisors))
            attn_qk_norm = draw(st.booleans())

    # MoE / block_mode
    block_mode = draw(st.sampled_from(["sequential", "paired"]))
    moe_every = None
    n_experts = 0
    top_k = 2
    n_shared_experts = 0
    moe_balance_rate = None
    moe_balance_mode = draw(st.sampled_from(["sign", "quantile", "pid", "id"]))

    if block_mode == "paired":
        n_experts = draw(st.sampled_from([1, 2, 4, 8]))
        top_k = 1 if n_experts == 1 else draw(st.integers(min_value=1, max_value=n_experts))
        n_shared_experts = draw(st.integers(min_value=0, max_value=2))
        if n_experts > 1:
            moe_balance_rate = draw(st.sampled_from([None, 1e-3, 1e-2]))
    else:
        enable_moe = draw(st.booleans())
        if enable_moe:
            # Find candidate moe_every values that select at least one non-attention layer
            def _is_attn(i: int) -> bool:
                if attn_layers is not None:
                    return i in attn_layers
                return bool(attn_every) and (i + 1) % attn_every == 0

            valid_moe_every = [
                m for m in range(1, n_layers + 1)
                if any((i + 1) % m == 0 and not _is_attn(i) for i in range(n_layers))
            ]
            if valid_moe_every:
                moe_every = draw(st.sampled_from(valid_moe_every))
                n_experts = draw(st.sampled_from([1, 2, 4, 8]))
                top_k = 1 if n_experts == 1 else draw(st.integers(min_value=1, max_value=n_experts))
                n_shared_experts = draw(st.integers(min_value=0, max_value=2))
                if n_experts > 1:
                    moe_balance_rate = draw(st.sampled_from([None, 1e-3]))

    # Engram
    use_engram = draw(st.booleans())
    engram_layers = None
    engram_orders = [2, 3]
    engram_n_heads = 2
    engram_head_dim = 8
    engram_table_size = 101
    engram_conv_width = 4
    engram_lr_scale = 4.0
    if use_engram:
        engram_layers = sorted(
            draw(st.lists(st.integers(0, n_layers - 1), min_size=1, max_size=n_layers, unique=True))
        )
        engram_orders = draw(st.sampled_from([[2], [2, 3], [2, 3, 4]]))
        engram_n_heads = draw(st.integers(min_value=1, max_value=4))
        engram_head_dim = draw(st.sampled_from([4, 8, 16]))
        engram_table_size = draw(st.sampled_from([17, 101, 1009]))
        engram_conv_width = draw(st.sampled_from([0, 2, 4]))
        engram_lr_scale = draw(st.floats(min_value=0.1, max_value=10.0, allow_nan=False, allow_infinity=False))

    # MTP
    mtp_depth = draw(st.integers(min_value=0, max_value=2))
    mtp_loss_weight = draw(st.floats(min_value=0.0, max_value=2.0, allow_nan=False, allow_infinity=False))
    mtp_soft_kl_weight = draw(st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False))

    return MambaConfig(
        d_model=d_model,
        n_layers=n_layers,
        d_state=d_state,
        expand=expand,
        d_conv=d_conv,
        head_dim=head_dim,
        dt_rank=dt_rank,
        vocab_size=vocab_size,
        seq_len=seq_len,
        precision=precision,
        optimizer=optimizer,
        chunk_size=chunk_size,
        attn_every=attn_every,
        attn_layers=attn_layers,
        n_attn_heads=n_attn_heads,
        n_kv_heads=n_kv_heads,
        attn_qk_norm=attn_qk_norm,
        attn_output_gate=attn_output_gate,
        block_mode=block_mode,
        use_mla=use_mla,
        mla_latent_dim=mla_latent_dim,
        mla_rope_dim=mla_rope_dim,
        moe_every=moe_every,
        n_experts=n_experts,
        top_k=top_k,
        n_shared_experts=n_shared_experts,
        moe_balance_rate=moe_balance_rate,
        moe_balance_mode=moe_balance_mode,
        long_ctx_factor=long_ctx_factor,
        mtp_depth=mtp_depth,
        mtp_loss_weight=mtp_loss_weight,
        mtp_soft_kl_weight=mtp_soft_kl_weight,
        use_engram=use_engram,
        engram_layers=engram_layers,
        engram_orders=engram_orders,
        engram_n_heads=engram_n_heads,
        engram_head_dim=engram_head_dim,
        engram_table_size=engram_table_size,
        engram_conv_width=engram_conv_width,
        engram_lr_scale=engram_lr_scale,
        recurrent_mixer=recurrent_mixer,
        gdn_n_heads=gdn_n_heads,
        gdn_head_dim=gdn_head_dim,
        gdn_use_rope_phase=gdn_use_rope_phase,
        gdn_use_trapezoidal=gdn_use_trapezoidal,
        gdn_conv_width=gdn_conv_width,
        dt_min=dt_min,
        dt_max=dt_max,
        dt_init_floor=dt_init_floor,
    )


@settings(max_examples=100, deadline=None)
@given(cfg=valid_mamba_configs())
def test_valid_mamba_configs_validate_and_have_consistent_param_counts(cfg: MambaConfig):
    cfg.validate()
    total = cfg.num_parameters()
    active = cfg.active_num_parameters()
    assert total > 0
    assert active > 0
    assert active <= total


@pytest.mark.parametrize(
    "field_name,bad_value",
    [
        ("vocab_size", 0),
        ("vocab_size", -1),
        ("vocab_size", True),
        ("vocab_size", (1 << 32) + 1),
        ("seq_len", 0),
        ("seq_len", -16),
        ("seq_len", False),
        ("expand", 0),
        ("expand", -2),
        ("expand", True),
        ("d_model", 0),
        ("d_model", -8),
        ("d_model", True),
        ("n_layers", 0),
        ("n_layers", -1),
        ("n_layers", True),
        ("d_conv", 0),
        ("d_conv", True),
        ("head_dim", 0),
        ("head_dim", True),
        ("head_dim", 7),
        ("chunk_size", 0),
        ("chunk_size", -4),
        ("chunk_size", True),
        ("dt_rank", 0),
        ("dt_rank", -3),
        ("dt_rank", True),
        ("dt_rank", "invalid"),
        ("dt_init_floor", 0.0),
        ("dt_init_floor", -1e-4),
        ("dt_init_floor", float("nan")),
        ("dt_init_floor", float("inf")),
        ("dt_init_floor", True),
        ("dt_min", 0.0),
        ("dt_min", float("nan")),
        ("dt_min", 1e-5),   # < dt_init_floor=1e-4
        ("dt_max", 0.0),
        ("dt_max", float("inf")),
        ("dt_max", 5e-4),   # < dt_min=1e-3
        ("long_ctx_factor", 0.5),
        ("long_ctx_factor", float("nan")),
        ("long_ctx_factor", float("inf")),
        ("long_ctx_factor", True),
    ],
)
def test_mamba_config_rejects_invalid_bounds_and_types(field_name: str, bad_value):
    cfg = MambaConfig(d_model=32, n_layers=2, head_dim=16)
    setattr(cfg, field_name, bad_value)
    with pytest.raises(ValueError):
        cfg.validate()


@settings(max_examples=100, deadline=None)
@given(
    cfg=valid_mamba_configs(),
    mutation=st.sampled_from([
        "vocab_nonpos",
        "seq_nonpos",
        "expand_nonpos",
        "bool_dim",
        "bad_dt_rank",
        "bad_dt_order",
        "nonfinite_dt",
        "nonfinite_long_ctx",
    ]),
)
def test_invalid_mutations_always_fail_validate(cfg: MambaConfig, mutation: str):
    if mutation == "vocab_nonpos":
        cfg.vocab_size = 0
    elif mutation == "seq_nonpos":
        cfg.seq_len = -1
    elif mutation == "expand_nonpos":
        cfg.expand = 0
    elif mutation == "bool_dim":
        cfg.d_model = True
    elif mutation == "bad_dt_rank":
        cfg.dt_rank = 0
    elif mutation == "bad_dt_order":
        cfg.dt_init_floor = 0.2
        cfg.dt_min = 0.1
        cfg.dt_max = 0.05
    elif mutation == "nonfinite_dt":
        cfg.dt_max = math.nan
    elif mutation == "nonfinite_long_ctx":
        cfg.long_ctx_factor = math.inf
    with pytest.raises(ValueError):
        cfg.validate()


@pytest.mark.parametrize(
    "yaml_path",
    CONFIG_YAMLS,
    ids=[str(p.relative_to(REPO_ROOT / "config")) for p in CONFIG_YAMLS],
)
def test_all_checked_in_config_yamls_validate(yaml_path: Path):
    cfg = load_config(yaml_path)
    assert cfg.num_parameters() > 0
    assert 0 < cfg.active_num_parameters() <= cfg.num_parameters()


# --------------------------------------------------------------------------- #
# Engram uint64 prime hashing wraparound PBT (portable NumPy half)
# --------------------------------------------------------------------------- #

_U64_BOUNDARY_VALUES = [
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
]

_U64_ST = st.one_of(
    st.sampled_from(_U64_BOUNDARY_VALUES),
    st.integers(min_value=0, max_value=(1 << 64) - 1),
)

_PRIME_ST = st.one_of(
    st.sampled_from([2, 3, 17, 257, 65521, 262139, (1 << 31) - 1]),
    st.integers(min_value=2, max_value=(1 << 31) - 1),
)


@settings(max_examples=100, deadline=None)
@given(
    values=st.lists(_U64_ST, min_size=1, max_size=16),
    prime=_PRIME_ST,
)
def test_engram_uint64_mod_via_int64_np_wraparound_pbt(values: list[int], prime: int):
    u64 = np.array(values, dtype=np.uint64)
    h_i64 = u64.view(np.int64)
    got = uint64_mod_via_int64_np(h_i64, prime)
    expected = (u64 % np.uint64(prime)).astype(np.int64)
    np.testing.assert_array_equal(got, expected)
    assert np.all((got >= 0) & (got < prime))


@settings(max_examples=100, deadline=None)
@given(
    B=st.integers(min_value=1, max_value=3),
    L=st.integers(min_value=1, max_value=6),
    orders=st.sampled_from([(2,), (2, 3), (2, 3, 4)]),
    n_heads=st.integers(min_value=1, max_value=4),
    prime=st.sampled_from([17, 257, 262139, (1 << 31) - 1]),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_engram_seq_vs_step_large_token_ids_pbt(
    B: int, L: int, orders: tuple[int, ...], n_heads: int, prime: int, seed: int
):
    rng = np.random.default_rng(seed)
    # Mix large uint32-ceiling token IDs with small IDs to trigger uint64 wraparound
    toks = rng.integers(0, 1 << 32, size=(B, L), dtype=np.int64)
    if L >= 1:
        toks[0, 0] = (1 << 32) - 1
    reset_mask = rng.integers(0, 2, size=(B, L)).astype(bool)
    seg_ids = reset_mask_to_seg_ids(reset_mask)

    seq_from_reset = compute_engram_indices_np(
        toks, orders, n_heads, prime, reset_mask=reset_mask
    )
    seq_from_seg = compute_engram_indices_np(
        toks, orders, n_heads, prime, seg_ids=seg_ids
    )
    np.testing.assert_array_equal(seq_from_reset, seq_from_seg)

    max_order = max(orders)
    hist = np.zeros((B, max_order - 1), dtype=np.int64)
    step_cols = []
    for t in range(L):
        idx_t, hist = compute_engram_step_indices_np(
            toks[:, t], hist, orders, n_heads, prime, reset_mask=reset_mask[:, t]
        )
        step_cols.append(idx_t)
    step_all = np.stack(step_cols, axis=-1)
    np.testing.assert_array_equal(step_all, seq_from_reset)


# --------------------------------------------------------------------------- #
# Portable ModelInterface jaxtyping + beartype seam contract tests
# --------------------------------------------------------------------------- #


from src.model.interface import ModelInterface  # noqa: E402


class _PortableDummyModel(ModelInterface):
    def __init__(
        self,
        config: MambaConfig,
        *,
        bad_output_vocab: int | None = None,
        bad_output_hidden: int | None = None,
    ):
        self.config = config
        self._out_v = bad_output_vocab if bad_output_vocab is not None else config.vocab_size
        self._out_d = bad_output_hidden if bad_output_hidden is not None else config.d_model
        self._state = None

    def forward(self, token_batch, seg_ids=None):
        B, L = token_batch.shape
        return np.zeros((B, L, self._out_v), dtype=np.float32)

    def forward_hidden(self, token_batch, seg_ids=None):
        B, L = token_batch.shape
        return np.zeros((B, L, self._out_d), dtype=np.float32)

    def step(self, token, state, *, return_hidden: bool = False):
        B = token.shape[0]
        logits = np.zeros((B, self._out_v), dtype=np.float32)
        if return_hidden:
            hidden = np.zeros((B, self._out_d), dtype=np.float32)
            return logits, state, hidden
        return logits, state

    def prefill(self, token_batch, seg_ids=None, *, last_only: bool = False):
        B, L = token_batch.shape
        if last_only:
            return np.zeros((B, self._out_v), dtype=np.float32), None
        return np.zeros((B, L, self._out_v), dtype=np.float32), None

    def init_state(self, batch_size: int):
        return None

    def get_state(self):
        return self._state

    def set_state(self, state) -> None:
        self._state = state

    def clone_state(self, state):
        return state

    def save(self, path: str) -> None:
        pass

    def load(self, path: str) -> None:
        pass


def test_model_interface_contracts_accept_valid_numpy_arrays():
    cfg = MambaConfig(d_model=16, n_layers=1, head_dim=8, vocab_size=32, seq_len=16)
    m = _PortableDummyModel(cfg)
    toks_i32 = np.zeros((2, 5), dtype=np.int32)
    toks_u16 = np.zeros((2, 5), dtype=np.uint16)
    seg = np.zeros((2, 5), dtype=np.int64)
    step_tok = np.zeros((2,), dtype=np.int32)

    assert m.forward(toks_i32).shape == (2, 5, 32)
    assert m.forward(toks_u16, seg).shape == (2, 5, 32)
    assert m.forward_hidden(toks_i32, seg).shape == (2, 5, 16)
    logits, _ = m.step(step_tok, m.init_state(2))
    assert logits.shape == (2, 32)
    logits_h, _, hidden = m.step(step_tok, m.init_state(2), return_hidden=True)
    assert logits_h.shape == (2, 32)
    assert hidden.shape == (2, 16)
    full_logits, _ = m.prefill(toks_i32, last_only=False)
    assert full_logits.shape == (2, 5, 32)
    last_logits, _ = m.prefill(toks_i32, last_only=True)
    assert last_logits.shape == (2, 32)


def test_model_interface_contracts_reject_bad_inputs_and_outputs():
    cfg = MambaConfig(d_model=16, n_layers=1, head_dim=8, vocab_size=32, seq_len=16)
    m = _PortableDummyModel(cfg)

    # Floating-point token batch
    with pytest.raises((TypeError, ValueError)):
        m.forward(np.zeros((2, 5), dtype=np.float32))
    # 1D or 3D token_batch to forward / prefill / forward_hidden
    with pytest.raises((TypeError, ValueError)):
        m.forward(np.zeros((5,), dtype=np.int32))
    with pytest.raises((TypeError, ValueError)):
        m.forward(np.zeros((2, 5, 1), dtype=np.int32))
    with pytest.raises((TypeError, ValueError)):
        m.prefill(np.zeros((5,), dtype=np.int32))
    with pytest.raises((TypeError, ValueError)):
        m.forward_hidden(np.zeros((2, 5, 1), dtype=np.int32))
    # Mismatched seg_ids shape or float seg_ids
    with pytest.raises((TypeError, ValueError)):
        m.forward(np.zeros((2, 5), dtype=np.int32), np.zeros((2, 4), dtype=np.int32))
    with pytest.raises((TypeError, ValueError)):
        m.forward(np.zeros((2, 5), dtype=np.int32), np.zeros((2, 5), dtype=np.float32))
    # Non-1D or float token to step
    with pytest.raises((TypeError, ValueError)):
        m.step(np.zeros((2, 1), dtype=np.int32), None)
    with pytest.raises((TypeError, ValueError)):
        m.step(np.zeros((2,), dtype=np.float32), None)
    # Output vocab_size / d_model mismatch caught at boundary
    bad_m = _PortableDummyModel(cfg, bad_output_vocab=17)
    with pytest.raises(ValueError):
        bad_m.forward(np.zeros((2, 5), dtype=np.int32))
    bad_hidden_m = _PortableDummyModel(cfg, bad_output_hidden=9)
    with pytest.raises(ValueError):
        bad_hidden_m.step(np.zeros((2,), dtype=np.int32), None, return_hidden=True)


def test_model_interface_contracts_mlx_acceptance_and_rejection():
    mx = pytest.importorskip("mlx.core")
    from src.model.mlx_backend import MLXMambaModel

    cfg = MambaConfig(d_model=16, n_layers=1, d_state=8, head_dim=8, vocab_size=32, seq_len=16, chunk_size=4)
    mx.random.seed(0)
    m = MLXMambaModel(cfg)
    toks = mx.zeros((2, 5), dtype=mx.int32)
    seg = mx.zeros((2, 5), dtype=mx.int32)
    assert m.forward(toks, seg).shape == (2, 5, 32)
    assert m.forward_hidden(toks, seg).shape == (2, 5, 16)
    logits, st = m.prefill(toks, last_only=True)
    assert logits.shape == (2, 32)
    step_logits, _ = m.step(mx.zeros((2,), dtype=mx.int32), st)
    assert step_logits.shape == (2, 32)
    step_logits_h, _, step_hidden = m.step(
        mx.zeros((2,), dtype=mx.int32), st, return_hidden=True
    )
    assert step_logits_h.shape == (2, 32)
    assert step_hidden.shape == (2, 16)

    with pytest.raises((TypeError, ValueError)):
        m.forward(mx.zeros((2, 5), dtype=mx.float32))
    with pytest.raises((TypeError, ValueError)):
        m.forward(mx.zeros((5,), dtype=mx.int32))
    with pytest.raises((TypeError, ValueError)):
        m.forward(toks, mx.zeros((2, 4), dtype=mx.int32))
    with pytest.raises((TypeError, ValueError)):
        m.step(mx.zeros((2, 1), dtype=mx.int32), st)

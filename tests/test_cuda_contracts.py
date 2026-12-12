"""CUDA/PyTorch contract and property-based tests (#482).

Picked up by the `cuda-cpu` CI job (`tests/test_cuda_*.py`). Covers:
  - Engram uint64 prime hashing wraparound parity (`_uint64_mod_i64`, `_engram_indices_seq`,
    `_engram_indices_step`) against the portable NumPy reference near 2**63-1, 2**63, 2**64-1.
  - Runtime `ModelInterface` shape/dtype contracts on `CUDAMambaModel` (including
    `torch_compile=True` compatibility and bad-input rejection).
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

torch = pytest.importorskip("torch")

from src.model.blocks import MambaConfig
from src.model.cuda_backend import CUDAMambaModel, _uint64_mod_i64
from src.model.engram import (
    compute_engram_indices_np,
    reset_mask_to_seg_ids,
    uint64_mod_via_int64_np,
)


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
def test_cuda_uint64_mod_i64_wraparound_pbt(values: list[int], prime: int):
    u64 = np.array(values, dtype=np.uint64)
    h_i64_np = u64.view(np.int64)
    expected = (u64 % np.uint64(prime)).astype(np.int64)
    np_ref = uint64_mod_via_int64_np(h_i64_np, prime)
    got_torch = _uint64_mod_i64(torch.from_numpy(h_i64_np.copy()), prime).numpy()
    np.testing.assert_array_equal(got_torch, expected)
    np.testing.assert_array_equal(got_torch, np_ref)


_CUDA_ENGRAM_MODEL: CUDAMambaModel | None = None


def _get_cuda_engram_model() -> CUDAMambaModel:
    global _CUDA_ENGRAM_MODEL
    if _CUDA_ENGRAM_MODEL is None:
        torch.manual_seed(71)
        cfg = MambaConfig(
            d_model=16,
            n_layers=2,
            d_state=8,
            head_dim=8,
            vocab_size=32,
            seq_len=32,
            chunk_size=4,
            use_engram=True,
            engram_layers=[0],
            engram_orders=[2, 3],
            engram_n_heads=3,
            engram_head_dim=4,
            engram_table_size=262139,
            engram_conv_width=2,
        )
        _CUDA_ENGRAM_MODEL = CUDAMambaModel(cfg)
    return _CUDA_ENGRAM_MODEL


@settings(max_examples=50, deadline=None)
@given(
    B=st.integers(min_value=1, max_value=3),
    L=st.integers(min_value=1, max_value=6),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_cuda_engram_indices_seq_and_step_wraparound_pbt(B: int, L: int, seed: int):
    m = _get_cuda_engram_model()
    cfg = m.config
    rng = np.random.default_rng(seed)
    toks = rng.integers(0, 1 << 32, size=(B, L), dtype=np.int64)
    toks[0, 0] = (1 << 32) - 1
    reset_mask = rng.integers(0, 2, size=(B, L)).astype(bool)
    seg_ids = reset_mask_to_seg_ids(reset_mask)

    expected = compute_engram_indices_np(
        toks, cfg.engram_orders, cfg.engram_n_heads, cfg.engram_table_size, seg_ids=seg_ids
    )
    got_seq = (
        m._engram_indices_seq(
            torch.from_numpy(toks.copy()),
            torch.from_numpy(seg_ids.copy()),
        )
        .detach()
        .cpu()
        .numpy()
    )
    np.testing.assert_array_equal(got_seq, expected)

    hist = torch.zeros((B, cfg.engram_max_order - 1), dtype=torch.int64)
    step_cols = []
    for t in range(L):
        idx_t, hist = m._engram_indices_step(
            torch.from_numpy(toks[:, t].copy()),
            hist,
            reset_mask=torch.from_numpy(reset_mask[:, t].copy()),
        )
        step_cols.append(idx_t.detach().cpu().numpy())
    got_step = np.stack(step_cols, axis=-1)
    np.testing.assert_array_equal(got_step, expected)


# --------------------------------------------------------------------------- #
# ModelInterface jaxtyping + beartype seam contracts on CUDAMambaModel
# --------------------------------------------------------------------------- #


def test_cuda_model_interface_contracts_accept_and_reject():
    torch.manual_seed(0)
    cfg = MambaConfig(
        d_model=16, n_layers=1, d_state=8, head_dim=8, vocab_size=32, seq_len=16, chunk_size=4
    )
    m = CUDAMambaModel(cfg)
    toks = torch.zeros((2, 5), dtype=torch.int64)
    seg = torch.zeros((2, 5), dtype=torch.int64)

    assert m.forward(toks, seg).shape == (2, 5, 32)
    assert m.forward_hidden(toks, seg).shape == (2, 5, 16)
    full_logits, st = m.prefill(toks, last_only=False)
    assert full_logits.shape == (2, 5, 32)
    last_logits, st = m.prefill(toks, last_only=True)
    assert last_logits.shape == (2, 32)
    step_logits, _ = m.step(torch.zeros((2,), dtype=torch.int64), st)
    assert step_logits.shape == (2, 32)
    step_logits_h, _, step_hidden = m.step(
        torch.zeros((2,), dtype=torch.int64), st, return_hidden=True
    )
    assert step_logits_h.shape == (2, 32)
    assert step_hidden.shape == (2, 16)

    # Also accepts NumPy arrays cleanly at the portable seam
    assert m.forward(np.zeros((2, 5), dtype=np.int64)).shape == (2, 5, 32)

    # Bad dtype / rank / shape rejections before backend compute
    with pytest.raises((TypeError, ValueError)):
        m.forward(torch.zeros((2, 5), dtype=torch.float32))
    with pytest.raises((TypeError, ValueError)):
        m.forward(torch.zeros((5,), dtype=torch.int64))
    with pytest.raises((TypeError, ValueError)):
        m.forward(torch.zeros((2, 5, 1), dtype=torch.int64))
    with pytest.raises((TypeError, ValueError)):
        m.forward(toks, torch.zeros((2, 4), dtype=torch.int64))
    with pytest.raises((TypeError, ValueError)):
        m.step(torch.zeros((2, 1), dtype=torch.int64), st)
    with pytest.raises((TypeError, ValueError)):
        m.step(torch.zeros((2,), dtype=torch.float32), st)

    # Bad hidden dimension from step(..., return_hidden=True) caught at seam
    class _BadHiddenCUDAModel(CUDAMambaModel):
        def step(self, token, state, *, return_hidden=False, reset_mask=None):
            B = token.shape[0]
            logits = torch.zeros((B, self.config.vocab_size), dtype=torch.float32)
            if return_hidden:
                bad_hidden = torch.zeros((B, self.config.d_model + 1), dtype=torch.float32)
                return logits, state, bad_hidden
            return logits, state

    bad_m = _BadHiddenCUDAModel(cfg)
    with pytest.raises(ValueError, match="step hidden"):
        bad_m.step(torch.zeros((2,), dtype=torch.int64), st, return_hidden=True)


def test_cuda_model_interface_contracts_compatible_with_torch_compile():
    torch.manual_seed(0)
    cfg = MambaConfig(
        d_model=16,
        n_layers=1,
        d_state=8,
        head_dim=8,
        vocab_size=32,
        seq_len=16,
        chunk_size=4,
        torch_compile=True,
    )
    m = CUDAMambaModel(cfg)
    toks = torch.zeros((2, 5), dtype=torch.int64)
    out = m.forward(toks)
    assert out.shape == (2, 5, 32)
    with pytest.raises((TypeError, ValueError)):
        m.forward(torch.zeros((2, 5), dtype=torch.float32))

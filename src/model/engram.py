"""Portable Engram conditional N-gram memory specification (#461, arXiv:2601.07372).

ABOVE THE SEAM — pure NumPy + stdlib only (MUST NEVER import `mlx` or `torch`;
guarded by `tests/test_import_guard.py::PORTABLE_MODULES`).

Defines the deterministic `uint64` multi-head prime hashing scheme and boundary-safe
N-gram suffix extraction shared across the portable reference, `mlx_backend.py`, and
`cuda_backend.py`. Raw token IDs are hashed directly without case-folding because
casing (`User` vs `user`, `Record` vs `record`) is semantically load-bearing in code.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

# Fixed SplitMix64 seed ("GORGON_E" in ASCII) for deterministic odd uint64 multipliers.
_ENGRAM_HASH_SEED: int = 0x474F52474F4E5F45
_U64_MASK: int = (1 << 64) - 1


def _splitmix64_next(state: int) -> Tuple[int, int]:
    """Advance SplitMix64 state and return `(new_state, value)` as unsigned 64-bit ints."""
    state = (state + 0x9E3779B97F4A7C15) & _U64_MASK
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _U64_MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _U64_MASK
    z = (z ^ (z >> 31)) & _U64_MASK
    return state, z


def engram_hash_multipliers(n_heads: int, max_order: int) -> np.ndarray:
    """Return fixed odd `uint64` hash multipliers of shape `(n_heads, max_order)`.

    Every multiplier has bit 0 set (`| 1`) so multiplication mod `2**64` is a bijection.
    """
    if n_heads < 1:
        raise ValueError(f"n_heads must be >= 1, got {n_heads}")
    if max_order < 2:
        raise ValueError(f"max_order must be >= 2, got {max_order}")
    state = _ENGRAM_HASH_SEED
    out = np.empty((n_heads, max_order), dtype=np.uint64)
    for k in range(n_heads):
        for m in range(max_order):
            state, val = _splitmix64_next(state)
            out[k, m] = np.uint64(val | 1)
    return out


def reset_mask_to_seg_ids(reset_mask: np.ndarray) -> np.ndarray:
    """Convert a boolean `(B, L)` document-reset mask into monotonic `(B, L)` `seg_ids`.

    A `True` entry at `(b, t)` starts a new document at position `t`, so any lag
    `t - m` strictly prior to the most recent reset has a different `seg_id`.
    """
    mask = np.asarray(reset_mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError(f"reset_mask must be 2D (B, L), got shape {mask.shape}")
    return np.cumsum(mask.astype(np.int64), axis=1)


def uint64_mod_via_int64_np(h_i64: np.ndarray, prime: int) -> np.ndarray:
    """Exact unsigned `uint64(h_i64) % prime` using only signed `int64` ops.

    Mirrors `cuda_backend.py`'s exact PyTorch `int64` modulo path (required because
    PyTorch lacks full `torch.uint64` remainder kernels). Valid for all
    `1 <= prime < 2**31` with zero signed overflow (`(prime - 1)**2 < 2**62 < 2**63`).
    """
    if not (1 <= prime < (1 << 31)):
        raise ValueError(f"prime must be in [1, 2**31 - 1], got {prime}")
    h = np.asarray(h_i64, dtype=np.int64)
    hi = (h >> np.int64(32)) & np.int64(0xFFFFFFFF)
    lo = h & np.int64(0xFFFFFFFF)
    pow32_mod_p = np.int64((1 << 32) % prime)
    p = np.int64(prime)
    return ((hi % p) * pow32_mod_p + (lo % p)) % p


def compute_engram_indices_np(
    token_ids: np.ndarray,
    orders: Sequence[int],
    n_heads: int,
    table_size: int,
    *,
    seg_ids: Optional[np.ndarray] = None,
    reset_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute boundary-safe Engram table indices in pure `uint64` NumPy.

    Args:
        token_ids: `(B, L)` integer token IDs.
        orders: Sequence of N-gram orders `>= 2` (e.g. `(2, 3)`).
        n_heads: Number of independent hash heads per order.
        table_size: Prime row count `P` per `(order, head)` table.
        seg_ids: Optional `(B, L)` per-position document IDs.
        reset_mask: Optional `(B, L)` boolean reset mask (converted to `seg_ids` if
            `seg_ids` is not provided).

    Returns:
        `np.ndarray` of shape `(len(orders) * n_heads, B, L)` with dtype `np.int64`
        and values in `[0, table_size - 1]`. Table ordering is outer loop `orders`,
        inner loop `range(n_heads)`.
    """
    toks = np.asarray(token_ids, dtype=np.uint64)
    if toks.ndim != 2:
        raise ValueError(f"token_ids must be 2D (B, L), got shape {toks.shape}")
    if seg_ids is not None and reset_mask is not None:
        raise ValueError("Specify at most one of seg_ids or reset_mask")
    if seg_ids is None and reset_mask is not None:
        seg_ids = reset_mask_to_seg_ids(reset_mask)
    seg = np.asarray(seg_ids, dtype=np.int64) if seg_ids is not None else None

    B, L = toks.shape
    max_order = max(orders)
    mult = engram_hash_multipliers(n_heads, max_order)  # (K, max_order) uint64

    # Build boundary-safe lagged tokens: lags[m] holds x_{t-m} (or sentinel 0).
    lags = np.zeros((max_order, B, L), dtype=np.uint64)
    lags[0] = toks
    for m in range(1, max_order):
        if m >= L:
            continue
        shifted = toks[:, : L - m]
        if seg is not None:
            same_doc = seg[:, m:] == seg[:, : L - m]
            lags[m, :, m:] = np.where(same_doc, shifted, np.uint64(0))
        else:
            lags[m, :, m:] = shifted

    n_tables = len(orders) * n_heads
    out = np.empty((n_tables, B, L), dtype=np.int64)
    p = np.uint64(table_size)
    with np.errstate(over="ignore"):
        t_idx = 0
        for order in orders:
            for k in range(n_heads):
                acc = lags[0] * mult[k, 0]
                for m in range(1, order):
                    acc = np.bitwise_xor(acc, lags[m] * mult[k, m])
                out[t_idx] = (acc % p).astype(np.int64)
                t_idx += 1
    return out


def compute_engram_step_indices_np(
    token_ids: np.ndarray,
    token_history: np.ndarray,
    orders: Sequence[int],
    n_heads: int,
    table_size: int,
    *,
    reset_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Single-step boundary-safe Engram index computation and history update.

    Args:
        token_ids: `(B,)` current token IDs.
        token_history: `(B, max_order - 1)` previous token IDs (column `-1` is `x_{t-1}`).
        orders: Sequence of N-gram orders `>= 2`.
        n_heads: Number of hash heads per order.
        table_size: Prime row count `P`.
        reset_mask: Optional `(B,)` boolean mask; `True` zeroes history before lookup.

    Returns:
        `(indices, new_history)` where `indices` has shape `(len(orders) * n_heads, B)`
        (`int64`) and `new_history` has shape `(B, max_order - 1)` (`int64`).
    """
    toks = np.asarray(token_ids, dtype=np.int64).reshape(-1)
    hist = np.asarray(token_history, dtype=np.int64)
    B = toks.shape[0]
    max_order = max(orders)
    if hist.shape != (B, max_order - 1):
        raise ValueError(
            f"token_history shape {hist.shape} does not match expected {(B, max_order - 1)}"
        )
    if reset_mask is not None:
        rm = np.asarray(reset_mask, dtype=bool).reshape(B, 1)
        hist = np.where(rm, np.int64(0), hist)

    window = np.concatenate([hist, toks[:, None]], axis=1)  # (B, max_order)
    window_u64 = window.astype(np.uint64)
    mult = engram_hash_multipliers(n_heads, max_order)      # (K, max_order) uint64

    n_tables = len(orders) * n_heads
    out = np.empty((n_tables, B), dtype=np.int64)
    p = np.uint64(table_size)
    with np.errstate(over="ignore"):
        t_idx = 0
        for order in orders:
            for k in range(n_heads):
                acc = window_u64[:, max_order - 1] * mult[k, 0]
                for m in range(1, order):
                    acc = np.bitwise_xor(acc, window_u64[:, max_order - 1 - m] * mult[k, m])
                out[t_idx] = (acc % p).astype(np.int64)
                t_idx += 1
    new_history = window[:, 1:].astype(np.int64)
    return out, new_history

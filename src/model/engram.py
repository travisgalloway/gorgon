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


# --------------------------------------------------------------------------- #
# Portable mmap-friendly INT8 / FP Engram table store (#550)
# --------------------------------------------------------------------------- #
class MmapEngramTableStore:
    """Host-RAM / OS-`mmap` on-demand Engram table reader over `.safetensors` (#550).

    Uses `safetensors.safe_open(..., framework="numpy")` and `get_slice(key)` to gather
    only the requested `len(orders) * n_heads` rows per token without loading the full
    table into memory. Supports both per-row symmetric INT8 tables (`int8` weight +
    per-row `scales` tensor, `1.0 KB/token` INT8 contract for `gorgon-serve`) and
    unquantized FP32/FP16 tables.
    """

    def __init__(self, weights_path: str):
        from safetensors import safe_open  # lazy: keeps import lightweight

        self.weights_path = str(weights_path)
        self._reader = safe_open(self.weights_path, framework="numpy")
        self._keys = set(self._reader.keys())

    def close(self) -> None:
        if self._reader is not None:
            self._reader.__exit__(None, None, None)
            self._reader = None

    def __enter__(self) -> "MmapEngramTableStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def is_int8_table(self, module_path: str) -> bool:
        """Return True if `module_path` (e.g. `engram_blocks.2.engram_tables.0`) is INT8."""
        base = module_path[: -len(".weight")] if module_path.endswith(".weight") else module_path
        return f"{base}.scales" in self._keys and f"{base}.weight" in self._keys

    def gather_table_rows(self, module_path: str, row_indices: np.ndarray) -> np.ndarray:
        """Gather and (if INT8) dequantize only the requested rows via `mmap` slicing.

        Args:
            module_path: Table module path (with or without trailing `.weight`).
            row_indices: Integer array of arbitrary shape `(*pos_shape,)` with entries
                in `[0, table_size - 1]`.

        Returns:
            `float32` array of shape `(*pos_shape, head_dim)`.
        """
        if self._reader is None:
            raise RuntimeError("MmapEngramTableStore is closed")
        base = module_path[: -len(".weight")] if module_path.endswith(".weight") else module_path
        w_key = f"{base}.weight"
        s_key = f"{base}.scales"
        if w_key not in self._keys:
            raise KeyError(
                f"Engram table tensor {w_key!r} not found in {self.weights_path}"
            )
        idx = np.asarray(row_indices, dtype=np.int64)
        orig_shape = idx.shape
        flat_idx = idx.reshape(-1)
        w_slice = self._reader.get_slice(w_key)
        if flat_idx.size == 0:
            head_dim = int(w_slice.get_shape()[-1])
            return np.empty((*orig_shape, head_dim), dtype=np.float32)
        unique_rows, inv = np.unique(flat_idx, return_inverse=True)

        # Slice one row at a time via safetensors' mmap PySafeSlice so only requested
        # pages are faulted in, never materializing the full [P, D] table.
        rows = np.stack([np.asarray(w_slice[int(r)]) for r in unique_rows], axis=0)
        if s_key in self._keys:
            s_slice = self._reader.get_slice(s_key)
            scales = np.array([float(s_slice[int(r)]) for r in unique_rows], dtype=np.float32)
            deq = rows.astype(np.float32) * scales[:, None]
        else:
            deq = rows.astype(np.float32)
        gathered = deq[inv]
        return gathered.reshape(*orig_shape, deq.shape[-1])

    def gather_block(self, block_prefix: str, indices: np.ndarray) -> np.ndarray:
        """Gather all `n_tables` for an Engram block and concatenate along the last axis.

        Args:
            block_prefix: e.g. `"engram_blocks.2"`.
            indices: `(n_tables, *pos_shape)` integer indices from `compute_engram_indices_np`
                or `compute_engram_step_indices_np`.

        Returns:
            `float32` array of shape `(*pos_shape, n_tables * head_dim)`.
        """
        idx = np.asarray(indices, dtype=np.int64)
        if idx.ndim < 2:
            raise ValueError(
                f"indices must have shape (n_tables, *pos_shape), got {idx.shape}"
            )
        n_tables = idx.shape[0]
        parts = [
            self.gather_table_rows(f"{block_prefix}.engram_tables.{t}", idx[t])
            for t in range(n_tables)
        ]
        return np.concatenate(parts, axis=-1)

    @staticmethod
    def int8_bytes_per_token(
        n_tables_per_layer: int,
        head_dim: int,
        n_layers: int = 1,
        *,
        include_scales: bool = False,
        scale_bytes: int = 2,
    ) -> int:
        """Exact INT8 host-RAM read footprint per token (bytes).

        For Gorgon v2 (`n_layers=2`, `n_tables_per_layer=16`, `head_dim=32`):
          - INT8 weights only: `2 * 16 * 32 = 1024 B/token` (`1.0 KB/token` vs `2.0 KB/token` BF16).
          - With float16 per-row scales: `+ 2 * 16 * 2 = 64 B/token` (`1088 B/token`).
        """
        base = int(n_layers) * int(n_tables_per_layer) * int(head_dim)
        if include_scales:
            return base + int(n_layers) * int(n_tables_per_layer) * int(scale_bytes)
        return base

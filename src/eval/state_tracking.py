"""Synthetic state-tracking probes for recurrent mixers (#484).

ABOVE THE SEAM — pure NumPy and Python stdlib only, zero hardware backend
(`mlx`, `torch`, `bitsandbytes`) imports (enforced by
`tests/test_import_guard.py::PORTABLE_MODULES`).

Implements canonical finite-state / group word-problem benchmarks that
mathematically separate scalar-decay SSMs (`recurrent_mixer="mamba2"`, limited
to $TC^0$ / positive scalar eigenvalues) from phase-rotated negative-eigenvalue
DeltaNet mixers (`recurrent_mixer="gdn2"`, $NC^1$-complete state tracking):

  * `parity`    — $\\mathbb{Z}_2$ running XOR (vocab size 2).
  * `mod_arith` — $\\mathbb{Z}_m$ running modular sum (configurable $m \\ge 2$).
  * `s5`        — $S_5$ non-solvable symmetric-group word problem (vocab size 120)
                  via canonical lexicographic Cayley table.

All batch generators return `(inputs, targets, mask)` int64 arrays of shape
`(B, L)` matching `src/eval/retrieval_probe.py::make_recall_batch` so they plug
directly into `backend.make_sft_train_step(model, opt)`.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import Any, Optional, Tuple

import numpy as np

VALID_TASKS = ("parity", "mod_arith", "s5")
VALID_SUPERVISION = ("dense", "final")
S5_ORDER = 120


@lru_cache(maxsize=1)
def _s5_permutations() -> Tuple[Tuple[int, ...], ...]:
    """Canonical lexicographic enumeration of all 120 permutations in S_5."""
    return tuple(itertools.permutations(range(5)))


@lru_cache(maxsize=1)
def _s5_cayley_table_cached() -> np.ndarray:
    """Build and cache the (120, 120) Cayley table for S_5.

    Entry `table[a, b]` is the index of permutation composition `(a o b)` defined
    by `(a o b)(i) = a[b[i]]`.
    """
    perms = _s5_permutations()
    index_of = {p: i for i, p in enumerate(perms)}
    table = np.empty((S5_ORDER, S5_ORDER), dtype=np.int64)
    for a_idx, a in enumerate(perms):
        for b_idx, b in enumerate(perms):
            composed = tuple(a[b[i]] for i in range(5))
            table[a_idx, b_idx] = index_of[composed]
    table.setflags(write=False)
    return table


def s5_cayley_table() -> np.ndarray:
    """Return the read-only canonical `(120, 120)` int64 Cayley table for $S_5$.

    `table[a, b]` encodes `(a o b)(i) = a[b[i]]` with identity at index `0`
    (`(0, 1, 2, 3, 4)`).
    """
    return _s5_cayley_table_cached()


@lru_cache(maxsize=1)
def _s5_canonical_generator_order() -> np.ndarray:
    """Deterministic ordering of S_5 elements whose first 2 elements generate S_5.

    Starts with the transposition `(1, 0, 2, 3, 4)` and the 5-cycle
    `(1, 2, 3, 4, 0)` (which together generate all 120 elements of $S_5$),
    followed by all remaining elements in canonical lexicographic order.
    """
    perms = _s5_permutations()
    index_of = {p: i for i, p in enumerate(perms)}
    lead = [index_of[(1, 0, 2, 3, 4)], index_of[(1, 2, 3, 4, 0)]]
    lead_set = set(lead)
    rest = [i for i in range(S5_ORDER) if i not in lead_set]
    order = np.array(lead + rest, dtype=np.int64)
    order.setflags(write=False)
    return order


def _validate_modulus(modulus: int) -> int:
    if isinstance(modulus, bool) or not isinstance(modulus, int) or modulus < 2:
        raise ValueError(f"modulus must be an integer >= 2, got {modulus!r}")
    return modulus


def task_vocab_size(task: str, *, modulus: int = 5) -> int:
    """Return vocabulary size for `task` in `{'parity', 'mod_arith', 's5'}`."""
    if task == "parity":
        return 2
    if task == "mod_arith":
        return _validate_modulus(modulus)
    if task == "s5":
        return S5_ORDER
    raise ValueError(f"unknown state-tracking task {task!r}; expected one of {VALID_TASKS}")


def make_state_tracking_batch(
    rng: np.random.Generator,
    batch_size: int,
    seq_len: int,
    *,
    task: str,
    modulus: int = 5,
    supervision: str = "dense",
    n_generators: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a state-tracking batch `(inputs, targets, mask)` of shape `(B, L)`.

    Matches the SFT masked-CE contract (`src/eval/retrieval_probe.py`) so it
    feeds directly into `backend.make_sft_train_step(model, opt)`.

    Args:
        rng: NumPy random generator for deterministic sampling.
        batch_size: Number of sequences `B >= 1`.
        seq_len: Sequence length `L >= 1` (supports arbitrary extrapolated lengths).
        task: One of `"parity"`, `"mod_arith"`, or `"s5"`.
        modulus: Group order $m \\ge 2$ for `"mod_arith"` (ignored by other tasks).
        supervision: `"dense"` supervises all positions `0..L-1`; `"final"`
            supervises only the final position `L-1`.
        n_generators: Optional restriction on the number of distinct input
            generators sampled for `"s5"` (`1 <= n_generators <= 120`). When
            `n_generators >= 2`, the chosen subset generates all 120 elements of
            $S_5$ while keeping targets over the full 120-element vocabulary.

    Returns:
        `(inputs, targets, mask)` — all `np.int64` arrays of shape `(B, L)`.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be an integer >= 1, got {batch_size!r}")
    if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len < 1:
        raise ValueError(f"seq_len must be an integer >= 1, got {seq_len!r}")
    if supervision not in VALID_SUPERVISION:
        raise ValueError(
            f"supervision must be one of {VALID_SUPERVISION}, got {supervision!r}"
        )

    if task == "parity":
        inputs = rng.integers(0, 2, size=(batch_size, seq_len), dtype=np.int64)
        targets = (np.cumsum(inputs, axis=1, dtype=np.int64) % 2).astype(np.int64)
    elif task == "mod_arith":
        m = _validate_modulus(modulus)
        inputs = rng.integers(0, m, size=(batch_size, seq_len), dtype=np.int64)
        targets = (np.cumsum(inputs, axis=1, dtype=np.int64) % m).astype(np.int64)
    elif task == "s5":
        table = s5_cayley_table()
        if n_generators is None:
            inputs = rng.integers(0, S5_ORDER, size=(batch_size, seq_len), dtype=np.int64)
        else:
            if (
                isinstance(n_generators, bool)
                or not isinstance(n_generators, int)
                or not (1 <= n_generators <= S5_ORDER)
            ):
                raise ValueError(
                    f"n_generators must be an integer in [1, {S5_ORDER}], got {n_generators!r}"
                )
            gen_pool = _s5_canonical_generator_order()[:n_generators]
            picks = rng.integers(0, n_generators, size=(batch_size, seq_len), dtype=np.int64)
            inputs = gen_pool[picks].astype(np.int64)
        targets = np.empty((batch_size, seq_len), dtype=np.int64)
        targets[:, 0] = inputs[:, 0]
        for t in range(1, seq_len):
            targets[:, t] = table[inputs[:, t], targets[:, t - 1]]
    else:
        raise ValueError(f"unknown state-tracking task {task!r}; expected one of {VALID_TASKS}")

    if supervision == "dense":
        mask = np.ones((batch_size, seq_len), dtype=np.int64)
    else:
        mask = np.zeros((batch_size, seq_len), dtype=np.int64)
        mask[:, -1] = 1

    return inputs, targets, mask


def evaluate_state_tracking(
    logits: np.ndarray,
    targets: np.ndarray,
    mask: np.ndarray,
) -> dict[str, Any]:
    """Evaluate state-tracking predictions against targets and supervision mask.

    Args:
        logits: Model logits of shape `(B, L, V)`.
        targets: Ground-truth class IDs of shape `(B, L)`.
        mask: Binary supervision mask of shape `(B, L)`.

    Returns:
        Dict with `token_acc`, `final_acc`, `seq_exact_acc`, and `n_supervised`.
        Returns `NaN` for accuracy metrics when zero positions are supervised
        (anti-vacuity guard).
    """
    logits_arr = np.asarray(logits)
    targets_arr = np.asarray(targets)
    mask_arr = np.asarray(mask)

    if logits_arr.ndim != 3:
        raise ValueError(f"logits must be 3D (B, L, V), got shape {logits_arr.shape}")
    if targets_arr.shape != logits_arr.shape[:2]:
        raise ValueError(
            f"targets shape {targets_arr.shape} does not match logits prefix {logits_arr.shape[:2]}"
        )
    if mask_arr.shape != targets_arr.shape:
        raise ValueError(
            f"mask shape {mask_arr.shape} does not match targets shape {targets_arr.shape}"
        )

    m = mask_arr.astype(bool)
    n_supervised = int(m.sum())
    if n_supervised == 0:
        return {
            "token_acc": float("nan"),
            "final_acc": float("nan"),
            "seq_exact_acc": float("nan"),
            "n_supervised": 0,
        }

    finite = np.all(np.isfinite(logits_arr), axis=-1)
    pred = logits_arr.argmax(axis=-1)
    correct = finite & (pred == targets_arr)
    token_acc = float(correct[m].mean())

    final_mask = m[:, -1]
    final_acc = (
        float(correct[:, -1][final_mask].mean()) if bool(final_mask.any()) else float("nan")
    )

    seq_has_sup = m.any(axis=1)
    seq_all_correct = np.all(np.where(m, correct, True), axis=1)
    seq_exact_acc = (
        float(seq_all_correct[seq_has_sup].mean()) if bool(seq_has_sup.any()) else float("nan")
    )

    return {
        "token_acc": token_acc,
        "final_acc": final_acc,
        "seq_exact_acc": seq_exact_acc,
        "n_supervised": n_supervised,
    }


def _fmt_acc(value: Any) -> str:
    if value is None:
        return "n/a"
    v = float(value)
    if not math.isfinite(v):
        return "NaN"
    return f"{v:.3f}"


def format_state_tracking_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """Format state-tracking benchmark rows into a deterministic ASCII table."""
    if not rows:
        return "(no state-tracking rows)"

    headers = (
        "variant",
        "task",
        "eval_len",
        "mult",
        "token_acc",
        "final_acc",
        "seq_exact",
        "chance",
    )
    formatted: list[tuple[str, ...]] = []
    for row in rows:
        mult_val = row.get("multiple")
        mult_str = f"{mult_val}x" if mult_val is not None else "-"
        formatted.append(
            (
                str(row.get("variant", "?")),
                str(row.get("task", "?")),
                str(row.get("eval_len", "?")),
                mult_str,
                _fmt_acc(row.get("token_acc")),
                _fmt_acc(row.get("final_acc")),
                _fmt_acc(row.get("seq_exact_acc")),
                _fmt_acc(row.get("chance")),
            )
        )

    widths = [
        max(len(headers[i]), *(len(r[i]) for r in formatted))
        for i in range(len(headers))
    ]
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    header_line = "| " + " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers))) + " |"
    lines = [sep, header_line, sep]
    for r in formatted:
        lines.append(
            "| " + " | ".join(r[i].ljust(widths[i]) for i in range(len(headers))) + " |"
        )
    lines.append(sep)
    return "\n".join(lines)

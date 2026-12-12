"""Backward-pass gradient conformance harness (#481).

Portable — numpy-only, zero backend (`mlx`, `torch`, `bitsandbytes`) imports
(enforced by `tests/test_import_guard.py::PORTABLE_MODULES`).

Three primitives for Stage 1 backward verification (`docs/design/23-model-verification-strategy.md`):
  1. `check_jacobian_causality`: asserts `||dL_t / dX_{>t}||_inf == 0` with an
     anti-vacuity check that `||dL_t / dX_{<=t}||_inf > 0`.
  2. `check_cross_doc_grad_isolation`: asserts `||dL_{doc A} / dX_{doc B}||_inf == 0`
     under packed `seg_ids` with an anti-vacuity check that `||dL_{doc A} / dX_{doc A}||_inf > 0`.
  3. `compare_param_grads`: asserts 1:1 parameter key-set equality, shape alignment,
     finiteness, non-vacuity, and elementwise fp32 `np.allclose` parity
     (`PARITY_TOLERANCES["fp32"]` = `rtol=1e-4, atol=1e-5`) across two gradient dicts.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from .tolerances import PARITY_TOLERANCES

FP32_RTOL, FP32_ATOL = PARITY_TOLERANCES["fp32"]


def _prefix(context: str) -> str:
    return f"[{context}] " if context else ""


def check_jacobian_causality(
    grad_h: np.ndarray,
    t: int,
    *,
    time_axis: int = 1,
    atol: float = 0.0,
    context: str = "",
) -> dict[str, Any]:
    """Assert zero future-token gradient leak (`> t`) and non-zero causal grad (`<= t`).

    Args:
        grad_h: Input-embedding gradient array `dL_t / dh`, typically shape `(B, L, D)`.
        t: Probe token index `0 <= t < L - 1` where the scalar loss `L_t` was evaluated.
        time_axis: Sequence-length axis in `grad_h` (default `1` for `(B, L, D)`).
        atol: Maximum permitted future-token gradient magnitude (default `0.0`, exact zero).
        context: Optional diagnostic label prepended to failure messages.
    """
    arr = np.asarray(grad_h, dtype=np.float64)
    pfx = _prefix(context)
    if arr.ndim < 2:
        raise AssertionError(
            f"{pfx}jacobian causality expects grad_h with ndim >= 2, got shape {arr.shape}"
        )
    if not (-arr.ndim <= time_axis < arr.ndim):
        raise AssertionError(
            f"{pfx}time_axis={time_axis} out of range for grad_h with ndim={arr.ndim}"
        )
    axis = time_axis % arr.ndim
    seq_len = arr.shape[axis]
    if not (0 <= t < seq_len - 1):
        raise AssertionError(
            f"{pfx}probe position t={t} must satisfy 0 <= t < L-1 (L={seq_len}) "
            f"so future positions exist"
        )
    if not np.all(np.isfinite(arr)):
        raise AssertionError(f"{pfx}jacobian causality FAILED: non-finite values in grad_h")

    causal_slice = [slice(None)] * arr.ndim
    causal_slice[axis] = slice(0, t + 1)
    future_slice = [slice(None)] * arr.ndim
    future_slice[axis] = slice(t + 1, seq_len)

    causal = arr[tuple(causal_slice)]
    future = arr[tuple(future_slice)]

    max_causal = float(np.max(np.abs(causal)))
    max_leak = float(np.max(np.abs(future)))

    if not (max_causal > 0.0):
        raise AssertionError(
            f"{pfx}jacobian causality VACUOUS: max|dL_{t}/dX_{{<=t}}| == 0.0 "
            f"(gradient graph detached or zeroed)"
        )
    if max_leak > atol:
        raise AssertionError(
            f"{pfx}jacobian causality FAILED at t={t}: "
            f"max|dL_{t}/dX_{{>t}}| = {max_leak:.3e} > atol={atol:.3e} "
            f"(max_causal={max_causal:.3e})"
        )
    return {
        "ok": True,
        "t": t,
        "max_leak": max_leak,
        "max_causal": max_causal,
    }


def check_cross_doc_grad_isolation(
    grad_h: np.ndarray,
    seg_ids: np.ndarray,
    target_doc: int,
    *,
    atol: float = 0.0,
    context: str = "",
) -> dict[str, Any]:
    """Assert zero cross-document gradient bleed under packed `seg_ids`.

    Args:
        grad_h: Input-embedding gradient array `dL_{doc A} / dh` of shape `(B, L, ...)`.
        seg_ids: Integer document-ID array of shape `(B, L)`.
        target_doc: Document ID `A` over which `L_{doc A}` was computed.
        atol: Maximum permitted gradient magnitude on tokens with `seg_ids != target_doc`
            (default `0.0`, exact zero).
        context: Optional diagnostic label prepended to failure messages.
    """
    arr = np.asarray(grad_h, dtype=np.float64)
    seg = np.asarray(seg_ids)
    pfx = _prefix(context)
    if arr.ndim < 2 or seg.ndim != 2 or arr.shape[:2] != seg.shape:
        raise AssertionError(
            f"{pfx}cross-doc grad isolation shape mismatch: "
            f"grad_h={arr.shape}, seg_ids={seg.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise AssertionError(f"{pfx}cross-doc grad isolation FAILED: non-finite values in grad_h")

    in_mask = seg == target_doc
    out_mask = ~in_mask
    if not np.any(in_mask):
        raise AssertionError(
            f"{pfx}cross-doc grad isolation VACUOUS: no tokens match target_doc={target_doc}"
        )
    if not np.any(out_mask):
        raise AssertionError(
            f"{pfx}cross-doc grad isolation VACUOUS: no cross-document tokens exist "
            f"outside target_doc={target_doc}"
        )

    max_in_doc = float(np.max(np.abs(arr[in_mask])))
    max_leak = float(np.max(np.abs(arr[out_mask])))

    if not (max_in_doc > 0.0):
        raise AssertionError(
            f"{pfx}cross-doc grad isolation VACUOUS: "
            f"max|dL_{{doc {target_doc}}}/dX_{{doc {target_doc}}}| == 0.0"
        )
    if max_leak > atol:
        raise AssertionError(
            f"{pfx}cross-doc grad isolation FAILED for target_doc={target_doc}: "
            f"max|dL_{{doc A}}/dX_{{doc B}}| = {max_leak:.3e} > atol={atol:.3e} "
            f"(max_in_doc={max_in_doc:.3e})"
        )
    return {
        "ok": True,
        "target_doc": int(target_doc),
        "max_leak": max_leak,
        "max_in_doc": max_in_doc,
    }


def compare_param_grads(
    grads_a: Mapping[str, np.ndarray],
    grads_b: Mapping[str, np.ndarray],
    *,
    rtol: float = FP32_RTOL,
    atol: float = FP32_ATOL,
    require_nonzero: bool = True,
    context: str = "",
) -> dict[str, Any]:
    """Assert 1:1 parameter gradient agreement across two gradient dictionaries in fp32.

    Checks exact key-set equality, shape alignment, finiteness, non-vacuity
    (at least one parameter gradient is non-zero when `require_nonzero=True`),
    and elementwise `np.allclose(..., rtol=rtol, atol=atol)`.
    """
    pfx = _prefix(context)
    keys_a = set(grads_a.keys())
    keys_b = set(grads_b.keys())
    if not keys_a and not keys_b:
        raise AssertionError(f"{pfx}param grad parity VACUOUS: empty gradient dicts")
    if keys_a != keys_b:
        only_a = sorted(keys_a - keys_b)
        only_b = sorted(keys_b - keys_a)
        raise AssertionError(
            f"{pfx}param grad key mismatch: only_in_a={only_a[:8]} (total {len(only_a)}), "
            f"only_in_b={only_b[:8]} (total {len(only_b)})"
        )

    worst_diff = 0.0
    worst_key = ""
    nonzero_count = 0
    failures: list[str] = []

    for key in sorted(keys_a):
        a = np.asarray(grads_a[key], dtype=np.float64)
        b = np.asarray(grads_b[key], dtype=np.float64)
        if a.shape != b.shape:
            raise AssertionError(
                f"{pfx}param grad shape mismatch for '{key}': {a.shape} vs {b.shape}"
            )
        if not np.all(np.isfinite(a)):
            raise AssertionError(f"{pfx}non-finite gradient in grads_a['{key}']")
        if not np.all(np.isfinite(b)):
            raise AssertionError(f"{pfx}non-finite gradient in grads_b['{key}']")

        if a.size > 0:
            max_mag = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))))
            if max_mag > 0.0:
                nonzero_count += 1
            diff = float(np.max(np.abs(a - b)))
            if diff >= worst_diff:
                worst_diff = diff
                worst_key = key
            if not np.allclose(a, b, rtol=rtol, atol=atol):
                err = np.abs(a - b)
                tol = atol + rtol * np.abs(b)
                ratios = np.where(
                    tol > 0.0,
                    np.divide(err, tol, out=np.zeros_like(err), where=tol > 0.0),
                    np.where(err > 0.0, np.inf, 0.0),
                )
                rel = float(np.max(ratios))
                failures.append(f"{key}: max|diff|={diff:.3e} (ratio={rel:.2f}x tol)")

    if require_nonzero and nonzero_count == 0:
        raise AssertionError(
            f"{pfx}param grad parity VACUOUS: all {len(keys_a)} parameter gradients are zero"
        )

    if failures:
        sample = "; ".join(failures[:8])
        more = f" (+{len(failures) - 8} more)" if len(failures) > 8 else ""
        raise AssertionError(
            f"{pfx}param grad parity FAILED ({len(failures)}/{len(keys_a)} params exceed "
            f"rtol={rtol:.1e}, atol={atol:.1e}): {sample}{more}"
        )

    return {
        "ok": True,
        "n_params": len(keys_a),
        "n_nonzero": nonzero_count,
        "max_abs_diff": worst_diff,
        "worst_key": worst_key,
    }

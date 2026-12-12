"""Scalar nonlinear numerical stability audit against fp64 references (#484).

ABOVE THE SEAM — pure NumPy and Python stdlib only, zero hardware backend
(`mlx`, `torch`, `bitsandbytes`) imports (enforced by
`tests/test_import_guard.py::PORTABLE_MODULES`).

Audits the three critical scalar nonlinearities in Gorgon's recurrent and
normalization blocks against IEEE-754 float64 references across normal,
cancellation-prone, zero, subnormal, mixed-precision, and extreme-magnitude
inputs:

  1. `dt_bias` inverse-softplus: `dt + log(-expm1(-dt))` vs naive `log(exp(dt) - 1)`.
  2. GDN-2 L2 normalization: hardened `_safe_l2_norm(x, eps=1e-6)` vs naive
     `x / sqrt(sum(x^2) + eps)` (overflow at `|x| > 1.84e19`).
  3. `RMSNorm`: fp32 and fp16-upcast `weight * (x * rsqrt(mean(x^2) + eps))`
     vs raw fp16 reduction (overflow at `|x| > 256`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np


def _float32_ulp_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Elementwise IEEE-754 float32 ULP distance between finite arrays `a` and `b`.

    Maps `+0.0` and `-0.0` both to ordered integer `0` so zero sign does not
    register as a spurious ULP discrepancy.
    """
    a_f32 = np.asarray(a, dtype=np.float32)
    b_f32 = np.asarray(b, dtype=np.float32)

    def _to_ordered_int64(arr: np.ndarray) -> np.ndarray:
        bits = arr.view(np.uint32).astype(np.int64)
        mag = bits & 0x7FFFFFFF
        return np.where((bits & 0x80000000) != 0, -mag, mag)

    return np.abs(_to_ordered_int64(a_f32) - _to_ordered_int64(b_f32))


def _max_rel_error(got: np.ndarray, ref: np.ndarray, *, floor: float = 1e-12) -> float:
    got64 = np.asarray(got, dtype=np.float64)
    ref64 = np.asarray(ref, dtype=np.float64)
    if not (np.all(np.isfinite(got64)) and np.all(np.isfinite(ref64))):
        return float("inf")
    denom = np.maximum(np.abs(ref64), floor)
    return float(np.max(np.abs(got64 - ref64) / denom))


def safe_l2_norm_numpy(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Reference NumPy implementation of hardened scale-invariant L2 normalization.

    Exact mirror of `_safe_l2_norm` in `cuda_backend.py` and `mlx_backend.py`:
      - For `max(|x|) <= 1.0`, `scale == 1.0` -> bit-identical to naive formula.
      - For `max(|x|) > 1.0` (including `1e20`), rescaling prevents fp32 `x * x`
        overflow while preserving the exact mathematical quotient.
    """
    xf = np.asarray(x, dtype=np.float32)
    scale = np.maximum(np.max(np.abs(xf), axis=-1, keepdims=True), np.float32(1.0))
    xs = xf / scale
    eps_scaled = (np.float32(eps) / scale) / scale
    return xs / np.sqrt(np.sum(xs * xs, axis=-1, keepdims=True) + eps_scaled)


def _naive_l2_norm_numpy(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    xf = np.asarray(x, dtype=np.float32)
    return xf / np.sqrt(np.sum(xf * xf, axis=-1, keepdims=True) + np.float32(eps))


def _l2_norm_fp64(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    return x64 / np.sqrt(np.sum(x64 * x64, axis=-1, keepdims=True) + np.float64(eps))


def audit_inv_softplus() -> dict[str, Any]:
    """Audit `dt_bias` inverse-softplus `dt + log(-expm1(-dt))` against fp64."""
    dt64 = np.geomspace(1e-7, 1e2, 4096, dtype=np.float64)
    dt32 = dt64.astype(np.float32)
    # Compute fp64 reference at the exact fp32 input points so ULP error measures
    # formula accuracy rather than input quantization.
    dt_exact64 = dt32.astype(np.float64)
    ref64 = dt_exact64 + np.log(-np.expm1(-dt_exact64))
    ref32 = ref64.astype(np.float32)

    stable32 = dt32 + np.log(-np.expm1(-dt32))
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        naive32 = np.log(np.exp(dt32) - np.float32(1.0))

    stable_nonfinite = int(np.sum(~np.isfinite(stable32)))
    naive_nonfinite = int(np.sum(~np.isfinite(naive32)))
    max_ulp = int(np.max(_float32_ulp_distance(stable32, ref32))) if stable_nonfinite == 0 else -1
    max_rel = _max_rel_error(stable32, ref64)

    # Subnormal and extreme probes
    probes32 = np.array([1e-38, 1e-7, 1e-3, 1.0, 50.0, 100.0], dtype=np.float32)
    probes_stable = probes32 + np.log(-np.expm1(-probes32))
    subnormal_finite = bool(np.all(np.isfinite(probes_stable)))

    # Round-trip check over the dt_bias initialization range [1e-4, 1e1]
    rt_dt = np.geomspace(1e-4, 1e1, 1024, dtype=np.float32)
    rt_bias = rt_dt + np.log(-np.expm1(-rt_dt))
    # Stable softplus(x) = max(x, 0) + log1p(exp(-|x|))
    rt_softplus = np.maximum(rt_bias, np.float32(0.0)) + np.log1p(
        np.exp(-np.abs(rt_bias))
    )
    roundtrip_max_rel = _max_rel_error(rt_softplus, rt_dt.astype(np.float64))

    ok = (
        stable_nonfinite == 0
        and naive_nonfinite > 0
        and subnormal_finite
        and max_ulp <= 128
        and max_rel < 1e-5
        and roundtrip_max_rel < 1e-5
    )
    return {
        "ok": bool(ok),
        "name": "inv_softplus",
        "max_ulp_error": max_ulp,
        "max_rel_error": max_rel,
        "roundtrip_max_rel_error": roundtrip_max_rel,
        "stable_nonfinite_count": stable_nonfinite,
        "naive_nonfinite_count": naive_nonfinite,
        "subnormal_finite": subnormal_finite,
        "notes": (
            f"naive overflows/underflows on {naive_nonfinite}/{len(dt32)} points; "
            f"stable finite everywhere (max {max_ulp} ULP)"
        ),
    }


def audit_l2_norm(*, eps: float = 1e-6, dim: int = 64, seed: int = 0) -> dict[str, Any]:
    """Audit GDN-2 L2 normalization (`_safe_l2_norm` vs naive) against fp64."""
    rng = np.random.default_rng(seed)
    base = rng.standard_normal((128, dim)).astype(np.float32)

    # Normal scales spanning [1e-2, 1e4]
    max_ulp = 0
    max_rel = 0.0
    for scale in (1e-2, 1e-1, 1.0, 1e1, 1e2, 1e4):
        x = (base * np.float32(scale)).astype(np.float32)
        got = safe_l2_norm_numpy(x, eps=eps)
        ref64 = _l2_norm_fp64(x, eps=eps)
        ref32 = ref64.astype(np.float32)
        if not np.all(np.isfinite(got)):
            max_ulp = -1
            max_rel = float("inf")
            break
        max_ulp = max(max_ulp, int(np.max(_float32_ulp_distance(got, ref32))))
        max_rel = max(max_rel, _max_rel_error(got, ref64))

    # Bit-identity check when max(|x|) <= 1.0
    unit_x = (base / np.maximum(np.max(np.abs(base), axis=-1, keepdims=True), np.float32(1.0))).astype(
        np.float32
    )
    unit_safe = safe_l2_norm_numpy(unit_x, eps=eps)
    unit_naive = _naive_l2_norm_numpy(unit_x, eps=eps)
    unit_range_bit_identical = bool(np.array_equal(unit_safe, unit_naive))

    # Zero-vector guard
    zero_x = np.zeros((4, dim), dtype=np.float32)
    zero_out = safe_l2_norm_numpy(zero_x, eps=eps)
    zero_exact = bool(np.all(np.isfinite(zero_out)) and np.all(zero_out == 0.0))

    # Subnormal-magnitude guard
    sub_x = np.full((4, dim), 1e-25, dtype=np.float32)
    sub_out = safe_l2_norm_numpy(sub_x, eps=eps)
    subnormal_finite = bool(np.all(np.isfinite(sub_out)))

    # Extreme-magnitude overflow probe (|x| ~ 1e20 -> x^2 = 1e40 > fp32 max 3.4e38)
    ext_x = (base * np.float32(1e20)).astype(np.float32)
    ext_safe = safe_l2_norm_numpy(ext_x, eps=eps)
    with np.errstate(over="ignore", invalid="ignore"):
        ext_naive = _naive_l2_norm_numpy(ext_x, eps=eps)
    ext_ref64 = _l2_norm_fp64(ext_x, eps=eps)

    ext_safe_finite = bool(np.all(np.isfinite(ext_safe)))
    ext_safe_norms = np.linalg.norm(ext_safe.astype(np.float64), axis=-1)
    ext_safe_norm_err = float(np.max(np.abs(ext_safe_norms - 1.0))) if ext_safe_finite else float("inf")
    ext_safe_rel_err = _max_rel_error(ext_safe, ext_ref64)

    ext_naive_norms = np.linalg.norm(ext_naive.astype(np.float64), axis=-1)
    ext_naive_norm_err = (
        float(np.max(np.abs(ext_naive_norms - 1.0)))
        if np.all(np.isfinite(ext_naive_norms))
        else float("inf")
    )
    naive_overflow_detected = bool(
        (not np.all(np.isfinite(ext_naive))) or ext_naive_norm_err > 0.5
    )

    ok = (
        max_ulp >= 0
        and max_ulp <= 8
        and max_rel < 1e-5
        and unit_range_bit_identical
        and zero_exact
        and subnormal_finite
        and ext_safe_finite
        and ext_safe_norm_err < 1e-5
        and ext_safe_rel_err < 1e-5
        and naive_overflow_detected
    )
    return {
        "ok": bool(ok),
        "name": "gdn2_l2_norm",
        "max_ulp_error": max_ulp,
        "max_rel_error": max(max_rel, ext_safe_rel_err),
        "unit_range_bit_identical": unit_range_bit_identical,
        "zero_exact": zero_exact,
        "subnormal_finite": subnormal_finite,
        "extreme_safe_finite": ext_safe_finite,
        "extreme_safe_norm_error": ext_safe_norm_err,
        "extreme_naive_norm_error": ext_naive_norm_err,
        "naive_overflow_detected": naive_overflow_detected,
        "notes": (
            f"|x|=1e20 naive norm_err={ext_naive_norm_err:.2f} vs "
            f"safe norm_err={ext_safe_norm_err:.2e}; unit-range bit-identical={unit_range_bit_identical}"
        ),
    }


def _rmsnorm_f32(x: np.ndarray, weight: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    xf = np.asarray(x, dtype=np.float32)
    wf = np.asarray(weight, dtype=np.float32)
    inv_rms = np.float32(1.0) / np.sqrt(
        np.mean(xf * xf, axis=-1, keepdims=True) + np.float32(eps)
    )
    return wf * (xf * inv_rms)


def _rmsnorm_f64(x: np.ndarray, weight: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    w64 = np.asarray(weight, dtype=np.float64)
    inv_rms = 1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + np.float64(eps))
    return w64 * (x64 * inv_rms)


def audit_rmsnorm(*, eps: float = 1e-5, dim: int = 64, seed: int = 0) -> dict[str, Any]:
    """Audit fp32 and fp16-upcast `RMSNorm` against fp64 references."""
    rng = np.random.default_rng(seed)
    base = rng.standard_normal((128, dim)).astype(np.float32)
    weight = np.ones((dim,), dtype=np.float32)

    max_ulp = 0
    max_rel = 0.0
    for scale in (1e-2, 1.0, 1e2, 1e4):
        x = (base * np.float32(scale)).astype(np.float32)
        got = _rmsnorm_f32(x, weight, eps=eps)
        ref64 = _rmsnorm_f64(x, weight, eps=eps)
        ref32 = ref64.astype(np.float32)
        if not np.all(np.isfinite(got)):
            max_ulp = -1
            max_rel = float("inf")
            break
        max_ulp = max(max_ulp, int(np.max(_float32_ulp_distance(got, ref32))))
        max_rel = max(max_rel, _max_rel_error(got, ref64))

    # Zero and subnormal guards
    zero_out = _rmsnorm_f32(np.zeros((4, dim), dtype=np.float32), weight, eps=eps)
    zero_exact = bool(np.all(np.isfinite(zero_out)) and np.all(zero_out == 0.0))

    sub_out = _rmsnorm_f32(np.full((4, dim), 1e-25, dtype=np.float32), weight, eps=eps)
    subnormal_finite = bool(np.all(np.isfinite(sub_out)))

    # fp16-overflow-prone magnitude: |x| ~ 300 -> x^2 = 90000 > fp16 max 65504
    x16 = (base * np.float32(300.0)).astype(np.float16)
    with np.errstate(over="ignore", invalid="ignore"):
        raw_fp16_sq = x16 * x16
        raw_fp16_mean = np.mean(raw_fp16_sq, axis=-1, keepdims=True)
        raw_fp16_out = x16 / np.sqrt(raw_fp16_mean + np.float16(eps))
    fp16_raw_overflow_detected = bool(
        (not np.all(np.isfinite(raw_fp16_sq))) or (not np.all(np.isfinite(raw_fp16_out)))
    )

    # Upcast-to-fp32 RMSNorm (matches cuda_backend.RMSNorm & mlx_backend.RMSNorm)
    upcast_out = _rmsnorm_f32(x16.astype(np.float32), weight, eps=eps).astype(np.float16)
    upcast_ref64 = _rmsnorm_f64(x16.astype(np.float64), weight, eps=eps)
    fp16_upcast_finite = bool(np.all(np.isfinite(upcast_out)))
    fp16_upcast_max_rel = _max_rel_error(upcast_out.astype(np.float64), upcast_ref64)

    ok = (
        max_ulp >= 0
        and max_ulp <= 8
        and max_rel < 1e-5
        and zero_exact
        and subnormal_finite
        and fp16_raw_overflow_detected
        and fp16_upcast_finite
        and fp16_upcast_max_rel < 2e-3
    )
    return {
        "ok": bool(ok),
        "name": "rmsnorm",
        "max_ulp_error": max_ulp,
        "max_rel_error": max_rel,
        "zero_exact": zero_exact,
        "subnormal_finite": subnormal_finite,
        "fp16_raw_overflow_detected": fp16_raw_overflow_detected,
        "fp16_upcast_finite": fp16_upcast_finite,
        "fp16_upcast_max_rel_error": fp16_upcast_max_rel,
        "notes": (
            f"fp32 safe <=1e4 (max {max_ulp} ULP); "
            f"|x|=300 raw-fp16 overflows={fp16_raw_overflow_detected}, "
            f"fp32-upcast rel_err={fp16_upcast_max_rel:.2e}"
        ),
    }


def run_all_scalar_audits() -> dict[str, Any]:
    """Run all three scalar numerical stability audits and return combined summary."""
    inv_sp = audit_inv_softplus()
    l2 = audit_l2_norm()
    rms = audit_rmsnorm()
    return {
        "ok": bool(inv_sp["ok"] and l2["ok"] and rms["ok"]),
        "inv_softplus": inv_sp,
        "l2_norm": l2,
        "rmsnorm": rms,
    }


def format_scalar_audit_table(results: Mapping[str, Any]) -> str:
    """Format `run_all_scalar_audits()` output into a deterministic ASCII table."""
    keys = ("inv_softplus", "l2_norm", "rmsnorm")
    rows: list[tuple[str, ...]] = []
    for k in keys:
        if k not in results:
            continue
        r = results[k]
        rel = float(r.get("max_rel_error", float("nan")))
        rel_str = f"{rel:.2e}" if math.isfinite(rel) else "Inf"
        rows.append(
            (
                str(r.get("name", k)),
                str(r.get("max_ulp_error", "?")),
                rel_str,
                "PASS" if r.get("ok") else "FAIL",
                str(r.get("notes", "")),
            )
        )
    if not rows:
        return "(no scalar audit rows)"

    headers = ("nonlinearity", "max_ulp", "max_rel_err", "status", "notes")
    widths = [
        max(len(headers[i]), *(len(r[i]) for r in rows))
        for i in range(len(headers))
    ]
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    header_line = "| " + " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers))) + " |"
    lines = [sep, header_line, sep]
    for r in rows:
        lines.append(
            "| " + " | ".join(r[i].ljust(widths[i]) for i in range(len(headers))) + " |"
        )
    lines.append(sep)
    return "\n".join(lines)

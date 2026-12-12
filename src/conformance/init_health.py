"""Stage 2 initialization health & stability telemetry harness (#483).

Portable — numpy + stdlib only, zero hardware backend (`mlx`, `torch`, `bitsandbytes`)
imports (enforced by `tests/test_import_guard.py::PORTABLE_MODULES`).

Provides single-sourced checks and telemetry primitives for `tests/test_init_health.py`
and `scripts/coord_check.py` (`docs/design/23-model-verification-strategy.md` §3 Stage 2):
  - `check_step0_loss`: initial cross-entropy loss near `ln(V)`.
  - `check_activation_rms`: finite, bounded per-layer activation RMS (anti-vacuous).
  - `check_step0_grads`: finite, non-zero step-0 parameter gradients.
  - `check_moe_router_entropy`: fresh-init MoE router entropy near `ln(E)`.
  - `check_dt_bias_timescales`: log-uniform inverse-softplus `dt_bias` bounds & round-trip.
  - `compute_grad_spike_score`: OLMo 2 grad-norm spike ratio `max(g) / median(g)`.
  - `compute_moe_load_cv`: BLIND-guarded MoE load coefficient of variation `max_l(std / mean)`.
  - `format_width_sweep_table` & `format_lr_sweep_table`: deterministic ASCII tables.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Optional

import numpy as np


def _prefix(context: str) -> str:
    return f"[{context}] " if context else ""


def check_step0_loss(
    loss: float,
    vocab_size: int,
    *,
    rtol: float = 0.25,
    atol: float = 0.5,
    context: str = "",
) -> dict[str, Any]:
    """Assert that step-0 cross-entropy loss is finite and near `ln(vocab_size)`."""
    pfx = _prefix(context)
    if not isinstance(vocab_size, int) or isinstance(vocab_size, bool) or vocab_size < 2:
        raise AssertionError(
            f"{pfx}step-0 loss check requires integer vocab_size >= 2, got {vocab_size!r}"
        )
    if isinstance(loss, bool) or not isinstance(loss, (int, float, np.floating, np.integer)):
        raise AssertionError(
            f"{pfx}step-0 loss must be a real scalar, got {type(loss).__name__}"
        )
    loss_val = float(loss)
    if not math.isfinite(loss_val):
        raise AssertionError(f"{pfx}step-0 loss FAILED: non-finite loss={loss_val!r}")

    expected = math.log(vocab_size)
    tol = max(float(atol), float(rtol) * expected)
    abs_diff = abs(loss_val - expected)
    if abs_diff > tol:
        raise AssertionError(
            f"{pfx}step-0 loss FAILED: loss={loss_val:.4f} deviates from "
            f"ln(V={vocab_size})={expected:.4f} by {abs_diff:.4f} > tol={tol:.4f} "
            f"(rtol={rtol}, atol={atol})"
        )
    return {
        "ok": True,
        "loss": loss_val,
        "expected": expected,
        "abs_diff": abs_diff,
        "tol": tol,
    }


def check_activation_rms(
    layer_rms: Mapping[str, float],
    *,
    min_rms: float = 1e-3,
    max_rms: float = 1e2,
    context: str = "",
) -> dict[str, Any]:
    """Assert every recorded layer activation RMS is finite and within `[min_rms, max_rms]`."""
    pfx = _prefix(context)
    if not layer_rms:
        raise AssertionError(f"{pfx}activation RMS check VACUOUS: empty layer_rms mapping")
    if min_rms < 0.0 or max_rms <= min_rms:
        raise AssertionError(
            f"{pfx}invalid RMS bounds: min_rms={min_rms}, max_rms={max_rms}"
        )

    cleaned: dict[str, float] = {}
    failures: list[str] = []
    for name, raw in layer_rms.items():
        val = float(raw)
        cleaned[str(name)] = val
        if not math.isfinite(val):
            failures.append(f"{name}=non-finite({val!r})")
        elif val < min_rms or val > max_rms:
            failures.append(
                f"{name}={val:.4e} outside [{min_rms:.1e}, {max_rms:.1e}]"
            )

    if failures:
        sample = "; ".join(failures[:8])
        more = f" (+{len(failures) - 8} more)" if len(failures) > 8 else ""
        raise AssertionError(
            f"{pfx}activation RMS FAILED ({len(failures)}/{len(cleaned)} layers): "
            f"{sample}{more}"
        )

    vals = list(cleaned.values())
    return {
        "ok": True,
        "n_layers": len(cleaned),
        "min_rms": min(vals),
        "max_rms": max(vals),
        "layer_rms": cleaned,
    }


def check_step0_grads(
    grads: Mapping[str, np.ndarray],
    *,
    min_nonzero_fraction: float = 0.5,
    context: str = "",
) -> dict[str, Any]:
    """Assert step-0 parameter gradients are finite with non-zero global norm and coverage."""
    pfx = _prefix(context)
    if not grads:
        raise AssertionError(f"{pfx}step-0 grads check VACUOUS: empty gradient dict")
    if not (0.0 < min_nonzero_fraction <= 1.0):
        raise AssertionError(
            f"{pfx}min_nonzero_fraction must be in (0, 1], got {min_nonzero_fraction!r}"
        )

    non_finite: list[str] = []
    sq_sum = 0.0
    n_nonempty = 0
    n_nonzero = 0

    for key in sorted(grads.keys()):
        arr = np.asarray(grads[key], dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            non_finite.append(str(key))
            continue
        if arr.size == 0:
            continue
        n_nonempty += 1
        max_abs = float(np.max(np.abs(arr)))
        if max_abs > 0.0:
            n_nonzero += 1
            sq_sum += float(np.sum(arr * arr))

    if non_finite:
        sample = ", ".join(non_finite[:8])
        more = f" (+{len(non_finite) - 8} more)" if len(non_finite) > 8 else ""
        raise AssertionError(
            f"{pfx}step-0 grads FAILED: non-finite gradients in {len(non_finite)} params: "
            f"{sample}{more}"
        )

    if n_nonempty == 0:
        raise AssertionError(f"{pfx}step-0 grads check VACUOUS: all gradient arrays are empty")

    global_norm = math.sqrt(sq_sum)
    if not (global_norm > 0.0) or not math.isfinite(global_norm):
        raise AssertionError(
            f"{pfx}step-0 grads VACUOUS: global grad norm={global_norm!r} "
            f"(0/{n_nonempty} params received non-zero gradients)"
        )

    nonzero_fraction = n_nonzero / n_nonempty
    if nonzero_fraction < min_nonzero_fraction:
        raise AssertionError(
            f"{pfx}step-0 grads FAILED: only {n_nonzero}/{n_nonempty} "
            f"({nonzero_fraction:.1%}) params have non-zero grads "
            f"(< min_nonzero_fraction={min_nonzero_fraction:.1%})"
        )

    return {
        "ok": True,
        "n_params": n_nonempty,
        "n_nonzero": n_nonzero,
        "nonzero_fraction": nonzero_fraction,
        "global_norm": global_norm,
    }


def check_moe_router_entropy(
    entropies: Sequence[Optional[float]],
    n_experts: int,
    *,
    min_ratio: float = 0.75,
    context: str = "",
) -> dict[str, Any]:
    """Assert fresh-init MoE router entropy per layer is finite and near `ln(n_experts)`."""
    pfx = _prefix(context)
    if not isinstance(n_experts, int) or isinstance(n_experts, bool) or n_experts < 2:
        raise AssertionError(
            f"{pfx}MoE router entropy check requires integer n_experts >= 2, got {n_experts!r}"
        )
    if not entropies:
        raise AssertionError(f"{pfx}MoE router entropy check VACUOUS: empty entropies sequence")

    max_entropy = math.log(n_experts)
    min_allowed = float(min_ratio) * max_entropy
    vals: list[float] = []
    failures: list[str] = []

    for idx, raw in enumerate(entropies):
        if raw is None:
            failures.append(f"layer[{idx}]=None (unobserved)")
            continue
        val = float(raw)
        if not math.isfinite(val):
            failures.append(f"layer[{idx}]=non-finite({val!r})")
            continue
        vals.append(val)
        if val < min_allowed:
            failures.append(
                f"layer[{idx}]={val:.4f} < {min_allowed:.4f} "
                f"({min_ratio:.2f} * ln({n_experts})={max_entropy:.4f})"
            )
        elif val > max_entropy + 1e-4:
            failures.append(
                f"layer[{idx}]={val:.4f} > ln({n_experts})={max_entropy:.4f}"
            )

    if failures:
        raise AssertionError(
            f"{pfx}MoE router entropy FAILED: {'; '.join(failures)}"
        )

    return {
        "ok": True,
        "n_layers": len(vals),
        "max_entropy": max_entropy,
        "min_entropy": min(vals),
        "mean_entropy": float(np.mean(vals)),
    }


def check_dt_bias_timescales(
    bias: np.ndarray,
    *,
    n_heads: int,
    dt_min: float,
    dt_max: float,
    dt_init_floor: float,
    context: str = "",
) -> dict[str, Any]:
    """Assert `dt_proj.bias` shape, `softplus(bias)` timescale bounds, and inverse-softplus round-trip."""
    pfx = _prefix(context)
    arr = np.asarray(bias, dtype=np.float64)
    if arr.shape != (n_heads,):
        raise AssertionError(
            f"{pfx}dt_bias shape mismatch: expected ({n_heads},), got {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise AssertionError(f"{pfx}dt_bias FAILED: non-finite values in dt_bias")

    dt = np.logaddexp(arr, 0.0)
    if not np.all(dt > 0.0):
        raise AssertionError(
            f"{pfx}dt_bias FAILED: softplus(bias) has non-positive entries (min={float(dt.min()):.3e})"
        )

    eff_min = max(float(dt_init_floor), float(dt_min))
    dt_lo = float(dt.min())
    dt_hi = float(dt.max())
    if dt_lo < float(dt_init_floor) - 1e-6:
        raise AssertionError(
            f"{pfx}dt_bias FAILED: min(softplus(bias))={dt_lo:.6e} < dt_init_floor={dt_init_floor:.6e}"
        )
    if dt_lo < eff_min - 1e-4:
        raise AssertionError(
            f"{pfx}dt_bias FAILED: min(softplus(bias))={dt_lo:.6e} < eff_min={eff_min:.6e}"
        )
    if dt_hi > float(dt_max) + 1e-4:
        raise AssertionError(
            f"{pfx}dt_bias FAILED: max(softplus(bias))={dt_hi:.6e} > dt_max={dt_max:.6e}"
        )

    with np.errstate(divide="ignore", invalid="ignore"):
        recon = dt + np.log(-np.expm1(-dt))
    if not np.all(np.isfinite(recon)):
        raise AssertionError(
            f"{pfx}dt_bias FAILED: inverse-softplus reconstruction produced non-finite values"
        )
    max_err = float(np.max(np.abs(recon - arr)))
    if max_err >= 1e-4:
        raise AssertionError(
            f"{pfx}dt_bias FAILED: inv_softplus(softplus(bias)) error {max_err:.3e} >= 1e-4"
        )

    return {
        "ok": True,
        "n_heads": int(n_heads),
        "dt_min": dt_lo,
        "dt_max": dt_hi,
        "max_inv_softplus_err": max_err,
    }


def compute_grad_spike_score(grad_norms: Sequence[float]) -> float:
    """OLMo 2 grad-norm spike ratio: `max(g) / median(positive g)`.

    Returns `inf` if any entry is non-finite (NaN/Inf), and `0.0` if there are
    no positive finite entries.
    """
    if not grad_norms:
        return 0.0
    vals = [float(g) for g in grad_norms]
    if any(not math.isfinite(v) for v in vals):
        return float("inf")
    positive = [v for v in vals if v > 0.0]
    if not positive:
        return 0.0
    med = float(np.median(positive))
    return float(max(vals) / med)


def compute_moe_load_cv(loads: Sequence[Sequence[float]]) -> Optional[float]:
    """BLIND-guarded MoE load coefficient of variation: `max_layer(std(c) / mean(c))`.

    Returns `None` when `loads` is empty or every layer has zero total routed load
    (so unobserved routing is never reported as `0.0` "perfectly balanced").
    """
    if not loads:
        return None
    cvs: list[float] = []
    for layer_loads in loads:
        arr = np.asarray(layer_loads, dtype=np.float64)
        if arr.size == 0:
            continue
        if not np.all(np.isfinite(arr)):
            return float("inf")
        mean = float(np.mean(arr))
        if mean <= 0.0:
            continue
        cvs.append(float(np.std(arr) / mean))
    if not cvs:
        return None
    return float(max(cvs))


def _format_ascii_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    widths = [len(h) for h in headers]
    for r in rows:
        for i, cell in enumerate(r):
            widths[i] = max(widths[i], len(cell))
    header_line = "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |"
    sep_line = "|-" + "-|-".join("-" * widths[i] for i in range(len(headers))) + "-|"
    body_lines = [
        "| " + " | ".join(cell.rjust(widths[i]) if i > 0 else cell.ljust(widths[i])
                          for i, cell in enumerate(r)) + " |"
        for r in rows
    ]
    return "\n".join([header_line, sep_line, *body_lines])


def _fmt_float(val: Optional[float], *, fmt: str = ".4f") -> str:
    if val is None:
        return "N/A"
    v = float(val)
    if math.isnan(v):
        return "nan"
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    return format(v, fmt)


def format_width_sweep_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """Format a deterministic fixed-width Markdown/ASCII table for width-sweep results."""
    if not rows:
        return "(no width sweep results)"
    module_names: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for name in row.get("layer_rms", {}).keys():
            if name not in seen:
                seen.add(name)
                module_names.append(str(name))

    headers = ["width", "step0_loss", "final_loss", *module_names]
    formatted_rows: list[list[str]] = []
    for row in rows:
        layer_rms = row.get("layer_rms", {})
        cells = [
            str(row.get("width", "")),
            _fmt_float(row.get("step0_loss")),
            _fmt_float(row.get("final_loss")),
        ]
        for name in module_names:
            cells.append(_fmt_float(layer_rms.get(name)))
        formatted_rows.append(cells)
    return _format_ascii_table(headers, formatted_rows)


def format_lr_sweep_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """Format a deterministic fixed-width Markdown/ASCII table for Wortsman LR-sweep results."""
    if not rows:
        return "(no LR sweep results)"
    headers = [
        "lr",
        "step0_loss",
        "final_loss",
        "status",
        "max_qk_logit",
        "grad_spike",
        "moe_load_cv",
    ]
    formatted_rows: list[list[str]] = []
    for row in rows:
        lr_val = row.get("lr")
        lr_str = f"{float(lr_val):.2e}" if lr_val is not None else "N/A"
        status = "DIVERGED" if row.get("diverged") else "ok"
        formatted_rows.append([
            lr_str,
            _fmt_float(row.get("step0_loss")),
            _fmt_float(row.get("final_loss")),
            status,
            _fmt_float(row.get("max_qk_logit"), fmt=".2f"),
            _fmt_float(row.get("grad_spike_score"), fmt=".2f"),
            _fmt_float(row.get("moe_load_cv"), fmt=".3f"),
        ])
    return _format_ascii_table(headers, formatted_rows)

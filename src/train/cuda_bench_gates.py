"""Portable Wave 2 Go/No-Go gate evaluator and ledger formatter (#532).

Strictly above the hardware seam: zero `torch`, `mlx`, `bitsandbytes`, `fla`, or
`triton` imports. Registered in `tests/test_import_guard.py::PORTABLE_MODULES`.

Evaluates empirical measurements from `scripts/bench_cuda_moe_fp8.py` against the
locked Wave 2 Go/No-Go criteria before committing Stage 3 pretraining budget:

  * BF16 MFU >= 38.0% (target band 38%–45%)
  * SM90 FP8 speedup >= 1.35x over BF16
  * Peak HBM < 72.0 GB per 80GB H100 at 8k and 64k context
  * 0 NaN/Inf events over 50 stability steps
  * Regional `torch.compile` cold start < 90.0s to step 1

Missing CUDA/hardware measurements are always surfaced as `hardware_pending` — never
coerced to `pass` or `go`.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional


# Reference peak dense BF16/FP8 tensor TFLOP/s per GPU (datasheet, without sparsity).
GPU_PEAK_BF16_TFLOPS: dict[str, float] = {
    "H100-SXM": 989.0,
    "H100-PCIE": 756.0,
    "A100-SXM4": 312.0,
    "A100-PCIE": 312.0,
    "L40S": 362.05,
}


@dataclass(frozen=True)
class Wave2GateConfig:
    """Numeric Wave 2 Go/No-Go thresholds for Gorgon 0.1.0 Stage 3 pretraining (#532)."""

    min_bf16_mfu_pct: float = 38.0
    target_bf16_mfu_pct: float = 45.0
    min_sm90_fp8_speedup: float = 1.35
    max_peak_hbm_gb: float = 72.0
    stability_steps: int = 50
    max_nan_inf: int = 0
    max_regional_compile_s: float = 90.0

    def validate(self) -> None:
        if not _is_valid_number(self.min_bf16_mfu_pct) or not (0.0 < float(self.min_bf16_mfu_pct) <= 100.0):
            raise ValueError(f"min_bf16_mfu_pct must be in (0, 100], got {self.min_bf16_mfu_pct!r}")
        if (
            not _is_valid_number(self.target_bf16_mfu_pct)
            or float(self.target_bf16_mfu_pct) < float(self.min_bf16_mfu_pct)
            or float(self.target_bf16_mfu_pct) > 100.0
        ):
            raise ValueError(
                f"target_bf16_mfu_pct must be in [min_bf16_mfu_pct, 100], got {self.target_bf16_mfu_pct!r}"
            )
        if not _is_valid_number(self.min_sm90_fp8_speedup) or float(self.min_sm90_fp8_speedup) <= 0.0:
            raise ValueError(f"min_sm90_fp8_speedup must be > 0, got {self.min_sm90_fp8_speedup!r}")
        if not _is_valid_number(self.max_peak_hbm_gb) or float(self.max_peak_hbm_gb) <= 0.0:
            raise ValueError(f"max_peak_hbm_gb must be > 0, got {self.max_peak_hbm_gb!r}")
        if isinstance(self.stability_steps, bool) or not isinstance(self.stability_steps, int) or self.stability_steps < 1:
            raise ValueError(f"stability_steps must be an int >= 1, got {self.stability_steps!r}")
        if isinstance(self.max_nan_inf, bool) or not isinstance(self.max_nan_inf, int) or self.max_nan_inf < 0:
            raise ValueError(f"max_nan_inf must be an int >= 0, got {self.max_nan_inf!r}")
        if not _is_valid_number(self.max_regional_compile_s) or float(self.max_regional_compile_s) <= 0.0:
            raise ValueError(
                f"max_regional_compile_s must be > 0, got {self.max_regional_compile_s!r}"
            )


def _is_valid_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def compute_achieved_mfu(
    active_params: int | float,
    tokens_per_sec: float,
    peak_tflops_per_gpu: float,
    *,
    num_gpus: int = 1,
    flops_per_param_token: float = 6.0,
) -> float:
    """Compute achieved Model FLOPs Utilization (MFU) as a percentage in [0, +inf).

    Uses the standard `6 * N_active * tok/s` forward+backward FLOPs approximation divided
    by aggregate hardware peak TFLOP/s (`peak_tflops_per_gpu * 1e12 * num_gpus`).
    """
    if not _is_valid_number(active_params) or float(active_params) <= 0.0:
        raise ValueError(f"active_params must be finite and > 0, got {active_params!r}")
    if not _is_valid_number(tokens_per_sec) or float(tokens_per_sec) < 0.0:
        raise ValueError(f"tokens_per_sec must be finite and >= 0, got {tokens_per_sec!r}")
    if not _is_valid_number(peak_tflops_per_gpu) or float(peak_tflops_per_gpu) <= 0.0:
        raise ValueError(
            f"peak_tflops_per_gpu must be finite and > 0, got {peak_tflops_per_gpu!r}"
        )
    if isinstance(num_gpus, bool) or not isinstance(num_gpus, int) or num_gpus < 1:
        raise ValueError(f"num_gpus must be an int >= 1, got {num_gpus!r}")
    if not _is_valid_number(flops_per_param_token) or float(flops_per_param_token) <= 0.0:
        raise ValueError(
            f"flops_per_param_token must be finite and > 0, got {flops_per_param_token!r}"
        )

    achieved_flops = float(flops_per_param_token) * float(active_params) * float(tokens_per_sec)
    peak_flops = float(peak_tflops_per_gpu) * 1e12 * float(num_gpus)
    return (achieved_flops / peak_flops) * 100.0


def _eval_min_gate(
    observed: Any,
    threshold: float,
    *,
    unit: str,
    allow_zero: bool = False,
    target_note: str = "",
) -> dict[str, Any]:
    if observed is None:
        return {
            "status": "hardware_pending",
            "observed": None,
            "threshold": threshold,
            "unit": unit,
            "detail": f"missing measurement (requires >= {threshold:g}{unit}{target_note})",
        }
    if not _is_valid_number(observed):
        return {
            "status": "fail",
            "observed": observed,
            "threshold": threshold,
            "unit": unit,
            "detail": f"non-finite or invalid measurement: {observed!r}",
        }
    val = float(observed)
    if val < 0.0 or (not allow_zero and val == 0.0):
        return {
            "status": "fail",
            "observed": val,
            "threshold": threshold,
            "unit": unit,
            "detail": f"invalid non-positive value {val:g}{unit} (requires >= {threshold:g}{unit})",
        }
    if val >= threshold:
        return {
            "status": "pass",
            "observed": val,
            "threshold": threshold,
            "unit": unit,
            "detail": f"{val:.2f}{unit} >= {threshold:g}{unit}{target_note}",
        }
    return {
        "status": "fail",
        "observed": val,
        "threshold": threshold,
        "unit": unit,
        "detail": f"{val:.2f}{unit} < {threshold:g}{unit}{target_note}",
    }


def _eval_strict_upper_gate(
    observed: Any,
    threshold: float,
    *,
    unit: str,
) -> dict[str, Any]:
    if observed is None:
        return {
            "status": "hardware_pending",
            "observed": None,
            "threshold": threshold,
            "unit": unit,
            "detail": f"missing measurement (requires < {threshold:g}{unit})",
        }
    if not _is_valid_number(observed):
        return {
            "status": "fail",
            "observed": observed,
            "threshold": threshold,
            "unit": unit,
            "detail": f"non-finite or invalid measurement: {observed!r}",
        }
    val = float(observed)
    if val < 0.0:
        return {
            "status": "fail",
            "observed": val,
            "threshold": threshold,
            "unit": unit,
            "detail": f"invalid negative value {val:g}{unit} (requires 0 <= v < {threshold:g}{unit})",
        }
    if val < threshold:
        return {
            "status": "pass",
            "observed": val,
            "threshold": threshold,
            "unit": unit,
            "detail": f"{val:.2f}{unit} < {threshold:g}{unit}",
        }
    return {
        "status": "fail",
        "observed": val,
        "threshold": threshold,
        "unit": unit,
        "detail": f"{val:.2f}{unit} >= {threshold:g}{unit}",
    }


def _eval_stability_gate(
    nan_inf_count: Any,
    stability_steps: Any,
    cfg: Wave2GateConfig,
) -> dict[str, Any]:
    threshold = {"max_nan_inf": cfg.max_nan_inf, "min_steps": cfg.stability_steps}
    if nan_inf_count is None:
        return {
            "status": "hardware_pending",
            "observed": {"nan_inf_count": None, "stability_steps": stability_steps},
            "threshold": threshold,
            "unit": "events",
            "detail": f"missing stability run (requires <= {cfg.max_nan_inf} NaN/Inf over >= {cfg.stability_steps} steps)",
        }
    if not _is_valid_number(nan_inf_count) or int(nan_inf_count) != float(nan_inf_count):
        return {
            "status": "fail",
            "observed": {"nan_inf_count": nan_inf_count, "stability_steps": stability_steps},
            "threshold": threshold,
            "unit": "events",
            "detail": f"invalid nan_inf_count: {nan_inf_count!r}",
        }
    n_bad = int(nan_inf_count)
    if n_bad < 0:
        return {
            "status": "fail",
            "observed": {"nan_inf_count": n_bad, "stability_steps": stability_steps},
            "threshold": threshold,
            "unit": "events",
            "detail": f"negative nan_inf_count: {n_bad}",
        }
    if n_bad > cfg.max_nan_inf:
        return {
            "status": "fail",
            "observed": {"nan_inf_count": n_bad, "stability_steps": stability_steps},
            "threshold": threshold,
            "unit": "events",
            "detail": f"{n_bad} NaN/Inf events > allowed {cfg.max_nan_inf}",
        }
    if stability_steps is None:
        return {
            "status": "hardware_pending",
            "observed": {"nan_inf_count": n_bad, "stability_steps": None},
            "threshold": threshold,
            "unit": "events",
            "detail": f"stability_steps not reported (requires >= {cfg.stability_steps} steps)",
        }
    if not _is_valid_number(stability_steps) or int(stability_steps) != float(stability_steps):
        return {
            "status": "fail",
            "observed": {"nan_inf_count": n_bad, "stability_steps": stability_steps},
            "threshold": threshold,
            "unit": "events",
            "detail": f"invalid stability_steps: {stability_steps!r}",
        }
    n_steps = int(stability_steps)
    if n_steps < 0:
        return {
            "status": "fail",
            "observed": {"nan_inf_count": n_bad, "stability_steps": n_steps},
            "threshold": threshold,
            "unit": "events",
            "detail": f"negative stability_steps: {n_steps}",
        }
    if n_steps < cfg.stability_steps:
        return {
            "status": "hardware_pending",
            "observed": {"nan_inf_count": n_bad, "stability_steps": n_steps},
            "threshold": threshold,
            "unit": "events",
            "detail": (
                f"{n_bad} NaN/Inf over {n_steps}/{cfg.stability_steps} steps "
                f"(full {cfg.stability_steps}-step run pending)"
            ),
        }
    return {
        "status": "pass",
        "observed": {"nan_inf_count": n_bad, "stability_steps": n_steps},
        "threshold": threshold,
        "unit": "events",
        "detail": f"{n_bad} NaN/Inf over {n_steps} steps (<= {cfg.max_nan_inf})",
    }


def evaluate_wave2_gates(
    measurements: Mapping[str, Any],
    config: Optional[Wave2GateConfig] = None,
) -> dict[str, Any]:
    """Evaluate Wave 2 Go/No-Go numeric gates from a benchmark measurements dict.

    Expected measurement keys (any missing or `None` key yields `hardware_pending`):
      - `bf16_mfu_pct`: float | None
      - `sm90_fp8_speedup`: float | None
      - `peak_hbm_8k_gb`: float | None
      - `peak_hbm_64k_gb`: float | None
      - `stability_steps`: int | None
      - `nan_inf_count`: int | None
      - `regional_compile_cold_start_s`: float | None

    Verdict:
      - `"no_go"` if ANY gate evaluates to `"fail"`.
      - `"hardware_pending"` if no gate failed and ANY gate is `"hardware_pending"`.
      - `"go"` only when EVERY gate evaluates to `"pass"`.
    """
    cfg = config if config is not None else Wave2GateConfig()
    cfg.validate()

    gates: dict[str, dict[str, Any]] = {
        "bf16_mfu_pct": _eval_min_gate(
            measurements.get("bf16_mfu_pct"),
            cfg.min_bf16_mfu_pct,
            unit="%",
            target_note=f" (target {cfg.min_bf16_mfu_pct:g}–{cfg.target_bf16_mfu_pct:g}%)",
        ),
        "sm90_fp8_speedup": _eval_min_gate(
            measurements.get("sm90_fp8_speedup"),
            cfg.min_sm90_fp8_speedup,
            unit="x",
        ),
        "peak_hbm_8k_gb": _eval_strict_upper_gate(
            measurements.get("peak_hbm_8k_gb"),
            cfg.max_peak_hbm_gb,
            unit=" GB",
        ),
        "peak_hbm_64k_gb": _eval_strict_upper_gate(
            measurements.get("peak_hbm_64k_gb"),
            cfg.max_peak_hbm_gb,
            unit=" GB",
        ),
        "stability_nan_inf": _eval_stability_gate(
            measurements.get("nan_inf_count"),
            measurements.get("stability_steps"),
            cfg,
        ),
        "regional_compile_cold_start_s": _eval_strict_upper_gate(
            measurements.get("regional_compile_cold_start_s"),
            cfg.max_regional_compile_s,
            unit="s",
        ),
    }

    n_pass = sum(1 for g in gates.values() if g["status"] == "pass")
    n_fail = sum(1 for g in gates.values() if g["status"] == "fail")
    n_pending = sum(1 for g in gates.values() if g["status"] == "hardware_pending")

    if n_fail > 0:
        verdict = "no_go"
    elif n_pending > 0:
        verdict = "hardware_pending"
    else:
        verdict = "go"

    return {
        "verdict": verdict,
        "passed": n_pass,
        "failed": n_fail,
        "hardware_pending": n_pending,
        "gates": gates,
        "config": dataclasses.asdict(cfg),
    }


_GATE_LABELS: dict[str, tuple[str, str]] = {
    "bf16_mfu_pct": ("BF16 MFU", ">= 38.0% (target 38–45%)"),
    "sm90_fp8_speedup": ("SM90 FP8 Speedup", ">= 1.35x vs BF16"),
    "peak_hbm_8k_gb": ("Peak HBM @ 8k", "< 72.0 GB / 80GB H100"),
    "peak_hbm_64k_gb": ("Peak HBM @ 64k", "< 72.0 GB / 80GB H100"),
    "stability_nan_inf": ("Numerical Stability", "0 NaN/Inf over 50 steps"),
    "regional_compile_cold_start_s": ("Regional Compile Cold Start", "< 90.0s to step 1"),
}

_STATUS_DISPLAY: dict[str, str] = {
    "pass": "PASS",
    "fail": "FAIL",
    "hardware_pending": "*Hardware-pending*",
}


def format_markdown_ledger(
    measurements: Mapping[str, Any],
    evaluation: Optional[Mapping[str, Any]] = None,
    *,
    meta: Optional[Mapping[str, Any]] = None,
) -> str:
    """Format a provenance-honest Markdown Wave 2 Go/No-Go ledger table.

    Never fabricates GPU values: missing metrics render as `*Hardware-pending*`.
    """
    ev = evaluation if evaluation is not None else evaluate_wave2_gates(measurements)
    gates = ev["gates"]
    verdict = str(ev["verdict"]).upper()

    lines: list[str] = []
    if meta:
        parts = []
        for key in ("device", "gpu", "config", "torch_version"):
            val = meta.get(key)
            if val is not None and val != "":
                parts.append(f"`{key}={val}`")
        if parts:
            lines.append("Provenance: " + " · ".join(parts))
            lines.append("")

    lines.append(f"**Wave 2 Verdict:** `{verdict}`")
    lines.append("")
    lines.append("| Gate | Threshold | Observed | Status |")
    lines.append("| --- | --- | --- | --- |")

    cfg_dict = ev.get("config") or dataclasses.asdict(Wave2GateConfig())
    thresholds: dict[str, str] = {
        "bf16_mfu_pct": (
            f">= {float(cfg_dict['min_bf16_mfu_pct']):.1f}% "
            f"(target {float(cfg_dict['min_bf16_mfu_pct']):g}–{float(cfg_dict['target_bf16_mfu_pct']):g}%)"
        ),
        "sm90_fp8_speedup": f">= {float(cfg_dict['min_sm90_fp8_speedup']):.2f}x vs BF16",
        "peak_hbm_8k_gb": f"< {float(cfg_dict['max_peak_hbm_gb']):.1f} GB / 80GB H100",
        "peak_hbm_64k_gb": f"< {float(cfg_dict['max_peak_hbm_gb']):.1f} GB / 80GB H100",
        "stability_nan_inf": f"{int(cfg_dict['max_nan_inf'])} NaN/Inf over {int(cfg_dict['stability_steps'])} steps",
        "regional_compile_cold_start_s": f"< {float(cfg_dict['max_regional_compile_s']):.1f}s to step 1",
    }

    for key, (label, default_thresh) in _GATE_LABELS.items():
        g = gates[key]
        thresh_str = thresholds.get(key, default_thresh)
        status_str = _STATUS_DISPLAY.get(g["status"], str(g["status"]))
        obs = g["observed"]
        if key == "stability_nan_inf":
            if not isinstance(obs, Mapping) or obs.get("nan_inf_count") is None:
                obs_str = "*Hardware-pending*"
            else:
                steps = obs.get("stability_steps")
                steps_str = str(steps) if steps is not None else "?"
                obs_str = f"{obs['nan_inf_count']} NaN/Inf ({steps_str} steps)"
        elif obs is None:
            obs_str = "*Hardware-pending*"
        elif isinstance(obs, (int, float)) and not isinstance(obs, bool) and math.isfinite(float(obs)):
            obs_str = f"{float(obs):.2f}{g['unit']}"
        else:
            obs_str = str(obs)
        lines.append(f"| {label} | {thresh_str} | {obs_str} | {status_str} |")

    return "\n".join(lines)

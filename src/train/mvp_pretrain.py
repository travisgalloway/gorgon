"""MVP 50B–70B multi-GPU pretraining orchestrator and stability monitor (#430).

Provides two portable, above-the-seam components:
  1. Launch plan validation and command generation (`MVPPretrainPlan`, `validate_plan`,
     `build_cloud_pod_command`, `build_torchrun_command`, `project_run_metrics`) for
     50B–70B token pretraining with FSDP2 + Expert Parallelism, hybrid Muon+AdamW, and
     bounded-cache direct R2 shard streaming (`s3://gorgon-training/data/shards/`).
  2. Live/post-hoc telemetry and acceptance monitoring (`MonitorThresholds`,
     `MonitorReport`, `evaluate_metrics_log`, `evaluate_metrics_file`) verifying
     sustained throughput (>250k tok/s), steady decreasing BPB, finite bounded gradient
     norms, and Loss-Free Balancing stability.

ABOVE THE SEAM — no `mlx`, `torch`, or `bitsandbytes` imports.
"""

from __future__ import annotations

import json
import math
import shlex
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

from ..data.r2_shard_stream import DEFAULT_R2_SHARDS_URI
from ..data.r2_sync import DEFAULT_R2_CKPT_URI
from ..model.blocks import load_config
from .parallel import ParallelConfig

MIN_MVP_TOKENS = 50_000_000_000
MAX_MVP_TOKENS = 70_000_000_000
DEFAULT_MIN_TOKENS_PER_SEC = 250_000.0

#: Multi-GPU RunPod hardware profiles mirrored from `scripts/cloud_pod.py::POD_TEMPLATES`.
MVP_HARDWARE_TEMPLATES: dict[str, dict[str, Any]] = {
    "4x-a40": {
        "gpu": "NVIDIA A40",
        "gpu_count": 4,
        "approx_hourly_cost": 1.60,
        "expected_tok_per_sec": 120_000.0,
    },
    "4x-a100-sxm4": {
        "gpu": "NVIDIA A100-SXM4-80GB",
        "gpu_count": 4,
        "approx_hourly_cost": 9.96,
        "expected_tok_per_sec": 280_000.0,
    },
    "8x-a100-sxm4": {
        "gpu": "NVIDIA A100-SXM4-80GB",
        "gpu_count": 8,
        "approx_hourly_cost": 19.92,
        "expected_tok_per_sec": 540_000.0,
    },
    "4x-h100-sxm": {
        "gpu": "NVIDIA H100 80GB HBM3",
        "gpu_count": 4,
        "approx_hourly_cost": 15.56,
        "expected_tok_per_sec": 520_000.0,
    },
    "8x-h100-sxm": {
        "gpu": "NVIDIA H100 80GB HBM3",
        "gpu_count": 8,
        "approx_hourly_cost": 31.12,
        "expected_tok_per_sec": 1_000_000.0,
    },
}


@dataclass(frozen=True)
class MVPPretrainPlan:
    """Declarative specification for a 50B–70B multi-GPU MVP pretraining run."""

    config_path: str = "config/code-large-v2.yaml"
    hardware_template: str = "4x-a100-sxm4"
    world_size: Optional[int] = None
    ep_size: int = 4
    total_tokens: int = 60_000_000_000
    batch_size: int = 4
    grad_accum: int = 8
    seq_len: Optional[int] = None
    base_lr: float = 3e-4
    data_uri: str = DEFAULT_R2_SHARDS_URI
    data_dir: str = "data/shards"
    out_dir: str = "runs/mvp-pretrain"
    pod_name: str = "gorgon-mvp-pretrain"
    r2_cache_max_shards: int = 2
    verify_manifest: bool = True
    network_volume_id: Optional[str] = None
    # #431 preemption/checkpoint-sync hooks (defaults: R2 sync every 1,000 steps)
    r2_ckpt_uri: Optional[str] = DEFAULT_R2_CKPT_URI
    max_budget_usd: Optional[float] = None
    hourly_rate_usd: Optional[float] = None
    max_runtime_hours: Optional[float] = None
    # Optional #432 WSD decay hooks
    lr_schedule: str = "wsd"
    decay_frac: float = 0.2
    decay_shape: str = "cosine"
    freeze_router_bias_at_decay: bool = True
    ckpt_every: int = 1000
    eval_every: int = 500
    log_every: int = 10
    seed: int = 42
    allow_non_mvp_budget: bool = False
    allow_non_bf16: bool = False


@dataclass(frozen=True)
class ValidatedPlan:
    """Validated topology, token budget, and hardware projections for an MVP run."""

    plan: MVPPretrainPlan
    parallel: ParallelConfig
    world_size: int
    dp_size: int
    ep_size: int
    seq_len: int
    global_tokens_per_step: int
    total_steps: int
    hourly_rate_usd: float
    expected_tok_per_sec: float
    optimizer: str
    precision: str
    n_experts: int
    config_seq_len: int = 0


def validate_plan(plan: MVPPretrainPlan) -> ValidatedPlan:
    """Validate an `MVPPretrainPlan` against #430 hardware, topology, and budget invariants."""
    if plan.hardware_template not in MVP_HARDWARE_TEMPLATES:
        valid = ", ".join(sorted(MVP_HARDWARE_TEMPLATES))
        raise ValueError(
            f"Unknown hardware_template {plan.hardware_template!r}; expected one of: {valid}"
        )
    tmpl = MVP_HARDWARE_TEMPLATES[plan.hardware_template]
    world_size = int(plan.world_size) if plan.world_size is not None else int(tmpl["gpu_count"])
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")

    if plan.total_tokens <= 0:
        raise ValueError(f"total_tokens must be > 0, got {plan.total_tokens}")
    if not plan.allow_non_mvp_budget and not (MIN_MVP_TOKENS <= plan.total_tokens <= MAX_MVP_TOKENS):
        raise ValueError(
            f"MVP total_tokens must be in [{MIN_MVP_TOKENS:,}, {MAX_MVP_TOKENS:,}] (50B-70B), "
            f"got {plan.total_tokens:,} (set allow_non_mvp_budget=True to override)"
        )

    if plan.batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {plan.batch_size}")
    if plan.grad_accum < 1:
        raise ValueError(f"grad_accum must be >= 1, got {plan.grad_accum}")
    if plan.base_lr <= 0.0 or not math.isfinite(plan.base_lr):
        raise ValueError(f"base_lr must be finite and > 0, got {plan.base_lr}")
    if plan.r2_cache_max_shards < 1:
        raise ValueError(f"r2_cache_max_shards must be >= 1, got {plan.r2_cache_max_shards}")
    if not plan.data_uri or not plan.data_uri.strip():
        raise ValueError("data_uri must be a non-empty fsspec/R2 URI")
    if plan.lr_schedule not in ("cosine", "wsd"):
        raise ValueError(f"lr_schedule must be 'cosine' or 'wsd', got {plan.lr_schedule!r}")
    if plan.decay_shape not in ("sqrt", "cosine"):
        raise ValueError(f"decay_shape must be 'sqrt' or 'cosine', got {plan.decay_shape!r}")
    if not (0.0 <= plan.decay_frac <= 1.0) or not math.isfinite(plan.decay_frac):
        raise ValueError(f"decay_frac must be in [0.0, 1.0], got {plan.decay_frac}")
    if plan.max_budget_usd is not None and (plan.max_budget_usd <= 0.0 or not math.isfinite(plan.max_budget_usd)):
        raise ValueError(f"max_budget_usd must be finite and > 0, got {plan.max_budget_usd}")
    if plan.hourly_rate_usd is not None and (plan.hourly_rate_usd <= 0.0 or not math.isfinite(plan.hourly_rate_usd)):
        raise ValueError(f"hourly_rate_usd must be finite and > 0, got {plan.hourly_rate_usd}")
    if plan.max_runtime_hours is not None and (
        plan.max_runtime_hours <= 0.0 or not math.isfinite(plan.max_runtime_hours)
    ):
        raise ValueError(f"max_runtime_hours must be finite and > 0, got {plan.max_runtime_hours}")
    if plan.ckpt_every < 1:
        raise ValueError(f"ckpt_every must be >= 1, got {plan.ckpt_every}")
    if plan.log_every < 1:
        raise ValueError(f"log_every must be >= 1, got {plan.log_every}")
    if plan.eval_every < 0:
        raise ValueError(f"eval_every must be >= 0, got {plan.eval_every}")

    cfg = load_config(plan.config_path)
    if cfg.optimizer != "muon":
        raise ValueError(
            f"MVP pretraining requires hybrid Muon+AdamW (optimizer='muon'), "
            f"but {plan.config_path} sets optimizer={cfg.optimizer!r}"
        )
    if not plan.allow_non_bf16 and cfg.precision != "bf16":
        raise ValueError(
            f"MVP pretraining requires bf16 mixed precision (precision='bf16'), "
            f"but {plan.config_path} sets precision={cfg.precision!r}"
        )

    n_experts = int(cfg.n_experts) if cfg.n_moe_layers else 0
    parallel = ParallelConfig(
        world_size=world_size,
        ep_size=plan.ep_size,
        n_experts=n_experts if cfg.n_moe_layers else None,
    )

    cfg_seq_len = int(cfg.seq_len)
    seq_len = int(plan.seq_len) if plan.seq_len is not None else cfg_seq_len
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")

    global_tokens_per_step = plan.batch_size * seq_len * plan.grad_accum * parallel.dp_size
    total_steps = max(1, plan.total_tokens // global_tokens_per_step)

    tmpl_gpus = int(tmpl["gpu_count"])
    per_gpu_rate = float(tmpl["approx_hourly_cost"]) / max(1, tmpl_gpus)
    hourly_rate = (
        float(plan.hourly_rate_usd)
        if plan.hourly_rate_usd is not None
        else round(per_gpu_rate * world_size, 4)
    )
    per_gpu_tps = float(tmpl["expected_tok_per_sec"]) / max(1, tmpl_gpus)
    expected_tps = per_gpu_tps * world_size

    return ValidatedPlan(
        plan=plan,
        parallel=parallel,
        world_size=world_size,
        dp_size=parallel.dp_size,
        ep_size=parallel.ep_size,
        seq_len=seq_len,
        global_tokens_per_step=global_tokens_per_step,
        total_steps=total_steps,
        hourly_rate_usd=hourly_rate,
        expected_tok_per_sec=expected_tps,
        optimizer=str(cfg.optimizer),
        precision=str(cfg.precision),
        n_experts=n_experts,
        config_seq_len=cfg_seq_len,
    )


def build_cloud_pod_command(validated: ValidatedPlan) -> list[str]:
    """Build the `scripts/cloud_pod.py launch` command for a validated MVP plan."""
    p = validated.plan
    cmd = [
        "python",
        "scripts/cloud_pod.py",
        "launch",
        "--template",
        p.hardware_template,
        "--gpu-count",
        str(validated.world_size),
        "--name",
        p.pod_name,
    ]
    if p.network_volume_id:
        cmd.extend(["--network-volume-id", p.network_volume_id])
    if p.max_budget_usd is not None:
        cmd.extend(["--max-budget", f"{p.max_budget_usd:.2f}"])
    if p.max_runtime_hours is not None:
        cmd.extend(["--max-runtime-hours", f"{p.max_runtime_hours:.2f}"])
    return cmd


def build_torchrun_command(validated: ValidatedPlan) -> list[str]:
    """Build the `torchrun ... scripts/train_dist.py` command for a validated MVP plan."""
    p = validated.plan
    cmd = [
        "torchrun",
        "--standalone",
        f"--nproc_per_node={validated.world_size}",
        "scripts/train_dist.py",
        "--config",
        p.config_path,
        "--data",
        p.data_dir,
        "--data-uri",
        p.data_uri,
        "--stream-r2-shards",
        "--r2-cache-max-shards",
        str(p.r2_cache_max_shards),
        "--ep-size",
        str(validated.ep_size),
        "--out",
        p.out_dir,
        "--total-tokens",
        str(p.total_tokens),
        "--batch-size",
        str(p.batch_size),
        "--grad-accum",
        str(p.grad_accum),
        "--base-lr",
        str(p.base_lr),
        "--lr-schedule",
        p.lr_schedule,
        "--decay-frac",
        str(p.decay_frac),
        "--decay-shape",
        p.decay_shape,
        "--ckpt-every",
        str(p.ckpt_every),
        "--eval-every",
        str(p.eval_every),
        "--log-every",
        str(p.log_every),
        "--seed",
        str(p.seed),
    ]
    if validated.config_seq_len and validated.seq_len != validated.config_seq_len:
        cmd.extend(["--curriculum", f"1.0:{validated.seq_len}:{p.batch_size}"])
    if p.verify_manifest:
        cmd.append("--verify-manifest")
    if p.freeze_router_bias_at_decay:
        cmd.append("--freeze-router-bias-at-decay")
    if p.r2_ckpt_uri and p.r2_ckpt_uri.strip():
        cmd.extend(["--r2-ckpt-uri", p.r2_ckpt_uri.strip()])
    if p.max_budget_usd is not None:
        cmd.extend(["--max-budget-usd", f"{p.max_budget_usd:.2f}"])
        cmd.extend(["--hourly-rate-usd", f"{validated.hourly_rate_usd:.2f}"])
    if p.max_runtime_hours is not None:
        cmd.extend(["--max-runtime-seconds", str(max(1, int(round(p.max_runtime_hours * 3600.0))))])
    return cmd


def format_command(cmd: Sequence[str]) -> str:
    """Render an argv list as a safely quoted shell command string."""
    return shlex.join(cmd)


def project_run_metrics(
    validated: ValidatedPlan,
    *,
    target_tok_per_sec: Optional[float] = None,
) -> dict[str, Any]:
    """Estimate wall-clock hours and compute spend for a validated MVP pretraining plan."""
    tps = float(target_tok_per_sec) if target_tok_per_sec is not None else validated.expected_tok_per_sec
    if not math.isfinite(tps) or tps <= 0.0:
        raise ValueError(f"target_tok_per_sec must be finite and > 0, got {tps}")
    if not math.isfinite(validated.hourly_rate_usd) or validated.hourly_rate_usd < 0.0:
        raise ValueError(f"hourly_rate_usd must be finite and >= 0, got {validated.hourly_rate_usd}")
    est_hours = validated.plan.total_tokens / tps / 3600.0
    est_cost = est_hours * validated.hourly_rate_usd
    return {
        "hardware_template": validated.plan.hardware_template,
        "world_size": validated.world_size,
        "dp_size": validated.dp_size,
        "ep_size": validated.ep_size,
        "n_experts": validated.n_experts,
        "optimizer": validated.optimizer,
        "precision": validated.precision,
        "seq_len": validated.seq_len,
        "global_tokens_per_step": validated.global_tokens_per_step,
        "total_steps": validated.total_steps,
        "total_tokens": validated.plan.total_tokens,
        "expected_tok_per_sec": round(tps, 1),
        "hourly_rate_usd": round(validated.hourly_rate_usd, 4),
        "estimated_hours": round(est_hours, 2),
        "estimated_cost_usd": round(est_cost, 2),
    }


@dataclass(frozen=True)
class MonitorThresholds:
    """Acceptance and stability ceilings for MVP pretraining telemetry (#430)."""

    min_tokens_per_sec: float = DEFAULT_MIN_TOKENS_PER_SEC
    warmup_steps: int = 0
    min_bpb_drop: float = 0.0
    max_terminal_rebound_ratio: float = 0.15
    max_grad_norm: float = 20.0
    max_moe_max_vio: float = 0.50
    max_moe_first_layer_max_vio: float = 0.50
    max_moe_util_var: float = 0.25
    min_records: int = 2


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str
    value: Optional[float] = None
    threshold: Optional[float] = None


@dataclass(frozen=True)
class MonitorReport:
    passed: bool
    n_records: int
    checks: list[CheckResult] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "n_records": self.n_records,
            "checks": [asdict(c) for c in self.checks],
            "failures": list(self.failures),
            "summary": dict(self.summary),
        }


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def evaluate_metrics_log(
    records: Sequence[dict[str, Any]],
    thresholds: Optional[MonitorThresholds] = None,
) -> MonitorReport:
    """Evaluate `metrics.jsonl` records against #430 throughput, BPB, grad norm, and LFB criteria."""
    thr = thresholds or MonitorThresholds()
    step_rows = [r for r in records if isinstance(r, dict) and r.get("event") is None and "step" in r]
    checks: list[CheckResult] = []
    failures: list[str] = []
    summary: dict[str, Any] = {"step_records": len(step_rows)}

    if len(step_rows) < thr.min_records:
        msg = f"insufficient step records: got {len(step_rows)}, need >= {thr.min_records}"
        checks.append(CheckResult("record_count", False, msg, float(len(step_rows)), float(thr.min_records)))
        failures.append(msg)
        return MonitorReport(passed=False, n_records=len(step_rows), checks=checks, failures=failures, summary=summary)

    # 1. Sustained throughput check (>250k tok/s default)
    warmup = max(0, int(thr.warmup_steps))
    tps_rows = step_rows[warmup:] if warmup < len(step_rows) else step_rows
    raw_tps = [r["tokens_per_sec"] for r in tps_rows if "tokens_per_sec" in r]
    if not raw_tps:
        msg = "throughput check failed: no tokens_per_sec entries found"
        checks.append(CheckResult("throughput", False, msg, None, thr.min_tokens_per_sec))
        failures.append(msg)
    elif not all(_is_finite_number(v) for v in raw_tps):
        msg = "throughput check failed: non-finite tokens_per_sec value detected"
        checks.append(CheckResult("throughput", False, msg, None, thr.min_tokens_per_sec))
        failures.append(msg)
    else:
        mean_tps = sum(float(v) for v in raw_tps) / len(raw_tps)
        summary["mean_tokens_per_sec"] = round(mean_tps, 2)
        ok = mean_tps >= thr.min_tokens_per_sec
        detail = (
            f"sustained mean tokens_per_sec={mean_tps:,.1f} "
            f"({'>=' if ok else '<'} floor {thr.min_tokens_per_sec:,.1f})"
        )
        checks.append(CheckResult("throughput", ok, detail, mean_tps, thr.min_tokens_per_sec))
        if not ok:
            failures.append(f"throughput: {detail}")

    # 2. Steady decreasing BPB curve (prefer val_bpb, then train_bpb, then loss)
    bpb_key: Optional[str] = None
    bpb_raw: list[Any] = []
    non_finite_metric: Optional[str] = None
    for candidate in ("val_bpb", "train_bpb", "loss"):
        vals = [r[candidate] for r in step_rows if candidate in r]
        if vals and not all(_is_finite_number(v) for v in vals):
            non_finite_metric = candidate
            break
        if bpb_key is None and len(vals) >= 2:
            bpb_key = candidate
            bpb_raw = vals

    if non_finite_metric is not None:
        msg = f"bpb_trend check failed: non-finite {non_finite_metric} value detected"
        checks.append(CheckResult("bpb_trend", False, msg, None, thr.min_bpb_drop))
        failures.append(msg)
    elif bpb_key is None:
        msg = "bpb_trend check failed: fewer than 2 val_bpb/train_bpb/loss points"
        checks.append(CheckResult("bpb_trend", False, msg, None, thr.min_bpb_drop))
        failures.append(msg)
    else:
        series = [float(v) for v in bpb_raw]
        win = max(1, len(series) // 3)
        early_mean = sum(series[:win]) / win
        late_mean = sum(series[-win:]) / win
        drop = early_mean - late_mean
        min_seen = min(series)
        terminal_rebound = (series[-1] - min_seen) / max(abs(min_seen), 1e-9)
        summary["bpb_metric"] = bpb_key
        summary["bpb_early_mean"] = round(early_mean, 6)
        summary["bpb_late_mean"] = round(late_mean, 6)
        summary["bpb_drop"] = round(drop, 6)

        decreasing = (drop > thr.min_bpb_drop) and (series[-1] < series[0])
        no_rebound = terminal_rebound <= thr.max_terminal_rebound_ratio
        ok = decreasing and no_rebound
        detail = (
            f"{bpb_key} early_mean={early_mean:.4f} -> late_mean={late_mean:.4f} "
            f"(drop={drop:.4f}, terminal_rebound={terminal_rebound:.3f})"
        )
        checks.append(CheckResult("bpb_trend", ok, detail, drop, thr.min_bpb_drop))
        if not ok:
            failures.append(f"bpb_trend: {detail}")

    # 3. Gradient norm health
    raw_gn = [r["grad_norm"] for r in step_rows if "grad_norm" in r]
    if raw_gn:
        if not all(_is_finite_number(v) for v in raw_gn):
            msg = "grad_norm check failed: non-finite grad_norm detected"
            checks.append(CheckResult("grad_norm", False, msg, None, thr.max_grad_norm))
            failures.append(msg)
        else:
            max_gn = max(float(v) for v in raw_gn)
            summary["max_grad_norm"] = round(max_gn, 4)
            ok = max_gn <= thr.max_grad_norm
            detail = f"max grad_norm={max_gn:.4f} ({'<=' if ok else '>'} ceiling {thr.max_grad_norm:.4f})"
            checks.append(CheckResult("grad_norm", ok, detail, max_gn, thr.max_grad_norm))
            if not ok:
                failures.append(f"grad_norm: {detail}")

    # 4. Loss-Free Balancing (LFB) stability
    lfb_specs = (
        ("moe_max_vio", thr.max_moe_max_vio),
        ("moe_first_layer_max_vio", thr.max_moe_first_layer_max_vio),
        ("moe_util_var", thr.max_moe_util_var),
    )
    for key, ceiling in lfb_specs:
        raw_vals = [r[key] for r in step_rows if key in r]
        if not raw_vals:
            continue
        if not all(_is_finite_number(v) for v in raw_vals):
            msg = f"lfb_stability ({key}) failed: non-finite value detected"
            checks.append(CheckResult(f"lfb:{key}", False, msg, None, ceiling))
            failures.append(msg)
            continue
        vals = [float(v) for v in raw_vals]
        tail_win = max(1, len(vals) // 3)
        tail_max = max(vals[-tail_win:])
        summary[f"tail_max_{key}"] = round(tail_max, 5)
        ok = tail_max <= ceiling
        detail = f"tail max {key}={tail_max:.4f} ({'<=' if ok else '>'} ceiling {ceiling:.4f})"
        checks.append(CheckResult(f"lfb:{key}", ok, detail, tail_max, ceiling))
        if not ok:
            failures.append(f"lfb:{key}: {detail}")

    return MonitorReport(
        passed=(len(failures) == 0),
        n_records=len(step_rows),
        checks=checks,
        failures=failures,
        summary=summary,
    )


def evaluate_metrics_file(
    path: Path | str,
    thresholds: Optional[MonitorThresholds] = None,
) -> MonitorReport:
    """Load a `metrics.jsonl` file and evaluate it with `evaluate_metrics_log`."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Metrics file not found: {p}")
    records: list[dict[str, Any]] = []
    for line_no, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        text = raw.strip()
        if not text:
            continue
        try:
            records.append(json.loads(text))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {p}:{line_no}: {exc}") from exc
    return evaluate_metrics_log(records, thresholds=thresholds)

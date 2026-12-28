"""MVP 50B–70B multi-GPU pretraining orchestrator, stability monitor, and completion gate (#430, #432).

Provides three portable, above-the-seam components:
  1. Launch & WSD decay-phase command generation (`MVPPretrainPlan`, `validate_plan`,
     `validate_decay_plan`, `build_cloud_pod_command`, `build_torchrun_command`,
     `build_decay_torchrun_command`, `build_consolidate_command`, `project_run_metrics`)
     for 50B–70B token pretraining with FSDP2 + Expert Parallelism, hybrid Muon+AdamW,
     and bounded-cache direct R2 shard streaming (`s3://gorgon-training/data/shards/`).
  2. Live/post-hoc telemetry and acceptance monitoring (`MonitorThresholds`,
     `MonitorReport`, `evaluate_metrics_log`, `evaluate_metrics_file`) verifying
     sustained throughput (>250k tok/s), steady decreasing BPB, finite bounded gradient
     norms, and Loss-Free Balancing stability.
  3. Run completion & WSD cosine decay verification (`CompletionThresholds`,
     `CompletionReport`, `evaluate_completion_log`, `evaluate_completion_file`) gating
     canonical weight consolidation on full 50B–70B token completion, trailing 20%
     cosine WSD LR decay to floor, and target validation perplexity / BPB.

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
from ..ops.cloud import VALID_PROVIDERS, get_provider_capabilities, normalize_provider_name
from .curriculum import parse_curriculum_spec, parse_wsd_curriculum
from .parallel import ParallelConfig

MIN_MVP_TOKENS = 50_000_000_000
MAX_MVP_TOKENS = 70_000_000_000
RELEASE_010_TOKENS = 30_000_000_000
RELEASE_010_STABLE_SNAPSHOT_TOKENS = 27_000_000_000
RELEASE_010_SNAPSHOT_TAG = "0.1.0-stable-27B"
DEFAULT_MIN_TOKENS_PER_SEC = 250_000.0
DEFAULT_R2_CACHE_DIR = "/tmp/gorgon-cache"
DEFAULT_CKPT_EVERY_MINUTES = 15.0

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
    r2_cache_dir: str = DEFAULT_R2_CACHE_DIR
    verify_manifest: bool = True
    network_volume_id: Optional[str] = None
    cloud_type: Optional[str] = None
    provider: str = "runpod"
    # #431/#576 preemption/checkpoint-sync hooks (15-20 min wall-clock + step cadence)
    r2_ckpt_uri: Optional[str] = DEFAULT_R2_CKPT_URI
    ckpt_every_minutes: Optional[float] = DEFAULT_CKPT_EVERY_MINUTES
    max_budget_usd: Optional[float] = None
    hourly_rate_usd: Optional[float] = None
    max_runtime_hours: Optional[float] = None
    # Optional #432/#576 WSD decay & curriculum hooks
    lr_schedule: str = "wsd"
    decay_frac: float = 0.2
    decay_shape: str = "cosine"
    freeze_router_bias_at_decay: bool = True
    curriculum: Optional[str] = None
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
    curriculum_spec: Optional[str] = None
    pre_decay_snapshot_tag: Optional[str] = None
    pre_decay_snapshot_tokens: Optional[int] = None


def validate_plan(plan: MVPPretrainPlan) -> ValidatedPlan:
    """Validate an `MVPPretrainPlan` against #430/#576 hardware, topology, and budget invariants."""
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
    if plan.cloud_type is not None and plan.cloud_type not in ("ALL", "COMMUNITY", "SECURE"):
        raise ValueError(
            f"cloud_type must be one of ('ALL', 'COMMUNITY', 'SECURE'), got {plan.cloud_type!r}"
        )
    provider = normalize_provider_name(plan.provider)
    provider_caps = get_provider_capabilities(provider)
    if provider == "colab" or (world_size > 1 and not provider_caps.supports_multi_gpu):
        raise ValueError(
            f"Provider {provider!r} does not support multi-GPU 30B/MVP pretraining "
            f"(world_size={world_size}, supports_multi_gpu={provider_caps.supports_multi_gpu}, "
            f"max_session_hours={provider_caps.max_session_hours}). "
            f"Choose one of: {', '.join(p for p in VALID_PROVIDERS if p != 'colab')}."
        )
    if plan.decay_shape not in ("sqrt", "cosine", "linear"):
        raise ValueError(f"decay_shape must be 'sqrt', 'cosine', or 'linear', got {plan.decay_shape!r}")
    if not (0.0 <= plan.decay_frac <= 1.0) or not math.isfinite(plan.decay_frac):
        raise ValueError(f"decay_frac must be in [0.0, 1.0], got {plan.decay_frac}")
    if plan.ckpt_every_minutes is not None and (
        not math.isfinite(plan.ckpt_every_minutes) or plan.ckpt_every_minutes <= 0.0
    ):
        raise ValueError(
            f"ckpt_every_minutes must be finite and > 0, got {plan.ckpt_every_minutes}"
        )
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
    wsd_cfg = parse_wsd_curriculum(cfg.wsd_curriculum) if cfg.wsd_curriculum is not None else None
    is_canonical_010 = (
        plan.total_tokens == RELEASE_010_TOKENS
        and (
            (wsd_cfg is not None and wsd_cfg.total_tokens == RELEASE_010_TOKENS)
            or Path(plan.config_path).name == "gorgon-0.1.0.yaml"
        )
    )
    if (
        not plan.allow_non_mvp_budget
        and not is_canonical_010
        and not (MIN_MVP_TOKENS <= plan.total_tokens <= MAX_MVP_TOKENS)
    ):
        raise ValueError(
            f"MVP total_tokens must be in [{MIN_MVP_TOKENS:,}, {MAX_MVP_TOKENS:,}] (50B-70B) "
            f"or the canonical 0.1.0 30B budget ({RELEASE_010_TOKENS:,} with gorgon-0.1.0.yaml), "
            f"got {plan.total_tokens:,} (set allow_non_mvp_budget=True to override)"
        )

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

    curriculum_spec: Optional[str] = None
    if plan.curriculum is not None and plan.curriculum.strip():
        parse_curriculum_spec(plan.curriculum.strip())
        curriculum_spec = plan.curriculum.strip()
    elif (
        plan.seq_len is None
        and wsd_cfg is not None
        and (wsd_cfg.total_tokens is not None or wsd_cfg.pre_decay_snapshot_tag is not None)
    ):
        curriculum_spec = wsd_cfg.to_curriculum_spec()

    pre_decay_snapshot_tag = wsd_cfg.pre_decay_snapshot_tag if wsd_cfg is not None else None
    pre_decay_snapshot_tokens = (
        wsd_cfg.pre_decay_snapshot_tokens(plan.total_tokens)
        if wsd_cfg is not None and pre_decay_snapshot_tag is not None
        else None
    )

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
        curriculum_spec=curriculum_spec,
        pre_decay_snapshot_tag=pre_decay_snapshot_tag,
        pre_decay_snapshot_tokens=pre_decay_snapshot_tokens,
    )


def build_cloud_pod_command(validated: ValidatedPlan) -> list[str]:
    """Build the `scripts/cloud_pod.py launch` command for a validated MVP plan."""
    p = validated.plan
    provider = normalize_provider_name(p.provider)
    cmd = [
        "python",
        "scripts/cloud_pod.py",
        "launch",
    ]
    if provider != "runpod":
        cmd.extend(["--provider", provider])
    cmd.extend([
        "--template",
        p.hardware_template,
        "--gpu-count",
        str(validated.world_size),
        "--name",
        p.pod_name,
    ])
    if p.cloud_type:
        cmd.extend(["--cloud-type", p.cloud_type])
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
    if validated.curriculum_spec:
        cmd.extend(["--curriculum", validated.curriculum_spec])
    elif validated.config_seq_len and validated.seq_len != validated.config_seq_len:
        cmd.extend(["--curriculum", f"1.0:{validated.seq_len}:{p.batch_size}"])
    if p.r2_cache_dir and p.r2_cache_dir.strip():
        cmd.extend(["--r2-cache-dir", p.r2_cache_dir.strip()])
    if p.ckpt_every_minutes is not None:
        cmd.extend(["--ckpt-every-minutes", f"{p.ckpt_every_minutes:g}"])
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


def validate_decay_plan(
    validated: ValidatedPlan,
    *,
    require_freeze_router_bias: bool = True,
) -> None:
    """Enforce #432 final 20% cosine WSD decay invariants on a `ValidatedPlan`."""
    p = validated.plan
    if p.lr_schedule != "wsd":
        raise ValueError(
            f"WSD cosine decay phase requires lr_schedule='wsd', got {p.lr_schedule!r}"
        )
    if p.decay_shape != "cosine":
        raise ValueError(
            f"WSD cosine decay phase requires decay_shape='cosine', got {p.decay_shape!r}"
        )
    if not math.isfinite(p.decay_frac) or not (0.0 < p.decay_frac <= 0.5):
        raise ValueError(
            f"WSD cosine decay phase requires decay_frac in (0.0, 0.5], got {p.decay_frac}"
        )
    if require_freeze_router_bias and not p.freeze_router_bias_at_decay:
        raise ValueError(
            "WSD cosine decay phase requires freeze_router_bias_at_decay=True "
            "(pass require_freeze_router_bias=False to override)"
        )


def build_decay_torchrun_command(
    validated: ValidatedPlan,
    *,
    resume_dir: Optional[str] = None,
    init_weights: Optional[str] = None,
    require_freeze_router_bias: bool = True,
) -> list[str]:
    """Build the resume-to-decay `torchrun ... scripts/train_dist.py` command (#432).

    Validates WSD cosine decay invariants and wires either `--resume <resume_dir>`
    (continuing from a DCP/CheckpointStore directory) or `--init <init_weights>`
    (branching from a portable stable-phase checkpoint). Specifying both raises `ValueError`.
    """
    validate_decay_plan(validated, require_freeze_router_bias=require_freeze_router_bias)
    has_resume = bool(resume_dir and str(resume_dir).strip())
    has_init = bool(init_weights and str(init_weights).strip())
    if has_resume and has_init:
        raise ValueError("Cannot specify both resume_dir and init_weights for decay-phase launch")

    cmd = build_torchrun_command(validated)
    if has_resume:
        cmd.extend(["--resume", str(resume_dir).strip()])
    elif has_init:
        cmd.extend(["--init", str(init_weights).strip()])
    return cmd


def build_consolidate_command(
    validated: ValidatedPlan,
    *,
    baseline_out: str,
    source_dir: Optional[str] = None,
    metrics_path: Optional[str] = None,
    publish_uri: Optional[str] = None,
    verify_backends: str = "auto",
    require_completion: bool = True,
    max_val_perplexity: Optional[float] = None,
    max_val_bpb: Optional[float] = None,
) -> list[str]:
    """Build the post-decay `scripts/consolidate_checkpoint.py` command (#432)."""
    validate_decay_plan(validated)
    if not baseline_out or not str(baseline_out).strip():
        raise ValueError("baseline_out must be a non-empty output directory path")
    if max_val_perplexity is not None and (
        not _is_finite_number(max_val_perplexity) or float(max_val_perplexity) <= 0.0
    ):
        raise ValueError(f"max_val_perplexity must be finite and > 0, got {max_val_perplexity}")
    if max_val_bpb is not None and (
        not _is_finite_number(max_val_bpb) or float(max_val_bpb) <= 0.0
    ):
        raise ValueError(f"max_val_bpb must be finite and > 0, got {max_val_bpb}")

    out_prefix = validated.plan.out_dir.rstrip("/")
    src = str(source_dir).strip() if (source_dir and str(source_dir).strip()) else f"{out_prefix}/resume"
    mpath = str(metrics_path).strip() if (metrics_path and str(metrics_path).strip()) else f"{out_prefix}/metrics.jsonl"

    cmd = [
        "python",
        "scripts/consolidate_checkpoint.py",
        "--source",
        src,
        "--out",
        str(baseline_out).strip(),
        "--verify-backends",
        verify_backends,
        "--metrics",
        mpath,
        "--min-tokens",
        str(validated.plan.total_tokens),
    ]
    if validated.plan.allow_non_mvp_budget and validated.plan.total_tokens > MAX_MVP_TOKENS:
        cmd.extend(["--max-tokens", str(validated.plan.total_tokens)])
    if not math.isclose(validated.plan.decay_frac, 0.2, rel_tol=0.0, abs_tol=1e-12):
        cmd.extend(["--decay-frac", str(validated.plan.decay_frac)])
    if require_completion:
        cmd.append("--require-completion")
    if max_val_perplexity is not None:
        cmd.extend(["--max-val-ppl", str(max_val_perplexity)])
    if max_val_bpb is not None:
        cmd.extend(["--max-val-bpb", str(max_val_bpb)])
    if publish_uri and str(publish_uri).strip():
        cmd.extend(["--publish-uri", str(publish_uri).strip()])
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

    # 3. Gradient norm & 4. Loss-Free Balancing (LFB) stability
    _check_stability_health(step_rows, thr, checks, failures, summary)

    return MonitorReport(
        passed=(len(failures) == 0),
        n_records=len(step_rows),
        checks=checks,
        failures=failures,
        summary=summary,
    )


def _check_stability_health(
    step_rows: Sequence[dict[str, Any]],
    thr: MonitorThresholds,
    checks: list[CheckResult],
    failures: list[str],
    summary: dict[str, Any],
) -> None:
    """Append gradient norm and LFB stability checks to `checks`/`failures`/`summary`."""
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


def _load_jsonl_records(path: Path | str) -> list[dict[str, Any]]:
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
    return records


def evaluate_metrics_file(
    path: Path | str,
    thresholds: Optional[MonitorThresholds] = None,
) -> MonitorReport:
    """Load a `metrics.jsonl` file and evaluate it with `evaluate_metrics_log`."""
    return evaluate_metrics_log(_load_jsonl_records(path), thresholds=thresholds)


@dataclass(frozen=True)
class CompletionThresholds:
    """Acceptance thresholds for 50B–70B WSD cosine decay completion verification (#432)."""

    min_tokens: int = MIN_MVP_TOKENS
    max_tokens: Optional[int] = MAX_MVP_TOKENS
    expected_total_steps: Optional[int] = None
    decay_frac: float = 0.2
    min_lr_ratio: float = 0.1
    lr_floor_rel_tol: float = 0.10
    lr_monotonic_tol: float = 1e-12
    max_val_perplexity: Optional[float] = None
    max_val_bpb: Optional[float] = None
    require_val_improvement: bool = True
    require_stability_checks: bool = True
    monitor_thresholds: Optional[MonitorThresholds] = None


@dataclass(frozen=True)
class CompletionReport:
    """Result of evaluating a completed `metrics.jsonl` trace against #432 criteria."""

    passed: bool
    n_records: int
    tokens_completed: Optional[int] = None
    final_step: Optional[int] = None
    final_lr: Optional[float] = None
    peak_lr: Optional[float] = None
    wsd_decay_verified: bool = False
    final_val_perplexity: Optional[float] = None
    final_val_bpb: Optional[float] = None
    checks: list[CheckResult] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "n_records": self.n_records,
            "tokens_completed": self.tokens_completed,
            "final_step": self.final_step,
            "final_lr": self.final_lr,
            "peak_lr": self.peak_lr,
            "wsd_decay_verified": self.wsd_decay_verified,
            "final_val_perplexity": self.final_val_perplexity,
            "final_val_bpb": self.final_val_bpb,
            "checks": [asdict(c) for c in self.checks],
            "failures": list(self.failures),
            "summary": dict(self.summary),
        }


def _validate_completion_thresholds(thr: CompletionThresholds) -> None:
    if isinstance(thr.min_tokens, bool) or not isinstance(thr.min_tokens, int) or thr.min_tokens < 0:
        raise ValueError(f"min_tokens must be an int >= 0, got {thr.min_tokens!r}")
    if thr.max_tokens is not None:
        if isinstance(thr.max_tokens, bool) or not isinstance(thr.max_tokens, int) or thr.max_tokens < thr.min_tokens:
            raise ValueError(
                f"max_tokens must be None or an int >= min_tokens ({thr.min_tokens}), got {thr.max_tokens!r}"
            )
    if thr.expected_total_steps is not None:
        if (
            isinstance(thr.expected_total_steps, bool)
            or not isinstance(thr.expected_total_steps, int)
            or thr.expected_total_steps < 1
        ):
            raise ValueError(
                f"expected_total_steps must be None or an int >= 1, got {thr.expected_total_steps!r}"
            )
    if not _is_finite_number(thr.decay_frac) or not (0.0 < float(thr.decay_frac) <= 1.0):
        raise ValueError(f"decay_frac must be finite and in (0.0, 1.0], got {thr.decay_frac!r}")
    if not _is_finite_number(thr.min_lr_ratio) or not (0.0 <= float(thr.min_lr_ratio) < 1.0):
        raise ValueError(f"min_lr_ratio must be finite and in [0.0, 1.0), got {thr.min_lr_ratio!r}")
    if not _is_finite_number(thr.lr_floor_rel_tol) or float(thr.lr_floor_rel_tol) < 0.0:
        raise ValueError(f"lr_floor_rel_tol must be finite and >= 0, got {thr.lr_floor_rel_tol!r}")
    if not _is_finite_number(thr.lr_monotonic_tol) or float(thr.lr_monotonic_tol) < 0.0:
        raise ValueError(f"lr_monotonic_tol must be finite and >= 0, got {thr.lr_monotonic_tol!r}")
    if thr.max_val_perplexity is not None and (
        not _is_finite_number(thr.max_val_perplexity) or float(thr.max_val_perplexity) <= 0.0
    ):
        raise ValueError(
            f"max_val_perplexity must be None or finite and > 0, got {thr.max_val_perplexity!r}"
        )
    if thr.max_val_bpb is not None and (
        not _is_finite_number(thr.max_val_bpb) or float(thr.max_val_bpb) <= 0.0
    ):
        raise ValueError(f"max_val_bpb must be None or finite and > 0, got {thr.max_val_bpb!r}")


def evaluate_completion_log(
    records: Sequence[dict[str, Any]],
    thresholds: Optional[CompletionThresholds] = None,
) -> CompletionReport:
    """Evaluate a completed `metrics.jsonl` trace against #432 token budget, WSD decay, and eval criteria."""
    thr = thresholds or CompletionThresholds()
    _validate_completion_thresholds(thr)
    step_rows = [r for r in records if isinstance(r, dict) and r.get("event") is None and "step" in r]
    checks: list[CheckResult] = []
    failures: list[str] = []
    summary: dict[str, Any] = {"step_records": len(step_rows)}

    if len(step_rows) < 2:
        msg = f"insufficient step records for completion verification: got {len(step_rows)}, need >= 2"
        checks.append(CheckResult("record_count", False, msg, float(len(step_rows)), 2.0))
        failures.append(msg)
        return CompletionReport(
            passed=False,
            n_records=len(step_rows),
            checks=checks,
            failures=failures,
            summary=summary,
        )

    if not all(_is_finite_number(r["step"]) for r in step_rows):
        msg = "step index check failed: non-finite step value detected"
        checks.append(CheckResult("step_index", False, msg, None, None))
        failures.append(msg)
        return CompletionReport(
            passed=False,
            n_records=len(step_rows),
            checks=checks,
            failures=failures,
            summary=summary,
        )

    ordered_rows = sorted(step_rows, key=lambda r: float(r["step"]))
    final_step = int(ordered_rows[-1]["step"])
    summary["final_step"] = final_step

    # 1. Token budget completion check (50B-70B default)
    raw_tokens: list[Any] = []
    for r in ordered_rows:
        if "tokens" in r:
            raw_tokens.append(r["tokens"])
        elif "tokens_seen" in r:
            raw_tokens.append(r["tokens_seen"])

    tokens_completed: Optional[int] = None
    if not raw_tokens:
        msg = "token_budget check failed: no tokens/tokens_seen entries found"
        checks.append(CheckResult("token_budget", False, msg, None, float(thr.min_tokens)))
        failures.append(msg)
    elif not all(_is_finite_number(v) and float(v) >= 0.0 for v in raw_tokens):
        msg = "token_budget check failed: non-finite or negative token count detected"
        checks.append(CheckResult("token_budget", False, msg, None, float(thr.min_tokens)))
        failures.append(msg)
    else:
        tokens_completed = int(max(float(v) for v in raw_tokens))
        summary["tokens_completed"] = tokens_completed
        meets_min = tokens_completed >= thr.min_tokens
        meets_max = (thr.max_tokens is None) or (tokens_completed <= thr.max_tokens)
        meets_steps = (thr.expected_total_steps is None) or (final_step >= thr.expected_total_steps)
        ok = meets_min and meets_max and meets_steps
        bounds = f">={thr.min_tokens:,}" + (f", <={thr.max_tokens:,}" if thr.max_tokens is not None else "")
        step_note = (
            f"; final_step={final_step} (need >={thr.expected_total_steps})"
            if thr.expected_total_steps is not None
            else ""
        )
        detail = f"tokens_completed={tokens_completed:,} (required {bounds}{step_note})"
        checks.append(CheckResult("token_budget", ok, detail, float(tokens_completed), float(thr.min_tokens)))
        if not ok:
            failures.append(f"token_budget: {detail}")

    # 2. Trailing WSD cosine learning-rate decay check
    raw_lr_pairs = [(r["step"], r["lr"]) for r in ordered_rows if "lr" in r]
    peak_lr: Optional[float] = None
    final_lr: Optional[float] = None
    wsd_decay_verified = False
    if not raw_lr_pairs:
        msg = "wsd_decay check failed: no lr entries found"
        checks.append(CheckResult("wsd_decay", False, msg, None, thr.min_lr_ratio))
        failures.append(msg)
    elif (
        not all(_is_finite_number(lr) and float(lr) >= 0.0 for _, lr in raw_lr_pairs)
        if thr.min_lr_ratio == 0.0
        else not all(_is_finite_number(lr) and float(lr) > 0.0 for _, lr in raw_lr_pairs)
    ):
        msg = (
            "wsd_decay check failed: non-finite or negative lr detected"
            if thr.min_lr_ratio == 0.0
            else "wsd_decay check failed: non-finite or non-positive lr detected"
        )
        checks.append(CheckResult("wsd_decay", False, msg, None, thr.min_lr_ratio))
        failures.append(msg)
    else:
        lr_points = [(int(s), float(lr)) for s, lr in raw_lr_pairs]
        peak_lr = max(lr for _, lr in lr_points)
        final_lr = lr_points[-1][1]
        if peak_lr <= 0.0:
            msg = f"wsd_decay check failed: peak_lr={peak_lr:.6g} must be > 0"
            checks.append(CheckResult("wsd_decay", False, msg, final_lr, 0.0))
            failures.append(msg)
        else:
            total_steps = max(thr.expected_total_steps or 0, max(s for s, _ in lr_points))
            decay_start = round(total_steps * (1.0 - thr.decay_frac))
            decay_points = [(s, lr) for s, lr in lr_points if s >= decay_start]
            expected_floor = peak_lr * thr.min_lr_ratio
            floor_tol = thr.lr_floor_rel_tol * peak_lr

            summary["peak_lr"] = peak_lr
            summary["final_lr"] = final_lr
            summary["expected_lr_floor"] = expected_floor
            summary["decay_window_points"] = len(decay_points)

            decay_reasons: list[str] = []
            if not decay_points:
                decay_reasons.append(f"no lr points logged in trailing decay window (step >= {decay_start})")
            else:
                for idx in range(len(decay_points) - 1):
                    s_prev, lr_prev = decay_points[idx]
                    s_next, lr_next = decay_points[idx + 1]
                    if lr_next > lr_prev + thr.lr_monotonic_tol:
                        decay_reasons.append(
                            f"non-monotonic lr increase in decay window: step {s_prev} ({lr_prev:.6g}) -> "
                            f"step {s_next} ({lr_next:.6g})"
                        )
                        break
            if final_lr >= peak_lr:
                decay_reasons.append(f"final_lr={final_lr:.6g} did not decay below peak_lr={peak_lr:.6g}")
            elif abs(final_lr - expected_floor) > floor_tol:
                decay_reasons.append(
                    f"final_lr={final_lr:.6g} outside floor target {expected_floor:.6g} "
                    f"(+/- {floor_tol:.6g})"
                )

            wsd_decay_verified = len(decay_reasons) == 0
            detail = (
                f"peak_lr={peak_lr:.6g} -> final_lr={final_lr:.6g} "
                f"(target floor={expected_floor:.6g}, decay_points={len(decay_points)})"
                if wsd_decay_verified
                else "; ".join(decay_reasons)
            )
            checks.append(CheckResult("wsd_decay", wsd_decay_verified, detail, final_lr, expected_floor))
            if not wsd_decay_verified:
                failures.append(f"wsd_decay: {detail}")

    # 3. Validation perplexity / BPB ceilings and decay-phase improvement
    total_steps_for_decay = max(thr.expected_total_steps or 0, final_step)
    val_decay_start = round(total_steps_for_decay * (1.0 - thr.decay_frac))

    val_ppl_points: list[tuple[int, float]] = []
    val_ppl_non_finite = False
    for r in ordered_rows:
        step_i = int(r["step"])
        if "val_perplexity" in r:
            v = r["val_perplexity"]
            if not _is_finite_number(v) or float(v) <= 0.0:
                val_ppl_non_finite = True
                break
            val_ppl_points.append((step_i, float(v)))
        elif "val_loss" in r:
            v = r["val_loss"]
            if not _is_finite_number(v):
                val_ppl_non_finite = True
                break
            try:
                ppl = math.exp(float(v))
            except OverflowError:
                val_ppl_non_finite = True
                break
            if not math.isfinite(ppl):
                val_ppl_non_finite = True
                break
            val_ppl_points.append((step_i, ppl))

    val_bpb_points: list[tuple[int, float]] = []
    val_bpb_non_finite = False
    for r in ordered_rows:
        step_i = int(r["step"])
        if "val_bpb" in r:
            v = r["val_bpb"]
            if not _is_finite_number(v):
                val_bpb_non_finite = True
                break
            val_bpb_points.append((step_i, float(v)))

    val_ppl_series = [v for _, v in val_ppl_points]
    val_bpb_series = [v for _, v in val_bpb_points]

    final_val_perplexity: Optional[float] = val_ppl_series[-1] if (val_ppl_series and not val_ppl_non_finite) else None
    final_val_bpb: Optional[float] = val_bpb_series[-1] if (val_bpb_series and not val_bpb_non_finite) else None
    if final_val_perplexity is not None:
        summary["final_val_perplexity"] = round(final_val_perplexity, 6)
    if final_val_bpb is not None:
        summary["final_val_bpb"] = round(final_val_bpb, 6)

    if val_ppl_non_finite:
        msg = "val_perplexity check failed: non-finite or non-positive val_perplexity/val_loss detected"
        checks.append(CheckResult("val_perplexity", False, msg, None, thr.max_val_perplexity))
        failures.append(msg)
    elif thr.max_val_perplexity is not None:
        if final_val_perplexity is None:
            msg = "val_perplexity check failed: no val_perplexity or val_loss entries found"
            checks.append(CheckResult("val_perplexity", False, msg, None, thr.max_val_perplexity))
            failures.append(msg)
        else:
            ok = final_val_perplexity <= thr.max_val_perplexity
            detail = (
                f"final_val_perplexity={final_val_perplexity:.4f} "
                f"({'<=' if ok else '>'} ceiling {thr.max_val_perplexity:.4f})"
            )
            checks.append(CheckResult("val_perplexity", ok, detail, final_val_perplexity, thr.max_val_perplexity))
            if not ok:
                failures.append(f"val_perplexity: {detail}")

    if val_bpb_non_finite:
        msg = "val_bpb check failed: non-finite val_bpb detected"
        checks.append(CheckResult("val_bpb", False, msg, None, thr.max_val_bpb))
        failures.append(msg)
    elif thr.max_val_bpb is not None:
        if final_val_bpb is None:
            msg = "val_bpb check failed: no val_bpb entries found"
            checks.append(CheckResult("val_bpb", False, msg, None, thr.max_val_bpb))
            failures.append(msg)
        else:
            ok = final_val_bpb <= thr.max_val_bpb
            detail = f"final_val_bpb={final_val_bpb:.4f} ({'<=' if ok else '>'} ceiling {thr.max_val_bpb:.4f})"
            checks.append(CheckResult("val_bpb", ok, detail, final_val_bpb, thr.max_val_bpb))
            if not ok:
                failures.append(f"val_bpb: {detail}")

    if thr.require_val_improvement:
        if not val_ppl_non_finite and len(val_ppl_series) >= 2:
            overall_ok = val_ppl_series[-1] <= val_ppl_series[0]
            decay_ppl = [v for s, v in val_ppl_points if s >= val_decay_start]
            decay_ok = (len(decay_ppl) < 2) or (decay_ppl[-1] <= decay_ppl[0])
            ok = overall_ok and decay_ok
            detail = f"val_perplexity {val_ppl_series[0]:.4f} -> {val_ppl_series[-1]:.4f}"
            if len(decay_ppl) >= 2:
                detail += f" (decay window {decay_ppl[0]:.4f} -> {decay_ppl[-1]:.4f})"
            checks.append(CheckResult("val_perplexity_trend", ok, detail, val_ppl_series[-1], val_ppl_series[0]))
            if not ok:
                failures.append(f"val_perplexity_trend: regressed ({detail})")
        if not val_bpb_non_finite and len(val_bpb_series) >= 2:
            overall_ok = val_bpb_series[-1] <= val_bpb_series[0]
            decay_bpb = [v for s, v in val_bpb_points if s >= val_decay_start]
            decay_ok = (len(decay_bpb) < 2) or (decay_bpb[-1] <= decay_bpb[0])
            ok = overall_ok and decay_ok
            detail = f"val_bpb {val_bpb_series[0]:.4f} -> {val_bpb_series[-1]:.4f}"
            if len(decay_bpb) >= 2:
                detail += f" (decay window {decay_bpb[0]:.4f} -> {decay_bpb[-1]:.4f})"
            checks.append(CheckResult("val_bpb_trend", ok, detail, val_bpb_series[-1], val_bpb_series[0]))
            if not ok:
                failures.append(f"val_bpb_trend: regressed ({detail})")

    # 4. Stability health (grad norm & LFB)
    if thr.require_stability_checks:
        mon_thr = thr.monitor_thresholds or MonitorThresholds()
        _check_stability_health(ordered_rows, mon_thr, checks, failures, summary)

    return CompletionReport(
        passed=(len(failures) == 0),
        n_records=len(ordered_rows),
        tokens_completed=tokens_completed,
        final_step=final_step,
        final_lr=final_lr,
        peak_lr=peak_lr,
        wsd_decay_verified=wsd_decay_verified,
        final_val_perplexity=final_val_perplexity,
        final_val_bpb=final_val_bpb,
        checks=checks,
        failures=failures,
        summary=summary,
    )


def evaluate_completion_file(
    path: Path | str,
    thresholds: Optional[CompletionThresholds] = None,
) -> CompletionReport:
    """Load a `metrics.jsonl` file and evaluate it with `evaluate_completion_log`."""
    return evaluate_completion_log(_load_jsonl_records(path), thresholds=thresholds)

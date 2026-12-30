#!/usr/bin/env python3
"""Deterministic preemptible multi-provider GPU fleet runner CLI (#623).

Orchestrates multi-provider spot/preemptible GPU provisioning (`#614`), R2 fencing
leases (`#621`), 15-second pre-flight gating (`#622`), R2 heartbeat monitoring,
hard USD budget caps, and a bounded `google-genai` escalation advisor.

ABOVE THE SEAM — no `mlx`, `torch`, `bitsandbytes`, `fla`, or `triton` imports.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ops.cloud.registry import (  # noqa: E402
    get_provider,
    list_configured_providers,
)
from src.ops.fleet.advisor import (  # noqa: E402
    ADVISOR_MODEL_ENV,
    AdvisorConfig,
    DEFAULT_ADVISOR_MODEL,
    EscalationAdvisor,
)
from src.ops.fleet.runner import (  # noqa: E402
    FleetRunner,
    FleetRunnerConfig,
    SSHHostExecutor,
)
from src.ops.fleet.scheduler import (  # noqa: E402
    DEFAULT_BAD_HOST_DENYLIST,
    FleetScheduler,
    SchedulerConfig,
)
from src.ops.fleet.state import (  # noqa: E402
    DEFAULT_QUARANTINE_HOURS,
    FleetPhase,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fleet_runner.py",
        description=(
            "Deterministic preemptible GPU fleet runner with R2 state persistence, "
            "$/B tok scheduling, 72h pre-flight quarantine, and bounded Gemini escalation."
        ),
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default="gorgon-pretrain",
        help="Stable run identifier used for instance naming and state tracking.",
    )
    parser.add_argument(
        "--state-uri",
        type=str,
        required=True,
        help="R2 or file:// URI prefix (or .json path) for atomic fleet_state.json persistence.",
    )
    parser.add_argument(
        "--ckpt-uri",
        type=str,
        required=True,
        help="R2 or file:// checkpoint prefix holding lease.json and immutable commits.",
    )
    parser.add_argument(
        "--heartbeat-uri",
        type=str,
        default=None,
        help="R2 or file:// URI for heartbeat.json (default: <state-uri>/heartbeat.json).",
    )
    parser.add_argument(
        "--providers",
        type=str,
        default="all",
        help="Comma-separated compute providers (e.g. 'runpod,shadeform,vast' or 'all').",
    )
    parser.add_argument(
        "--gpu-filter",
        type=str,
        default=None,
        help="Canonical GPU family filter (e.g. 'H100 SXM', 'A100', 'RTX 4090').",
    )
    parser.add_argument(
        "--gpu-count",
        type=int,
        default=1,
        help="Number of GPUs required per host (default: 1).",
    )
    parser.add_argument(
        "--min-nvme-gb",
        type=float,
        default=400.0,
        help="Minimum local NVMe disk capacity in GB (default: 400.0).",
    )
    parser.add_argument(
        "--max-hourly-usd",
        type=float,
        default=None,
        help="Maximum acceptable hourly host price in USD.",
    )
    parser.add_argument(
        "--max-budget-usd",
        type=float,
        default=100.0,
        help="Hard cumulative USD budget cap across all hosts including failed pre-flight spend.",
    )
    parser.add_argument(
        "--heartbeat-timeout-min",
        type=float,
        default=20.0,
        help="Stale R2 heartbeat timeout in minutes before stall recovery (default: 20.0).",
    )
    parser.add_argument(
        "--quarantine-hours",
        type=float,
        default=DEFAULT_QUARANTINE_HOURS,
        help="Hours to quarantine (provider, machine_id) after pre-flight failure (default: 72.0).",
    )
    parser.add_argument(
        "--denylist",
        type=str,
        default=None,
        help=(
            "Optional comma-separated extra provider:machine_id entries to deny in addition "
            "to the default verified bad-host denylist (e.g. 'vast:140139,runpod:caamjkifeh6u')."
        ),
    )
    parser.add_argument(
        "--no-default-denylist",
        action="store_true",
        help="Disable the built-in verified bad-host denylist.",
    )
    parser.add_argument(
        "--target-steps",
        type=int,
        default=None,
        help="Target training step count to trigger graceful drain and completion.",
    )
    parser.add_argument(
        "--target-tokens",
        type=int,
        default=None,
        help="Target token count to trigger graceful drain and completion.",
    )
    parser.add_argument(
        "--advisor-model",
        type=str,
        default=os.environ.get(ADVISOR_MODEL_ENV, "").strip() or DEFAULT_ADVISOR_MODEL,
        help=f"Gemini model ID for bounded escalation advisor (default: {DEFAULT_ADVISOR_MODEL}).",
    )
    parser.add_argument(
        "--max-advisor-calls",
        type=int,
        default=3,
        help="Maximum advisor invocations per run before fail-safe HALT_AND_ALERT (default: 3).",
    )
    parser.add_argument(
        "--advisor-cooldown-sec",
        type=float,
        default=900.0,
        help="Minimum seconds between advisor invocations (default: 900.0).",
    )
    parser.add_argument(
        "--poll-interval-sec",
        type=float,
        default=30.0,
        help="Seconds between state-machine poll ticks when running continuously (default: 30.0).",
    )
    parser.add_argument(
        "--image",
        type=str,
        default="pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel",
        help="Container image for newly provisioned hosts.",
    )
    parser.add_argument(
        "--sync-cmd",
        type=str,
        default=None,
        help="Optional remote command executed during SYNCING_DATA.",
    )
    parser.add_argument(
        "--train-cmd",
        type=str,
        default=None,
        help="Remote training launch command executed when entering TRAINING.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Reconcile and execute at most one state-machine tick before exiting.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Reconcile and rank offers without provisioning, terminating, or mutating state.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the resulting fleet state as strict RFC 8259 JSON on stdout.",
    )
    return parser


def _resolve_denylist(
    extra_spec: Optional[str],
    *,
    include_defaults: bool = True,
) -> tuple[tuple[str, str], ...]:
    entries: list[tuple[str, str]] = list(DEFAULT_BAD_HOST_DENYLIST.keys()) if include_defaults else []
    if extra_spec:
        for raw in extra_spec.split(","):
            part = raw.strip()
            if not part:
                continue
            if ":" not in part:
                raise ValueError(f"--denylist entry must be 'provider:machine_id', got {part!r}")
            prov, mid = part.split(":", 1)
            prov_c, mid_c = prov.strip().lower(), mid.strip()
            if not prov_c or not mid_c:
                raise ValueError(f"--denylist entry must be 'provider:machine_id', got {part!r}")
            pair = (prov_c, mid_c)
            if pair not in entries:
                entries.append(pair)
    return tuple(entries)


def _resolve_providers(spec: str):
    cleaned = spec.strip().lower()
    if cleaned in ("", "all"):
        names = [p for p in list_configured_providers() if p in ("runpod", "shadeform", "vast")]
    else:
        names = [part.strip().lower() for part in cleaned.split(",") if part.strip()]
    return [get_provider(name) for name in names]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    providers = _resolve_providers(args.providers)
    denylist = _resolve_denylist(
        args.denylist,
        include_defaults=not args.no_default_denylist,
    )
    scheduler = FleetScheduler(
        providers,
        SchedulerConfig(
            gpu_filter=args.gpu_filter,
            gpu_count=args.gpu_count,
            min_nvme_gb=args.min_nvme_gb,
            max_hourly_usd=args.max_hourly_usd,
            quarantine_hours=args.quarantine_hours,
            denylist=denylist,
        ),
    )
    advisor = EscalationAdvisor(
        AdvisorConfig(
            model=args.advisor_model,
            max_advisor_calls=args.max_advisor_calls,
            cooldown_seconds=args.advisor_cooldown_sec,
        )
    )
    executor = SSHHostExecutor(
        sync_cmd=args.sync_cmd,
        train_cmd_template=args.train_cmd,
    )
    runner_cfg = FleetRunnerConfig(
        run_id=args.run_id,
        state_uri=args.state_uri,
        ckpt_uri=args.ckpt_uri,
        heartbeat_uri=args.heartbeat_uri,
        max_budget_usd=args.max_budget_usd,
        heartbeat_timeout_seconds=args.heartbeat_timeout_min * 60.0,
        quarantine_hours=args.quarantine_hours,
        target_steps=args.target_steps,
        target_tokens=args.target_tokens,
        image=args.image,
        poll_interval_seconds=args.poll_interval_sec,
        dry_run=args.dry_run,
    )
    runner = FleetRunner(
        runner_cfg,
        scheduler=scheduler,
        executor=executor,
        advisor=advisor,
    )
    state = runner.run(once=args.once or args.dry_run)

    if args.json:
        print(json.dumps(state.to_dict(), indent=2, allow_nan=False))
    else:
        print(
            f"[fleet] run_id={state.run_id} phase={state.phase.value} "
            f"step={state.step} tokens={state.tokens_seen} "
            f"spend=${state.cumulative_usd:.4f}/{args.max_budget_usd:.2f}"
        )

    if state.phase == FleetPhase.HALTED:
        return 2
    if state.phase == FleetPhase.BUDGET_EXHAUSTED:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

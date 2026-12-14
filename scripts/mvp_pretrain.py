#!/usr/bin/env python3
"""CLI for MVP 50B–70B multi-GPU pretraining orchestration and stability monitoring (#430).

Examples:
    # Validate a 60B-token 4x A100-SXM4 plan and print provisioning + torchrun commands:
    python scripts/mvp_pretrain.py plan \\
        --config config/code-large-v2.yaml \\
        --template 4x-a100-sxm4 --ep-size 4 \\
        --total-tokens 60000000000 \\
        --data-uri s3://gorgon-training/data/shards/

    # Evaluate a live or completed metrics.jsonl trace against #430 acceptance criteria:
    python scripts/mvp_pretrain.py monitor runs/mvp-pretrain/metrics.jsonl --strict
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.r2_shard_stream import DEFAULT_R2_SHARDS_URI
from src.data.r2_sync import DEFAULT_R2_CKPT_URI
from src.train.mvp_pretrain import (
    DEFAULT_MIN_TOKENS_PER_SEC,
    MVP_HARDWARE_TEMPLATES,
    MVPPretrainPlan,
    MonitorThresholds,
    build_cloud_pod_command,
    build_torchrun_command,
    evaluate_metrics_file,
    format_command,
    project_run_metrics,
    validate_plan,
)


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="command", required=True)

    # plan
    p_plan = sub.add_parser("plan", help="Validate an MVP 50B-70B launch plan and emit commands")
    p_plan.add_argument("--config", default="config/code-large-v2.yaml", help="Model YAML config path")
    p_plan.add_argument(
        "--template",
        choices=sorted(MVP_HARDWARE_TEMPLATES.keys()),
        default="4x-a100-sxm4",
        help="Multi-GPU RunPod hardware template",
    )
    p_plan.add_argument("--world-size", type=int, default=None, help="Override GPU count (default: template gpu_count)")
    p_plan.add_argument("--ep-size", type=int, default=4, help="Expert-parallel degree (divides world_size & n_experts)")
    p_plan.add_argument("--total-tokens", type=int, default=60_000_000_000, help="Target token budget (50B-70B)")
    p_plan.add_argument("--batch-size", type=int, default=4, help="Per-DP-rank micro-batch size")
    p_plan.add_argument("--grad-accum", type=int, default=8, help="Gradient accumulation steps")
    p_plan.add_argument("--seq-len", type=int, default=None, help="Override sequence length (default: config seq_len)")
    p_plan.add_argument("--base-lr", type=float, default=3e-4, help="Peak learning rate")
    p_plan.add_argument("--data-uri", default=DEFAULT_R2_SHARDS_URI, help="Remote R2/fsspec shard URI")
    p_plan.add_argument("--data-dir", default="data/shards", help="Local data directory path")
    p_plan.add_argument("--out", default="runs/mvp-pretrain", help="Output run directory")
    p_plan.add_argument("--pod-name", default="gorgon-mvp-pretrain", help="RunPod instance name")
    p_plan.add_argument("--r2-cache-max-shards", type=int, default=2, help="Max locally cached shard .bin files per rank")
    p_plan.add_argument("--no-verify-manifest", action="store_true", help="Disable per-shard SHA-256 verification")
    p_plan.add_argument("--network-volume-id", default=None, help="Optional RunPod network volume ID")
    p_plan.add_argument(
        "--r2-ckpt-uri",
        default=DEFAULT_R2_CKPT_URI,
        help="R2 checkpoint sync URI (default: s3://gorgon-training/ckpt/mvp/)",
    )
    p_plan.add_argument(
        "--no-r2-ckpt-sync",
        action="store_true",
        help="Disable R2 checkpoint synchronization in the generated torchrun command",
    )
    p_plan.add_argument("--ckpt-every", type=int, default=1000, help="Checkpoint cadence in steps (default: 1000)")
    p_plan.add_argument("--max-budget-usd", type=float, default=None, help="Optional hard USD budget cap")
    p_plan.add_argument("--hourly-rate-usd", type=float, default=None, help="Optional hourly rate override")
    p_plan.add_argument("--max-runtime-hours", type=float, default=None, help="Optional max runtime hours")
    p_plan.add_argument("--lr-schedule", choices=("cosine", "wsd"), default="wsd")
    p_plan.add_argument("--decay-frac", type=float, default=0.2)
    p_plan.add_argument("--decay-shape", choices=("sqrt", "cosine"), default="cosine")
    p_plan.add_argument("--no-freeze-router-bias", action="store_true")
    p_plan.add_argument("--target-tps", type=float, default=None, help="Override tok/s for wall-clock/cost projection")
    p_plan.add_argument("--allow-non-mvp-budget", action="store_true", help="Allow token budgets outside 50B-70B")
    p_plan.add_argument("--json", action="store_true", help="Emit machine-readable JSON")

    # monitor
    p_mon = sub.add_parser("monitor", help="Evaluate metrics.jsonl against #430 acceptance & stability criteria")
    p_mon.add_argument("metrics_path", type=Path, help="Path to metrics.jsonl")
    p_mon.add_argument("--min-tps", type=float, default=DEFAULT_MIN_TOKENS_PER_SEC, help="Sustained global tok/s floor")
    p_mon.add_argument("--warmup-steps", type=int, default=0, help="Leading logged steps to exclude from throughput avg")
    p_mon.add_argument("--max-grad-norm", type=float, default=20.0, help="Maximum allowed finite grad_norm")
    p_mon.add_argument("--max-moe-vio", type=float, default=0.50, help="Maximum allowed tail LFB violation")
    p_mon.add_argument("--max-moe-util-var", type=float, default=0.25, help="Maximum allowed tail MoE utilization variance")
    p_mon.add_argument("--strict", action="store_true", help="Exit non-zero (1) if any acceptance check fails")
    p_mon.add_argument("--json", action="store_true", help="Emit machine-readable JSON")

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = _build_parser()
    args = ap.parse_args(argv)

    if args.command == "plan":
        plan = MVPPretrainPlan(
            config_path=args.config,
            hardware_template=args.template,
            world_size=args.world_size,
            ep_size=args.ep_size,
            total_tokens=args.total_tokens,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            seq_len=args.seq_len,
            base_lr=args.base_lr,
            data_uri=args.data_uri,
            data_dir=args.data_dir,
            out_dir=args.out,
            pod_name=args.pod_name,
            r2_cache_max_shards=args.r2_cache_max_shards,
            verify_manifest=not args.no_verify_manifest,
            network_volume_id=args.network_volume_id,
            r2_ckpt_uri=None if args.no_r2_ckpt_sync else args.r2_ckpt_uri,
            ckpt_every=args.ckpt_every,
            max_budget_usd=args.max_budget_usd,
            hourly_rate_usd=args.hourly_rate_usd,
            max_runtime_hours=args.max_runtime_hours,
            lr_schedule=args.lr_schedule,
            decay_frac=args.decay_frac,
            decay_shape=args.decay_shape,
            freeze_router_bias_at_decay=not args.no_freeze_router_bias,
            allow_non_mvp_budget=args.allow_non_mvp_budget,
        )
        try:
            validated = validate_plan(plan)
            proj = project_run_metrics(validated, target_tok_per_sec=args.target_tps)
        except (ValueError, FileNotFoundError) as exc:
            print(f"Plan validation error: {exc}", file=sys.stderr)
            return 2

        pod_cmd = build_cloud_pod_command(validated)
        train_cmd = build_torchrun_command(validated)

        if args.json:
            payload = {
                "projections": proj,
                "cloud_pod_argv": pod_cmd,
                "cloud_pod_command": format_command(pod_cmd),
                "torchrun_argv": train_cmd,
                "torchrun_command": format_command(train_cmd),
            }
            print(json.dumps(payload, indent=2))
            return 0

        print("=== MVP Pretraining Launch Plan (#430) ===")
        print(
            f"Topology:      template={proj['hardware_template']} | world_size={proj['world_size']} "
            f"(dp={proj['dp_size']}, ep={proj['ep_size']}, experts={proj['n_experts']})"
        )
        print(
            f"Model/Opt:     optimizer={proj['optimizer']} | precision={proj['precision']} | "
            f"seq_len={proj['seq_len']}"
        )
        print(
            f"Budget:        total_tokens={proj['total_tokens']:,} | "
            f"global_tok/step={proj['global_tokens_per_step']:,} | total_steps={proj['total_steps']:,}"
        )
        print(
            f"Projection:    ~{proj['expected_tok_per_sec']:,.0f} tok/s | "
            f"~{proj['estimated_hours']:.1f}h @ ${proj['hourly_rate_usd']:.2f}/hr "
            f"(~${proj['estimated_cost_usd']:,.2f})"
        )
        print("\n1. Provision cloud pod:")
        print(f"  {format_command(pod_cmd)}")
        print("\n2. Launch distributed pretraining:")
        print(f"  {format_command(train_cmd)}")
        return 0

    # monitor
    thresholds = MonitorThresholds(
        min_tokens_per_sec=args.min_tps,
        warmup_steps=args.warmup_steps,
        max_grad_norm=args.max_grad_norm,
        max_moe_max_vio=args.max_moe_vio,
        max_moe_first_layer_max_vio=args.max_moe_vio,
        max_moe_util_var=args.max_moe_util_var,
    )
    try:
        report = evaluate_metrics_file(args.metrics_path, thresholds=thresholds)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Monitor error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        status = "PASS" if report.passed else "FAIL"
        print(f"=== MVP Pretraining Monitor: {status} ({report.n_records} step records) ===")
        for chk in report.checks:
            mark = "OK" if chk.passed else "FAIL"
            print(f"  [{mark}] {chk.name}: {chk.detail}")
        if report.failures:
            print("\nFailures:")
            for f in report.failures:
                print(f"  - {f}")

    if args.strict and not report.passed:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

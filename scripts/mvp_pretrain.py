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
from src.ops.cloud import VALID_PROVIDERS
from src.train.mvp_pretrain import (
    DEFAULT_MIN_TOKENS_PER_SEC,
    MAX_MVP_TOKENS,
    MIN_MVP_TOKENS,
    MVP_HARDWARE_TEMPLATES,
    CompletionThresholds,
    MVPPretrainPlan,
    MonitorThresholds,
    build_cloud_pod_command,
    build_consolidate_command,
    build_decay_torchrun_command,
    build_torchrun_command,
    evaluate_completion_file,
    evaluate_metrics_file,
    format_command,
    project_run_metrics,
    validate_plan,
)


def _add_plan_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default="config/code-large-v2.yaml", help="Model YAML config path")
    parser.add_argument(
        "--template",
        choices=sorted(MVP_HARDWARE_TEMPLATES.keys()),
        default="4x-a100-sxm4",
        help="Multi-GPU RunPod hardware template",
    )
    parser.add_argument("--world-size", type=int, default=None, help="Override GPU count (default: template gpu_count)")
    parser.add_argument("--ep-size", type=int, default=4, help="Expert-parallel degree (divides world_size & n_experts)")
    parser.add_argument("--total-tokens", type=int, default=60_000_000_000, help="Target token budget (50B-70B)")
    parser.add_argument("--batch-size", type=int, default=4, help="Per-DP-rank micro-batch size")
    parser.add_argument("--grad-accum", type=int, default=8, help="Gradient accumulation steps")
    parser.add_argument("--seq-len", type=int, default=None, help="Override sequence length (default: config seq_len)")
    parser.add_argument("--base-lr", type=float, default=3e-4, help="Peak learning rate")
    parser.add_argument("--data-uri", default=DEFAULT_R2_SHARDS_URI, help="Remote R2/fsspec shard URI")
    parser.add_argument("--data-dir", default="data/shards", help="Local data directory path")
    parser.add_argument("--out", default="runs/mvp-pretrain", help="Output run directory")
    parser.add_argument("--pod-name", default="gorgon-mvp-pretrain", help="RunPod instance name")
    parser.add_argument("--r2-cache-max-shards", type=int, default=2, help="Max locally cached shard .bin files per rank")
    parser.add_argument("--r2-cache-dir", default="/tmp/gorgon-cache", help="Ephemeral local NVMe cache directory for R2 shards")
    parser.add_argument("--no-verify-manifest", action="store_true", help="Disable per-shard SHA-256 verification")
    parser.add_argument("--network-volume-id", default=None, help="Optional RunPod network volume ID")
    parser.add_argument(
        "--provider",
        choices=VALID_PROVIDERS,
        default="runpod",
        help="Cloud compute provider (default: runpod; 'colab' is rejected for multi-GPU 30B/MVP pretraining)",
    )
    parser.add_argument(
        "--cloud-type",
        choices=("ALL", "COMMUNITY", "SECURE"),
        default=None,
        help="Optional RunPod cloud tier (e.g. COMMUNITY for lowest H100/A100 rates)",
    )
    parser.add_argument(
        "--r2-ckpt-uri",
        default=DEFAULT_R2_CKPT_URI,
        help="R2 checkpoint sync URI (default: s3://gorgon-training/ckpt/mvp/)",
    )
    parser.add_argument(
        "--no-r2-ckpt-sync",
        action="store_true",
        help="Disable R2 checkpoint synchronization in the generated torchrun command",
    )
    parser.add_argument("--ckpt-every", type=int, default=1000, help="Checkpoint cadence in steps (default: 1000)")
    parser.add_argument(
        "--ckpt-every-minutes",
        type=float,
        default=15.0,
        help="Wall-clock atomic R2 checkpoint cadence in minutes (default: 15.0)",
    )
    parser.add_argument("--curriculum", default=None, help="Optional explicit --curriculum spec override")
    parser.add_argument("--max-budget-usd", type=float, default=None, help="Optional hard USD budget cap")
    parser.add_argument("--hourly-rate-usd", type=float, default=None, help="Optional hourly rate override")
    parser.add_argument("--max-runtime-hours", type=float, default=None, help="Optional max runtime hours")
    parser.add_argument("--lr-schedule", choices=("cosine", "wsd"), default="wsd")
    parser.add_argument("--decay-frac", type=float, default=0.2)
    parser.add_argument("--decay-shape", choices=("sqrt", "cosine", "linear"), default="cosine")
    parser.add_argument("--no-freeze-router-bias", action="store_true")
    parser.add_argument("--allow-non-mvp-budget", action="store_true", help="Allow token budgets outside 50B-70B")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")


def _plan_from_args(args: argparse.Namespace) -> MVPPretrainPlan:
    return MVPPretrainPlan(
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
        r2_cache_dir=args.r2_cache_dir,
        verify_manifest=not args.no_verify_manifest,
        network_volume_id=args.network_volume_id,
        cloud_type=args.cloud_type,
        provider=args.provider,
        r2_ckpt_uri=None if args.no_r2_ckpt_sync else args.r2_ckpt_uri,
        ckpt_every=args.ckpt_every,
        ckpt_every_minutes=args.ckpt_every_minutes,
        curriculum=args.curriculum,
        max_budget_usd=args.max_budget_usd,
        hourly_rate_usd=args.hourly_rate_usd,
        max_runtime_hours=args.max_runtime_hours,
        lr_schedule=args.lr_schedule,
        decay_frac=args.decay_frac,
        decay_shape=args.decay_shape,
        freeze_router_bias_at_decay=not args.no_freeze_router_bias,
        allow_non_mvp_budget=args.allow_non_mvp_budget,
    )


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="command", required=True)

    # plan
    p_plan = sub.add_parser("plan", help="Validate an MVP 50B-70B launch plan and emit commands")
    _add_plan_args(p_plan)
    p_plan.add_argument("--target-tps", type=float, default=None, help="Override tok/s for wall-clock/cost projection")

    # decay-plan (#432)
    p_decay = sub.add_parser(
        "decay-plan",
        help="Validate a final 20%% cosine WSD decay plan and emit resume + consolidation commands (#432)",
    )
    _add_plan_args(p_decay)
    p_decay.add_argument("--resume-dir", default=None, help="CheckpointStore/DCP directory to resume from")
    p_decay.add_argument("--init-weights", default=None, help="Portable .safetensors checkpoint to branch decay from")
    p_decay.add_argument("--baseline-out", default="runs/mvp-baseline", help="Output dir for consolidated baseline weights")
    p_decay.add_argument("--publish-uri", default=None, help="Optional R2 baseline publish URI (e.g. s3://gorgon-training/baselines/mvp/)")
    p_decay.add_argument("--verify-backends", default="auto", help="Backends passed to consolidate_checkpoint.py")
    p_decay.add_argument("--max-val-ppl", type=float, default=None, help="Optional validation perplexity ceiling")
    p_decay.add_argument("--max-val-bpb", type=float, default=None, help="Optional validation BPB ceiling")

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

    # verify-completion (#432)
    p_comp = sub.add_parser(
        "verify-completion",
        help="Verify 50B-70B token completion, WSD cosine decay, and validation perplexity/BPB (#432)",
    )
    p_comp.add_argument("metrics_path", type=Path, help="Path to completed metrics.jsonl")
    p_comp.add_argument("--min-tokens", type=int, default=MIN_MVP_TOKENS, help="Minimum completed token budget (default: 50B)")
    p_comp.add_argument(
        "--max-tokens",
        type=int,
        default=MAX_MVP_TOKENS,
        help="Maximum completed token sanity ceiling (default: 70B; pass 0 to disable)",
    )
    p_comp.add_argument("--expected-total-steps", type=int, default=None, help="Optional minimum final step count")
    p_comp.add_argument("--decay-frac", type=float, default=0.2, help="Trailing WSD decay window fraction (default: 0.2)")
    p_comp.add_argument("--min-lr-ratio", type=float, default=0.1, help="Expected final_lr / peak_lr floor ratio (default: 0.1)")
    p_comp.add_argument("--max-val-ppl", type=float, default=None, help="Target maximum final validation perplexity")
    p_comp.add_argument("--max-val-bpb", type=float, default=None, help="Target maximum final validation BPB")
    p_comp.add_argument("--no-require-val-improvement", action="store_true", help="Do not fail on non-improving validation trend")
    p_comp.add_argument("--no-stability-checks", action="store_true", help="Skip grad_norm / LFB stability checks")
    p_comp.add_argument("--strict", action="store_true", help="Exit non-zero (1) if any completion check fails")
    p_comp.add_argument("--json", action="store_true", help="Emit machine-readable JSON")

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = _build_parser()
    args = ap.parse_args(argv)

    if args.command == "plan":
        plan = _plan_from_args(args)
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
                "curriculum_spec": validated.curriculum_spec,
                "pre_decay_snapshot_tag": validated.pre_decay_snapshot_tag,
                "pre_decay_snapshot_tokens": validated.pre_decay_snapshot_tokens,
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

    if args.command == "decay-plan":
        plan = _plan_from_args(args)
        try:
            validated = validate_plan(plan)
            decay_cmd = build_decay_torchrun_command(
                validated,
                resume_dir=args.resume_dir,
                init_weights=args.init_weights,
            )
            consolidate_cmd = build_consolidate_command(
                validated,
                baseline_out=args.baseline_out,
                publish_uri=args.publish_uri,
                verify_backends=args.verify_backends,
                require_completion=True,
                max_val_perplexity=args.max_val_ppl,
                max_val_bpb=args.max_val_bpb,
            )
        except (ValueError, FileNotFoundError) as exc:
            print(f"Decay plan validation error: {exc}", file=sys.stderr)
            return 2

        if args.json:
            payload = {
                "total_tokens": validated.plan.total_tokens,
                "total_steps": validated.total_steps,
                "decay_frac": validated.plan.decay_frac,
                "decay_shape": validated.plan.decay_shape,
                "decay_torchrun_argv": decay_cmd,
                "decay_torchrun_command": format_command(decay_cmd),
                "consolidate_argv": consolidate_cmd,
                "consolidate_command": format_command(consolidate_cmd),
            }
            print(json.dumps(payload, indent=2))
            return 0

        print("=== MVP WSD Cosine Decay & Consolidation Plan (#432) ===")
        print(
            f"Schedule:      lr_schedule={validated.plan.lr_schedule} | "
            f"decay_shape={validated.plan.decay_shape} | decay_frac={validated.plan.decay_frac} | "
            f"freeze_router_bias={validated.plan.freeze_router_bias_at_decay}"
        )
        print(f"Budget:        total_tokens={validated.plan.total_tokens:,} | total_steps={validated.total_steps:,}")
        print("\n1. Run final WSD cosine decay phase:")
        print(f"  {format_command(decay_cmd)}")
        print("\n2. Consolidate & verify baseline weights:")
        print(f"  {format_command(consolidate_cmd)}")
        return 0

    if args.command == "verify-completion":
        max_tokens = None if args.max_tokens == 0 else args.max_tokens
        thresholds = CompletionThresholds(
            min_tokens=args.min_tokens,
            max_tokens=max_tokens,
            expected_total_steps=args.expected_total_steps,
            decay_frac=args.decay_frac,
            min_lr_ratio=args.min_lr_ratio,
            max_val_perplexity=args.max_val_ppl,
            max_val_bpb=args.max_val_bpb,
            require_val_improvement=not args.no_require_val_improvement,
            require_stability_checks=not args.no_stability_checks,
        )
        try:
            report = evaluate_completion_file(args.metrics_path, thresholds=thresholds)
        except (FileNotFoundError, ValueError) as exc:
            print(f"Completion verification error: {exc}", file=sys.stderr)
            return 2

        if args.json:
            print(json.dumps(report.to_dict(), indent=2))
        else:
            status = "PASS" if report.passed else "FAIL"
            print(f"=== MVP Completion Verification: {status} ({report.n_records} step records) ===")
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

"""CLI orchestrator for POC Small MoE TypeScript LSP RLVR/GRPO (#425).

Subcommands:
  plan           Validate a `POCRLVRPlan` targeting `config/code-small-moe.yaml` and emit the
                 deterministic `scripts/rlvr.py` launch command (no duplicate GRPO trainer).
  build-prompts  Write the clean-license TypeScript RLVR prompt JSONL (`DEFAULT_TS_HELD_OUT_PROMPTS`).
  verify         Compare an SFT baseline vs. RLVR policy on the held-out TypeScript prompt battery,
                 enforcing statistically significant diagnostic reduction (`p < alpha`), bounded
                 finite KL stability, and zero reward hacking.

Examples:
  .venv/bin/python scripts/poc_rlvr.py plan --config config/code-small-moe.yaml
  .venv/bin/python scripts/poc_rlvr.py build-prompts --out data/shared/rlvr/ts_lsp_train.jsonl
  .venv/bin/python scripts/poc_rlvr.py verify --stub-model --byte-fallback --strict
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path
from typing import Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.instruct_sft import _effective_vocab_size, _load_tokenizer
from src.train.poc_rlvr import (
    FakeTsDiagnosticOracle,
    POCRLVRPlan,
    TsRlvrStubModel,
    build_ts_rlvr_problem_set,
    evaluate_ts_rlvr_gate,
)


def _cmd_plan(args: argparse.Namespace) -> int:
    plan = POCRLVRPlan(
        config_path=args.config,
        init_checkpoint=args.init,
        problems_path=args.problems,
        out_dir=args.out,
        ref_checkpoint=args.ref,
        backend=args.backend,
        tokenizer=args.tokenizer,
        oracle=args.oracle,
        reward_mode=args.reward_mode,
        ignore_module_resolution=args.ignore_module_resolution,
        hatches=args.hatches,
        syntax_penalty=args.syntax_penalty,
        hallucinated_import_penalty=args.hallucinated_import_penalty,
        symbol_resolution_penalty=args.symbol_resolution_penalty,
        beta=args.beta,
        track_kl=args.track_kl,
        kl_estimator=args.kl_estimator,
        max_kl_threshold=args.max_kl_threshold,
        use_gspo=args.use_gspo,
        use_sapo=args.use_sapo,
        use_r3=args.use_r3,
        dapo_filter=args.dapo_filter,
        normalize_std=args.normalize_std,
        group_size=args.group_size,
        steps=args.steps,
        lr=args.lr,
        temperature=args.temperature,
        top_k=args.top_k,
        max_new_tokens=args.max_new_tokens,
        ckpt_every=args.ckpt_every,
        log_every=args.log_every,
        verifier_workers=args.verifier_workers,
        seed=args.seed,
    )
    summary = plan.to_dict()
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"POC RLVR Plan (#425): config={summary['config_path']} "
        f"d_model={summary['model']['d_model']} n_layers={summary['model']['n_layers']} "
        f"experts={summary['model']['n_experts']} top_k={summary['model']['top_k']} "
        f"reward_mode={summary['reward_mode']} beta={summary['beta']} "
        f"hatches={summary['hatches']} ignore_mod_res={summary['ignore_module_resolution']}"
    )
    print(f"Launch command:\n  {shlex.join(summary['command'])}")
    return 0


def _cmd_build_prompts(args: argparse.Namespace) -> int:
    manifest = build_ts_rlvr_problem_set(args.out)
    print(
        f"ts_rlvr prompts: {manifest['n_prompts']} prompts "
        f"(categories={manifest['category_counts']}) -> {manifest['path']}"
    )
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    tok = _load_tokenizer(args.tokenizer, args.model_id, args.byte_fallback)
    to_numpy = None
    oracle = None
    telemetry = None
    kl_history = None

    if args.telemetry is not None:
        telemetry = json.loads(args.telemetry.read_text(encoding="utf-8"))

    if args.stub_model:
        baseline_model = TsRlvrStubModel(tok, mode="sft_baseline")
        rlvr_model = TsRlvrStubModel(tok, mode=args.stub_rlvr_mode)
        oracle = FakeTsDiagnosticOracle()
        if telemetry is None:
            if args.stub_kl_spike:
                kl_history = [0.02, 0.05, args.max_kl_threshold * 3.0]
            else:
                kl_history = [0.01, 0.02, 0.03, 0.025]
    else:
        if args.baseline_weights is None or args.rlvr_weights is None:
            raise ValueError(
                "real-model verify requires both --baseline-weights and --rlvr-weights "
                "(or pass --stub-model for hermetic verification)"
            )
        from src.model.backend import get_backend
        from src.model.blocks import load_config
        from src.train.checkpoint import check_weight_keys, load_weights_dict

        backend = get_backend(args.backend)
        cfg = load_config(str(args.config))
        tok_vocab = _effective_vocab_size(tok)
        if tok_vocab is not None and tok_vocab > cfg.vocab_size:
            raise ValueError(
                f"tokenizer effective vocab_size ({tok_vocab}) exceeds model config "
                f"vocab_size ({cfg.vocab_size}); pass matching --tokenizer / --config"
            )
        backend.seed(args.seed)
        baseline_model = backend.model_cls(cfg)
        b_weights = load_weights_dict(str(args.baseline_weights))
        check_weight_keys(
            b_weights, baseline_model._portable_state_dict(), where=f"--baseline-weights {args.baseline_weights}"
        )
        baseline_model._load_portable(b_weights)

        rlvr_model = backend.model_cls(cfg)
        r_weights = load_weights_dict(str(args.rlvr_weights))
        check_weight_keys(
            r_weights, rlvr_model._portable_state_dict(), where=f"--rlvr-weights {args.rlvr_weights}"
        )
        rlvr_model._load_portable(r_weights)
        to_numpy = backend.to_numpy

    report = evaluate_ts_rlvr_gate(
        baseline_model,
        rlvr_model,
        tok,
        oracle=oracle,
        to_numpy=to_numpy,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        seed=args.seed,
        alpha=args.alpha,
        kl_history=kl_history,
        telemetry=telemetry,
        max_kl_threshold=args.max_kl_threshold,
        max_hack_rate=args.max_hack_rate,
        max_degenerate_rate=args.max_degenerate_rate,
        hatches=args.hatches,
    )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    status = "PASS" if report["passed"] else "FAIL"
    ci_lo, ci_hi = report["bootstrap_ci_95"]
    print(
        f"ts_rlvr verify [{status}]: diags {report['baseline_total_diagnostics']}->"
        f"{report['rlvr_total_diagnostics']} "
        f"(mean_red={report['mean_diag_reduction']:.3f}, 95% CI=[{ci_lo:.3f}, {ci_hi:.3f}], "
        f"p={report['p_value']:.4g}, clean={report['rlvr_clean_rate']:.2%}, "
        f"kl_stable={report['kl_stable']}, hack_rate={report['rlvr_hack_rate']:.2%})"
    )
    if not report["passed"]:
        for reason in report["failure_reasons"]:
            print(f"  FAIL: {reason}")
    if args.strict and not report["passed"]:
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="subcommand", required=True)

    # --- plan ---
    p_plan = sub.add_parser("plan", help="validate POC TypeScript LSP RLVR plan and print command")
    p_plan.add_argument("--config", type=Path, default=Path("config/code-small-moe.yaml"))
    p_plan.add_argument("--init", type=Path, default=Path("runs/poc_sft_dual_mode/weights.safetensors"))
    p_plan.add_argument("--problems", type=Path, default=Path("data/shared/rlvr/ts_lsp_train.jsonl"))
    p_plan.add_argument("--out", type=Path, default=Path("runs/poc_rlvr_ts_lsp"))
    p_plan.add_argument("--ref", type=Path, default=None)
    p_plan.add_argument("--backend", choices=("auto", "mlx", "cuda"), default="auto")
    p_plan.add_argument(
        "--tokenizer",
        choices=("auto", "m12", "qwen3", "qwen25", "olmo", "starcoder2"),
        default="m12",
    )
    p_plan.add_argument("--oracle", choices=("ts", "opengrep", "both"), default="ts")
    p_plan.add_argument("--reward-mode", choices=("graded", "binary", "hybrid"), default="hybrid")
    p_plan.add_argument(
        "--ignore-module-resolution",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    p_plan.add_argument("--hatches", choices=("superset", "directives", "none"), default="superset")
    p_plan.add_argument("--syntax-penalty", type=float, default=0.50)
    p_plan.add_argument("--hallucinated-import-penalty", type=float, default=0.45)
    p_plan.add_argument("--symbol-resolution-penalty", type=float, default=0.40)
    p_plan.add_argument("--beta", type=float, default=0.04)
    p_plan.add_argument("--track-kl", action=argparse.BooleanOptionalAction, default=True)
    p_plan.add_argument("--kl-estimator", choices=("schulman", "log_ratio"), default="schulman")
    p_plan.add_argument("--max-kl-threshold", type=float, default=0.5)
    p_plan.add_argument("--use-gspo", action=argparse.BooleanOptionalAction, default=True)
    p_plan.add_argument("--use-sapo", action=argparse.BooleanOptionalAction, default=False)
    p_plan.add_argument("--use-r3", action=argparse.BooleanOptionalAction, default=True)
    p_plan.add_argument("--dapo-filter", action=argparse.BooleanOptionalAction, default=True)
    p_plan.add_argument("--normalize-std", action=argparse.BooleanOptionalAction, default=True)
    p_plan.add_argument("--group-size", type=int, default=8)
    p_plan.add_argument("--steps", type=int, default=200)
    p_plan.add_argument("--lr", type=float, default=1e-6)
    p_plan.add_argument("--temperature", type=float, default=1.0)
    p_plan.add_argument("--top-k", type=int, default=50)
    p_plan.add_argument("--max-new-tokens", type=int, default=256)
    p_plan.add_argument("--ckpt-every", type=int, default=50)
    p_plan.add_argument("--log-every", type=int, default=10)
    p_plan.add_argument("--verifier-workers", type=int, default=4)
    p_plan.add_argument("--seed", type=int, default=0)
    p_plan.add_argument("--json-out", type=Path, default=None)
    p_plan.set_defaults(func=_cmd_plan)

    # --- build-prompts ---
    p_prompts = sub.add_parser("build-prompts", help="write clean-license TS RLVR prompt JSONL")
    p_prompts.add_argument(
        "--out", type=Path, default=Path("data/shared/rlvr/ts_lsp_train.jsonl")
    )
    p_prompts.set_defaults(func=_cmd_build_prompts)

    # --- verify ---
    p_ver = sub.add_parser("verify", help="run #425 statistical TS LSP RLVR verification gate")
    p_ver.add_argument("--config", type=Path, default=Path("config/code-small-moe.yaml"))
    p_ver.add_argument("--baseline-weights", type=Path, default=None)
    p_ver.add_argument("--rlvr-weights", type=Path, default=None)
    p_ver.add_argument("--telemetry", type=Path, default=None)
    p_ver.add_argument("--backend", choices=("auto", "mlx", "cuda"), default="auto")
    p_ver.add_argument(
        "--tokenizer",
        choices=("m12", "qwen3", "qwen25", "olmo", "starcoder2"),
        default="m12",
    )
    p_ver.add_argument("--model-id", default=None)
    p_ver.add_argument("--byte-fallback", action="store_true")
    p_ver.add_argument("--stub-model", action="store_true", help="use deterministic portable stub models")
    p_ver.add_argument(
        "--stub-rlvr-mode",
        choices=TsRlvrStubModel.VALID_MODES,
        default="rlvr_improved",
        help="RLVR stub behavior for hermetic/fault-injection verification",
    )
    p_ver.add_argument(
        "--stub-kl-spike",
        action="store_true",
        help="inject a KL threshold violation in stub mode",
    )
    p_ver.add_argument("--hatches", choices=("superset", "directives", "none"), default="superset")
    p_ver.add_argument("--alpha", type=float, default=0.05)
    p_ver.add_argument("--max-kl-threshold", type=float, default=0.5)
    p_ver.add_argument("--max-hack-rate", type=float, default=0.05)
    p_ver.add_argument("--max-degenerate-rate", type=float, default=0.05)
    p_ver.add_argument("--max-new-tokens", type=int, default=128)
    p_ver.add_argument("--temperature", type=float, default=0.0)
    p_ver.add_argument("--seed", type=int, default=0)
    p_ver.add_argument("--json-out", type=Path, default=None)
    p_ver.add_argument("--strict", action="store_true", help="exit 1 if any acceptance criterion fails")
    p_ver.set_defaults(func=_cmd_verify)

    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())

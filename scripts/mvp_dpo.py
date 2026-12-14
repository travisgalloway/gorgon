"""CLI orchestrator for MVP Post-Train DPO and Rejection Fine-Tuning (#435).

Subcommands:
  plan        Validate an `MVPDPOPlan` targeting `config/code-large-v2.yaml` and emit
              deterministic `scripts/sft.py` (RFT) and `scripts/dpo.py` (DPO) commands.
  build-data  Build clean-license ChatML response-masked DPO preference pairs and RFT
              records from `--in-trajectories` or `build_default_mvp_trajectories()`.
  verify      Compare an unaligned baseline vs. a DPO/RFT aligned policy on the clean-license
              coding & multi-turn agent dialogue benchmark, enforcing statistically significant
              preference win-rate (`p < alpha`), verbosity reduction, 100% test pass rate,
              zero circular reasoning loops, and zero syntax errors.

Examples:
  .venv/bin/python scripts/mvp_dpo.py plan --config config/code-large-v2.yaml
  .venv/bin/python scripts/mvp_dpo.py build-data --dpo-out data/shared/dpo/mvp_verified \\
      --rft-out data/shared/rft/mvp_verified --byte-fallback
  .venv/bin/python scripts/mvp_dpo.py verify --stub-model --byte-fallback --strict
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dpo_trajectories import write_mvp_dpo_and_rft_datasets
from src.data.instruct_sft import _effective_vocab_size, _load_tokenizer
from src.train.mvp_dpo import (
    DEFAULT_MVP_DPO_BENCHMARK,
    MVPDPOPlan,
    DpoStubExecutionSandbox,
    MvpDpoStubModel,
    apply_dpo_config_overrides,
    build_default_mvp_trajectories,
    evaluate_mvp_dpo_gate,
)
from src.train.verifiers.execution import SandboxedCodeVerifier


class _HybridRealPythonDpoSandbox:
    """Runs Python tasks in real `SandboxedCodeVerifier` (`pytest`) and TS via stub sandbox."""

    def __init__(self, *, timeout_s: float = 2.0, memory_limit_mb: int = 256) -> None:
        self._real = SandboxedCodeVerifier(timeout_s=timeout_s, memory_limit_mb=memory_limit_mb)
        self._stub = DpoStubExecutionSandbox()

    def _infer_language_and_runner(self, code: str, language=None, runner=None):
        return self._real._infer_language_and_runner(code, language=language, runner=runner)

    def execute_with_tests(self, code, tests, *, language="python", runner=None, timeout=None):
        lang, rn = self._infer_language_and_runner(code, language=language, runner=runner)
        if lang == "python":
            return self._real.execute_with_tests(
                code, tests, language=lang, runner=rn, timeout=timeout
            )
        return self._stub.execute_with_tests(
            code, tests, language=lang, runner=rn, timeout=timeout
        )

    def close(self) -> None:
        self._real.close()
        self._stub.close()


def _cmd_plan(args: argparse.Namespace) -> int:
    plan = MVPDPOPlan(
        config_path=args.config,
        init_checkpoint=args.init,
        dpo_data_dir=args.dpo_data,
        dpo_out_dir=args.dpo_out,
        rft_data_dir=args.rft_data,
        rft_out_dir=args.rft_out,
        backend=args.backend,
        beta=args.beta,
        base_lr=args.base_lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        grad_clip=args.grad_clip,
        rft_epochs=args.rft_epochs,
        rft_base_lr=args.rft_base_lr,
        rft_batch_size=args.rft_batch_size,
        rft_grad_accum=args.rft_grad_accum,
        seed=args.seed,
        seq_len=args.seq_len,
        rope_base=args.rope_base,
        chain_from_rft=args.chain_from_rft,
    )
    summary = plan.to_dict()
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"MVP DPO/RFT Plan (#435): config={summary['config_path']} "
        f"d_model={summary['model']['d_model']} n_layers={summary['model']['n_layers']} "
        f"experts={summary['model']['n_experts']} top_k={summary['model']['top_k']} "
        f"seq_len={summary['seq_len']} rope_base={summary['rope_base']} "
        f"beta={summary['beta']} base_lr={summary['base_lr']}"
    )
    print(f"RFT command:\n  {shlex.join(summary['rft_command'])}")
    print(f"DPO command:\n  {shlex.join(summary['dpo_command'])}")
    return 0


def _load_trajectories_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _cmd_build_data(args: argparse.Namespace) -> int:
    tok = _load_tokenizer(args.tokenizer, args.model_id, args.byte_fallback)
    if args.in_trajectories is not None:
        trajectories = _load_trajectories_jsonl(args.in_trajectories)
    else:
        trajectories = build_default_mvp_trajectories()

    result = write_mvp_dpo_and_rft_datasets(
        trajectories,
        tok,
        dpo_out_dir=args.dpo_out,
        rft_out_dir=args.rft_out,
        max_seq_len=args.max_seq_len,
        val_frac=args.val_frac,
        seed=args.seed,
        min_score_margin=args.min_score_margin,
        min_quality_score=args.min_quality_score,
        max_chars=args.max_chars,
        max_per_prompt=args.max_per_prompt,
        source=args.source,
    )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(
        f"mvp_dpo build-data: dpo(train={result['dpo']['n_train']}, val={result['dpo']['n_val']}, "
        f"dropped={result['dpo']['n_dropped_over_len']}) -> {result['dpo_out_dir']} | "
        f"rft(train={result['rft']['n_train']}, val={result['rft']['n_val']}, "
        f"dropped={result['rft']['n_dropped_over_len']}) -> {result['rft_out_dir']}"
    )
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    tok = _load_tokenizer(args.tokenizer, args.model_id, args.byte_fallback)
    to_numpy = None
    sandbox = None

    if args.stub_model:
        baseline_model = MvpDpoStubModel(tok, mode="unaligned_baseline")
        aligned_model = MvpDpoStubModel(tok, mode=args.stub_aligned_mode)
        if args.real_python_exec:
            sandbox = _HybridRealPythonDpoSandbox(
                timeout_s=args.exec_timeout_s,
                memory_limit_mb=args.exec_memory_mb,
            )
        else:
            sandbox = DpoStubExecutionSandbox()
    else:
        if args.baseline_weights is None or args.aligned_weights is None:
            raise ValueError(
                "real-model verify requires both --baseline-weights and --aligned-weights "
                "(or pass --stub-model for hermetic verification)"
            )
        from src.model.backend import get_backend
        from src.model.blocks import load_config
        from src.train.checkpoint import check_weight_keys, load_weights_dict

        cfg = apply_dpo_config_overrides(
            load_config(str(args.config)),
            seq_len=args.seq_len,
            rope_base=args.rope_base,
        )
        tok_vocab = _effective_vocab_size(tok)
        if tok_vocab is not None and tok_vocab > cfg.vocab_size:
            raise ValueError(
                f"tokenizer effective vocab_size ({tok_vocab}) exceeds model config "
                f"vocab_size ({cfg.vocab_size}); pass matching --tokenizer / --config"
            )
        backend = get_backend(args.backend)
        backend.seed(args.seed)

        baseline_model = backend.model_cls(cfg)
        b_weights = load_weights_dict(str(args.baseline_weights))
        check_weight_keys(
            b_weights,
            baseline_model._portable_state_dict(),
            where=f"--baseline-weights {args.baseline_weights}",
        )
        baseline_model._load_portable(b_weights)

        aligned_model = backend.model_cls(cfg)
        a_weights = load_weights_dict(str(args.aligned_weights))
        check_weight_keys(
            a_weights,
            aligned_model._portable_state_dict(),
            where=f"--aligned-weights {args.aligned_weights}",
        )
        aligned_model._load_portable(a_weights)
        to_numpy = backend.to_numpy
        sandbox = SandboxedCodeVerifier(
            timeout_s=args.exec_timeout_s,
            memory_limit_mb=args.exec_memory_mb,
        )

    try:
        report = evaluate_mvp_dpo_gate(
            baseline_model,
            aligned_model,
            tok,
            tasks=DEFAULT_MVP_DPO_BENCHMARK,
            sandbox=sandbox,
            to_numpy=to_numpy,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            seed=args.seed,
            alpha=args.alpha,
            min_verbosity_reduction_pct=args.min_verbosity_reduction_pct,
        )
    finally:
        if sandbox is not None and hasattr(sandbox, "close"):
            sandbox.close()

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    status = "PASS" if report["passed"] else "FAIL"
    ci_lo, ci_hi = report["bootstrap_ci_95"]
    print(
        f"mvp_dpo verify [{status}]: win_rate={report['preference_win_rate']:.2%} "
        f"(95% CI=[{ci_lo:.2%}, {ci_hi:.2%}], p={report['p_value']:.4g}), "
        f"tokens {report['baseline_mean_tokens']:.1f}->{report['aligned_mean_tokens']:.1f} "
        f"({-report['verbosity_reduction_pct']:+.1f}%), "
        f"tests={report['aligned_test_pass_rate']:.2%}, "
        f"loops={report['aligned_circular_loop_count']}, "
        f"syntax_err={report['aligned_syntax_errors']}"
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
    p_plan = sub.add_parser("plan", help="validate MVP DPO/RFT plan and print launch commands")
    p_plan.add_argument("--config", type=Path, default=Path("config/code-large-v2.yaml"))
    p_plan.add_argument(
        "--init", type=Path, default=Path("runs/mvp_rlvr_mutation_exec/weights.safetensors")
    )
    p_plan.add_argument("--dpo-data", type=Path, default=Path("data/shared/dpo/mvp_verified"))
    p_plan.add_argument("--dpo-out", type=Path, default=Path("runs/mvp_dpo_aligned"))
    p_plan.add_argument("--rft-data", type=Path, default=Path("data/shared/rft/mvp_verified"))
    p_plan.add_argument("--rft-out", type=Path, default=Path("runs/mvp_rft_aligned"))
    p_plan.add_argument("--backend", choices=("auto", "mlx", "cuda"), default="auto")
    p_plan.add_argument("--beta", type=float, default=0.1)
    p_plan.add_argument("--base-lr", type=float, default=5e-7)
    p_plan.add_argument("--epochs", type=int, default=1)
    p_plan.add_argument("--batch-size", type=int, default=2)
    p_plan.add_argument("--grad-accum", type=int, default=8)
    p_plan.add_argument("--grad-clip", type=float, default=1.0)
    p_plan.add_argument("--rft-epochs", type=int, default=1)
    p_plan.add_argument("--rft-base-lr", type=float, default=5e-6)
    p_plan.add_argument("--rft-batch-size", type=int, default=2)
    p_plan.add_argument("--rft-grad-accum", type=int, default=8)
    p_plan.add_argument("--seed", type=int, default=0)
    p_plan.add_argument("--seq-len", type=int, default=None)
    p_plan.add_argument("--rope-base", type=float, default=None)
    p_plan.add_argument(
        "--chain-from-rft", action=argparse.BooleanOptionalAction, default=True
    )
    p_plan.add_argument("--json-out", type=Path, default=None)
    p_plan.set_defaults(func=_cmd_plan)

    # --- build-data ---
    p_data = sub.add_parser(
        "build-data", help="build ChatML response-masked DPO and RFT train/val JSONL datasets"
    )
    p_data.add_argument("--in-trajectories", type=Path, default=None)
    p_data.add_argument("--dpo-out", type=Path, default=Path("data/shared/dpo/mvp_verified"))
    p_data.add_argument("--rft-out", type=Path, default=Path("data/shared/rft/mvp_verified"))
    p_data.add_argument(
        "--tokenizer",
        choices=("m12", "qwen3", "qwen25", "olmo", "starcoder2"),
        default="m12",
    )
    p_data.add_argument("--model-id", default=None)
    p_data.add_argument("--byte-fallback", action="store_true")
    p_data.add_argument("--max-seq-len", type=int, default=2048)
    p_data.add_argument("--val-frac", type=float, default=0.2)
    p_data.add_argument("--seed", type=int, default=0)
    p_data.add_argument("--min-score-margin", type=float, default=0.05)
    p_data.add_argument("--min-quality-score", type=float, default=1.2)
    p_data.add_argument("--max-chars", type=int, default=None)
    p_data.add_argument("--max-per-prompt", type=int, default=1)
    p_data.add_argument("--source", default="gorgon-cc0-mvp-trajectories")
    p_data.add_argument("--json-out", type=Path, default=None)
    p_data.set_defaults(func=_cmd_build_data)

    # --- verify ---
    p_ver = sub.add_parser(
        "verify", help="run #435 MVP DPO & rejection-FT statistical verification gate"
    )
    p_ver.add_argument("--config", type=Path, default=Path("config/code-large-v2.yaml"))
    p_ver.add_argument("--seq-len", type=int, default=None)
    p_ver.add_argument("--rope-base", type=float, default=None)
    p_ver.add_argument("--baseline-weights", type=Path, default=None)
    p_ver.add_argument("--aligned-weights", type=Path, default=None)
    p_ver.add_argument("--backend", choices=("auto", "mlx", "cuda"), default="auto")
    p_ver.add_argument(
        "--tokenizer",
        choices=("m12", "qwen3", "qwen25", "olmo", "starcoder2"),
        default="m12",
    )
    p_ver.add_argument("--model-id", default=None)
    p_ver.add_argument("--byte-fallback", action="store_true")
    p_ver.add_argument(
        "--stub-model", action="store_true", help="use deterministic portable stub models"
    )
    p_ver.add_argument(
        "--stub-aligned-mode",
        choices=MvpDpoStubModel.VALID_MODES,
        default="dpo_aligned",
        help="aligned stub behavior for hermetic/fault-injection verification",
    )
    p_ver.add_argument(
        "--real-python-exec",
        action="store_true",
        help="execute Python tasks in real sandboxed pytest subprocesses even in --stub-model mode",
    )
    p_ver.add_argument("--exec-timeout-s", type=float, default=2.0)
    p_ver.add_argument("--exec-memory-mb", type=int, default=256)
    p_ver.add_argument("--alpha", type=float, default=0.05)
    p_ver.add_argument("--min-verbosity-reduction-pct", type=float, default=10.0)
    p_ver.add_argument("--max-new-tokens", type=int, default=768)
    p_ver.add_argument("--temperature", type=float, default=0.0)
    p_ver.add_argument("--seed", type=int, default=0)
    p_ver.add_argument("--json-out", type=Path, default=None)
    p_ver.add_argument(
        "--strict", action="store_true", help="exit 1 if any acceptance criterion fails"
    )
    p_ver.set_defaults(func=_cmd_verify)

    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""POC post-train diagnostic code evaluation CLI driver (#426).

Orchestrates ``scripts/eval_code_suite.py`` across ``recall``, ``needle`` (supporting
context lengths up to 32768 tokens), ``fim``, and ``external`` (or ingests a pre-computed
``--suite-results`` JSON), pairs it with an optional MoE routing specialization report
(``--routing-report``), runs the fail-closed Small-MoE acceptance gate, and persists
``results/poc_post_train_eval.json`` with full provenance.

Examples:
    # Run live against a real local checkpoint + routing report:
    .venv/bin/python scripts/eval_poc_post_train.py \\
        --config config/code-small-moe.yaml \\
        --checkpoint runs/poc_post_train/weights.safetensors \\
        --backend cuda --tokenizer-json artifacts/tokenizer.json \\
        --suites recall,needle,fim,external \\
        --context-lens 512,1024,4096,16384,32768 \\
        --routing-report results/routing_specialization_poc.json \\
        --output results/poc_post_train_eval.json

    # Gate an existing eval_code_suite.py JSON offline with routing report:
    .venv/bin/python scripts/eval_poc_post_train.py \\
        --suite-results results/poc_code_suite.json \\
        --routing-report results/routing_specialization_poc.json \\
        --output results/poc_post_train_eval.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval.poc_post_train_eval import (
    DEFAULT_DEPTHS,
    DEFAULT_DIAGNOSTIC_SUITES,
    DEFAULT_LOCAL_CONTEXT_LENS,
    POCPostTrainEvalPlan,
    build_poc_post_train_report,
    parse_csv_floats,
    parse_csv_ints,
    parse_csv_str,
)


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--config", type=Path, default=None, help="Model config YAML")
    ap.add_argument("--checkpoint", "--weights", dest="checkpoint", type=Path, default=None,
                    help="Portable weights (.safetensors) to evaluate")
    ap.add_argument("--backend", choices=("auto", "mlx", "cuda"), default="auto")
    ap.add_argument("--stub-model", action="store_true",
                    help="Run offline determinism check with StubCausalModel (never passes quality gate)")
    ap.add_argument("--byte-tokenizer", action="store_true",
                    help="Use ByteTokenizer (vocab 256)")
    ap.add_argument("--tokenizer-json", type=Path, default=None,
                    help="Path to tokenizer.json")
    ap.add_argument("--suites", default=",".join(DEFAULT_DIAGNOSTIC_SUITES),
                    help="Comma-separated suites (default: recall,needle,fim,external)")
    ap.add_argument("--context-lens",
                    default=",".join(str(x) for x in DEFAULT_LOCAL_CONTEXT_LENS),
                    help="Needle context lengths in tokens, up to 32768 "
                         "(e.g., 512,1024,4096,16384,32768)")
    ap.add_argument("--depths", default=",".join(str(x) for x in DEFAULT_DEPTHS),
                    help="Needle depths in [0.0, 1.0]")
    ap.add_argument("--limit", type=int, default=None, help="Cap instances per suite")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--routing-report", type=Path, default=None,
                    help="Optional MoE routing specialization JSON (e.g., results/routing_specialization_poc.json)")
    ap.add_argument("--suite-results", type=Path, default=None,
                    help="Optional pre-computed scripts/eval_code_suite.py JSON to gate offline")
    ap.add_argument("--min-mrr", type=float, default=0.15,
                    help="Cross-file recall MRR threshold (default: 0.15)")
    ap.add_argument("--kill-pair", default="typescript,math",
                    help="Comma-separated domain pair for routing kill-criterion")
    ap.add_argument("--kill-threshold", type=float, default=0.90,
                    help="Routing overlap kill threshold (default: 0.90)")
    ap.add_argument("--strict", action="store_true",
                    help="Exit non-zero if acceptance gate is not PASSED")
    ap.add_argument("--output", type=Path, default=REPO_ROOT / "results/poc_post_train_eval.json",
                    help="Output report JSON path")
    ap.add_argument("--transcript", type=Path, default=None,
                    help="Optional per-instance JSONL transcript path")
    return ap.parse_args(argv)


def _format_reproducible_command(argv: Optional[List[str]] = None) -> str:
    raw = argv if argv is not None else sys.argv[1:]
    parts = [".venv/bin/python", "scripts/eval_poc_post_train.py", *raw]
    return " ".join(shlex.quote(p) for p in parts)


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)

    kill_parts = parse_csv_str(args.kill_pair)
    if len(kill_parts) != 2:
        raise SystemExit(f"--kill-pair must have exactly 2 domains, got {args.kill_pair!r}")

    try:
        plan = POCPostTrainEvalPlan(
            suites=parse_csv_str(args.suites),
            context_lens=parse_csv_ints(args.context_lens),
            depths=parse_csv_floats(args.depths),
            config_path=str(args.config) if args.config else None,
            checkpoint_path=str(args.checkpoint) if args.checkpoint else None,
            backend=args.backend,
            stub_model=bool(args.stub_model),
            byte_tokenizer=bool(args.byte_tokenizer),
            tokenizer_json=str(args.tokenizer_json) if args.tokenizer_json else None,
            limit=args.limit,
            batch_size=args.batch_size,
            seed=args.seed,
            min_mrr=args.min_mrr,
            kill_pair=(kill_parts[0], kill_parts[1]),
            kill_threshold=args.kill_threshold,
            routing_report_path=str(args.routing_report) if args.routing_report else None,
            suite_results_path=str(args.suite_results) if args.suite_results else None,
            output_path=str(args.output) if args.output else None,
            transcript_path=str(args.transcript) if args.transcript else None,
        )
        plan.validate()
    except ValueError as exc:
        raise SystemExit(f"Invalid POC post-train eval plan: {exc}") from exc

    if args.suite_results is not None:
        if not args.suite_results.exists():
            raise SystemExit(f"--suite-results file not found: {args.suite_results}")
        try:
            suite_results = json.loads(args.suite_results.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise SystemExit(f"--suite-results is not valid JSON: {exc}") from exc
        if not isinstance(suite_results, dict):
            raise SystemExit("--suite-results JSON root must be an object")
    else:
        with tempfile.TemporaryDirectory(prefix="poc_post_train_") as tmpdir:
            tmp_suite_out = Path(tmpdir) / "suite_results.json"
            cmd = plan.build_eval_code_suite_cmd(
                python_executable=sys.executable,
                script_path=REPO_ROOT / "scripts/eval_code_suite.py",
                suite_output_path=tmp_suite_out,
                transcript_path=args.transcript,
            )
            proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
            if proc.returncode != 0:
                if proc.stdout:
                    print(proc.stdout, file=sys.stderr)
                if proc.stderr:
                    print(proc.stderr, file=sys.stderr)
                raise SystemExit(f"eval_code_suite.py failed with exit code {proc.returncode}")
            suite_results = json.loads(tmp_suite_out.read_text(encoding="utf-8"))

    routing_report = None
    if args.routing_report is not None:
        if not args.routing_report.exists():
            raise SystemExit(f"--routing-report file not found: {args.routing_report}")
        try:
            routing_report = json.loads(args.routing_report.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise SystemExit(f"--routing-report is not valid JSON: {exc}") from exc
        if not isinstance(routing_report, dict):
            raise SystemExit("--routing-report JSON root must be an object")

    report = build_poc_post_train_report(
        plan,
        suite_results,
        routing_report=routing_report,
        command=_format_reproducible_command(argv),
    )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    rc = report["acceptance"]["recall_check"]
    rt = report["acceptance"]["routing_check"]
    print(
        f"[poc-post-train] gate={report['gate_status']} accepted={report['accepted']} "
        f"provenance={report['provenance_kind']} hardware_pending={report['hardware_pending']} "
        f"recall={rc['status']} (mrr={rc['mrr']}) routing={rt['status']} (overlap={rt['overlap']})"
    )
    if args.output is not None:
        print(f"[poc-post-train] wrote {args.output}")

    if args.strict and not report["accepted"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

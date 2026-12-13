"""Unified portable runner for Gorgon's decontaminated agentic eval suite (#498).

Aggregates all four 2025–2026 agentic benchmarks:
  - `mcp_atlas` (`ScaleAI/MCP-Atlas`)
  - `mcp_universe` (`Salesforce/MCP-Universe`)
  - `skillsbench` (`benchflow/skillsbench` / `benchflow/skillsbench-data`, paired)
  - `firecrawl_scrape_v1` (`firecrawl/scrape-content-dataset-v1`)

Includes an eval-only isolation self-check verifying that all four benchmarks
remain hard-excluded in `src.data.corpus_registry.FORBIDDEN_DATASETS`.

ABOVE THE SEAM — pure Python stdlib + portable modules only. Zero `mlx`, `torch`,
or `bitsandbytes` imports, and zero live-LSP tools (guarded by
`tests/test_import_guard.py`).

CLI:
    python -m src.eval.agentic_suite --fixture-only
    python -m src.eval.agentic_suite --fixture-only --json-out /tmp/agentic_report.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

from ..data.corpus_registry import (
    AGENTIC_EVAL_ONLY_DATASETS,
    check_dataset_exclusion,
)
from .mcp_eval import evaluate_mcp, load_mcp_atlas, load_mcp_universe
from .skillsbench_eval import evaluate_skillsbench, load_skillsbench
from .web_extract_eval import evaluate_web_extract, load_firecrawl_scrape_v1


ALL_BENCHMARKS: tuple[str, ...] = (
    "mcp_atlas",
    "mcp_universe",
    "skillsbench",
    "firecrawl_scrape_v1",
)


def verify_eval_only_isolation() -> dict:
    """Verify every canonical agentic benchmark is hard-excluded as `eval_only`."""
    missing: List[str] = []
    checked: Dict[str, Optional[str]] = {}
    for ds_id in AGENTIC_EVAL_ONLY_DATASETS:
        hit = check_dataset_exclusion(ds_id)
        if hit is not None and hit[0] == "eval_only":
            checked[ds_id] = hit[0]
        else:
            checked[ds_id] = hit[0] if hit is not None else None
            missing.append(ds_id)
    return {
        "verified": len(missing) == 0,
        "checked_datasets": checked,
        "missing": missing,
    }


def _headline_rate(name: str, summary: dict) -> float:
    if name == "skillsbench":
        return float(summary.get("with_skill_pass_rate", float("nan")))
    return float(summary.get("pass_rate", float("nan")))


def evaluate_agentic_suite(
    generate_fn: Callable,
    *,
    benchmarks: Optional[Sequence[str]] = None,
    fixture_only: bool = True,
    tool_executor: Optional[Callable[[str, str, dict], dict]] = None,
    verify_fn: Optional[Callable] = None,
) -> dict:
    """Run selected agentic benchmarks and return a unified JSON-serializable report."""
    selected = tuple(benchmarks) if benchmarks is not None else ALL_BENCHMARKS
    unknown = [b for b in selected if b not in ALL_BENCHMARKS]
    if unknown:
        raise ValueError(
            f"Unknown agentic benchmark(s): {unknown}. Valid: {list(ALL_BENCHMARKS)}"
        )

    bench_summaries: Dict[str, dict] = {}
    for name in selected:
        if name == "mcp_atlas":
            tasks = load_mcp_atlas(fixture_only=fixture_only)
            bench_summaries[name] = evaluate_mcp(
                tasks, generate_fn, tool_executor=tool_executor
            )
        elif name == "mcp_universe":
            tasks = load_mcp_universe(fixture_only=fixture_only)
            bench_summaries[name] = evaluate_mcp(
                tasks, generate_fn, tool_executor=tool_executor
            )
        elif name == "skillsbench":
            tasks = load_skillsbench(fixture_only=fixture_only)
            bench_summaries[name] = evaluate_skillsbench(
                tasks, generate_fn, verify_fn=verify_fn
            )
        elif name == "firecrawl_scrape_v1":
            tasks = load_firecrawl_scrape_v1(fixture_only=fixture_only)
            bench_summaries[name] = evaluate_web_extract(tasks, generate_fn)

    rates = [
        _headline_rate(name, summary)
        for name, summary in bench_summaries.items()
        if not math.isnan(_headline_rate(name, summary))
    ]
    overall_pass_rate = sum(rates) / len(rates) if rates else float("nan")
    isolation = verify_eval_only_isolation()

    return {
        "suite": "decontaminated-agentic-eval-suite",
        "fixture_only": fixture_only,
        "eval_only_isolation_verified": isolation["verified"],
        "eval_only_isolation": isolation,
        "overall_pass_rate": overall_pass_rate,
        "benchmarks": bench_summaries,
    }


def _smoke_noop_generate(messages: Sequence[dict]) -> str:
    """Minimal offline smoke callable for CLI dry-runs without a loaded model."""
    return ""


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--benchmarks",
        nargs="+",
        choices=ALL_BENCHMARKS,
        default=list(ALL_BENCHMARKS),
        help="Subset of agentic benchmarks to run (default: all four).",
    )
    ap.add_argument(
        "--fixture-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use offline synthetic fixtures (default: True).",
    )
    ap.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write the aggregated JSON report.",
    )
    args = ap.parse_args()

    report = evaluate_agentic_suite(
        _smoke_noop_generate,
        benchmarks=args.benchmarks,
        fixture_only=args.fixture_only,
    )
    payload = json.dumps(report, indent=2, sort_keys=True)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0 if report["eval_only_isolation_verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""CLI driver for clean-license multi-lab OpenRouter synthetic SFT trajectory generation (#495).

Usage (offline smoke test):
    .venv/bin/python scripts/generate_synthetic_sft.py \
        --offline-smoke --target-count 50 --max-budget-usd 1.0 \
        --build-tool-sft --byte-fallback --out-dir /tmp/gorgon-synth-smoke
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

# Ensure repo root is on sys.path when invoked as `python scripts/generate_synthetic_sft.py`
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.data.synthetic_sft import (
    DEFAULT_TEACHER_ROTATION,
    generate_synthetic_dataset,
    load_synthetic_jsonl,
)
from src.data.tool_sft import build_tool_sft
from src.runtime.sandbox import create_sandbox


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Generate and verify clean-license synthetic Agent Skills & Firecrawl SFT trajectories (#495).",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/synthetic_sft"),
        help="Output directory for verified.jsonl, telemetry.jsonl, and summary.json",
    )
    ap.add_argument(
        "--target-count",
        type=int,
        default=50,
        help="Target number of verified trajectories (default: 50; production: 30000)",
    )
    ap.add_argument(
        "--skills-ratio",
        type=float,
        default=2.0 / 3.0,
        help="Fraction of trajectories for Agent Skills track (default: 0.6667)",
    )
    ap.add_argument(
        "--abstention-ratio",
        type=float,
        default=0.20,
        help="Fraction of Agent Skills trajectories that are negative/abstention cases (default: 0.20)",
    )
    ap.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_TEACHER_ROTATION),
        help="Allowlisted OSI-permissive OpenRouter teacher model IDs to rotate across",
    )
    ap.add_argument(
        "--max-budget-usd",
        type=float,
        default=10.0,
        help="Hard cumulative USD spend cap; generation halts cleanly before overspending",
    )
    ap.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Telemetry JSONL flush cadence in attempts (default: 10)",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic RNG seed (default: 42)",
    )
    ap.add_argument(
        "--offline-smoke",
        action="store_true",
        help="Use deterministic offline fixtures and mock OpenRouter transport (zero network)",
    )
    ap.add_argument(
        "--sandbox",
        choices=("none", "local", "docker", "podman"),
        default="none",
        help="Optional execution sandbox for verifying generated code edits (default: none)",
    )
    ap.add_argument(
        "--holdout-file",
        type=Path,
        default=None,
        help="Optional holdout text/JSONL file for extra 13-gram/7-gram decontamination",
    )
    ap.add_argument(
        "--build-tool-sft",
        action="store_true",
        help="Immediately pass verified.jsonl through src.data.tool_sft.build_tool_sft",
    )
    ap.add_argument(
        "--byte-fallback",
        action="store_true",
        help="Use ByteTokenizer when --build-tool-sft is enabled (offline testing)",
    )
    ap.add_argument(
        "--tokenizer",
        choices=("m12", "qwen3", "qwen25", "olmo", "starcoder2"),
        default="qwen3",
        help="Tokenizer name for --build-tool-sft (default: qwen3)",
    )
    ap.add_argument(
        "--seq-len",
        type=int,
        default=8192,
        help="Sequence length for --build-tool-sft (default: 8192)",
    )
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)

    sandbox = None
    if args.sandbox != "none":
        sandbox = create_sandbox(args.sandbox)

    try:
        summary = generate_synthetic_dataset(
            args.out_dir,
            target_count=args.target_count,
            skills_ratio=args.skills_ratio,
            abstention_ratio=args.abstention_ratio,
            models=args.models,
            max_budget_usd=args.max_budget_usd,
            batch_size=args.batch_size,
            rng_seed=args.seed,
            offline=args.offline_smoke,
            sandbox=sandbox,
            holdout_file=args.holdout_file,
        )
    finally:
        if sandbox is not None:
            sandbox.close()

    if args.build_tool_sft:
        rows = load_synthetic_jsonl(summary["verified_path"])
        # ByteTokenizer encodes 1 token/byte (~4x denser than BPE), so scale max_seq_len accordingly.
        effective_max_seq_len = args.seq_len * 4 if args.byte_fallback else args.seq_len
        manifest = build_tool_sft(
            rows,
            args.out_dir / "tool_sft",
            tokenizer=args.tokenizer,
            seq_len=args.seq_len,
            max_seq_len=effective_max_seq_len,
            byte_fallback=args.byte_fallback,
        )
        summary["tool_sft_manifest"] = manifest
        (Path(args.out_dir) / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )

    print(
        f"synthetic_sft: accepted={summary['accepted']}/{summary['target_count']} "
        f"rejected={summary['rejected']} cost=${summary['total_cost_usd']:.6f}/"
        f"${summary['max_budget_usd']:.2f} budget_exhausted={summary['budget_exhausted']} "
        f"-> {summary['verified_path']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

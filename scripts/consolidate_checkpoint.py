#!/usr/bin/env python3
"""Consolidate a distributed or slot checkpoint into canonical baseline weights (#432).

Usage:
    python scripts/consolidate_checkpoint.py \
        --source runs/mvp/resume \
        --out runs/mvp/baseline \
        --verify-backends auto \
        --publish-uri s3://gorgon-training/baselines/mvp/
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.train.consolidate import consolidate_checkpoint
from src.train.mvp_pretrain import CompletionThresholds, MAX_MVP_TOKENS, MIN_MVP_TOKENS


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--source",
        required=True,
        help="CheckpointStore root, direct .safetensors file, or remote URI (e.g. s3://...)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output directory for canonical weights.safetensors, .config.json, and manifest",
    )
    ap.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional MambaConfig YAML path (required only if source lacks .config.json sidecar)",
    )
    ap.add_argument(
        "--verify-backends",
        default="auto",
        help="Comma-separated backends to verify ('auto', 'none', 'cuda', 'mlx', or 'cuda,mlx')",
    )
    ap.add_argument(
        "--publish-uri",
        default=None,
        help="Optional remote fsspec/R2 URI to upload the verified consolidated directory to",
    )
    ap.add_argument(
        "--metrics",
        type=Path,
        default=None,
        help="Optional completed metrics.jsonl path for #432 completion verification & manifest provenance",
    )
    ap.add_argument(
        "--require-completion",
        action="store_true",
        help="Abort consolidation and publication if --metrics fails completion verification",
    )
    ap.add_argument(
        "--min-tokens",
        type=int,
        default=MIN_MVP_TOKENS,
        help="Minimum completed token budget when verifying --metrics (default: 50B)",
    )
    ap.add_argument(
        "--max-tokens",
        type=int,
        default=MAX_MVP_TOKENS,
        help="Maximum completed token sanity bound when verifying --metrics (default: 70B; pass 0 to disable)",
    )
    ap.add_argument(
        "--decay-frac",
        type=float,
        default=0.2,
        help="Trailing WSD decay fraction expected in --metrics (default: 0.2)",
    )
    ap.add_argument(
        "--max-val-ppl",
        type=float,
        default=None,
        help="Optional target maximum final validation perplexity",
    )
    ap.add_argument(
        "--max-val-bpb",
        type=float,
        default=None,
        help="Optional target maximum final validation BPB",
    )
    ap.add_argument(
        "--swift-verify-cmd",
        default=None,
        help="Optional command string for live Swift MLX binary verification (receives weights.safetensors path)",
    )
    return ap.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)
    raw_backends = args.verify_backends.strip().lower()
    if raw_backends in ("", "none", "off"):
        backends: tuple[str, ...] = ()
    else:
        backends = tuple(b.strip() for b in raw_backends.split(",") if b.strip())

    completion_thresholds: Optional[CompletionThresholds] = None
    if args.metrics is not None:
        completion_thresholds = CompletionThresholds(
            min_tokens=args.min_tokens,
            max_tokens=None if args.max_tokens == 0 else args.max_tokens,
            decay_frac=args.decay_frac,
            max_val_perplexity=args.max_val_ppl,
            max_val_bpb=args.max_val_bpb,
        )

    try:
        swift_cmd = (
            shlex.split(args.swift_verify_cmd)
            if (args.swift_verify_cmd and args.swift_verify_cmd.strip())
            else None
        )

        manifest = consolidate_checkpoint(
            args.source,
            args.out,
            config_path=args.config,
            verify_backends=backends,
            publish_uri=args.publish_uri,
            metrics_path=args.metrics,
            completion_thresholds=completion_thresholds,
            require_completion=args.require_completion,
            swift_verify_cmd=swift_cmd,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Consolidation error: {exc}", file=sys.stderr)
        return 2
    except RuntimeError as exc:
        print(f"Consolidation verification error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

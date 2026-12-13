#!/usr/bin/env python3
"""CLI for portable annealing checkpoint souping (#490, arXiv:2501.00656).

Examples:
    python scripts/soup_checkpoints.py \
        --sources ckpt_a/weights.safetensors ckpt_b/weights.safetensors ckpt_c/weights.safetensors \
        --out out/souped

    python scripts/soup_checkpoints.py \
        --sources ckpt_a ckpt_b --weights 0.6 0.4 --out out/souped --verify-backends none
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

# Allow direct script execution (`python scripts/soup_checkpoints.py ...`) from repo root.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.train.checkpoint_soup import soup_checkpoints


def _parse_verify_backends(spec: str) -> Sequence[str]:
    norm = spec.strip().lower()
    if norm in ("", "none", "off", "false"):
        return ()
    if norm == "auto":
        return ("auto",)
    return tuple(p.strip() for p in norm.split(",") if p.strip())


def _load_val_tokens(path: Optional[str]) -> Optional[np.ndarray]:
    if not path:
        return None
    p = Path(path)
    if p.suffix == ".npy":
        return np.load(p)
    return np.fromfile(p, dtype=np.uint16).astype(np.int64)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Average 2+ safetensors checkpoints in fp32 with dtype preservation (#490)."
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        required=True,
        help="Two or more checkpoint paths (.safetensors files, CheckpointStore dirs, or URIs).",
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        default=None,
        help="Optional per-source positive weights (must sum to 1.0 unless --normalize-weights is set).",
    )
    parser.add_argument(
        "--normalize-weights",
        action="store_true",
        help="Normalize positive --weights to sum to 1.0.",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output directory for souped weights.safetensors, config sidecar, and soup_manifest.json.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional YAML config path (overrides/supplements checkpoint sidecars).",
    )
    parser.add_argument(
        "--verify-backends",
        default="auto",
        help="Backends to verify ('auto', 'none', 'cuda', 'mlx', or comma-separated).",
    )
    parser.add_argument(
        "--val-tokens",
        default=None,
        help="Optional .npy or uint16 .bin token fixture for finite val-loss verification.",
    )
    args = parser.parse_args(argv)

    manifest = soup_checkpoints(
        args.sources,
        args.out,
        weights=args.weights,
        normalize_weights=args.normalize_weights,
        config_path=args.config,
        verify_backends=_parse_verify_backends(args.verify_backends),
        val_tokens=_load_val_tokens(args.val_tokens),
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Consolidate a distributed or slot checkpoint into canonical baseline weights (#432).

Usage:
    python scripts/consolidate_checkpoint.py \
        --source runs/mvp/resume \
        --out runs/mvp/baseline \
        --verify-backends auto \
        --publish-uri s3://monica-training/baselines/mvp/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.train.consolidate import consolidate_checkpoint


def _parse_args() -> argparse.Namespace:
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
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    raw_backends = args.verify_backends.strip().lower()
    if raw_backends in ("", "none", "off"):
        backends: tuple[str, ...] = ()
    else:
        backends = tuple(b.strip() for b in raw_backends.split(",") if b.strip())

    manifest = consolidate_checkpoint(
        args.source,
        args.out,
        config_path=args.config,
        verify_backends=backends,
        publish_uri=args.publish_uri,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

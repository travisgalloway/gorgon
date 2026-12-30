"""Persistent R2 compile-cache sync for TorchInductor & Triton (#632).

ABOVE THE SEAM — pure Python stdlib + lazy `src.data.r2_sync` imports, zero
`torch` or `mlx` imports at module load time.

Eliminates the 3–8 minute `torch.compile` + Triton autotune cold-start penalty
on spot/preemptible GPU restarts by mirroring `TORCHINDUCTOR_CACHE_DIR` and
`TRITON_CACHE_DIR` under a deterministic hardware/toolchain fingerprint prefix:

    <base_uri>/<gpu_arch>-torch<ver>-triton<ver>-<config_hash>/{inductor,triton}/
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Callable, Optional

DEFAULT_INDUCTOR_CACHE_DIR = Path("/tmp/gorgon-inductor-cache")
DEFAULT_TRITON_CACHE_DIR = Path("/tmp/gorgon-triton-cache")

_SAFE_TOKEN_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _sanitize_token(raw: str) -> str:
    cleaned = _SAFE_TOKEN_RE.sub("_", str(raw).strip()).strip("._-")
    return cleaned or "unknown"


def build_compile_cache_key(
    *,
    gpu_arch: str,
    torch_version: str,
    triton_version: str,
    config_payload: dict[str, Any] | str,
) -> str:
    """Build a deterministic, URI-safe cache key from GPU arch, toolchain, and model config."""
    if isinstance(config_payload, str):
        canonical_cfg = config_payload
    else:
        canonical_cfg = json.dumps(config_payload, sort_keys=True, separators=(",", ":"), default=str)
    cfg_hash = hashlib.sha256(canonical_cfg.encode("utf-8")).hexdigest()[:12]
    arch = _sanitize_token(gpu_arch)
    t_ver = _sanitize_token(torch_version)
    tr_ver = _sanitize_token(triton_version)
    return f"{arch}-torch{t_ver}-triton{tr_ver}-{cfg_hash}"


def resolve_compile_cache_dirs(
    *,
    inductor_dir: Optional[Path | str] = None,
    triton_dir: Optional[Path | str] = None,
) -> dict[str, Path]:
    """Resolve and create local TorchInductor and Triton cache directories."""
    ind = Path(
        inductor_dir
        if inductor_dir is not None
        else os.environ.get("TORCHINDUCTOR_CACHE_DIR", str(DEFAULT_INDUCTOR_CACHE_DIR))
    )
    tri = Path(
        triton_dir
        if triton_dir is not None
        else os.environ.get("TRITON_CACHE_DIR", str(DEFAULT_TRITON_CACHE_DIR))
    )
    ind.mkdir(parents=True, exist_ok=True)
    tri.mkdir(parents=True, exist_ok=True)
    return {"inductor": ind, "triton": tri}


def _join_uri(base_uri: str, *parts: str) -> str:
    root = str(base_uri).rstrip("/")
    suffix = "/".join(p.strip("/") for p in parts if p.strip("/"))
    return f"{root}/{suffix}" if suffix else root


def _dir_has_files(path: Path) -> bool:
    if not path.is_dir():
        return False
    for _, _, filenames in os.walk(path):
        if filenames:
            return True
    return False


def restore_compile_cache_from_r2(
    base_uri: str,
    cache_key: str,
    *,
    inductor_dir: Optional[Path | str] = None,
    triton_dir: Optional[Path | str] = None,
    download_fn: Optional[Callable[[str, Path], list[Path]]] = None,
    warn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Best-effort restore of TorchInductor and Triton caches from R2/fsspec.

    Never raises on missing remote prefixes or transient network failures so
    training can proceed with cold compilation and populate the cache afterward.
    """
    dirs = resolve_compile_cache_dirs(inductor_dir=inductor_dir, triton_dir=triton_dir)
    if download_fn is None:
        from .r2_sync import download_dir

        download_fn = download_dir

    restored_files: dict[str, int] = {}
    errors: dict[str, str] = {}
    for name, local_dir in dirs.items():
        src_uri = _join_uri(base_uri, cache_key, name)
        try:
            files = download_fn(src_uri, local_dir)
            restored_files[name] = len(files) if files is not None else 0
        except Exception as exc:  # noqa: BLE001 — degrade gracefully on missing/unreachable cache
            restored_files[name] = 0
            errors[name] = f"{type(exc).__name__}: {exc}"
            warn(f"[compile-cache] restore skipped for {name} ({src_uri}): {errors[name]}")

    return {
        "cache_key": cache_key,
        "restored_files": restored_files,
        "restored": any(v > 0 for v in restored_files.values()),
        "errors": errors,
    }


def upload_compile_cache_to_r2(
    base_uri: str,
    cache_key: str,
    *,
    inductor_dir: Optional[Path | str] = None,
    triton_dir: Optional[Path | str] = None,
    upload_fn: Optional[Callable[[Path, str], list[str]]] = None,
    warn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Best-effort upload of non-empty local TorchInductor and Triton caches to R2/fsspec."""
    dirs = resolve_compile_cache_dirs(inductor_dir=inductor_dir, triton_dir=triton_dir)
    if upload_fn is None:
        from .r2_sync import upload_dir

        upload_fn = upload_dir

    uploaded_files: dict[str, int] = {}
    errors: dict[str, str] = {}
    for name, local_dir in dirs.items():
        if not _dir_has_files(local_dir):
            uploaded_files[name] = 0
            continue
        dst_uri = _join_uri(base_uri, cache_key, name)
        try:
            files = upload_fn(local_dir, dst_uri)
            uploaded_files[name] = len(files) if files is not None else 0
        except Exception as exc:  # noqa: BLE001 — non-fatal cache upload failure
            uploaded_files[name] = 0
            errors[name] = f"{type(exc).__name__}: {exc}"
            warn(f"[compile-cache] upload failed for {name} ({dst_uri}): {errors[name]}")

    return {
        "cache_key": cache_key,
        "uploaded_files": uploaded_files,
        "uploaded": any(v > 0 for v in uploaded_files.values()),
        "errors": errors,
    }

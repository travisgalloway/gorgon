"""Sync a locally-built artifact tree to/from object storage (#80).

The corpus/teacher/checkpoint builders all write **local directory trees** (cleaned Parquet,
tokenized `.bin`/`.bounds`/`manifest.json`, ...). This module is the thin, isolated seam that
pushes one of those trees to a durable S3-compatible store — **Cloudflare R2** for us — and pulls
it back on a compute host. It is the runbook's "build locally, then sync results to durable
storage" step (docs/infrastructure.md): nothing in the hot data path changes; the few large
shards are simply mirrored under the same `src/data/storage.py` prefix on R2.

Addressing is storage-URI agnostic (the `corpus.py` writers already are): `file://` / bare paths
resolve to the local FS, `s3://bucket/prefix` resolves to R2 via `s3fs`. Cloudflare R2 credentials
and endpoint are read from `R2_ACCESS_KEY_ID` / `R2_SECRET_ACCESS_KEY` / `R2_ENDPOINT_URL_S3` /
`R2_DEFAULT_REGION` (falling back to legacy `AWS_*` vars only when `R2_*` vars are unset, keeping
`AWS_*` isolated for Software Heritage S3 — see `.env.example`).

ABOVE THE SEAM — no `mlx`/`torch`. `fsspec`/`s3fs` are imported LAZILY inside the functions, so
importing this module stays cheap and the seam guard (tests/test_import_guard.py) needs nothing
extra.

CLI:
    set -a; . ./.env; set +a                          # load HF/R2 secrets into the env
    python -m src.data.r2_sync up   data/poc-distill   s3://gorgon/poc-distill
    python -m src.data.r2_sync down s3://gorgon/poc-distill   data/poc-distill
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, List, Optional

#: Default Cloudflare R2 prefix for MVP pretraining checkpoints (#431).
DEFAULT_R2_CKPT_URI = "s3://gorgon-training/ckpt/mvp/"

#: Environment variables that hold the R2 S3 endpoint, in precedence order.
#: `R2_*` variables take priority so `AWS_*` remains isolated for AWS S3 (Software Heritage).
_R2_ENDPOINT_ENV = ("R2_ENDPOINT_URL_S3", "R2_ENDPOINT")
_AWS_ENDPOINT_ENV = ("AWS_ENDPOINT_URL_S3", "AWS_ENDPOINT_URL")
_ENDPOINT_ENV = _R2_ENDPOINT_ENV + _AWS_ENDPOINT_ENV

#: Basenames treated as commit/pointer markers and uploaded only after all payload files succeed.
#: Ordered by publication precedence so `LATEST` is always written very last (#440).
_POINTER_FILENAMES = (
    "manifest.json",
    "consolidation_manifest.json",
    "dcp_meta.json",
    "COMMIT",
    "LATEST",
)


def _has_r2_credentials() -> bool:
    """Return True when either `R2_ACCESS_KEY_ID` or `R2_SECRET_ACCESS_KEY` is non-empty."""
    return bool(os.environ.get("R2_ACCESS_KEY_ID") or os.environ.get("R2_SECRET_ACCESS_KEY"))


def r2_endpoint() -> str | None:
    """The configured R2/S3 endpoint URL from the environment, or None (then s3fs hits AWS).

    Falls back to `AWS_ENDPOINT_URL_S3` / `AWS_ENDPOINT_URL` only when BOTH
    `R2_ACCESS_KEY_ID` and `R2_SECRET_ACCESS_KEY` are unset, so R2 credentials are never
    sent to an AWS endpoint by accident.
    """
    for var in _R2_ENDPOINT_ENV:
        val = os.environ.get(var)
        if val:
            return val
    if _has_r2_credentials():
        return None
    for var in _AWS_ENDPOINT_ENV:
        val = os.environ.get(var)
        if val:
            return val
    return None


def r2_storage_options(endpoint_url: str | None = None) -> dict[str, Any]:
    """Build fsspec/s3fs storage options for Cloudflare R2.

    Uses `R2_ACCESS_KEY_ID` / `R2_SECRET_ACCESS_KEY` when set, falling back to
    `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` only when both `R2_*` credential vars
    are unset. Uses `R2_DEFAULT_REGION` (defaulting to `"auto"` when an R2 endpoint is
    configured) and omits empty/None entries cleanly.
    """
    endpoint = endpoint_url if endpoint_url is not None else r2_endpoint()
    r2_key = os.environ.get("R2_ACCESS_KEY_ID")
    r2_secret = os.environ.get("R2_SECRET_ACCESS_KEY")
    if r2_key or r2_secret:
        key = r2_key or ""
        secret = r2_secret or ""
    else:
        key = os.environ.get("AWS_ACCESS_KEY_ID") or ""
        secret = os.environ.get("AWS_SECRET_ACCESS_KEY") or ""

    opts: dict[str, Any] = {}
    if key:
        opts["key"] = key
    if secret:
        opts["secret"] = secret

    region = os.environ.get("R2_DEFAULT_REGION") or ("auto" if endpoint else "")
    client_kwargs: dict[str, Any] = {}
    if endpoint:
        client_kwargs["endpoint_url"] = endpoint
    if region:
        client_kwargs["region_name"] = region
    if client_kwargs:
        opts["client_kwargs"] = client_kwargs
    return opts


def r2_boto3_client(endpoint_url: str | None = None):
    """Return a boto3 S3 client configured for Cloudflare R2 (`R2_*` env vars)."""
    import boto3

    opts = r2_storage_options(endpoint_url=endpoint_url)
    client_kwargs = dict(opts.get("client_kwargs") or {})
    kwargs: dict[str, Any] = {
        "region_name": client_kwargs.get("region_name") or "auto",
    }
    if opts.get("key"):
        kwargs["aws_access_key_id"] = opts["key"]
    if opts.get("secret"):
        kwargs["aws_secret_access_key"] = opts["secret"]
    if client_kwargs.get("endpoint_url"):
        kwargs["endpoint_url"] = client_kwargs["endpoint_url"]
    return boto3.client("s3", **kwargs)


def _is_s3_uri(uri: Any) -> bool:
    """Return True when `uri` targets an `s3://` object-store prefix."""
    return str(uri).startswith("s3://")


def _rust_io_disabled() -> bool:
    """Return True when `GORGON_DISABLE_RUST_IO` explicitly disables `gorgon_io`."""
    raw = os.environ.get("GORGON_DISABLE_RUST_IO", "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def _try_import_gorgon_io():
    """Lazily import the optional `gorgon_io` Rust accelerator unless disabled.

    Returns the `gorgon_io` module when installed and enabled, or `None` when
    `GORGON_DISABLE_RUST_IO=1` is set or the wheel is not installed.
    """
    if _rust_io_disabled():
        return None
    try:
        import gorgon_io  # type: ignore[import-not-found]

        return gorgon_io
    except ImportError:
        return None


def _inactive_slot_name(local_dir: Path) -> Optional[str]:
    """Return the inactive checkpoint slot (`slot-a` or `slot-b`) from `local_dir/LATEST`, if any."""
    latest_path = local_dir / "LATEST"
    if not latest_path.is_file():
        return None
    try:
        slot = latest_path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if slot == "slot-a":
        return "slot-b"
    if slot == "slot-b":
        return "slot-a"
    return None


def _fs_for(uri):
    """Resolve an fsspec URI to (filesystem, path). For `s3://` inject R2 credentials and
    endpoint via `r2_storage_options()`; everything else (bare paths, `file://`, `memory://`)
    resolves with no extra options."""
    import fsspec

    opts: dict[str, Any] = {}
    if _is_s3_uri(uri):
        opts = r2_storage_options()
    return fsspec.core.url_to_fs(str(uri), **opts)


def _relpath(remote: str, root: str) -> str:
    """`remote` with the `root` prefix stripped, as a clean relative posix path."""
    rel = remote[len(root):] if remote.startswith(root) else remote
    return rel.lstrip("/")


def upload_dir(
    local_dir,
    dst_uri,
    *,
    active_slot_only: bool = False,
    max_workers: int = 8,
) -> List[str]:
    """Mirror every file under local `local_dir` to `dst_uri` (a directory prefix on any fsspec
    backend), preserving the relative tree. Returns the destination paths written, in order.

    Two-phase atomic ordering (#440): all non-pointer payload files are uploaded first;
    pointer/commit markers (`manifest.json`, `consolidation_manifest.json`, `dcp_meta.json`,
    `COMMIT`, `LATEST`) are uploaded sequentially only after every payload upload succeeds,
    with `LATEST` always last. `.tmp-*` staging artifacts are skipped. When
    `active_slot_only=True` and `local_dir/LATEST` names `slot-a` or `slot-b`, files under
    the inactive slot are skipped.

    For `s3://` URIs, automatically accelerates uploads via the optional `gorgon_io` Rust
    extension (#609) unless `GORGON_DISABLE_RUST_IO=1` is set; non-`s3://` URIs (`memory://`,
    `file://`, local paths) always use the pure-Python `fsspec` path."""
    local_dir = Path(local_dir)
    if not local_dir.is_dir():
        raise NotADirectoryError(f"{local_dir} is not a directory")

    if _is_s3_uri(dst_uri):
        rust_io = _try_import_gorgon_io()
        if rust_io is not None:
            return list(
                rust_io.upload_dir(
                    str(local_dir),
                    str(dst_uri),
                    active_slot_only=bool(active_slot_only),
                )
            )

    fs, root = _fs_for(dst_uri)
    root = root.rstrip("/")
    inactive_slot = _inactive_slot_name(local_dir) if active_slot_only else None

    all_files = sorted(
        (
            p for p in local_dir.rglob("*")
            if p.is_file()
            and not any(part.startswith(".tmp-") for part in p.relative_to(local_dir).parts)
            and (inactive_slot is None or p.relative_to(local_dir).parts[0] != inactive_slot)
        ),
        key=lambda p: p.relative_to(local_dir).as_posix(),
    )
    pointer_rank = {name: idx for idx, name in enumerate(_POINTER_FILENAMES)}
    payload_files = [p for p in all_files if p.name not in pointer_rank]
    pointer_files = sorted(
        (p for p in all_files if p.name in pointer_rank),
        key=lambda p: (
            pointer_rank[p.name],
            -len(p.relative_to(local_dir).parts),
            p.relative_to(local_dir).as_posix(),
        ),
    )

    # Pre-create parent directories once before parallel payload upload.
    parent_dirs = sorted(
        {f"{root}/{p.relative_to(local_dir).as_posix()}".rsplit("/", 1)[0] for p in payload_files + pointer_files}
    )
    for parent in parent_dirs:
        fs.makedirs(parent, exist_ok=True)

    def _put_one(p: Path) -> str:
        rel = p.relative_to(local_dir).as_posix()
        remote = f"{root}/{rel}"
        fs.put_file(str(p), remote)
        return remote

    written: List[str] = []
    if len(payload_files) > 1 and max_workers > 1:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(payload_files))) as pool:
            written.extend(pool.map(_put_one, payload_files))
    else:
        for p in payload_files:
            written.append(_put_one(p))

    for p in pointer_files:
        written.append(_put_one(p))
    return written


def sync_checkpoint_to_r2(
    local_dir: Path | str,
    dst_uri: str,
    *,
    active_slot_only: bool = False,
    max_retries: int = 3,
    retry_backoff_seconds: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> List[str]:
    """Synchronously mirror a local checkpoint directory to R2/fsspec with atomic ordering and retries.

    Delegates to `upload_dir` (two-phase payload-first, `LATEST`/pointer-last publication)
    with bounded exponential backoff so preemption/EXIT-trap flushes survive transient
    object-store errors.
    """
    if not isinstance(dst_uri, str) or not dst_uri.strip():
        raise ValueError("dst_uri must be a non-empty URI")
    local_path = Path(local_dir)
    if not local_path.is_dir():
        raise NotADirectoryError(f"{local_path} is not a directory")
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise ValueError(f"max_retries must be an int >= 0, got {max_retries!r}")
    if (
        isinstance(retry_backoff_seconds, bool)
        or not isinstance(retry_backoff_seconds, (int, float))
        or not math.isfinite(float(retry_backoff_seconds))
        or float(retry_backoff_seconds) < 0.0
    ):
        raise ValueError(
            f"retry_backoff_seconds must be finite and >= 0, got {retry_backoff_seconds!r}"
        )

    last_exc: Optional[BaseException] = None
    for attempt in range(max_retries + 1):
        try:
            if active_slot_only:
                return upload_dir(local_path, dst_uri.strip(), active_slot_only=True)
            return upload_dir(local_path, dst_uri.strip())
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt >= max_retries:
                raise
            delay = float(retry_backoff_seconds) * (2 ** attempt)
            if delay > 0.0:
                sleep_fn(delay)
    assert last_exc is not None
    raise last_exc


def download_dir(src_uri, local_dir) -> List[str]:
    """Pull every file under `src_uri` (a directory prefix on any fsspec backend) to local
    `local_dir`, preserving the relative tree. Reverses `upload_dir`; returns the local paths.

    For `s3://` URIs, automatically accelerates downloads via `gorgon_io` (#609) unless
    `GORGON_DISABLE_RUST_IO=1` is set."""
    if _is_s3_uri(src_uri):
        rust_io = _try_import_gorgon_io()
        if rust_io is not None:
            return list(rust_io.download_dir(str(src_uri), str(local_dir)))

    fs, root = _fs_for(src_uri)
    root = root.rstrip("/")
    local_dir = Path(local_dir)
    got: List[str] = []
    for remote in sorted(fs.find(root)):           # files only, recursive
        dst = local_dir / _relpath(remote, root)
        dst.parent.mkdir(parents=True, exist_ok=True)
        fs.get_file(remote, str(dst))
        got.append(str(dst))
    return got


def download_dir_if_exists(src_uri, local_dir) -> List[str]:
    """Download `src_uri` to `local_dir` if the remote prefix exists and is non-empty.

    Returns the list of downloaded local paths, or `[]` when the remote prefix does
    not exist yet (e.g. fresh training run with `--r2-ckpt-uri` before step 1).
    """
    if _is_s3_uri(src_uri):
        rust_io = _try_import_gorgon_io()
        if rust_io is not None:
            try:
                return list(rust_io.download_dir(str(src_uri), str(local_dir)))
            except FileNotFoundError:
                return []

    fs, root = _fs_for(src_uri)
    root = root.rstrip("/")
    if not fs.exists(root):
        return []
    try:
        remotes = sorted(fs.find(root))
    except FileNotFoundError:
        return []
    if not remotes:
        return []
    local_dir = Path(local_dir)
    got: List[str] = []
    for remote in remotes:
        dst = local_dir / _relpath(remote, root)
        dst.parent.mkdir(parents=True, exist_ok=True)
        fs.get_file(remote, str(dst))
        got.append(str(dst))
    return got


def sha256_file(path: Path | str, chunk_size: int = 1 << 20) -> str:
    """Compute hex SHA-256 digest of a file in streaming chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def upload_json_atomic(payload: dict[str, Any], dst_uri: str) -> str:
    """Serialize `payload` to a local temporary JSON file and upload to `dst_uri`."""
    fs, remote = _fs_for(dst_uri)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp-r2json-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            f.flush()
        if "/" in remote:
            parent = remote.rsplit("/", 1)[0]
            if parent:
                fs.makedirs(parent, exist_ok=True)
        fs.put_file(tmp_path, remote)
        return remote
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def read_json_if_exists(src_uri: str) -> Optional[dict[str, Any]]:
    """Read and parse a JSON object from `src_uri`, returning `None` if absent."""
    fs, remote = _fs_for(src_uri)
    if not fs.exists(remote):
        return None
    try:
        with fs.open(remote, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return None
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object at {src_uri}, got {type(data).__name__}")
    return data


def _atomic_write_text_local(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-", suffix=".swap")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def inspect_remote_checkpoint(ckpt_uri: str) -> dict[str, Any]:
    """Inspect a remote CheckpointStore prefix (`LATEST` -> active slot + artifact availability)."""
    fs, root = _fs_for(ckpt_uri)
    root = root.rstrip("/")
    latest_remote = f"{root}/LATEST"
    if not fs.exists(latest_remote):
        raise FileNotFoundError(f"Remote LATEST pointer not found: {latest_remote}")
    with fs.open(latest_remote, "r", encoding="utf-8") as f:
        slot = f.read().strip()
    if slot not in ("slot-a", "slot-b"):
        raise ValueError(
            f"Invalid remote LATEST slot {slot!r} at {latest_remote}; expected 'slot-a' or 'slot-b'"
        )

    weights_remote = f"{root}/{slot}/weights.safetensors"
    config_remote = f"{root}/{slot}/weights.safetensors.config.json"
    meta_remote = f"{root}/{slot}/resume_meta.json"
    has_weights = bool(fs.exists(weights_remote))
    has_config = bool(fs.exists(config_remote))
    has_meta = bool(fs.exists(meta_remote))

    step: Optional[int] = None
    if has_meta:
        try:
            with fs.open(meta_remote, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Corrupted remote resume_meta.json at {meta_remote}: {exc}") from exc
        if isinstance(meta, dict) and meta.get("step") is not None:
            raw_step = meta["step"]
            if (
                isinstance(raw_step, bool)
                or not isinstance(raw_step, (int, float))
                or not math.isfinite(raw_step)
            ):
                raise ValueError(
                    f"Invalid step value {raw_step!r} in remote resume_meta.json at {meta_remote}"
                )
            step = int(raw_step)

    return {
        "ckpt_uri": str(ckpt_uri),
        "slot": slot,
        "step": step,
        "weights_remote": weights_remote,
        "config_remote": config_remote,
        "meta_remote": meta_remote,
        "has_weights": has_weights,
        "has_config": has_config,
        "has_meta": has_meta,
    }


def fetch_latest_weights(ckpt_uri: str, local_dir: Path | str) -> dict[str, Any]:
    """Stream ONLY the live slot's portable weights, config sidecar, and resume_meta.json.

    Skips the inactive slot and any DCP optimizer shard files so downstream evaluation
    suites can pull portable weights cheaply without downloading multi-GB optimizer state.
    """
    info = inspect_remote_checkpoint(ckpt_uri)
    if not info["has_weights"]:
        raise FileNotFoundError(
            f"Remote live slot {info['slot']!r} is missing weights.safetensors: {info['weights_remote']}"
        )

    fs, _ = _fs_for(ckpt_uri)
    local_root = Path(local_dir)
    slot_dir = local_root / info["slot"]
    slot_dir.mkdir(parents=True, exist_ok=True)

    weights_path = slot_dir / "weights.safetensors"
    fs.get_file(info["weights_remote"], str(weights_path))
    downloaded_files: List[str] = [str(weights_path)]

    config_file = slot_dir / "weights.safetensors.config.json"
    config_path: Optional[Path] = None
    if info["has_config"]:
        config_path = config_file
        fs.get_file(info["config_remote"], str(config_path))
        downloaded_files.append(str(config_path))
    else:
        config_file.unlink(missing_ok=True)

    meta_file = slot_dir / "resume_meta.json"
    meta_path: Optional[Path] = None
    if info["has_meta"]:
        meta_path = meta_file
        fs.get_file(info["meta_remote"], str(meta_path))
        downloaded_files.append(str(meta_path))
    else:
        meta_file.unlink(missing_ok=True)

    _atomic_write_text_local(local_root / "LATEST", f"{info['slot']}\n")

    return {
        "slot": info["slot"],
        "step": info["step"],
        "weights_path": str(weights_path),
        "config_path": str(config_path) if config_path is not None else None,
        "meta_path": str(meta_path) if meta_path is not None else None,
        "downloaded_files": downloaded_files,
    }


def verify_remote_checkpoint(
    ckpt_uri: str,
    local_dir: Optional[Path | str] = None,
    *,
    expected_keys: Optional[dict[str, Any]] = None,
    require_config: bool = True,
) -> dict[str, Any]:
    """Fetch and verify the live slot's portable weights from a remote checkpoint prefix.

    Validates `LATEST` -> active slot, `MambaConfig` sidecar (when `require_config=True`),
    non-empty tensor set, 100% finite floating-point tensors, optional `check_weight_keys`,
    and returns SHA-256 digests and tensor/parameter counts.
    """
    import numpy as np
    from ..train.checkpoint import check_weight_keys, load_config_sidecar, load_weights_dict

    tmp_ctx = tempfile.TemporaryDirectory(prefix="gorgon-verify-ckpt-") if local_dir is None else None
    try:
        work_dir = Path(tmp_ctx.name) if tmp_ctx is not None else Path(local_dir)
        fetched = fetch_latest_weights(ckpt_uri, work_dir)
        weights_path = fetched["weights_path"]
        config_path = fetched["config_path"]

        if require_config:
            if config_path is None:
                raise FileNotFoundError(
                    f"Missing config sidecar for remote checkpoint {ckpt_uri} (slot={fetched['slot']})"
                )
            try:
                cfg = load_config_sidecar(weights_path)
            except (ValueError, TypeError, AttributeError) as exc:
                raise ValueError(
                    f"Invalid config sidecar for remote checkpoint {ckpt_uri} "
                    f"(slot={fetched['slot']}): {exc}"
                ) from exc
            if cfg is None:
                raise FileNotFoundError(
                    f"Missing config sidecar for remote checkpoint {ckpt_uri} (slot={fetched['slot']})"
                )

        try:
            weights = load_weights_dict(weights_path)
        except (FileNotFoundError, ValueError):
            raise
        except Exception as exc:  # noqa: BLE001
            raise ValueError(
                f"Corrupted weights.safetensors for remote checkpoint {ckpt_uri} "
                f"(slot={fetched['slot']}): {exc}"
            ) from exc
        if not weights:
            raise ValueError(
                f"Remote checkpoint {ckpt_uri} (slot={fetched['slot']}) contains no tensors"
            )

        total_params = 0
        for key, arr in weights.items():
            np_arr = np.asarray(arr)
            total_params += int(np_arr.size)
            if np.issubdtype(np_arr.dtype, np.floating) and not np.all(np.isfinite(np_arr)):
                raise ValueError(
                    f"Non-finite values (NaN/Inf) detected in remote checkpoint tensor {key!r} "
                    f"at {ckpt_uri} (slot={fetched['slot']})"
                )

        if expected_keys is not None:
            check_weight_keys(weights, expected_keys, where=f"remote:{ckpt_uri}")

        weights_sha256 = sha256_file(weights_path)
        config_sha256 = sha256_file(config_path) if config_path is not None else None

        return {
            "slot": fetched["slot"],
            "step": fetched["step"],
            "n_tensors": len(weights),
            "total_params": total_params,
            "weights_sha256": weights_sha256,
            "config_sha256": config_sha256,
            "weights_path": weights_path if local_dir is not None else None,
            "config_path": config_path if local_dir is not None else None,
        }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def verify_shard_manifest(shard_dir: Path | str) -> dict:
    """Verify every shard listed in `<shard_dir>/manifest.json` before GPU launch (#430).

    Checks that `manifest.json` exists, every listed `<name>.bin` file exists with
    matching `size_bytes` and `sha256` (when recorded in the manifest), and every
    recorded `bounds_sha256` matches `<name>.bounds`. Raises `FileNotFoundError` or
    `ValueError` on any missing or corrupted file.
    """
    root = Path(shard_dir)
    mf_path = root / "manifest.json"
    if not mf_path.is_file():
        raise FileNotFoundError(f"Shard manifest not found: {mf_path}")
    manifest = json.loads(mf_path.read_text(encoding="utf-8"))
    shards = manifest.get("shards")
    if not isinstance(shards, list) or not shards:
        raise ValueError(f"Manifest {mf_path} contains no shard entries")

    total_tokens = 0
    total_bytes = 0
    verified_checksums = 0
    for entry in shards:
        name = entry.get("name")
        if not name:
            raise ValueError(f"Manifest {mf_path} has shard entry without 'name': {entry}")
        bin_path = root / f"{name}.bin"
        if not bin_path.is_file():
            raise FileNotFoundError(f"Missing shard binary: {bin_path}")
        actual_size = bin_path.stat().st_size
        expected_size = entry.get("size_bytes")
        if expected_size is not None and actual_size != int(expected_size):
            raise ValueError(
                f"Shard {bin_path.name} size mismatch: expected {expected_size} bytes, got {actual_size}"
            )
        expected_sha = entry.get("sha256")
        if expected_sha is not None:
            actual_sha = sha256_file(bin_path)
            if actual_sha != expected_sha:
                raise ValueError(
                    f"Shard {bin_path.name} SHA-256 mismatch: expected {expected_sha}, got {actual_sha}"
                )
            verified_checksums += 1

        expected_bounds_sha = entry.get("bounds_sha256")
        if expected_bounds_sha is not None:
            bounds_path = root / f"{name}.bounds"
            if not bounds_path.is_file():
                raise FileNotFoundError(f"Missing shard bounds sidecar: {bounds_path}")
            actual_bounds_sha = sha256_file(bounds_path)
            if actual_bounds_sha != expected_bounds_sha:
                raise ValueError(
                    f"Shard {bounds_path.name} SHA-256 mismatch: "
                    f"expected {expected_bounds_sha}, got {actual_bounds_sha}"
                )

        total_tokens += int(entry.get("n_tokens", 0))
        total_bytes += actual_size

    return {
        "n_shards": len(shards),
        "total_tokens": total_tokens,
        "total_bytes": total_bytes,
        "verified_checksums": verified_checksums,
    }


class BackgroundCheckpointSync:
    """Non-blocking background checkpoint uploader with coalescing, retry/backoff, and telemetry (#431).

    Submits local checkpoint directories to `upload_dir` (two-phase atomic `LATEST`-last
    ordering) on a single daemon worker thread. If multiple sync requests arrive while an
    upload is already in flight, intermediate requests coalesce so only the newest snapshot
    runs next. Transient upload failures are retried with bounded exponential backoff; any
    unrecoverable exception is captured and re-raised on `check_error()`, `wait_idle()`,
    the next `submit()`, or `close(drain=True)`.
    """

    def __init__(
        self,
        dst_uri: str,
        *,
        upload_fn: Optional[Callable[[Path | str, str], List[str]]] = None,
        active_slot_only: bool = True,
        max_retries: int = 3,
        retry_backoff_seconds: float = 1.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError(f"max_retries must be an int >= 0, got {max_retries!r}")
        if (
            isinstance(retry_backoff_seconds, bool)
            or not isinstance(retry_backoff_seconds, (int, float))
            or not math.isfinite(float(retry_backoff_seconds))
            or float(retry_backoff_seconds) < 0.0
        ):
            raise ValueError(
                f"retry_backoff_seconds must be finite and >= 0, got {retry_backoff_seconds!r}"
            )

        self.dst_uri = str(dst_uri)
        self._upload_fn = (
            upload_fn
            if upload_fn is not None
            else (lambda src, dst: upload_dir(src, dst, active_slot_only=active_slot_only))
        )
        self.max_retries = max_retries
        self.retry_backoff_seconds = float(retry_backoff_seconds)
        self._sleep_fn = sleep_fn
        self._wall_clock = wall_clock
        self._cond = threading.Condition()
        self._pending: Optional[Path] = None
        self._in_flight: bool = False
        self._closed: bool = False
        self._drain: bool = True
        self._error: Optional[BaseException] = None
        self.completed_uploads: int = 0
        self.failed_uploads: int = 0
        self.retry_count: int = 0
        self.last_sync_timestamp: Optional[float] = None
        self.last_error: Optional[str] = None
        self._thread = threading.Thread(
            target=self._worker,
            name="r2-checkpoint-sync",
            daemon=True,
        )
        self._thread.start()

    def _worker(self) -> None:
        while True:
            with self._cond:
                while self._pending is None and not self._closed:
                    self._cond.wait()
                if self._pending is None and self._closed:
                    return
                target = self._pending
                self._pending = None
                self._in_flight = True
            try:
                assert target is not None
                for attempt in range(self.max_retries + 1):
                    try:
                        self._upload_fn(target, self.dst_uri)
                        with self._cond:
                            self.completed_uploads += 1
                            self.last_sync_timestamp = self._wall_clock()
                            if self._error is None:
                                self.last_error = None
                        break
                    except BaseException as exc:  # noqa: BLE001
                        with self._cond:
                            abort_now = self._closed and not self._drain
                            if attempt < self.max_retries and not abort_now:
                                self.retry_count += 1
                                self.last_error = f"{type(exc).__name__}: {exc}"
                                do_retry = True
                            else:
                                self.failed_uploads += 1
                                if self._error is None:
                                    self._error = exc
                                self.last_error = f"{type(exc).__name__}: {exc}"
                                do_retry = False
                        if do_retry:
                            delay = self.retry_backoff_seconds * (2 ** attempt)
                            if self._sleep_fn is time.sleep:
                                deadline = time.monotonic() + delay
                                with self._cond:
                                    while not (self._closed and not self._drain):
                                        remaining = deadline - time.monotonic()
                                        if remaining <= 0.0:
                                            break
                                        self._cond.wait(timeout=remaining)
                                    if self._closed and not self._drain:
                                        self.failed_uploads += 1
                                        if self._error is None:
                                            self._error = exc
                                        break
                            else:
                                self._sleep_fn(delay)
                                with self._cond:
                                    if self._closed and not self._drain:
                                        self.failed_uploads += 1
                                        if self._error is None:
                                            self._error = exc
                                        break
                            continue
                        break
            finally:
                with self._cond:
                    self._in_flight = False
                    self._cond.notify_all()

    def status(self) -> dict[str, Any]:
        """Return a thread-safe snapshot of background sync telemetry."""
        with self._cond:
            return {
                "dst_uri": self.dst_uri,
                "completed_uploads": self.completed_uploads,
                "failed_uploads": self.failed_uploads,
                "retry_count": self.retry_count,
                "in_flight": self._in_flight,
                "has_pending": self._pending is not None,
                "last_sync_timestamp": self.last_sync_timestamp,
                "last_error": self.last_error,
            }

    def check_error(self) -> None:
        """Re-raise the first background upload error, if any."""
        with self._cond:
            err = self._error
        if err is not None:
            raise err

    def wait_idle(self) -> None:
        """Block until any in-flight and pending uploads finish, then propagate errors."""
        with self._cond:
            while self._in_flight or self._pending is not None:
                self._cond.wait()
            err = self._error
        if err is not None:
            raise err

    def submit(self, local_dir: Path | str) -> None:
        """Schedule `local_dir` for asynchronous upload (coalescing superseded requests)."""
        with self._cond:
            if self._error is not None:
                raise self._error
            if self._closed:
                raise RuntimeError("BackgroundCheckpointSync is already closed")
            self._pending = Path(local_dir)
            self._cond.notify_all()

    def close(self, *, drain: bool = True, raise_on_error: bool = True) -> None:
        """Shut down the worker thread, optionally draining pending uploads first."""
        with self._cond:
            if not drain:
                self._pending = None
                self._drain = False
            self._closed = True
            self._cond.notify_all()
        self._thread.join()
        if raise_on_error:
            self.check_error()

    def __enter__(self) -> "BackgroundCheckpointSync":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close(drain=(exc_type is None), raise_on_error=(exc_type is None))


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    up = sub.add_parser("up", help="upload a local dir tree to an fsspec URI (e.g. s3://...)")
    up.add_argument("local")
    up.add_argument("dst")
    dn = sub.add_parser("down", help="download an fsspec URI tree to a local dir")
    dn.add_argument("src")
    dn.add_argument("local")
    vf = sub.add_parser("verify", help="verify shard manifest SHA-256 checksums in a local dir")
    vf.add_argument("local")
    vc = sub.add_parser(
        "verify-ckpt",
        help="stream and verify the live slot of a remote checkpoint prefix",
    )
    vc.add_argument("uri")
    vc.add_argument("--cache-dir", type=Path, default=None, help="optional local cache directory")
    vc.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    fw = sub.add_parser(
        "fetch-weights",
        help="stream only the live slot's portable weights and config sidecar to a local dir",
    )
    fw.add_argument("uri")
    fw.add_argument("local_dir")
    fw.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = ap.parse_args(argv)

    if args.cmd == "up":
        written = upload_dir(args.local, args.dst)
        print(f"uploaded {len(written)} file(s): {args.local} -> {args.dst}")
    elif args.cmd == "down":
        got = download_dir(args.src, args.local)
        print(f"downloaded {len(got)} file(s): {args.src} -> {args.local}")
    elif args.cmd == "verify":
        summary = verify_shard_manifest(args.local)
        print(
            f"verified {summary['n_shards']} shard(s), {summary['total_tokens']:,} tokens, "
            f"{summary['verified_checksums']} sha256 checksum(s) in {args.local}"
        )
    elif args.cmd == "verify-ckpt":
        summary = verify_remote_checkpoint(args.uri, local_dir=args.cache_dir)
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print(
                f"verified remote checkpoint {args.uri}: slot={summary['slot']} "
                f"step={summary['step']} tensors={summary['n_tensors']} "
                f"params={summary['total_params']:,} sha256={summary['weights_sha256'][:12]}"
            )
    elif args.cmd == "fetch-weights":
        fetched = fetch_latest_weights(args.uri, args.local_dir)
        if args.json:
            print(json.dumps(fetched, indent=2))
        else:
            print(
                f"fetched {len(fetched['downloaded_files'])} file(s) from {args.uri} "
                f"(slot={fetched['slot']}, step={fetched['step']}) -> {args.local_dir}"
            )


if __name__ == "__main__":
    main()

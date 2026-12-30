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
import re
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, List, Optional

#: Default Cloudflare R2 prefix for MVP pretraining checkpoints (#431).
DEFAULT_R2_CKPT_URI = "s3://gorgon-training/ckpt/mvp/"

#: Immutable commit constants (#621).
COMMIT_MANIFEST_VERSION = 1
COMMIT_MANIFEST_FILENAME = "commit_manifest.json"
COMMIT_LATEST_FILENAME = "COMMIT_LATEST"
DATA_CURSOR_FILENAME = "data_cursor.json"
COMMIT_TAGS_DIR = "tags"
DEFAULT_RETAIN_COMMITS = 2
_COMMIT_ID_RE = re.compile(r"^commit-(\d+)-(\d+)$")

#: Environment variables that hold the R2 S3 endpoint, in precedence order.
#: `R2_*` variables take priority so `AWS_*` remains isolated for AWS S3 (Software Heritage).
_R2_ENDPOINT_ENV = ("R2_ENDPOINT_URL_S3", "R2_ENDPOINT")
_AWS_ENDPOINT_ENV = ("AWS_ENDPOINT_URL_S3", "AWS_ENDPOINT_URL")
_ENDPOINT_ENV = _R2_ENDPOINT_ENV + _AWS_ENDPOINT_ENV

#: Basenames treated as commit/pointer markers and uploaded only after all payload files succeed.
#: Ordered by publication precedence so `LATEST` / `COMMIT_LATEST` is always written very last (#440, #621).
_POINTER_FILENAMES = (
    "manifest.json",
    "consolidation_manifest.json",
    "dcp_meta.json",
    "data_cursor.json",
    "commit_manifest.json",
    "COMMIT",
    "LATEST",
    "COMMIT_LATEST",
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


#: Default multipart upload tuning for large `s3://` files via boto3 (#629).
DEFAULT_MULTIPART_CONCURRENCY = 16
DEFAULT_MULTIPART_THRESHOLD_BYTES = 64 * 1024 * 1024
DEFAULT_MULTIPART_CHUNK_BYTES = 64 * 1024 * 1024


def _split_s3_bucket_key(s3_uri: str) -> tuple[str, str]:
    raw = str(s3_uri)
    if raw.startswith("s3://"):
        raw = raw[5:]
    raw = raw.lstrip("/")
    bucket, _, key = raw.partition("/")
    if not bucket or not key:
        raise ValueError(f"Expected s3://bucket/key URI, got {s3_uri!r}")
    return bucket, key


def upload_file_multipart_boto3(
    local_path: Path | str,
    s3_uri: str,
    *,
    max_concurrency: int = DEFAULT_MULTIPART_CONCURRENCY,
    multipart_threshold: int = DEFAULT_MULTIPART_THRESHOLD_BYTES,
    multipart_chunksize: int = DEFAULT_MULTIPART_CHUNK_BYTES,
    client: Any = None,
) -> str:
    """Upload a single file to `s3://bucket/key` using parallel multipart `boto3` TransferConfig."""
    from boto3.s3.transfer import TransferConfig

    bucket, key = _split_s3_bucket_key(s3_uri)
    s3_client = client if client is not None else r2_boto3_client()
    cfg = TransferConfig(
        max_concurrency=max(1, int(max_concurrency)),
        multipart_threshold=int(multipart_threshold),
        multipart_chunksize=int(multipart_chunksize),
        use_threads=True,
    )
    s3_client.upload_file(str(local_path), bucket, key, Config=cfg)
    return f"{bucket}/{key}"


def _is_s3_filesystem(fs: Any) -> bool:
    proto = getattr(fs, "protocol", ())
    if isinstance(proto, str):
        return proto.lower() in ("s3", "s3a")
    if isinstance(proto, (tuple, list, set, frozenset)):
        return any(str(p).lower() in ("s3", "s3a") for p in proto)
    return False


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

    use_boto3_multipart = _is_s3_uri(dst_uri) and _is_s3_filesystem(fs)
    boto3_client: Any = None
    boto3_lock = threading.Lock()

    def _put_one(p: Path) -> str:
        nonlocal boto3_client
        rel = p.relative_to(local_dir).as_posix()
        remote = f"{root}/{rel}"
        if use_boto3_multipart and p.stat().st_size >= DEFAULT_MULTIPART_THRESHOLD_BYTES:
            try:
                if boto3_client is None:
                    with boto3_lock:
                        if boto3_client is None:
                            boto3_client = r2_boto3_client()
                upload_file_multipart_boto3(p, f"s3://{remote}", client=boto3_client)
                return remote
            except ImportError:
                pass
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


def _invalidate_fs_cache(fs: Any, path: Optional[str] = None) -> None:
    """Clear fsspec directory/object listing caches before remote inspection."""
    invalidate = getattr(fs, "invalidate_cache", None)
    if not callable(invalidate):
        return
    if path is not None:
        try:
            invalidate(path)
            return
        except TypeError:
            pass
    invalidate()


def read_json_if_exists(src_uri: str) -> Optional[dict[str, Any]]:
    """Read and parse a JSON object from `src_uri`, returning `None` if absent."""
    fs, remote = _fs_for(src_uri)
    _invalidate_fs_cache(fs, remote)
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


def _upload_text_atomic(text: str, dst_uri: str) -> str:
    """Write `text` to a local temporary file and upload it atomically to `dst_uri`."""
    fs, remote = _fs_for(dst_uri)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp-r2txt-", suffix=".txt")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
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


def _read_text_if_exists(src_uri: str) -> Optional[str]:
    """Read UTF-8 text from `src_uri`, returning `None` if absent."""
    fs, remote = _fs_for(src_uri)
    _invalidate_fs_cache(fs, remote)
    if not fs.exists(remote):
        return None
    try:
        with fs.open(remote, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return None


def format_commit_id(step: int, fencing_token: int) -> str:
    """Format an immutable checkpoint commit directory name `commit-<step:08d>-<token>`."""
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError(f"step must be an int >= 0, got {step!r}")
    if isinstance(fencing_token, bool) or not isinstance(fencing_token, int) or fencing_token < 1:
        raise ValueError(f"fencing_token must be an int >= 1, got {fencing_token!r}")
    return f"commit-{step:08d}-{fencing_token}"


def parse_commit_id(commit_id: str) -> Optional[tuple[int, int]]:
    """Parse `commit-<step>-<fencing_token>` into `(step, fencing_token)` or `None`."""
    if not isinstance(commit_id, str):
        return None
    m = _COMMIT_ID_RE.match(commit_id.strip())
    if m is None:
        return None
    return int(m.group(1)), int(m.group(2))


def build_commit_manifest(
    local_commit_dir: Path | str,
    *,
    commit_id: str,
    global_step: int,
    fencing_token: int,
    tokens_seen: int,
    global_tokens_per_step: int,
    data_cursor: dict[str, Any],
    created_at: Optional[float] = None,
    require_dcp: bool = True,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Build a SHA-256 `commit_manifest.json` payload for an immutable checkpoint commit (#621)."""
    root = Path(local_commit_dir)
    if not root.is_dir():
        raise NotADirectoryError(f"{root} is not a directory")
    if parse_commit_id(commit_id) is None:
        raise ValueError(f"invalid commit_id {commit_id!r}; expected commit-<step:08d>-<token>")
    if isinstance(global_step, bool) or not isinstance(global_step, int) or global_step < 0:
        raise ValueError(f"global_step must be an int >= 0, got {global_step!r}")
    if isinstance(fencing_token, bool) or not isinstance(fencing_token, int) or fencing_token < 1:
        raise ValueError(f"fencing_token must be an int >= 1, got {fencing_token!r}")
    if isinstance(tokens_seen, bool) or not isinstance(tokens_seen, int) or tokens_seen < 0:
        raise ValueError(f"tokens_seen must be an int >= 0, got {tokens_seen!r}")
    if (
        isinstance(global_tokens_per_step, bool)
        or not isinstance(global_tokens_per_step, int)
        or global_tokens_per_step < 1
    ):
        raise ValueError(
            f"global_tokens_per_step must be an int >= 1, got {global_tokens_per_step!r}"
        )
    if not isinstance(data_cursor, dict):
        raise ValueError(f"data_cursor must be a dict, got {type(data_cursor).__name__}")

    files = sorted(
        (
            p
            for p in root.rglob("*")
            if p.is_file()
            and p.name != COMMIT_MANIFEST_FILENAME
            and not any(part.startswith(".tmp-") for part in p.relative_to(root).parts)
        ),
        key=lambda p: p.relative_to(root).as_posix(),
    )
    rel_names = {p.relative_to(root).as_posix() for p in files}

    if "dcp_meta.json" not in rel_names:
        raise FileNotFoundError(f"Commit directory {root} is missing required dcp_meta.json")
    if DATA_CURSOR_FILENAME not in rel_names:
        raise FileNotFoundError(
            f"Commit directory {root} is missing required {DATA_CURSOR_FILENAME}"
        )
    if require_dcp:
        has_metadata = ".metadata" in rel_names
        has_distcp = any(name.endswith(".distcp") for name in rel_names)
        if not has_metadata:
            raise FileNotFoundError(f"Commit directory {root} is missing required DCP .metadata")
        if not has_distcp:
            raise FileNotFoundError(f"Commit directory {root} is missing required *.distcp shards")

    def _entry_for(p: Path) -> dict[str, Any]:
        return {
            "path": p.relative_to(root).as_posix(),
            "size_bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
        }

    if len(files) > 1 and max_workers > 1:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(files))) as pool:
            entries = list(pool.map(_entry_for, files))
    else:
        entries = [_entry_for(p) for p in files]

    return {
        "version": COMMIT_MANIFEST_VERSION,
        "commit_id": commit_id,
        "global_step": int(global_step),
        "fencing_token": int(fencing_token),
        "tokens_seen": int(tokens_seen),
        "global_tokens_per_step": int(global_tokens_per_step),
        "created_at": float(time.time() if created_at is None else created_at),
        "data_cursor": data_cursor,
        "files": entries,
    }


def verify_local_commit(
    local_commit_dir: Path | str,
    *,
    expected_commit_id: Optional[str] = None,
    require_dcp: bool = True,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Verify every artifact in `local_commit_dir` against `commit_manifest.json` size & SHA-256."""
    root = Path(local_commit_dir).resolve()
    manifest_path = root / COMMIT_MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing commit manifest: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Corrupted commit_manifest.json at {manifest_path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError(f"commit_manifest.json at {manifest_path} must be a JSON object")
    if manifest.get("version") != COMMIT_MANIFEST_VERSION:
        raise ValueError(
            f"Unsupported commit_manifest version {manifest.get('version')!r} at {manifest_path}"
        )
    cid = manifest.get("commit_id")
    if not isinstance(cid, str) or parse_commit_id(cid) is None:
        raise ValueError(f"Invalid commit_id {cid!r} in {manifest_path}")
    if expected_commit_id is not None and cid != expected_commit_id:
        raise ValueError(
            f"Commit ID mismatch in {manifest_path}: expected {expected_commit_id!r}, got {cid!r}"
        )
    for key, min_val in (
        ("global_step", 0),
        ("fencing_token", 1),
        ("tokens_seen", 0),
        ("global_tokens_per_step", 1),
    ):
        val = manifest.get(key)
        if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
            raise ValueError(f"Invalid or missing {key} ({val!r}) in {manifest_path}")
    if not isinstance(manifest.get("data_cursor"), dict):
        raise ValueError(f"Missing or invalid data_cursor in {manifest_path}")

    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError(f"commit_manifest.json at {manifest_path} contains no file entries")

    seen_paths: set[str] = set()
    for entry in files:
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid file entry in {manifest_path}: {entry!r}")
        rel = entry.get("path")
        if not isinstance(rel, str) or not rel:
            raise ValueError(f"Unsafe manifest file path {rel!r} in {manifest_path}")
        if rel in seen_paths:
            raise ValueError(f"Duplicate manifest file entry {rel!r} in {manifest_path}")
        seen_paths.add(rel)

    if "dcp_meta.json" not in seen_paths:
        raise ValueError(f"commit_manifest.json at {manifest_path} is missing required dcp_meta.json")
    if DATA_CURSOR_FILENAME not in seen_paths:
        raise ValueError(
            f"commit_manifest.json at {manifest_path} is missing required {DATA_CURSOR_FILENAME}"
        )
    if require_dcp:
        if ".metadata" not in seen_paths:
            raise ValueError(
                f"commit_manifest.json at {manifest_path} is missing required DCP .metadata"
            )
        if not any(p.endswith(".distcp") for p in seen_paths):
            raise ValueError(
                f"commit_manifest.json at {manifest_path} is missing required *.distcp shards"
            )

    def _verify_entry(entry: Any) -> None:
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid file entry in {manifest_path}: {entry!r}")
        rel = entry.get("path")
        expected_size = entry.get("size_bytes")
        expected_sha = entry.get("sha256")
        if not isinstance(rel, str) or not rel or rel.startswith("/") or ".." in Path(rel).parts:
            raise ValueError(f"Unsafe manifest file path {rel!r} in {manifest_path}")
        if isinstance(expected_size, bool) or not isinstance(expected_size, int) or expected_size < 0:
            raise ValueError(f"Invalid size_bytes for {rel!r}: {expected_size!r}")
        if not isinstance(expected_sha, str) or len(expected_sha) != 64:
            raise ValueError(f"Invalid sha256 for {rel!r}: {expected_sha!r}")

        target = (root / rel).resolve()
        try:
            target.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Manifest path escapes commit root: {rel!r}") from exc
        if not target.is_file():
            raise FileNotFoundError(f"Missing commit artifact: {target}")
        actual_size = int(target.stat().st_size)
        if actual_size != expected_size:
            raise ValueError(
                f"Commit artifact {rel!r} size mismatch: expected {expected_size}, got {actual_size}"
            )
        actual_sha = sha256_file(target)
        if actual_sha != expected_sha:
            raise ValueError(
                f"Commit artifact {rel!r} SHA-256 mismatch: expected {expected_sha}, got {actual_sha}"
            )

    if len(files) > 1 and max_workers > 1:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(files))) as pool:
            list(pool.map(_verify_entry, files))
    else:
        for entry in files:
            _verify_entry(entry)

    return manifest


def verify_remote_commit_objects(
    commit_uri: str,
    manifest: dict[str, Any],
    *,
    manifest_size_bytes: Optional[int] = None,
) -> None:
    """Verify every manifest object (and `commit_manifest.json`) exists in remote storage with matching size."""
    fs, root = _fs_for(commit_uri)
    root = root.rstrip("/")
    _invalidate_fs_cache(fs, root)
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("manifest contains no file entries")

    for entry in files:
        rel = entry["path"]
        expected_size = int(entry["size_bytes"])
        remote = f"{root}/{rel}"
        if not fs.exists(remote):
            raise FileNotFoundError(f"Missing remote commit object: {remote}")
        actual_size = int(fs.size(remote))
        if actual_size != expected_size:
            raise ValueError(
                f"Remote commit object {remote} size mismatch: "
                f"expected {expected_size} bytes, got {actual_size}"
            )

    remote_manifest = f"{root}/{COMMIT_MANIFEST_FILENAME}"
    if not fs.exists(remote_manifest):
        raise FileNotFoundError(f"Missing remote commit manifest: {remote_manifest}")
    if manifest_size_bytes is not None:
        actual_mf_size = int(fs.size(remote_manifest))
        if actual_mf_size != int(manifest_size_bytes):
            raise ValueError(
                f"Remote commit manifest {remote_manifest} size mismatch: "
                f"expected {manifest_size_bytes} bytes, got {actual_mf_size}"
            )


def list_remote_commits(dst_uri: str) -> list[str]:
    """List immutable `commit-<step>-<token>` prefixes under `dst_uri`, sorted newest-first."""
    fs, root = _fs_for(dst_uri)
    root = root.rstrip("/")
    _invalidate_fs_cache(fs, root)
    if not fs.exists(root):
        return []
    try:
        entries = fs.ls(root, detail=False)
    except FileNotFoundError:
        return []
    commits: list[tuple[tuple[int, int], str]] = []
    seen: set[str] = set()
    for entry in entries:
        name = _relpath(str(entry).rstrip("/"), root)
        if "/" in name or not name or name in seen:
            continue
        parsed = parse_commit_id(name)
        if parsed is not None:
            seen.add(name)
            commits.append((parsed, name))
    commits.sort(key=lambda item: item[0], reverse=True)
    return [cid for _, cid in commits]


def tag_commit_milestone(dst_uri: str, tag_name: str, commit_id: str) -> str:
    """Pin an immutable commit under `<dst_uri>/tags/<tag_name>` so retention never prunes it."""
    if (
        not isinstance(tag_name, str)
        or not tag_name.strip()
        or "/" in tag_name
        or "\\" in tag_name
        or tag_name in (".", "..")
    ):
        raise ValueError(f"invalid milestone tag_name: {tag_name!r}")
    if parse_commit_id(commit_id) is None:
        raise ValueError(f"invalid commit_id for milestone tag: {commit_id!r}")
    tag_uri = f"{str(dst_uri).rstrip('/')}/{COMMIT_TAGS_DIR}/{tag_name.strip()}"
    return _upload_text_atomic(f"{commit_id.strip()}\n", tag_uri)


def list_milestone_tags(dst_uri: str) -> dict[str, str]:
    """Return `{tag_name: commit_id}` for all milestone tags under `<dst_uri>/tags/`."""
    fs, root = _fs_for(dst_uri)
    root = root.rstrip("/")
    tags_root = f"{root}/{COMMIT_TAGS_DIR}"
    _invalidate_fs_cache(fs, tags_root)
    if not fs.exists(tags_root):
        return {}
    try:
        entries = fs.ls(tags_root, detail=False)
    except FileNotFoundError:
        return {}
    tags: dict[str, str] = {}
    for entry in sorted(entries):
        name = _relpath(str(entry).rstrip("/"), tags_root)
        if not name or "/" in name:
            continue
        try:
            with fs.open(entry, "r", encoding="utf-8") as f:
                cid = f.read().strip()
        except (FileNotFoundError, IsADirectoryError, OSError):
            continue
        if parse_commit_id(cid) is not None:
            tags[name] = cid
    return tags


def prune_old_commits(dst_uri: str, *, retain: int = DEFAULT_RETAIN_COMMITS) -> list[str]:
    """Retain the newest `retain` verified commits, `COMMIT_LATEST`, and all `tags/*`; prune older prefixes."""
    if isinstance(retain, bool) or not isinstance(retain, int) or retain < 1:
        raise ValueError(f"retain must be an int >= 1, got {retain!r}")

    fs, root = _fs_for(dst_uri)
    root = root.rstrip("/")
    all_commits = list_remote_commits(dst_uri)
    if not all_commits:
        return []

    base_uri = str(dst_uri).rstrip("/")
    protected: set[str] = set(list_milestone_tags(dst_uri).values())
    latest_text = _read_text_if_exists(f"{base_uri}/{COMMIT_LATEST_FILENAME}")
    latest_parsed: Optional[tuple[int, int]] = None
    if latest_text is not None:
        latest_cid = latest_text.strip()
        latest_parsed = parse_commit_id(latest_cid)
        if latest_parsed is not None:
            protected.add(latest_cid)

    # Protect the newest `retain` verified commits (skipping incomplete/corrupt uploads
    # and uncommitted higher-step zombie prefixes that never flipped COMMIT_LATEST).
    retained_verified = 0
    for cid in all_commits:
        if retained_verified >= retain:
            break
        parsed = parse_commit_id(cid)
        if latest_parsed is not None and parsed is not None and parsed[0] > latest_parsed[0]:
            continue
        manifest = read_json_if_exists(f"{base_uri}/{cid}/{COMMIT_MANIFEST_FILENAME}")
        if not isinstance(manifest, dict):
            continue
        try:
            verify_remote_commit_objects(f"{base_uri}/{cid}", manifest)
        except (FileNotFoundError, ValueError, KeyError, TypeError, OSError):
            continue
        protected.add(cid)
        retained_verified += 1

    pruned: list[str] = []
    for cid in all_commits:
        if cid in protected:
            continue
        parsed = parse_commit_id(cid)
        if latest_parsed is not None and parsed is not None and parsed[1] > latest_parsed[1]:
            # Never prune an in-flight upload belonging to a strictly newer fencing token.
            continue
        remote_dir = f"{root}/{cid}"
        try:
            fs.rm(remote_dir, recursive=True)
            pruned.append(cid)
        except FileNotFoundError:
            pass
    return pruned


def prune_local_commits(
    local_resume_root: Path | str,
    *,
    retain: int = DEFAULT_RETAIN_COMMITS,
    keep_commit_id: Optional[str] = None,
) -> list[str]:
    """Prune local NVMe `commit-*` directories beyond the newest `retain`, preserving `COMMIT_LATEST`."""
    if isinstance(retain, bool) or not isinstance(retain, int) or retain < 1:
        raise ValueError(f"retain must be an int >= 1, got {retain!r}")

    root = Path(local_resume_root)
    if not root.is_dir():
        return []

    commits: list[tuple[tuple[int, int], Path]] = []
    for child in root.iterdir():
        if not child.is_dir() or child.is_symlink():
            continue
        parsed = parse_commit_id(child.name)
        if parsed is not None:
            commits.append((parsed, child))
    if not commits:
        return []

    commits.sort(key=lambda item: item[0], reverse=True)
    protected: set[str] = {child.name for _, child in commits[:retain]}
    if keep_commit_id is not None and parse_commit_id(keep_commit_id) is not None:
        protected.add(keep_commit_id.strip())
    latest_file = root / COMMIT_LATEST_FILENAME
    if latest_file.is_file():
        try:
            latest_cid = latest_file.read_text(encoding="utf-8").strip()
        except OSError:
            latest_cid = ""
        if parse_commit_id(latest_cid) is not None:
            protected.add(latest_cid)

    pruned: list[str] = []
    for _, child in commits:
        if child.name in protected:
            continue
        try:
            shutil.rmtree(child)
            pruned.append(child.name)
        except FileNotFoundError:
            pass
    return pruned


def publish_immutable_commit(
    local_commit_dir: Path | str,
    dst_uri: str,
    *,
    step: int,
    fencing_token: int,
    tokens_seen: int,
    global_tokens_per_step: int,
    data_cursor: dict[str, Any],
    verify_fencing_fn: Optional[Callable[[], Any]] = None,
    retain_commits: Optional[int] = DEFAULT_RETAIN_COMMITS,
    milestone_tag: Optional[str] = None,
    require_dcp: bool = True,
    max_workers: int = 8,
    upload_payload_fn: Optional[Callable[[Path, str], List[str]]] = None,
) -> dict[str, Any]:
    """Publish a local checkpoint directory to an immutable R2 commit prefix (#621).

    Strict publication order:
      1. Atomically write `data_cursor.json` and SHA-256 `commit_manifest.json` locally.
      2. Upload all payload files + `commit_manifest.json` to `<dst_uri>/<commit_id>/`.
      3. Verify every manifest object exists remotely with matching `size_bytes`.
      4. Re-validate active writer fencing token (`verify_fencing_fn`) immediately before flip.
      5. Write `<dst_uri>/COMMIT_LATEST` strictly last.
      6. Apply optional milestone tag and prune unpinned commits beyond `retain_commits`.
    """
    local_dir = Path(local_commit_dir)
    if not local_dir.is_dir():
        raise NotADirectoryError(f"{local_dir} is not a directory")
    commit_id = format_commit_id(step, fencing_token)

    _atomic_write_text_local(
        local_dir / DATA_CURSOR_FILENAME,
        json.dumps(data_cursor, indent=2, sort_keys=True),
    )
    manifest = build_commit_manifest(
        local_dir,
        commit_id=commit_id,
        global_step=step,
        fencing_token=fencing_token,
        tokens_seen=tokens_seen,
        global_tokens_per_step=global_tokens_per_step,
        data_cursor=data_cursor,
        require_dcp=require_dcp,
        max_workers=max_workers,
    )
    manifest_path = local_dir / COMMIT_MANIFEST_FILENAME
    _atomic_write_text_local(manifest_path, json.dumps(manifest, indent=2, sort_keys=True))
    manifest_size = int(manifest_path.stat().st_size)

    base_uri = str(dst_uri).rstrip("/")
    commit_uri = f"{base_uri}/{commit_id}"
    if upload_payload_fn is not None:
        upload_payload_fn(local_dir, commit_uri)
    else:
        upload_dir(local_dir, commit_uri, max_workers=max_workers)

    verify_remote_commit_objects(commit_uri, manifest, manifest_size_bytes=manifest_size)

    if verify_fencing_fn is not None:
        verify_fencing_fn()

    _upload_text_atomic(f"{commit_id}\n", f"{base_uri}/{COMMIT_LATEST_FILENAME}")

    if milestone_tag:
        tag_commit_milestone(base_uri, milestone_tag, commit_id)

    pruned: list[str] = []
    if retain_commits is not None:
        if verify_fencing_fn is not None:
            verify_fencing_fn()
        pruned = prune_old_commits(base_uri, retain=retain_commits)

    return {
        "commit_id": commit_id,
        "commit_uri": commit_uri,
        "manifest": manifest,
        "pruned_commits": pruned,
    }


def _wipe_directory_contents(root: Path) -> None:
    """Remove all files and subdirectories under `root`, creating `root` if needed."""
    root.mkdir(parents=True, exist_ok=True)
    for child in list(root.iterdir()):
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink(missing_ok=True)


def restore_verified_commit(
    src_uri: str,
    local_resume_root: Path | str,
    *,
    max_workers: int = 8,
) -> Optional[dict[str, Any]]:
    """Self-healing startup restore for immutable R2 commits (#621).

    Returns `None` when `<src_uri>/COMMIT_LATEST` does not exist (allowing callers to fall
    back to legacy `DCP_LATEST` or flat bundles). Otherwise:
      1. If local `<local_resume_root>/COMMIT_LATEST` matches remote `COMMIT_LATEST` and
         `verify_local_commit` passes all SHA-256 checks, trusts local state with 0 downloads.
      2. On any local mismatch, staleness, or corruption, wipes `<local_resume_root>` and
         pulls `COMMIT_LATEST`, automatically falling back to previous commits in descending
         `(step, fencing_token)` order if manifest or SHA-256 verification fails.
    """
    base_uri = str(src_uri).rstrip("/")
    latest_text = _read_text_if_exists(f"{base_uri}/{COMMIT_LATEST_FILENAME}")
    if latest_text is None:
        return None
    latest_cid = latest_text.strip()

    local_root = Path(local_resume_root)
    local_latest_path = local_root / COMMIT_LATEST_FILENAME
    if parse_commit_id(latest_cid) is not None and local_latest_path.is_file():
        try:
            local_cid = local_latest_path.read_text(encoding="utf-8").strip()
        except OSError:
            local_cid = ""
        if local_cid == latest_cid:
            try:
                manifest = verify_local_commit(
                    local_root / latest_cid,
                    expected_commit_id=latest_cid,
                    max_workers=max_workers,
                )
                return {
                    "commit_id": latest_cid,
                    "commit_dir": str(local_root / latest_cid),
                    "manifest": manifest,
                    "from_cache": True,
                    "fallback": False,
                }
            except (FileNotFoundError, ValueError, OSError):
                pass

    candidates: list[str] = []
    latest_parsed = parse_commit_id(latest_cid)
    if latest_parsed is not None:
        candidates.append(latest_cid)
    for cid in list_remote_commits(base_uri):
        if cid in candidates:
            continue
        cid_parsed = parse_commit_id(cid)
        if latest_parsed is not None and cid_parsed is not None and cid_parsed[0] > latest_parsed[0]:
            # Never resurrect an uncommitted higher-step orphan/zombie upload above COMMIT_LATEST.
            continue
        candidates.append(cid)

    if not candidates:
        raise RuntimeError(
            f"Remote {base_uri}/{COMMIT_LATEST_FILENAME} references {latest_cid!r}, "
            f"but no valid commit-* directories exist under {base_uri}"
        )

    _wipe_directory_contents(local_root)
    failures: list[str] = []
    for cid in candidates:
        target_dir = local_root / cid
        try:
            got = download_dir_if_exists(f"{base_uri}/{cid}", target_dir)
            if not got:
                raise FileNotFoundError(f"Remote commit prefix {base_uri}/{cid} is empty")
            manifest = verify_local_commit(
                target_dir,
                expected_commit_id=cid,
                max_workers=max_workers,
            )
            _atomic_write_text_local(local_latest_path, f"{cid}\n")
            return {
                "commit_id": cid,
                "commit_dir": str(target_dir),
                "manifest": manifest,
                "from_cache": False,
                "fallback": (cid != latest_cid),
            }
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{cid}: {type(exc).__name__}: {exc}")
            if target_dir.exists():
                shutil.rmtree(target_dir, ignore_errors=True)

    raise RuntimeError(
        f"No verified immutable R2 commit found under {base_uri}; attempted "
        f"{len(candidates)} candidate(s): {'; '.join(failures)}"
    )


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
        self._pending_task: Optional[Callable[[], Any]] = None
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
                while self._pending is None and self._pending_task is None and not self._closed:
                    self._cond.wait()
                if self._pending is None and self._pending_task is None and self._closed:
                    return
                task = self._pending_task
                target = self._pending
                self._pending_task = None
                self._pending = None
                self._in_flight = True
            try:
                for attempt in range(self.max_retries + 1):
                    try:
                        if task is not None:
                            task()
                        else:
                            assert target is not None
                            self._upload_fn(target, self.dst_uri)
                        with self._cond:
                            self.completed_uploads += 1
                            self.last_sync_timestamp = self._wall_clock()
                            if self._error is None:
                                self.last_error = None
                        break
                    except BaseException as exc:  # noqa: BLE001
                        non_retryable = any(
                            cls.__name__ in ("FencingTokenError", "LeaseConflictError")
                            for cls in type(exc).__mro__
                        )
                        with self._cond:
                            abort_now = (self._closed and not self._drain) or non_retryable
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
                "has_pending": (self._pending is not None or self._pending_task is not None),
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
            while self._in_flight or self._pending is not None or self._pending_task is not None:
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
            self._pending_task = None
            self._pending = Path(local_dir)
            self._cond.notify_all()

    def submit_commit(self, publish_fn: Callable[[], Any]) -> None:
        """Schedule an immutable commit publication callback on the background worker."""
        with self._cond:
            if self._error is not None:
                raise self._error
            if self._closed:
                raise RuntimeError("BackgroundCheckpointSync is already closed")
            self._pending = None
            self._pending_task = publish_fn
            self._cond.notify_all()

    def close(self, *, drain: bool = True, raise_on_error: bool = True) -> None:
        """Shut down the worker thread, optionally draining pending uploads first."""
        with self._cond:
            if not drain:
                self._pending = None
                self._pending_task = None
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

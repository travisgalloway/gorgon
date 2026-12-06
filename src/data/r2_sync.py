"""Sync a locally-built artifact tree to/from object storage (#80).

The corpus/teacher/checkpoint builders all write **local directory trees** (cleaned Parquet,
tokenized `.bin`/`.bounds`/`manifest.json`, ...). This module is the thin, isolated seam that
pushes one of those trees to a durable S3-compatible store — **Cloudflare R2** for us — and pulls
it back on a compute host. It is the runbook's "build locally, then sync results to durable
storage" step (docs/infrastructure.md): nothing in the hot data path changes; the few large
shards are simply mirrored under the same `src/data/storage.py` prefix on R2.

Addressing is storage-URI agnostic (the `corpus.py` writers already are): `file://` / bare paths
resolve to the local FS, `s3://bucket/prefix` resolves to R2 via `s3fs`. R2 is not AWS-default, so
its **endpoint** is injected from the environment (`AWS_ENDPOINT_URL_S3`); the key/secret are read
by `botocore`/`s3fs` from `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` (never committed — see
`.env.example`).

ABOVE THE SEAM — no `mlx`/`torch`. `fsspec`/`s3fs` are imported LAZILY inside the functions, so
importing this module stays cheap and the seam guard (tests/test_import_guard.py) needs nothing
extra.

CLI:
    set -a; . ./.env; set +a                          # load HF/R2 secrets into the env
    python -m src.data.r2_sync up   data/poc-distill   s3://monica/poc-distill
    python -m src.data.r2_sync down s3://monica/poc-distill   data/poc-distill
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Callable, List, Optional

#: Environment variables that hold the R2 S3 endpoint, in precedence order. (`s3fs` reads the
#: key/secret itself from the standard `AWS_*` vars; only the non-AWS endpoint must be injected.)
_ENDPOINT_ENV = ("AWS_ENDPOINT_URL_S3", "AWS_ENDPOINT_URL", "R2_ENDPOINT")

#: Basenames treated as commit/pointer markers and uploaded only after all payload files succeed.
#: Ordered by publication precedence so `LATEST` is always written very last (#440).
_POINTER_FILENAMES = (
    "manifest.json",
    "consolidation_manifest.json",
    "dcp_meta.json",
    "COMMIT",
    "LATEST",
)


def r2_endpoint() -> str | None:
    """The configured R2/S3 endpoint URL from the environment, or None (then s3fs hits AWS)."""
    for var in _ENDPOINT_ENV:
        val = os.environ.get(var)
        if val:
            return val
    return None


def _fs_for(uri):
    """Resolve an fsspec URI to (filesystem, path). For `s3://` inject the R2 endpoint from the
    env; everything else (bare paths, `file://`, `memory://`) resolves with no extra options."""
    import fsspec

    opts: dict = {}
    if str(uri).startswith("s3://"):
        endpoint = r2_endpoint()
        if endpoint:
            opts["client_kwargs"] = {
                "endpoint_url": endpoint,
                "region_name": os.environ.get("AWS_DEFAULT_REGION", "auto"),
            }
    return fsspec.core.url_to_fs(str(uri), **opts)


def _relpath(remote: str, root: str) -> str:
    """`remote` with the `root` prefix stripped, as a clean relative posix path."""
    rel = remote[len(root):] if remote.startswith(root) else remote
    return rel.lstrip("/")


def upload_dir(local_dir, dst_uri) -> List[str]:
    """Mirror every file under local `local_dir` to `dst_uri` (a directory prefix on any fsspec
    backend), preserving the relative tree. Returns the destination paths written, in order.

    Two-phase atomic ordering (#440): all non-pointer payload files are uploaded in deterministic
    sorted order first; pointer/commit markers (`manifest.json`, `COMMIT`, `LATEST`) are uploaded
    only after every payload upload succeeds, with `LATEST` always last.

    Per-file `put_file` (not a recursive `put`) keeps the behaviour identical across the local /
    `memory://` / `s3://` backends the tests and R2 use."""
    local_dir = Path(local_dir)
    if not local_dir.is_dir():
        raise NotADirectoryError(f"{local_dir} is not a directory")
    fs, root = _fs_for(dst_uri)
    root = root.rstrip("/")

    all_files = sorted(
        (p for p in local_dir.rglob("*") if p.is_file()),
        key=lambda p: p.relative_to(local_dir).as_posix(),
    )
    pointer_rank = {name: idx for idx, name in enumerate(_POINTER_FILENAMES)}
    payload_files = [p for p in all_files if p.name not in pointer_rank]
    pointer_files = sorted(
        (p for p in all_files if p.name in pointer_rank),
        key=lambda p: (pointer_rank[p.name], p.relative_to(local_dir).as_posix()),
    )

    written: List[str] = []
    for p in payload_files + pointer_files:
        rel = p.relative_to(local_dir).as_posix()
        remote = f"{root}/{rel}"
        fs.makedirs(remote.rsplit("/", 1)[0], exist_ok=True)
        fs.put_file(str(p), remote)
        written.append(remote)
    return written


def download_dir(src_uri, local_dir) -> List[str]:
    """Pull every file under `src_uri` (a directory prefix on any fsspec backend) to local
    `local_dir`, preserving the relative tree. Reverses `upload_dir`; returns the local paths."""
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
    """Non-blocking background checkpoint uploader with coalescing and error propagation (#431).

    Submits local checkpoint directories to `upload_dir` (two-phase atomic `LATEST`-last
    ordering) on a single daemon worker thread. If multiple sync requests arrive while an
    upload is already in flight, intermediate requests coalesce so only the newest snapshot
    runs next. Any upload exception is captured and re-raised on `check_error()`, the next
    `submit()`, or `close(drain=True)`.
    """

    def __init__(
        self,
        dst_uri: str,
        *,
        upload_fn: Callable[[Path | str, str], List[str]] = upload_dir,
    ) -> None:
        self.dst_uri = str(dst_uri)
        self._upload_fn = upload_fn
        self._cond = threading.Condition()
        self._pending: Optional[Path] = None
        self._in_flight: bool = False
        self._closed: bool = False
        self._error: Optional[BaseException] = None
        self.completed_uploads: int = 0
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
                self._upload_fn(target, self.dst_uri)
                with self._cond:
                    self.completed_uploads += 1
            except BaseException as exc:  # noqa: BLE001
                with self._cond:
                    if self._error is None:
                        self._error = exc
            finally:
                with self._cond:
                    self._in_flight = False
                    self._cond.notify_all()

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
            self._closed = True
            self._cond.notify_all()
        self._thread.join()
        if raise_on_error:
            self.check_error()

    def __enter__(self) -> "BackgroundCheckpointSync":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close(drain=(exc_type is None), raise_on_error=(exc_type is None))


def main() -> None:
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
    args = ap.parse_args()

    if args.cmd == "up":
        written = upload_dir(args.local, args.dst)
        print(f"uploaded {len(written)} file(s): {args.local} -> {args.dst}")
    elif args.cmd == "down":
        got = download_dir(args.src, args.local)
        print(f"downloaded {len(got)} file(s): {args.src} -> {args.local}")
    else:
        summary = verify_shard_manifest(args.local)
        print(
            f"verified {summary['n_shards']} shard(s), {summary['total_tokens']:,} tokens, "
            f"{summary['verified_checksums']} sha256 checksum(s) in {args.local}"
        )


if __name__ == "__main__":
    main()

"""Bounded-cache streaming loader for packed token shards on Cloudflare R2 / fsspec (#430).

Reads `manifest.json` from any fsspec URI (`s3://gorgon-training/data/shards/`, `file://`,
`memory://`, or a bare local path), partitions chunks deterministically across data-parallel
ranks (`dp_rank`/`dp_size`), prefetches the next shard in a background thread, verifies
optional per-shard SHA-256 digests on download, and evicts completed shards to keep local
disk usage bounded by `max_cache_shards` (and optional `max_cache_bytes`).

Exposes the `PackedLoader` duck-typed contract (`seq_len`, `batch_size`, `n_tokens`,
`n_bytes`, `rng`, `__len__`, `epoch(reseed=..., skip_batches=...)`, `close()`) so it plugs
directly into `MicroBatchStream` and `src/train/loop.py`.

ABOVE THE SEAM — no `mlx`, `torch`, or `bitsandbytes` imports. `fsspec`/`s3fs` are resolved
lazily via `src.data.r2_sync._fs_for`.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
import threading
import uuid
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np

from .r2_sync import _fs_for, _is_s3_uri, _try_import_gorgon_io, sha256_file

DEFAULT_R2_SHARDS_URI = "s3://gorgon-training/data/shards/"
CURSOR_VERSION = 1


def _serialize_rng_state(state: dict[str, Any]) -> dict[str, Any]:
    """Convert a NumPy BitGenerator state dict into a strictly JSON-serializable structure."""

    def _conv(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {str(k): _conv(v) for k, v in obj.items()}
        if isinstance(obj, np.ndarray):
            return {"__ndarray__": True, "dtype": obj.dtype.str, "data": obj.tolist()}
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, (list, tuple)):
            return [_conv(v) for v in obj]
        return obj

    return _conv(state)


def _deserialize_rng_state(state: dict[str, Any]) -> dict[str, Any]:
    """Invert `_serialize_rng_state` back into a NumPy BitGenerator state dict."""

    def _conv(obj: Any) -> Any:
        if isinstance(obj, dict):
            if obj.get("__ndarray__") is True:
                return np.asarray(obj["data"], dtype=np.dtype(obj["dtype"]))
            return {k: _conv(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_conv(v) for v in obj]
        return obj

    return _conv(state)


@dataclass(frozen=True)
class _ShardSpec:
    index: int
    name: str
    remote_path: str
    n_tokens: int
    n_chunks: int
    size_bytes: Optional[int]
    sha256: Optional[str]


class R2ShardStreamLoader:
    """Stream fixed-length `(inputs, targets)` batches from remote packed shards.

    Each shard is downloaded atomically into `cache_dir` via a temporary file, optionally
    verified against the manifest's `size_bytes` and `sha256`, memory-mapped read-only,
    and evicted in LRU order so at most `max_cache_shards` `.bin` files reside on disk at
    any time.
    """

    def __init__(
        self,
        data_uri: str = DEFAULT_R2_SHARDS_URI,
        seq_len: int = 2048,
        batch_size: int = 8,
        *,
        cache_dir: Path | str | None = None,
        max_cache_shards: int = 2,
        max_cache_bytes: Optional[int] = None,
        verify_checksums: bool = False,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = True,
        vocab_size: Optional[int] = None,
        dp_rank: int = 0,
        dp_size: int = 1,
        prefetch: bool = True,
        prefetch_workers: int = 2,
        shared_cache: bool = False,
    ) -> None:
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if dp_size < 1:
            raise ValueError(f"dp_size must be >= 1, got {dp_size}")
        if not (0 <= dp_rank < dp_size):
            raise ValueError(f"dp_rank must be in [0, {dp_size}), got {dp_rank}")
        if max_cache_shards < 1:
            raise ValueError(f"max_cache_shards must be >= 1, got {max_cache_shards}")
        if max_cache_bytes is not None and max_cache_bytes < 1:
            raise ValueError(f"max_cache_bytes must be >= 1, got {max_cache_bytes}")
        if prefetch_workers < 1:
            raise ValueError(f"prefetch_workers must be >= 1, got {prefetch_workers}")

        self.data_uri = str(data_uri)
        self.seq_len = int(seq_len)
        self.batch_size = int(batch_size)
        self.stride = self.seq_len + 1
        self.max_cache_shards = int(max_cache_shards)
        self.max_cache_bytes = int(max_cache_bytes) if max_cache_bytes is not None else None
        self.verify_checksums = bool(verify_checksums)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.vocab_size = vocab_size
        self.dp_rank = int(dp_rank)
        self.dp_size = int(dp_size)
        self.prefetch = bool(prefetch)
        self.prefetch_workers = int(prefetch_workers)
        self.shared_cache = bool(shared_cache)
        self.rng = np.random.default_rng(seed)

        self._rust_io = _try_import_gorgon_io()
        self._use_rust_s3 = bool(self._rust_io is not None and _is_s3_uri(self.data_uri))
        if self._use_rust_s3:
            self._fs = None
            self._remote_root = self.data_uri.rstrip("/")
            manifest_remote = f"{self._remote_root}/manifest.json"
            try:
                raw_manifest = self._rust_io.read_object_bytes(manifest_remote)
            except FileNotFoundError as exc:
                raise FileNotFoundError(
                    f"Remote shard manifest not found: {self.data_uri} (manifest.json)"
                ) from exc
            self.manifest: dict = json.loads(bytes(raw_manifest).decode("utf-8"))
        else:
            self._fs, root = _fs_for(self.data_uri)
            self._remote_root = root.rstrip("/")
            manifest_remote = f"{self._remote_root}/manifest.json"
            if not self._fs.exists(manifest_remote):
                raise FileNotFoundError(
                    f"Remote shard manifest not found: {self.data_uri} (manifest.json)"
                )

            with self._fs.open(manifest_remote, "rb") as f:
                self.manifest = json.loads(f.read().decode("utf-8"))

        self.dtype = np.dtype(self.manifest.get("dtype", "uint16"))
        raw_shards = self.manifest.get("shards")
        if not isinstance(raw_shards, list) or not raw_shards:
            raise ValueError(f"Remote manifest {manifest_remote} contains no shard entries")

        self._shards: list[_ShardSpec] = []
        total_tokens = 0
        for idx, entry in enumerate(raw_shards):
            name = entry.get("name")
            if not name:
                raise ValueError(f"Manifest {manifest_remote} has shard entry without 'name': {entry}")
            name_str = str(name)
            if (
                name_str in (".", "..")
                or "/" in name_str
                or "\\" in name_str
                or Path(name_str).name != name_str
            ):
                raise ValueError(f"Manifest {manifest_remote} contains unsafe shard name: {name_str!r}")
            n_tok = entry.get("n_tokens")
            size_b = entry.get("size_bytes")
            if n_tok is None:
                if size_b is not None:
                    n_tok = int(size_b) // self.dtype.itemsize
                else:
                    raise ValueError(f"Manifest shard '{name_str}' missing both 'n_tokens' and 'size_bytes'")
            n_tok = int(n_tok)
            shard_chunks = n_tok // self.stride
            self._shards.append(
                _ShardSpec(
                    index=idx,
                    name=name_str,
                    remote_path=f"{self._remote_root}/{name_str}.bin",
                    n_tokens=n_tok,
                    n_chunks=shard_chunks,
                    size_bytes=int(size_b) if size_b is not None else None,
                    sha256=entry.get("sha256"),
                )
            )
            total_tokens += n_tok

        self.n_tokens = total_tokens
        raw_bytes = (
            self.manifest.get("n_bytes")
            or self.manifest.get("total_raw_bytes")
            or self.manifest.get("total_volume_bytes")
        )
        self.n_bytes: Optional[int] = int(raw_bytes) if raw_bytes is not None else None

        self.n_chunks = sum(s.n_chunks for s in self._shards)
        if self.n_chunks == 0:
            raise ValueError(
                f"remote corpus {self.data_uri} too small for one chunk: "
                f"{self.n_tokens} tokens < stride {self.stride} (seq_len={self.seq_len} + 1)"
            )
        self.rank_chunks = self.n_chunks // self.dp_size
        if self.rank_chunks == 0:
            raise ValueError(
                f"remote corpus {self.data_uri} has only {self.n_chunks} chunk(s), "
                f"too few for dp_size={self.dp_size} (each rank needs >= 1 chunk)"
            )

        self._temp_dir: Optional[tempfile.TemporaryDirectory[str]] = None
        if cache_dir is None:
            self._temp_dir = tempfile.TemporaryDirectory(prefix="gorgon_r2_cache_")
            self.cache_dir = Path(self._temp_dir.name)
        else:
            self.cache_dir = Path(cache_dir)
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._cache: OrderedDict[int, Path] = OrderedDict()
        self._mmaps: dict[int, np.memmap] = {}
        self._rust_readers: dict[int, Any] = {}
        self._shared_leases: dict[int, Any] = {}
        self._use_rust_mmap = bool(
            self._rust_io is not None
            and hasattr(self._rust_io, "MmapShardReader")
            and self.dtype.name in ("uint16", "uint32", "int32", "int64")
        )
        self._pinned_shards: set[int] = set()
        self._executor: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(
                max_workers=self.prefetch_workers,
                thread_name_prefix="r2-shard-prefetch",
            )
            if (self.prefetch and self.max_cache_shards >= 2)
            else None
        )
        self._closed = False

        fp_payload = json.dumps(
            {
                "dtype": self.dtype.name,
                "shards": [
                    {"name": s.name, "n_tokens": s.n_tokens, "sha256": s.sha256}
                    for s in self._shards
                ],
            },
            sort_keys=True,
        ).encode("utf-8")
        self._corpus_fingerprint = hashlib.sha256(fp_payload).hexdigest()

        # Elastic cursor state (#534): tracks exact (shard_idx, sample_offset, rng_state)
        self._cursor_shard_idx: int = 0
        self._prev_cursor_shard_idx: int = 0
        self._cursor_sample_offset: int = 0
        self._cursor_epoch_rng_state: dict[str, Any] = _serialize_rng_state(
            self.rng.bit_generator.state
        )
        self._cursor_epoch_seed: Optional[int] = int(seed)

    def cursor_state(self) -> dict[str, Any]:
        """Return JSON-serializable elastic cursor state `(shard_idx, sample_offset, rng_state)`."""
        return {
            "version": CURSOR_VERSION,
            "shard_idx": int(self._cursor_shard_idx),
            "sample_offset": int(self._cursor_sample_offset),
            "rng_state": copy.deepcopy(self._cursor_epoch_rng_state),
            "epoch_seed": self._cursor_epoch_seed,
            "dp_rank": int(self.dp_rank),
            "dp_size": int(self.dp_size),
            "seq_len": int(self.seq_len),
            "batch_size": int(self.batch_size),
            "n_shards": len(self._shards),
            "n_chunks": int(self.n_chunks),
            "rank_chunks": int(self.rank_chunks),
            "n_tokens": int(self.n_tokens),
            "corpus_fingerprint": self._corpus_fingerprint,
        }

    def validate_cursor(self, cursor: dict[str, Any]) -> None:
        """Fail-fast validation of a saved elastic shard cursor against this loader."""
        if not isinstance(cursor, dict):
            raise ValueError(f"shard cursor must be a dict, got {type(cursor).__name__}")
        version = cursor.get("version")
        if version != CURSOR_VERSION:
            raise ValueError(f"shard cursor version {version!r} != {CURSOR_VERSION}")

        for req in ("shard_idx", "sample_offset", "rng_state"):
            if req not in cursor:
                raise ValueError(f"shard cursor missing required key {req!r}")

        shard_idx = cursor["shard_idx"]
        if isinstance(shard_idx, bool) or not isinstance(shard_idx, int):
            raise ValueError(f"shard cursor shard_idx must be an int, got {shard_idx!r}")
        if not (0 <= shard_idx < len(self._shards)):
            raise ValueError(
                f"shard cursor shard_idx {shard_idx} is out of range for {len(self._shards)} shards"
            )

        sample_offset = cursor["sample_offset"]
        if isinstance(sample_offset, bool) or not isinstance(sample_offset, int):
            raise ValueError(f"shard cursor sample_offset must be an int, got {sample_offset!r}")
        if not (0 <= sample_offset <= self.rank_chunks):
            raise ValueError(
                f"shard cursor sample_offset {sample_offset} is out of range [0, {self.rank_chunks}]"
            )

        rng_state = cursor["rng_state"]
        if not isinstance(rng_state, dict) or "bit_generator" not in rng_state:
            raise ValueError("shard cursor rng_state must be a NumPy BitGenerator state dict")
        try:
            restored_state = _deserialize_rng_state(rng_state)
            probe_rng = np.random.default_rng()
            probe_rng.bit_generator.state = restored_state
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"shard cursor rng_state is invalid: {exc}") from exc

        checks = (
            ("n_shards", len(self._shards)),
            ("n_chunks", self.n_chunks),
            ("n_tokens", self.n_tokens),
            ("dp_rank", self.dp_rank),
            ("dp_size", self.dp_size),
            ("seq_len", self.seq_len),
        )
        for key, expected in checks:
            if key in cursor:
                raw_val = cursor[key]
                if isinstance(raw_val, bool) or not isinstance(raw_val, int):
                    raise ValueError(
                        f"shard cursor {key} must be an int, got {raw_val!r}"
                    )
                if raw_val != expected:
                    raise ValueError(
                        f"shard cursor {key} mismatch: saved={raw_val!r}, current={expected!r}"
                    )

        if "corpus_fingerprint" in cursor and cursor["corpus_fingerprint"] != self._corpus_fingerprint:
            raise ValueError(
                "shard cursor corpus_fingerprint mismatch: saved corpus does not match current shards"
            )

    def _build_rank_schedule(self, rng: np.random.Generator) -> list[tuple[int, int]]:
        """Build this rank's deterministic `(shard_idx, chunk_idx)` epoch schedule."""
        shard_order = np.arange(len(self._shards))
        if self.shuffle:
            rng.shuffle(shard_order)

        full_schedule: list[tuple[int, int]] = []
        for s_idx in shard_order:
            spec = self._shards[int(s_idx)]
            if spec.n_chunks == 0:
                continue
            local_order = np.arange(spec.n_chunks)
            if self.shuffle:
                rng.shuffle(local_order)
            for c_idx in local_order:
                full_schedule.append((int(s_idx), int(c_idx)))

        if self.dp_size > 1:
            usable = self.rank_chunks * self.dp_size
            full_schedule = full_schedule[:usable][self.dp_rank::self.dp_size]
        return full_schedule

    def adapt_cursor_for_rank(self, cursor: dict[str, Any]) -> dict[str, Any]:
        """Adapt a shared rank-0 cursor to this loader's `dp_rank` without mutating input.

        Only adapts when `self.dp_size > 1`, `self.dp_rank > 0`, and `cursor` originated
        from `dp_rank == 0` with matching `dp_size`. Preserves all validation metadata
        (`sample_offset`, `rng_state`, `dp_size`, `n_shards`, `n_chunks`, `seq_len`,
        `corpus_fingerprint`, etc.) and recomputes `shard_idx` for this rank at
        `sample_offset`. `validate_cursor()` itself remains strict on `dp_rank`.
        """
        if not isinstance(cursor, dict):
            return cursor
        adapted = copy.deepcopy(cursor)
        raw_dp_rank = adapted.get("dp_rank")
        raw_dp_size = adapted.get("dp_size")
        if (
            self.dp_size <= 1
            or self.dp_rank <= 0
            or isinstance(raw_dp_rank, bool)
            or raw_dp_rank != 0
            or isinstance(raw_dp_size, bool)
            or raw_dp_size != self.dp_size
        ):
            return adapted

        adapted["dp_rank"] = int(self.dp_rank)
        adapted["batch_size"] = int(self.batch_size)
        adapted["rank_chunks"] = int(self.rank_chunks)
        sample_offset = adapted.get("sample_offset")
        rng_state = adapted.get("rng_state")
        if (
            isinstance(sample_offset, int)
            and not isinstance(sample_offset, bool)
            and 0 <= sample_offset <= self.rank_chunks
            and isinstance(rng_state, dict)
            and "bit_generator" in rng_state
        ):
            try:
                probe_rng = np.random.default_rng()
                probe_rng.bit_generator.state = _deserialize_rng_state(rng_state)
                full_schedule = self._build_rank_schedule(probe_rng)
                yielded = min(sample_offset, len(full_schedule))
                if yielded < len(full_schedule):
                    adapted["shard_idx"] = int(full_schedule[yielded][0])
                elif full_schedule:
                    adapted["shard_idx"] = int(full_schedule[-1][0])
                else:
                    adapted["shard_idx"] = 0
            except (KeyError, TypeError, ValueError):
                pass
        return adapted

    def adapt_cursor_for_world_size(self, cursor: dict[str, Any]) -> dict[str, Any]:
        """Adapt a rank-0 cursor across elastic `dp_size` changes (e.g. `8x <-> 4x`) with 0 duplicate tokens (#576).

        When `old_dp_size` ranks consumed `old_sample_offset` samples each in lockstep, the exact
        global prefix consumed is `global_consumed = old_sample_offset * old_dp_size`. Provided
        `global_consumed` is divisible by `self.dp_size` (guaranteed when `dp_size * grad_accum`
        is preserved across `8x <-> 4x`), each rank in the new topology resumes at
        `new_sample_offset = global_consumed // self.dp_size`, yielding the exact disjoint tail.
        """
        if not isinstance(cursor, dict):
            return cursor
        raw_dp_size = cursor.get("dp_size")
        raw_offset = cursor.get("sample_offset")
        if (
            isinstance(raw_dp_size, bool)
            or not isinstance(raw_dp_size, int)
            or raw_dp_size < 1
            or isinstance(raw_offset, bool)
            or not isinstance(raw_offset, int)
            or raw_offset < 0
        ):
            raise ValueError(
                f"invalid cursor for elastic world_size adaptation: dp_size={raw_dp_size!r}, "
                f"sample_offset={raw_offset!r}"
            )
        if raw_dp_size == self.dp_size:
            adapted_same = self.adapt_cursor_for_rank(cursor)
            if isinstance(adapted_same, dict):
                adapted_same["batch_size"] = int(self.batch_size)
                adapted_same["rank_chunks"] = int(self.rank_chunks)
            return adapted_same

        global_consumed = raw_offset * raw_dp_size
        if global_consumed % self.dp_size != 0:
            raise ValueError(
                f"global_consumed={global_consumed} (offset={raw_offset} * old_dp_size={raw_dp_size}) "
                f"is not evenly divisible by new dp_size={self.dp_size}"
            )
        new_offset = global_consumed // self.dp_size
        adapted = copy.deepcopy(cursor)
        adapted["dp_size"] = int(self.dp_size)
        adapted["dp_rank"] = int(self.dp_rank)
        adapted["batch_size"] = int(self.batch_size)
        adapted["rank_chunks"] = int(self.rank_chunks)
        adapted["sample_offset"] = int(new_offset)

        rng_state = adapted.get("rng_state")
        if isinstance(rng_state, dict) and "bit_generator" in rng_state:
            probe_rng = np.random.default_rng()
            probe_rng.bit_generator.state = _deserialize_rng_state(rng_state)
            full_schedule = self._build_rank_schedule(probe_rng)
            yielded = min(new_offset, len(full_schedule))
            if yielded < len(full_schedule):
                adapted["shard_idx"] = int(full_schedule[yielded][0])
            elif full_schedule:
                adapted["shard_idx"] = int(full_schedule[-1][0])
            else:
                adapted["shard_idx"] = 0
        return adapted

    def seek_cursor(self, cursor: dict[str, Any]) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Restore exact `(shard_idx, sample_offset, rng_state)` cursor and yield remaining batches."""
        self.validate_cursor(cursor)
        return self.epoch(cursor=cursor)

    def __len__(self) -> int:
        full = self.rank_chunks // self.batch_size
        return full if self.drop_last else (self.rank_chunks + self.batch_size - 1) // self.batch_size

    def _close_mmap_locked(self, shard_idx: int) -> None:
        mm = self._mmaps.pop(shard_idx, None)
        if mm is not None and hasattr(mm, "_mmap") and mm._mmap is not None:
            mm._mmap.close()
        reader = self._rust_readers.pop(shard_idx, None)
        if reader is not None and hasattr(reader, "close"):
            reader.close()
        lease_fh = self._shared_leases.pop(shard_idx, None)
        if lease_fh is not None:
            try:
                import fcntl as _fcntl
                _fcntl.flock(lease_fh.fileno(), _fcntl.LOCK_UN)
            except Exception:
                pass
            try:
                lease_fh.close()
            except Exception:
                pass

    def _try_unlink_victim(self, shard_idx: int, path: Path) -> None:
        """Unlink an evicted shard file, respecting cross-process shared leases."""
        if not self.shared_cache:
            path.unlink(missing_ok=True)
            return
        try:
            import fcntl as _fcntl
        except ImportError:
            # Without POSIX flock, avoid unlinking out from under peer ranks in shared cache.
            return
        spec = self._shards[shard_idx]
        lock_path = self.cache_dir / f".{spec.name}.lock"
        lock_fh = None
        try:
            lock_fh = open(lock_path, "a+b")
            _fcntl.flock(lock_fh.fileno(), _fcntl.LOCK_EX | _fcntl.LOCK_NB)
            path.unlink(missing_ok=True)
        except BlockingIOError:
            # Another local rank currently holds a shared lease or download lock on this shard.
            return
        finally:
            if lock_fh is not None:
                try:
                    _fcntl.flock(lock_fh.fileno(), _fcntl.LOCK_UN)
                except Exception:
                    pass
                lock_fh.close()

    def _acquire_shared_lease(self, shard_idx: int) -> None:
        """Hold a non-exclusive POSIX `LOCK_SH` lease on a shared-cache shard while mapped."""
        if not self.shared_cache:
            return
        with self._lock:
            if shard_idx in self._shared_leases:
                return
        try:
            import fcntl as _fcntl
        except ImportError:
            return
        spec = self._shards[shard_idx]
        lock_path = self.cache_dir / f".{spec.name}.lock"
        lease_fh = open(lock_path, "a+b")
        try:
            _fcntl.flock(lease_fh.fileno(), _fcntl.LOCK_SH)
        except BaseException:
            lease_fh.close()
            raise
        with self._lock:
            if shard_idx in self._shared_leases:
                try:
                    _fcntl.flock(lease_fh.fileno(), _fcntl.LOCK_UN)
                except Exception:
                    pass
                lease_fh.close()
            else:
                self._shared_leases[shard_idx] = lease_fh

    def _cached_bytes_locked(self) -> int:
        total = 0
        for p in self._cache.values():
            try:
                total += p.stat().st_size
            except OSError:
                pass
        return total

    def _evict_for_slot_locked(self, reserve_slots: int = 1, incoming_bytes: int = 0) -> None:
        """Evict LRU unpinned shards so adding `reserve_slots` stays within cache limits."""
        target_max = max(0, self.max_cache_shards - reserve_slots)
        while len(self._cache) > target_max:
            victim = next((idx for idx in self._cache if idx not in self._pinned_shards), None)
            if victim is None:
                break
            self._close_mmap_locked(victim)
            path = self._cache.pop(victim)
            self._try_unlink_victim(victim, path)

        if self.max_cache_bytes is not None:
            while self._cache and (self._cached_bytes_locked() + incoming_bytes > self.max_cache_bytes):
                victim = next((idx for idx in self._cache if idx not in self._pinned_shards), None)
                if victim is None:
                    break
                self._close_mmap_locked(victim)
                path = self._cache.pop(victim)
                self._try_unlink_victim(victim, path)

    def _verify_file(self, path: Path, spec: _ShardSpec) -> None:
        actual_size = path.stat().st_size
        if spec.size_bytes is not None and actual_size != spec.size_bytes:
            raise ValueError(
                f"Shard {spec.name}.bin size mismatch: expected {spec.size_bytes} bytes, got {actual_size}"
            )
        if spec.sha256 is not None:
            actual_sha = sha256_file(path)
            if actual_sha != spec.sha256:
                raise ValueError(
                    f"Shard {spec.name}.bin SHA-256 mismatch: expected {spec.sha256}, got {actual_sha}"
                )

    def _ensure_cached(self, shard_idx: int) -> Path:
        spec = self._shards[shard_idx]
        with self._lock:
            if shard_idx in self._cache and self._cache[shard_idx].is_file():
                self._cache.move_to_end(shard_idx)
                return self._cache[shard_idx]

        final_path = self.cache_dir / f"{spec.name}.bin"
        if final_path.is_file():
            try:
                if self.verify_checksums:
                    self._verify_file(final_path, spec)
                existing_bytes = final_path.stat().st_size
                with self._lock:
                    self._evict_for_slot_locked(reserve_slots=1, incoming_bytes=existing_bytes)
                    self._cache[shard_idx] = final_path
                    self._cache.move_to_end(shard_idx)
                return final_path
            except (ValueError, FileNotFoundError):
                if not self.shared_cache:
                    final_path.unlink(missing_ok=True)

        tmp_path = self.cache_dir / f".{spec.name}.{uuid.uuid4().hex}.tmp"
        lock_fh = None
        try:
            if self.shared_cache:
                try:
                    import fcntl as _fcntl
                except ImportError:
                    _fcntl = None
                if _fcntl is not None:
                    lock_path = self.cache_dir / f".{spec.name}.lock"
                    lock_fh = open(lock_path, "a+b")
                    _fcntl.flock(lock_fh.fileno(), _fcntl.LOCK_EX)
                    # Double-check after acquiring cross-process lock: another rank on this
                    # node may have finished downloading and atomically replacing `final_path`.
                    if final_path.is_file():
                        try:
                            if self.verify_checksums:
                                self._verify_file(final_path, spec)
                            existing_bytes = final_path.stat().st_size
                            with self._lock:
                                self._evict_for_slot_locked(
                                    reserve_slots=1, incoming_bytes=existing_bytes
                                )
                                self._cache[shard_idx] = final_path
                                self._cache.move_to_end(shard_idx)
                            return final_path
                        except ValueError:
                            final_path.unlink(missing_ok=True)
            if self._use_rust_s3:
                self._rust_io.download_shard_verified(
                    spec.remote_path,
                    str(tmp_path),
                    expected_size=spec.size_bytes if self.verify_checksums else None,
                    expected_sha256=spec.sha256 if self.verify_checksums else None,
                )
            else:
                self._fs.get_file(spec.remote_path, str(tmp_path))
                if self.verify_checksums:
                    self._verify_file(tmp_path, spec)
            incoming_bytes = tmp_path.stat().st_size
            with self._lock:
                self._evict_for_slot_locked(reserve_slots=1, incoming_bytes=incoming_bytes)
                os.replace(tmp_path, final_path)
                self._cache[shard_idx] = final_path
                self._cache.move_to_end(shard_idx)
            return final_path
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        finally:
            if lock_fh is not None:
                try:
                    import fcntl as _fcntl
                    _fcntl.flock(lock_fh.fileno(), _fcntl.LOCK_UN)
                except Exception:
                    pass
                lock_fh.close()

    def _open_rust_reader(self, shard_idx: int) -> Any:
        spec = self._shards[shard_idx]
        for _ in range(2):
            path = self._ensure_cached(shard_idx)
            self._acquire_shared_lease(shard_idx)
            try:
                with self._lock:
                    reader = self._rust_readers.get(shard_idx)
                    if reader is None:
                        reader = self._rust_io.MmapShardReader(
                            str(path), self.dtype.name, spec.n_tokens
                        )
                        self._rust_readers[shard_idx] = reader
                    self._cache.move_to_end(shard_idx)
                    return reader
            except FileNotFoundError:
                with self._lock:
                    self._close_mmap_locked(shard_idx)
                    self._cache.pop(shard_idx, None)
        raise FileNotFoundError(f"Shard {spec.name}.bin disappeared from shared cache")

    def _open_shard(self, shard_idx: int) -> np.memmap:
        spec = self._shards[shard_idx]
        for _ in range(2):
            path = self._ensure_cached(shard_idx)
            self._acquire_shared_lease(shard_idx)
            try:
                with self._lock:
                    mm = self._mmaps.get(shard_idx)
                    if mm is None:
                        mm = np.memmap(path, dtype=self.dtype, mode="r", shape=(spec.n_tokens,))
                        self._mmaps[shard_idx] = mm
                    self._cache.move_to_end(shard_idx)
                    return mm
            except FileNotFoundError:
                with self._lock:
                    self._close_mmap_locked(shard_idx)
                    self._cache.pop(shard_idx, None)
        raise FileNotFoundError(f"Shard {spec.name}.bin disappeared from shared cache")

    def _collate(self, batch: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        arr = np.stack(batch)
        if self.vocab_size is not None:
            top = int(arr.max())
            if top >= self.vocab_size:
                raise ValueError(
                    f"token id {top} >= vocab_size {self.vocab_size} in {self.data_uri}"
                )
        return arr[:, :-1], arr[:, 1:]

    def epoch(
        self,
        reseed: Optional[int] = None,
        skip_batches: int = 0,
        *,
        cursor: Optional[dict[str, Any]] = None,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield `(inputs, targets)` batches for one pass over this rank's shard partition."""
        if self._closed:
            raise RuntimeError("R2ShardStreamLoader is closed")

        if cursor is not None:
            if reseed is not None or skip_batches != 0:
                raise ValueError("cursor cannot be combined with reseed or skip_batches")
            self.validate_cursor(cursor)
            restored_state = _deserialize_rng_state(cursor["rng_state"])
            self.rng = np.random.default_rng()
            self.rng.bit_generator.state = restored_state
            epoch_seed = cursor.get("epoch_seed")
            start_sample_offset = int(cursor["sample_offset"])
        else:
            if skip_batches < 0:
                raise ValueError(f"skip_batches must be >= 0, got {skip_batches}")
            if reseed is not None:
                self.rng = np.random.default_rng(reseed)
                epoch_seed = int(reseed)
            else:
                epoch_seed = None
            start_sample_offset = skip_batches * self.batch_size

        self._cursor_epoch_rng_state = _serialize_rng_state(self.rng.bit_generator.state)
        self._cursor_epoch_seed = epoch_seed

        full_schedule = self._build_rank_schedule(self.rng)

        yielded_samples = min(start_sample_offset, len(full_schedule))
        self._cursor_sample_offset = yielded_samples
        if yielded_samples < len(full_schedule):
            self._cursor_shard_idx = full_schedule[yielded_samples][0]
        elif full_schedule:
            self._cursor_shard_idx = full_schedule[-1][0]
        else:
            self._cursor_shard_idx = 0
        self._prev_cursor_shard_idx = self._cursor_shard_idx

        schedule = full_schedule[start_sample_offset:]

        # Group consecutive entries by shard so each shard is opened once and prefetched cleanly.
        groups: list[tuple[int, list[int]]] = []
        for s_idx, c_idx in schedule:
            if groups and groups[-1][0] == s_idx:
                groups[-1][1].append(c_idx)
            else:
                groups.append((s_idx, [c_idx]))

        batch: list[np.ndarray] = []
        carry_inp: Optional[np.ndarray] = None
        carry_tgt: Optional[np.ndarray] = None
        carry_len = 0
        prefetch_futs: dict[int, Future[Path]] = {}
        prefetch_depth = min(self.prefetch_workers, max(1, self.max_cache_shards - 1))

        try:
            for g_pos, (s_idx, chunk_indices) in enumerate(groups):
                # Pin current shard before waiting/opening so LRU/byte eviction can never touch it.
                with self._lock:
                    self._pinned_shards.add(s_idx)

                try:
                    # Wait for any in-flight prefetch targeting this shard.
                    fut = prefetch_futs.pop(s_idx, None)
                    if fut is not None:
                        fut.result()

                    rust_reader = self._open_rust_reader(s_idx) if self._use_rust_mmap else None
                    mm = None if rust_reader is not None else self._open_shard(s_idx)

                    # Prefetch up to `prefetch_depth` upcoming distinct shards in the background
                    # while iterating this shard, pinning each so eviction cannot touch them.
                    if self._executor is not None:
                        for lookahead in range(1, prefetch_depth + 1):
                            if g_pos + lookahead >= len(groups):
                                break
                            next_shard = groups[g_pos + lookahead][0]
                            if next_shard == s_idx or next_shard in prefetch_futs:
                                continue
                            with self._lock:
                                self._pinned_shards.add(next_shard)
                            try:
                                prefetch_futs[next_shard] = self._executor.submit(
                                    self._ensure_cached, next_shard
                                )
                            except BaseException:
                                with self._lock:
                                    self._pinned_shards.discard(next_shard)
                                raise

                    if rust_reader is not None:
                        pos = 0
                        n_group = len(chunk_indices)
                        while pos < n_group:
                            need = self.batch_size - carry_len
                            take = chunk_indices[pos : pos + need]
                            pos += len(take)
                            inp_part, tgt_part = rust_reader.read_batch(
                                take, self.stride, self.vocab_size
                            )
                            if carry_len == 0 and len(take) == self.batch_size:
                                self._prev_cursor_shard_idx = self._cursor_shard_idx
                                yielded_samples += self.batch_size
                                self._cursor_sample_offset = yielded_samples
                                if yielded_samples < len(full_schedule):
                                    self._cursor_shard_idx = full_schedule[yielded_samples][0]
                                else:
                                    self._cursor_shard_idx = s_idx
                                yield inp_part, tgt_part
                            else:
                                if carry_inp is None:
                                    carry_inp, carry_tgt = inp_part, tgt_part
                                else:
                                    assert carry_tgt is not None
                                    carry_inp = np.concatenate((carry_inp, inp_part), axis=0)
                                    carry_tgt = np.concatenate((carry_tgt, tgt_part), axis=0)
                                carry_len += len(take)
                                if carry_len == self.batch_size:
                                    assert carry_inp is not None and carry_tgt is not None
                                    self._prev_cursor_shard_idx = self._cursor_shard_idx
                                    yielded_samples += carry_len
                                    self._cursor_sample_offset = yielded_samples
                                    if yielded_samples < len(full_schedule):
                                        self._cursor_shard_idx = full_schedule[yielded_samples][0]
                                    else:
                                        self._cursor_shard_idx = s_idx
                                    out_inp, out_tgt = carry_inp, carry_tgt
                                    carry_inp = None
                                    carry_tgt = None
                                    carry_len = 0
                                    yield out_inp, out_tgt
                    else:
                        assert mm is not None
                        for c_idx in chunk_indices:
                            start = c_idx * self.stride
                            chunk = np.asarray(mm[start : start + self.stride], dtype=np.int64)
                            batch.append(chunk)
                            if len(batch) == self.batch_size:
                                self._prev_cursor_shard_idx = self._cursor_shard_idx
                                yielded_samples += len(batch)
                                self._cursor_sample_offset = yielded_samples
                                if yielded_samples < len(full_schedule):
                                    self._cursor_shard_idx = full_schedule[yielded_samples][0]
                                else:
                                    self._cursor_shard_idx = s_idx
                                yield self._collate(batch)
                                batch = []
                finally:
                    with self._lock:
                        self._pinned_shards.discard(s_idx)

            if carry_len > 0 and not self.drop_last:
                assert carry_inp is not None and carry_tgt is not None
                self._prev_cursor_shard_idx = self._cursor_shard_idx
                yielded_samples += carry_len
                self._cursor_sample_offset = yielded_samples
                if yielded_samples < len(full_schedule):
                    self._cursor_shard_idx = full_schedule[yielded_samples][0]
                elif full_schedule:
                    self._cursor_shard_idx = full_schedule[-1][0]
                yield carry_inp, carry_tgt
            elif batch and not self.drop_last:
                self._prev_cursor_shard_idx = self._cursor_shard_idx
                yielded_samples += len(batch)
                self._cursor_sample_offset = yielded_samples
                if yielded_samples < len(full_schedule):
                    self._cursor_shard_idx = full_schedule[yielded_samples][0]
                elif full_schedule:
                    self._cursor_shard_idx = full_schedule[-1][0]
                yield self._collate(batch)
        finally:
            try:
                for fut in prefetch_futs.values():
                    try:
                        fut.result()
                    except Exception:
                        pass
            finally:
                if prefetch_futs:
                    with self._lock:
                        for pf_idx in prefetch_futs:
                            self._pinned_shards.discard(pf_idx)

    def close(self) -> None:
        """Shut down background prefetching, close open mmaps, and clean temporary cache."""
        if self._closed:
            return
        self._closed = True
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        with self._lock:
            for shard_idx in list(set(self._mmaps.keys()) | set(self._rust_readers.keys())):
                self._close_mmap_locked(shard_idx)
            self._pinned_shards.clear()
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None

    def __enter__(self) -> "R2ShardStreamLoader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def _stream_hash_and_size(
    fs: Any,
    remote_path: str,
    *,
    validate_binary_bounds: bool = False,
) -> tuple[str, int]:
    """Compute `(sha256_hex, size_bytes)` by streaming from an fsspec filesystem.

    When `validate_binary_bounds=True`, also validates that every byte is in `{0, 1}`.
    """
    h = hashlib.sha256()
    total = 0
    with fs.open(remote_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            if validate_binary_bounds and chunk:
                max_val = int(np.frombuffer(chunk, dtype=np.uint8).max())
                if max_val > 1:
                    raise ValueError(
                        f"Corrupt .bounds sidecar {remote_path!r}: found out-of-range flag value {max_val} (expected 0 or 1)"
                    )
            h.update(chunk)
            total += len(chunk)
    return h.hexdigest(), total


def verify_merged_stage_shards(
    data_uri: str,
    *,
    seq_len: int = 8192,
    batch_size: int = 2,
    max_batches: int = 2,
    max_cache_shards: int = 2,
    verify_all_sidecars: bool = False,
    sample_shards: int = 4,
    require_zero_overlap: bool = True,
    expected_dtype: str = "uint16",
    strict_sidecar_checksums: bool = False,
) -> dict[str, Any]:
    """Bounded-cache streaming smoke verifier for merged R2/fsspec stage manifests (#570).

    Streams up to `max_batches` via `R2ShardStreamLoader(..., verify_checksums=True,
    max_cache_shards=max_cache_shards)` and verifies `.bin`, `.bounds`, and `.domains`
    existence, `expected_dtype` (default `"uint16"`), exact token-to-sidecar byte alignment,
    `.bin` SHA-256 digests (`sha256`), `has_domains: True`, and
    `decontamination.zero_overlap_verified: True`. Sidecar digests (`bounds_sha256`,
    `domains_sha256`) are always required for delta shards (`delta_merges.added_shards`)
    and are also required for baseline shards when `strict_sidecar_checksums=True`; legacy
    baseline shards lacking sidecar digests are reported explicitly in
    `skipped_baseline_sidecar_checksums` and `missing_sidecar_checksums`.
    """
    if max_batches < 1:
        raise ValueError(f"max_batches must be >= 1, got {max_batches}")
    if sample_shards < 0:
        raise ValueError(f"sample_shards must be >= 0, got {sample_shards}")

    with R2ShardStreamLoader(
        data_uri,
        seq_len=seq_len,
        batch_size=batch_size,
        max_cache_shards=max_cache_shards,
        verify_checksums=True,
        shuffle=False,
        drop_last=False,
    ) as loader:
        manifest = loader.manifest
        expected_np_dtype = np.dtype(expected_dtype)
        if loader.dtype != expected_np_dtype:
            raise ValueError(
                f"Merged stage manifest at {data_uri} must have dtype={expected_np_dtype.name!r}, "
                f"got {loader.dtype.name!r}"
            )
        if manifest.get("has_domains") is not True:
            raise ValueError(
                f"Merged stage manifest at {data_uri} must have has_domains=True, "
                f"got {manifest.get('has_domains')!r}"
            )

        decon = manifest.get("decontamination")
        zero_overlap = isinstance(decon, dict) and decon.get("zero_overlap_verified") is True
        if require_zero_overlap and not zero_overlap:
            raise ValueError(
                f"Merged stage manifest at {data_uri} failed decontamination.zero_overlap_verified check: "
                f"{decon!r}"
            )

        # 1. Stream sample batches through bounded-cache loader with SHA-256 verification.
        batches_streamed = 0
        for x, y in loader.epoch(reseed=0):
            if x.shape != y.shape or x.ndim != 2 or x.shape[1] != seq_len:
                raise ValueError(
                    f"Unexpected batch shapes from {data_uri}: x={x.shape}, y={y.shape}, seq_len={seq_len}"
                )
            cached_bins = list(loader.cache_dir.glob("*.bin"))
            if len(cached_bins) > max_cache_shards:
                raise RuntimeError(
                    f"Cache limit exceeded for {data_uri}: {len(cached_bins)} > max_cache_shards={max_cache_shards}"
                )
            batches_streamed += 1
            if batches_streamed >= max_batches:
                break

        if batches_streamed < 1:
            raise ValueError(f"No batches could be streamed from {data_uri} with seq_len={seq_len}")

        # 2. Select shards to verify sidecars & checksums: all delta shards + baseline sample (or all).
        raw_shards: list[dict[str, Any]] = list(manifest.get("shards") or [])
        manifest_shard_names = {str(s.get("name", "")) for s in raw_shards}
        delta_names: set[str] = set()
        for merge_rec in manifest.get("delta_merges") or []:
            if isinstance(merge_rec, dict):
                for s_name in merge_rec.get("added_shards") or []:
                    delta_names.add(str(s_name))

        missing_delta_shards = sorted(delta_names - manifest_shard_names)
        if missing_delta_shards:
            raise ValueError(
                f"Merged stage manifest at {data_uri} records delta_merges.added_shards absent from "
                f"manifest['shards']: {missing_delta_shards}"
            )

        if verify_all_sidecars:
            target_entries = raw_shards
        else:
            delta_entries = [s for s in raw_shards if str(s.get("name", "")) in delta_names]
            baseline_entries = [s for s in raw_shards if str(s.get("name", "")) not in delta_names]
            if sample_shards <= 0:
                sampled_baseline: list[dict[str, Any]] = []
            elif len(baseline_entries) <= sample_shards:
                sampled_baseline = baseline_entries
            else:
                half = max(1, sample_shards // 2)
                tail_n = sample_shards - half
                sampled_baseline = baseline_entries[:half] + (baseline_entries[-tail_n:] if tail_n > 0 else [])
            seen_names: set[str] = set()
            target_entries = []
            for entry in sampled_baseline + delta_entries:
                ename = str(entry.get("name", ""))
                if ename not in seen_names:
                    seen_names.add(ename)
                    target_entries.append(entry)

        # 3. Verify .bin, .bounds, .domains presence, exact token-length alignment, and SHA-256 digests.
        if loader._fs is not None:
            sidecar_fs, sidecar_root = loader._fs, loader._remote_root
        else:
            sidecar_fs, raw_sidecar_root = _fs_for(data_uri)
            sidecar_root = raw_sidecar_root.rstrip("/")
        itemsize = int(loader.dtype.itemsize)
        verified_names: list[str] = []
        sidecar_checksums_verified: list[str] = []
        skipped_baseline_sidecar_checksums: list[str] = []
        for entry in target_entries:
            name = str(entry["name"])
            bin_path = f"{sidecar_root}/{name}.bin"
            bounds_path = f"{sidecar_root}/{name}.bounds"
            domains_path = f"{sidecar_root}/{name}.domains"

            for ext, remote_path in ((".bin", bin_path), (".bounds", bounds_path), (".domains", domains_path)):
                if not sidecar_fs.exists(remote_path):
                    raise FileNotFoundError(
                        f"Shard {name!r} missing required {ext} sidecar in {data_uri} ({remote_path})"
                    )

            bin_sha, bin_bytes = _stream_hash_and_size(sidecar_fs, bin_path)
            bounds_sha, bounds_bytes = _stream_hash_and_size(
                sidecar_fs, bounds_path, validate_binary_bounds=True
            )
            domains_sha, domains_bytes = _stream_hash_and_size(sidecar_fs, domains_path)

            if bin_bytes % itemsize != 0:
                raise ValueError(
                    f"Shard {name!r} .bin byte length {bin_bytes} not divisible by {loader.dtype.name} itemsize {itemsize}"
                )
            bin_tokens = bin_bytes // itemsize
            if bounds_bytes != bin_tokens:
                raise ValueError(
                    f"Shard {name!r} .bounds byte length {bounds_bytes} != .bin token count {bin_tokens}"
                )
            if domains_bytes != bin_tokens:
                raise ValueError(
                    f"Shard {name!r} .domains byte length {domains_bytes} != .bin token count {bin_tokens}"
                )
            if "n_tokens" in entry and int(entry["n_tokens"]) != bin_tokens:
                raise ValueError(
                    f"Shard {name!r} manifest n_tokens={entry['n_tokens']} != .bin token count {bin_tokens}"
                )

            expected_bin_sha = entry.get("sha256")
            if not expected_bin_sha:
                raise ValueError(f"Shard {name!r} missing required 'sha256' in manifest {data_uri}")
            if str(expected_bin_sha) != bin_sha:
                raise ValueError(
                    f"Shard {name!r} .bin sha256 mismatch: expected {expected_bin_sha}, got {bin_sha}"
                )

            require_sidecar_sha = (name in delta_names) or strict_sidecar_checksums
            expected_bounds_sha = entry.get("bounds_sha256")
            if require_sidecar_sha and not expected_bounds_sha:
                kind = "Delta shard" if name in delta_names else "Shard"
                raise ValueError(f"{kind} {name!r} missing required 'bounds_sha256' in manifest {data_uri}")
            if expected_bounds_sha and str(expected_bounds_sha) != bounds_sha:
                raise ValueError(
                    f"Shard {name!r} .bounds bounds_sha256 mismatch: expected {expected_bounds_sha}, got {bounds_sha}"
                )

            expected_domains_sha = entry.get("domains_sha256")
            if require_sidecar_sha and not expected_domains_sha:
                kind = "Delta shard" if name in delta_names else "Shard"
                raise ValueError(f"{kind} {name!r} missing required 'domains_sha256' in manifest {data_uri}")
            if expected_domains_sha and str(expected_domains_sha) != domains_sha:
                raise ValueError(
                    f"Shard {name!r} .domains domains_sha256 mismatch: expected {expected_domains_sha}, got {domains_sha}"
                )

            if expected_bounds_sha and expected_domains_sha:
                sidecar_checksums_verified.append(name)
            else:
                skipped_baseline_sidecar_checksums.append(name)

            verified_names.append(name)

        return {
            "data_uri": str(data_uri),
            "seq_len": int(seq_len),
            "n_shards": len(loader._shards),
            "n_tokens": int(loader.n_tokens),
            "batches_streamed": batches_streamed,
            "max_cache_shards": int(max_cache_shards),
            "verified_shards": verified_names,
            "delta_shards_verified": sorted(n for n in verified_names if n in delta_names),
            "sidecar_checksums_verified": sidecar_checksums_verified,
            "skipped_baseline_sidecar_checksums": skipped_baseline_sidecar_checksums,
            "missing_sidecar_checksums": len(skipped_baseline_sidecar_checksums),
            "has_domains": True,
            "zero_overlap_verified": zero_overlap,
        }


def main(argv: Optional[list[str]] = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Bounded-cache R2/fsspec merged shard smoke verifier (#570)")
    ap.add_argument("--verify-uri", required=True, help="Stage shard directory URI to smoke-verify")
    ap.add_argument("--seq-len", type=int, default=8192, help="Sequence length for streaming smoke read")
    ap.add_argument("--batch-size", type=int, default=2, help="Batch size for streaming smoke read")
    ap.add_argument("--max-batches", type=int, default=2, help="Number of batches to stream (default: 2)")
    ap.add_argument("--max-cache-shards", type=int, default=2, help="Bounded shard cache limit (default: 2)")
    ap.add_argument("--sample-shards", type=int, default=4, help="Baseline shards to sidecar-verify in addition to all delta shards")
    ap.add_argument("--verify-all-sidecars", action="store_true", help="Verify .bin/.bounds/.domains sidecars for every shard")
    ap.add_argument("--strict-sidecar-checksums", action="store_true", help="Require bounds_sha256 and domains_sha256 on baseline shards as well as delta shards")
    ap.add_argument("--no-require-zero-overlap", action="store_true", help="Skip decontamination.zero_overlap_verified check")
    args = ap.parse_args(argv)

    summary = verify_merged_stage_shards(
        args.verify_uri,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        max_batches=args.max_batches,
        max_cache_shards=args.max_cache_shards,
        verify_all_sidecars=args.verify_all_sidecars,
        sample_shards=args.sample_shards,
        require_zero_overlap=not args.no_require_zero_overlap,
        strict_sidecar_checksums=args.strict_sidecar_checksums,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

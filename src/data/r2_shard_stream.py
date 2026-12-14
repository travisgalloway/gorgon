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

import json
import os
import tempfile
import threading
import uuid
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

from .r2_sync import _fs_for, sha256_file

DEFAULT_R2_SHARDS_URI = "s3://gorgon-training/data/shards/"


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
        self.rng = np.random.default_rng(seed)

        self._fs, root = _fs_for(self.data_uri)
        self._remote_root = root.rstrip("/")
        manifest_remote = f"{self._remote_root}/manifest.json"
        if not self._fs.exists(manifest_remote):
            raise FileNotFoundError(f"Remote shard manifest not found: {self.data_uri} (manifest.json)")

        with self._fs.open(manifest_remote, "rb") as f:
            self.manifest: dict = json.loads(f.read().decode("utf-8"))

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
        self._pinned_shards: set[int] = set()
        self._executor: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="r2-shard-prefetch")
            if (self.prefetch and self.max_cache_shards >= 2)
            else None
        )
        self._closed = False

    def __len__(self) -> int:
        full = self.rank_chunks // self.batch_size
        return full if self.drop_last else (self.rank_chunks + self.batch_size - 1) // self.batch_size

    def _close_mmap_locked(self, shard_idx: int) -> None:
        mm = self._mmaps.pop(shard_idx, None)
        if mm is not None and hasattr(mm, "_mmap") and mm._mmap is not None:
            mm._mmap.close()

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
            path.unlink(missing_ok=True)

        if self.max_cache_bytes is not None:
            while self._cache and (self._cached_bytes_locked() + incoming_bytes > self.max_cache_bytes):
                victim = next((idx for idx in self._cache if idx not in self._pinned_shards), None)
                if victim is None:
                    break
                self._close_mmap_locked(victim)
                path = self._cache.pop(victim)
                path.unlink(missing_ok=True)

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
            except ValueError:
                final_path.unlink(missing_ok=True)

        tmp_path = self.cache_dir / f".{spec.name}.{uuid.uuid4().hex}.tmp"
        try:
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

    def _open_shard(self, shard_idx: int) -> np.memmap:
        path = self._ensure_cached(shard_idx)
        spec = self._shards[shard_idx]
        with self._lock:
            mm = self._mmaps.get(shard_idx)
            if mm is None:
                mm = np.memmap(path, dtype=self.dtype, mode="r", shape=(spec.n_tokens,))
                self._mmaps[shard_idx] = mm
            self._cache.move_to_end(shard_idx)
            return mm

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
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield `(inputs, targets)` batches for one pass over this rank's shard partition."""
        if self._closed:
            raise RuntimeError("R2ShardStreamLoader is closed")
        if skip_batches < 0:
            raise ValueError(f"skip_batches must be >= 0, got {skip_batches}")
        if reseed is not None:
            self.rng = np.random.default_rng(reseed)

        shard_order = np.arange(len(self._shards))
        if self.shuffle:
            self.rng.shuffle(shard_order)

        schedule: list[tuple[int, int]] = []
        for s_idx in shard_order:
            spec = self._shards[int(s_idx)]
            if spec.n_chunks == 0:
                continue
            local_order = np.arange(spec.n_chunks)
            if self.shuffle:
                self.rng.shuffle(local_order)
            for c_idx in local_order:
                schedule.append((int(s_idx), int(c_idx)))

        if self.dp_size > 1:
            usable = self.rank_chunks * self.dp_size
            schedule = schedule[:usable][self.dp_rank::self.dp_size]
        if skip_batches:
            schedule = schedule[skip_batches * self.batch_size:]

        # Group consecutive entries by shard so each shard is opened once and prefetched cleanly.
        groups: list[tuple[int, list[int]]] = []
        for s_idx, c_idx in schedule:
            if groups and groups[-1][0] == s_idx:
                groups[-1][1].append(c_idx)
            else:
                groups.append((s_idx, [c_idx]))

        batch: list[np.ndarray] = []
        prefetch_fut: Optional[Future[Path]] = None
        prefetch_shard_idx: Optional[int] = None

        try:
            for g_pos, (s_idx, chunk_indices) in enumerate(groups):
                # Pin current shard before waiting/opening so LRU/byte eviction can never touch it.
                with self._lock:
                    self._pinned_shards.add(s_idx)

                try:
                    # Wait for any in-flight prefetch targeting this shard.
                    if prefetch_fut is not None and prefetch_shard_idx == s_idx:
                        fut = prefetch_fut
                        prefetch_fut = None
                        prefetch_shard_idx = None
                        fut.result()

                    mm = self._open_shard(s_idx)

                    # Prefetch the next distinct shard in the background while iterating this shard,
                    # pinning it so neither the active shard nor the prefetched shard can be evicted.
                    if self._executor is not None and g_pos + 1 < len(groups):
                        next_shard = groups[g_pos + 1][0]
                        if next_shard != s_idx and prefetch_fut is None:
                            with self._lock:
                                self._pinned_shards.add(next_shard)
                            prefetch_shard_idx = next_shard
                            prefetch_fut = self._executor.submit(self._ensure_cached, next_shard)

                    for c_idx in chunk_indices:
                        start = c_idx * self.stride
                        chunk = np.asarray(mm[start : start + self.stride], dtype=np.int64)
                        batch.append(chunk)
                        if len(batch) == self.batch_size:
                            yield self._collate(batch)
                            batch = []
                finally:
                    with self._lock:
                        self._pinned_shards.discard(s_idx)

            if batch and not self.drop_last:
                yield self._collate(batch)
        finally:
            try:
                if prefetch_fut is not None:
                    try:
                        prefetch_fut.result()
                    except Exception:
                        pass
            finally:
                if prefetch_shard_idx is not None:
                    with self._lock:
                        self._pinned_shards.discard(prefetch_shard_idx)

    def close(self) -> None:
        """Shut down background prefetching, close open mmaps, and clean temporary cache."""
        if self._closed:
            return
        self._closed = True
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        with self._lock:
            for shard_idx in list(self._mmaps.keys()):
                self._close_mmap_locked(shard_idx)
            self._pinned_shards.clear()
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None

    def __enter__(self) -> "R2ShardStreamLoader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

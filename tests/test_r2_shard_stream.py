"""Tests for bounded-cache R2/fsspec shard streaming loader (#430)."""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from src.data.loader import PackedLoader
from src.data.r2_shard_stream import R2ShardStreamLoader
from src.data.r2_sync import sha256_file, upload_dir
from src.train.curriculum import LengthCurriculum
from src.train.stream import MicroBatchStream


def _make_sharded_corpus(
    root: Path,
    *,
    n_shards: int = 4,
    chunks_per_shard: int = 6,
    seq_len: int = 8,
    dtype=np.uint16,
    n_bytes: int | None = 4096,
) -> dict:
    """Create a multi-shard corpus with distinct sequential token IDs and manifest.json."""
    root.mkdir(parents=True, exist_ok=True)
    stride = seq_len + 1
    tokens_per_shard = chunks_per_shard * stride
    shards = []
    offset = 0
    for i in range(n_shards):
        name = f"part-{i:05d}"
        arr = np.arange(offset, offset + tokens_per_shard, dtype=dtype)
        offset += tokens_per_shard
        bin_path = root / f"{name}.bin"
        arr.tofile(bin_path)
        shards.append(
            {
                "name": name,
                "n_tokens": int(tokens_per_shard),
                "size_bytes": int(bin_path.stat().st_size),
                "sha256": sha256_file(bin_path),
            }
        )
    manifest: dict = {
        "dtype": np.dtype(dtype).name,
        "n_tokens": int(offset),
        "shards": shards,
    }
    if n_bytes is not None:
        manifest["n_bytes"] = int(n_bytes)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _batch_chunks(batches: list[tuple[np.ndarray, np.ndarray]]) -> list[tuple[bytes, bytes]]:
    out: list[tuple[bytes, bytes]] = []
    for inp, tgt in batches:
        for i in range(inp.shape[0]):
            out.append((inp[i].tobytes(), tgt[i].tobytes()))
    return out


def test_file_and_memory_uri_streaming_parity_and_dp_disjoint(tmp_path: Path) -> None:
    """Two DP ranks over file:// and memory:// yield disjoint chunks matching PackedLoader."""
    corpus_dir = tmp_path / "corpus"
    seq_len, batch_size = 8, 2
    _make_sharded_corpus(corpus_dir, n_shards=4, chunks_per_shard=6, seq_len=seq_len, n_bytes=9999)

    local_loader = PackedLoader(corpus_dir, seq_len=seq_len, batch_size=batch_size, shuffle=False, drop_last=False)
    expected_chunks = set(_batch_chunks(list(local_loader.epoch())))
    local_loader.close()

    # 1. file:// URI with dp_size=2 and max_cache_shards=2
    file_uri = corpus_dir.as_uri()
    cache0 = tmp_path / "cache_r0"
    cache1 = tmp_path / "cache_r1"
    with (
        R2ShardStreamLoader(
            file_uri,
            seq_len=seq_len,
            batch_size=batch_size,
            cache_dir=cache0,
            max_cache_shards=2,
            verify_checksums=True,
            shuffle=True,
            seed=42,
            drop_last=False,
            dp_rank=0,
            dp_size=2,
        ) as r0,
        R2ShardStreamLoader(
            file_uri,
            seq_len=seq_len,
            batch_size=batch_size,
            cache_dir=cache1,
            max_cache_shards=2,
            verify_checksums=True,
            shuffle=True,
            seed=42,
            drop_last=False,
            dp_rank=1,
            dp_size=2,
        ) as r1,
    ):
        assert r0.n_tokens == 4 * 6 * (seq_len + 1)
        assert r0.n_bytes == 9999
        assert len(r0) == len(r1) == (4 * 6 // 2) // batch_size

        b0 = list(r0.epoch(reseed=42))
        b1 = list(r1.epoch(reseed=42))
        c0 = set(_batch_chunks(b0))
        c1 = set(_batch_chunks(b1))
        assert c0.isdisjoint(c1), "DP ranks must yield strictly disjoint chunks"
        assert c0 | c1 == expected_chunks, "Union of DP ranks must match local PackedLoader"

    # 2. memory:// URI parity (hermetic S3-like remote store)
    mem_uri = f"memory://gorgon_stream_test_{uuid.uuid4().hex}/shards"
    upload_dir(corpus_dir, mem_uri)
    with R2ShardStreamLoader(
        mem_uri,
        seq_len=seq_len,
        batch_size=batch_size,
        cache_dir=tmp_path / "cache_mem",
        max_cache_shards=2,
        verify_checksums=True,
        shuffle=False,
        drop_last=False,
    ) as mem_loader:
        mem_chunks = set(_batch_chunks(list(mem_loader.epoch())))
        assert mem_chunks == expected_chunks


@pytest.mark.parametrize("max_cache_shards", [1, 2])
def test_bounded_cache_never_exceeds_max_cache_shards(tmp_path: Path, max_cache_shards: int) -> None:
    """Simultaneously cached .bin files on disk must never exceed max_cache_shards."""
    corpus_dir = tmp_path / "corpus"
    _make_sharded_corpus(corpus_dir, n_shards=6, chunks_per_shard=4, seq_len=8)
    cache_dir = tmp_path / f"cache_max_{max_cache_shards}"

    max_observed = 0
    with R2ShardStreamLoader(
        corpus_dir.as_uri(),
        seq_len=8,
        batch_size=2,
        cache_dir=cache_dir,
        max_cache_shards=max_cache_shards,
        shuffle=True,
        seed=7,
    ) as loader:
        for _inp, _tgt in loader.epoch(reseed=7):
            cached_bins = list(cache_dir.glob("*.bin"))
            max_observed = max(max_observed, len(cached_bins))
            assert len(cached_bins) <= max_cache_shards

    assert max_observed >= 1
    assert max_observed <= max_cache_shards


def test_skip_batches_and_microbatch_stream_resume_exactness(tmp_path: Path) -> None:
    """skip_batches and MicroBatchStream state_dict reproduce the exact remaining batches."""
    corpus_dir = tmp_path / "corpus"
    _make_sharded_corpus(corpus_dir, n_shards=4, chunks_per_shard=6, seq_len=8)
    uri = corpus_dir.as_uri()

    with R2ShardStreamLoader(
        uri, seq_len=8, batch_size=2, cache_dir=tmp_path / "c_full", max_cache_shards=2, shuffle=True, seed=11
    ) as full_loader:
        full_batches = [(inp.copy(), tgt.copy()) for inp, tgt in full_loader.epoch(reseed=11)]

    with R2ShardStreamLoader(
        uri, seq_len=8, batch_size=2, cache_dir=tmp_path / "c_skip", max_cache_shards=2, shuffle=True, seed=11
    ) as skip_loader:
        resumed = [(inp.copy(), tgt.copy()) for inp, tgt in skip_loader.epoch(reseed=11, skip_batches=5)]

    assert len(resumed) == len(full_batches) - 5
    for (i1, t1), (i2, t2) in zip(full_batches[5:], resumed):
        assert np.array_equal(i1, i2)
        assert np.array_equal(t1, t2)

    # Also verify MicroBatchStream RNG tripwire + state_dict restore
    curriculum = LengthCurriculum.single(seq_len=8, batch_size=2, steps=10, grad_accum=1)
    s1 = MicroBatchStream(
        curriculum,
        lambda sl, bs: R2ShardStreamLoader(
            uri, seq_len=sl, batch_size=bs, cache_dir=tmp_path / "s1", max_cache_shards=2, shuffle=True, seed=99
        ),
        seed=99,
    )
    first_four = [next(s1) for _ in range(4)]
    saved = s1.state_dict()
    rest_expected = [next(s1) for _ in range(4)]

    s2 = MicroBatchStream(
        curriculum,
        lambda sl, bs: R2ShardStreamLoader(
            uri, seq_len=sl, batch_size=bs, cache_dir=tmp_path / "s2", max_cache_shards=2, shuffle=True, seed=99
        ),
        seed=99,
    )
    s2.load_state_dict(saved)
    rest_actual = [next(s2) for _ in range(4)]
    assert len(first_four) == 4
    for (i1, t1), (i2, t2) in zip(rest_expected, rest_actual):
        assert np.array_equal(i1, i2)
        assert np.array_equal(t1, t2)


def test_corrupted_shard_fails_sha256_and_cleans_temp_file(tmp_path: Path) -> None:
    """Corrupted remote shard raises descriptive ValueError and leaves no stray temp/bin files."""
    corpus_dir = tmp_path / "corrupt_corpus"
    _make_sharded_corpus(corpus_dir, n_shards=2, chunks_per_shard=4, seq_len=8)
    # Corrupt part-00000.bin in-place while keeping manifest.json's original sha256
    target = corpus_dir / "part-00000.bin"
    raw = bytearray(target.read_bytes())
    raw[0] ^= 0xFF
    target.write_bytes(bytes(raw))

    cache_dir = tmp_path / "corrupt_cache"
    with R2ShardStreamLoader(
        corpus_dir.as_uri(),
        seq_len=8,
        batch_size=2,
        cache_dir=cache_dir,
        max_cache_shards=2,
        verify_checksums=True,
        shuffle=False,
        prefetch=False,
    ) as loader:
        with pytest.raises(ValueError, match=r"part-00000\.bin SHA-256 mismatch"):
            next(iter(loader.epoch()))

    assert list(cache_dir.glob("*.tmp")) == []
    assert not (cache_dir / "part-00000.bin").exists()


def test_train_dist_stream_r2_shards_wiring(tmp_path: Path) -> None:
    """scripts/train_dist.py --stream-r2-shards constructs R2ShardStreamLoader cleanly."""
    from scripts.train_dist import _build_train_loader_factory, _parse_args

    corpus_dir = tmp_path / "dist_corpus"
    _make_sharded_corpus(corpus_dir, n_shards=3, chunks_per_shard=4, seq_len=8)

    argv = [
        "train_dist.py",
        "--data-uri",
        corpus_dir.as_uri(),
        "--stream-r2-shards",
        "--r2-cache-dir",
        str(tmp_path / "dist_cache"),
        "--r2-cache-max-shards",
        "2",
        "--verify-manifest",
        "--total-steps",
        "4",
        "--out",
        str(tmp_path / "out"),
    ]
    with mock.patch.object(sys, "argv", argv):
        args = _parse_args()

    assert args.stream_r2_shards is True
    assert args.r2_cache_max_shards == 2
    assert args.verify_manifest is True

    created: list = []
    factory = _build_train_loader_factory(
        args, tmp_path / "out", rank=1, dp_rank=1, dp_size=2, created_loaders=created
    )
    loader = factory(8, 2)
    try:
        assert isinstance(loader, R2ShardStreamLoader)
        assert loader.dp_rank == 1
        assert loader.dp_size == 2
        assert loader.max_cache_shards == 2
        assert loader.verify_checksums is True
        assert loader.cache_dir == tmp_path / "dist_cache" / "rank_1"
        inp, tgt = next(iter(loader.epoch(reseed=0)))
        assert inp.shape == (2, 8)
        assert tgt.shape == (2, 8)
    finally:
        for ldr in created:
            ldr.close()


def test_dp_partitioning_non_divisible_three_ranks_disjoint_and_full_coverage(tmp_path: Path) -> None:
    """With dp_size=3 and non-divisible chunk count, ranks are disjoint and cover all usable chunks."""
    corpus_dir = tmp_path / "corpus_3dp"
    # 5 shards * 5 chunks = 25 chunks -> dp_size=3 => 8 chunks/rank (24 usable)
    _make_sharded_corpus(corpus_dir, n_shards=5, chunks_per_shard=5, seq_len=8)
    uri = corpus_dir.as_uri()

    rank_sets = []
    for r in range(3):
        with R2ShardStreamLoader(
            uri,
            seq_len=8,
            batch_size=2,
            cache_dir=tmp_path / f"cache_r{r}",
            max_cache_shards=2,
            shuffle=True,
            seed=123,
            drop_last=False,
            dp_rank=r,
            dp_size=3,
        ) as ldr:
            assert ldr.rank_chunks == 8
            assert len(ldr) == 4
            rank_sets.append(set(_batch_chunks(list(ldr.epoch(reseed=123)))))

    for i in range(3):
        assert len(rank_sets[i]) == 8
        for j in range(i + 1, 3):
            assert rank_sets[i].isdisjoint(rank_sets[j])
    assert len(rank_sets[0] | rank_sets[1] | rank_sets[2]) == 24


def test_skip_batches_across_shard_boundaries_avoids_downloading_skipped_shards(tmp_path: Path) -> None:
    """skip_batches past shard 0 matches full epoch tail and does not fetch skipped leading shards."""
    corpus_dir = tmp_path / "corpus_skip_boundary"
    # 4 shards * 4 chunks = 16 chunks; batch_size=2 -> 2 batches per shard
    _make_sharded_corpus(corpus_dir, n_shards=4, chunks_per_shard=4, seq_len=8)
    uri = corpus_dir.as_uri()

    with R2ShardStreamLoader(
        uri, seq_len=8, batch_size=2, cache_dir=tmp_path / "c_all", max_cache_shards=2, shuffle=False
    ) as full_ldr:
        full_batches = [(i.copy(), t.copy()) for i, t in full_ldr.epoch()]

    skip_cache = tmp_path / "c_skip_only_tail"
    with R2ShardStreamLoader(
        uri, seq_len=8, batch_size=2, cache_dir=skip_cache, max_cache_shards=4, shuffle=False, prefetch=True
    ) as skip_ldr:
        # Skip first 4 batches = entire shard 0 and shard 1
        tail_batches = [(i.copy(), t.copy()) for i, t in skip_ldr.epoch(skip_batches=4)]
        with pytest.raises(ValueError, match="skip_batches must be >= 0"):
            next(iter(skip_ldr.epoch(skip_batches=-1)))

    assert len(tail_batches) == len(full_batches) - 4
    for (i1, t1), (i2, t2) in zip(full_batches[4:], tail_batches):
        assert np.array_equal(i1, i2)
        assert np.array_equal(t1, t2)
    assert not (skip_cache / "part-00000.bin").exists()
    assert not (skip_cache / "part-00001.bin").exists()


def test_corrupted_prefetched_shard_raises_and_cleans_temp_files(tmp_path: Path) -> None:
    """Corruption in a background-prefetched shard fails before yielding its tokens and cleans .tmp."""
    corpus_dir = tmp_path / "corrupt_prefetch"
    _make_sharded_corpus(corpus_dir, n_shards=3, chunks_per_shard=4, seq_len=8)
    # Corrupt shard 1 while shard 0 remains valid
    target = corpus_dir / "part-00001.bin"
    raw = bytearray(target.read_bytes())
    raw[-1] ^= 0xFF
    target.write_bytes(bytes(raw))

    cache_dir = tmp_path / "corrupt_prefetch_cache"
    yielded = 0
    with R2ShardStreamLoader(
        corpus_dir.as_uri(),
        seq_len=8,
        batch_size=2,
        cache_dir=cache_dir,
        max_cache_shards=2,
        verify_checksums=True,
        shuffle=False,
        prefetch=True,
    ) as loader:
        with pytest.raises(ValueError, match=r"part-00001\.bin SHA-256 mismatch"):
            for _inp, _tgt in loader.epoch():
                yielded += 1

    # Only shard 0's 2 batches were yielded; shard 1 raised before yielding anything
    assert yielded == 2
    assert list(cache_dir.glob("*.tmp")) == []
    assert not (cache_dir / "part-00001.bin").exists()


def test_close_tears_down_prefetch_thread_and_blocks_reuse(tmp_path: Path) -> None:
    """close() shuts down background prefetch threads cleanly and rejects subsequent epoch() calls."""
    import threading

    corpus_dir = tmp_path / "close_corpus"
    _make_sharded_corpus(corpus_dir, n_shards=3, chunks_per_shard=4, seq_len=8)

    loader = R2ShardStreamLoader(
        corpus_dir.as_uri(),
        seq_len=8,
        batch_size=2,
        max_cache_shards=2,
        shuffle=False,
        prefetch=True,
    )
    # Break mid-epoch while prefetch is active
    it = iter(loader.epoch())
    _ = next(it)
    it.close()
    loader.close()

    leaked = [t for t in threading.enumerate() if t.name.startswith("r2-shard-prefetch") and t.is_alive()]
    assert leaked == [], f"prefetch threads leaked after close(): {leaked}"

    with pytest.raises(RuntimeError, match="closed"):
        next(iter(loader.epoch()))


def test_train_dist_eager_data_uri_compat_and_cli_validation(tmp_path: Path) -> None:
    """scripts/train_dist.py preserves eager PackedLoader path and validates streaming flag combinations."""
    from scripts.train_dist import _build_train_loader_factory, _parse_args

    corpus_dir = tmp_path / "eager_corpus"
    _make_sharded_corpus(corpus_dir, n_shards=2, chunks_per_shard=4, seq_len=8)

    # 1. Eager mode (no --stream-r2-shards) builds PackedLoader
    argv_eager = [
        "train_dist.py",
        "--data",
        str(corpus_dir),
        "--data-uri",
        corpus_dir.as_uri(),
        "--total-steps",
        "4",
        "--out",
        str(tmp_path / "out_eager"),
    ]
    with mock.patch.object(sys, "argv", argv_eager):
        args_eager = _parse_args()
    assert args_eager.stream_r2_shards is False
    created: list = []
    factory = _build_train_loader_factory(
        args_eager, tmp_path / "out_eager", rank=0, dp_rank=0, dp_size=1, created_loaders=created
    )
    ldr = factory(8, 2)
    try:
        assert isinstance(ldr, PackedLoader)
    finally:
        for item in created:
            item.close()

    # 2. --stream-r2-shards without --data-uri rejected
    with mock.patch.object(sys, "argv", ["train_dist.py", "--stream-r2-shards", "--total-steps", "4"]):
        with pytest.raises(SystemExit) as exc1:
            _parse_args()
        assert exc1.value.code == 2

    # 3. --stream-r2-shards with --eval-every > 0 and no --data rejected
    with mock.patch.object(
        sys,
        "argv",
        ["train_dist.py", "--stream-r2-shards", "--data-uri", corpus_dir.as_uri(), "--eval-every", "10", "--total-steps", "4"],
    ):
        with pytest.raises(SystemExit) as exc2:
            _parse_args()
        assert exc2.value.code == 2

    # 4. --r2-cache-max-shards 0 rejected
    with mock.patch.object(
        sys,
        "argv",
        [
            "train_dist.py",
            "--stream-r2-shards",
            "--data-uri",
            corpus_dir.as_uri(),
            "--r2-cache-max-shards",
            "0",
            "--total-steps",
            "4",
        ],
    ):
        with pytest.raises(SystemExit) as exc3:
            _parse_args()
        assert exc3.value.code == 2


@pytest.mark.parametrize(
    "bad_name",
    ["../escape", "..", ".", "sub/part-00000", "sub\\part-00000", "/etc/passwd"],
)
def test_unsafe_manifest_shard_name_rejected_before_cache_dir_creation(
    tmp_path: Path, bad_name: str
) -> None:
    """Unsafe shard names in manifest.json raise ValueError and do not create cache_dir."""
    corpus_dir = tmp_path / "unsafe_corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "dtype": "uint16",
        "n_tokens": 18,
        "shards": [{"name": bad_name, "n_tokens": 18}],
    }
    (corpus_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    cache_dir = tmp_path / "should_not_exist"
    with pytest.raises(ValueError, match="unsafe shard name"):
        R2ShardStreamLoader(corpus_dir.as_uri(), seq_len=8, batch_size=2, cache_dir=cache_dir)
    assert not cache_dir.exists()


def test_epoch_unpins_prefetch_shard_when_executor_submit_fails(tmp_path: Path) -> None:
    """If prefetch executor.submit() raises, _pinned_shards is still cleaned up in finally."""
    corpus_dir = tmp_path / "submit_fail_corpus"
    _make_sharded_corpus(corpus_dir, n_shards=2, chunks_per_shard=4, seq_len=8)

    with R2ShardStreamLoader(
        corpus_dir.as_uri(),
        seq_len=8,
        batch_size=2,
        cache_dir=tmp_path / "submit_fail_cache",
        max_cache_shards=2,
        shuffle=False,
        prefetch=True,
    ) as loader:
        assert loader._executor is not None
        with mock.patch.object(loader._executor, "submit", side_effect=RuntimeError("executor shutdown")):
            with pytest.raises(RuntimeError, match="executor shutdown"):
                list(loader.epoch())
        assert loader._pinned_shards == set()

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


def test_elastic_cursor_mid_epoch_spot_restart_is_bit_identical(tmp_path: Path) -> None:
    """#534: Mid-epoch cursor_state() -> JSON -> fresh loader seek_cursor() yields bit-exact tail."""
    corpus_dir = tmp_path / "elastic_corpus"
    _make_sharded_corpus(corpus_dir, n_shards=4, chunks_per_shard=6, seq_len=8)
    uri = corpus_dir.as_uri()

    # Reference uninterrupted epoch
    with R2ShardStreamLoader(
        uri, seq_len=8, batch_size=2, cache_dir=tmp_path / "c_ref", max_cache_shards=2, shuffle=True, seed=31
    ) as ref_loader:
        ref_batches = [(inp.copy(), tgt.copy()) for inp, tgt in ref_loader.epoch(reseed=31)]

    assert len(ref_batches) == 12

    # Pod 1: iterate 5 batches, export JSON cursor, close
    head_batches = []
    with R2ShardStreamLoader(
        uri, seq_len=8, batch_size=2, cache_dir=tmp_path / "c_pod1", max_cache_shards=2, shuffle=True, seed=31
    ) as pod1:
        it = iter(pod1.epoch(reseed=31))
        for _ in range(5):
            inp, tgt = next(it)
            head_batches.append((inp.copy(), tgt.copy()))
        cursor_json = json.dumps(pod1.cursor_state())
        it.close()

    cursor = json.loads(cursor_json)
    assert cursor["version"] == 1
    assert cursor["sample_offset"] == 10
    assert 0 <= cursor["shard_idx"] < 4
    assert isinstance(cursor["rng_state"], dict) and "bit_generator" in cursor["rng_state"]

    # Pod 2: fresh loader with different initial seed and empty cache restores exact cursor
    with R2ShardStreamLoader(
        uri, seq_len=8, batch_size=2, cache_dir=tmp_path / "c_pod2", max_cache_shards=2, shuffle=True, seed=999
    ) as pod2:
        tail_batches = [(inp.copy(), tgt.copy()) for inp, tgt in pod2.seek_cursor(cursor)]

    assert len(head_batches) + len(tail_batches) == len(ref_batches)
    for (i1, t1), (i2, t2) in zip(ref_batches, head_batches + tail_batches):
        assert np.array_equal(i1, i2)
        assert np.array_equal(t1, t2)


def test_elastic_cursor_unshuffled_skips_completed_shards_and_validates_errors(tmp_path: Path) -> None:
    """#534: seek_cursor avoids re-downloading skipped shards and fails fast on invalid cursors."""
    corpus_dir = tmp_path / "elastic_val_corpus"
    _make_sharded_corpus(corpus_dir, n_shards=4, chunks_per_shard=4, seq_len=8)
    uri = corpus_dir.as_uri()

    with R2ShardStreamLoader(
        uri, seq_len=8, batch_size=2, cache_dir=tmp_path / "c1", max_cache_shards=2, shuffle=False
    ) as ldr1:
        it = iter(ldr1.epoch())
        for _ in range(4):  # consumes shards 0 and 1 (2 batches each)
            next(it)
        cursor = ldr1.cursor_state()
        it.close()

    assert cursor["shard_idx"] == 2
    assert cursor["sample_offset"] == 8

    pod2_cache = tmp_path / "c2"
    with R2ShardStreamLoader(
        uri, seq_len=8, batch_size=2, cache_dir=pod2_cache, max_cache_shards=4, shuffle=False
    ) as ldr2:
        tail = list(ldr2.seek_cursor(cursor))
        assert len(tail) == 4
        assert not (pod2_cache / "part-00000.bin").exists()
        assert not (pod2_cache / "part-00001.bin").exists()

        # Fail-fast validation cases
        bad_shard = dict(cursor, shard_idx=99)
        with pytest.raises(ValueError, match="shard_idx 99 is out of range"):
            ldr2.validate_cursor(bad_shard)

        bad_offset = dict(cursor, sample_offset=-1)
        with pytest.raises(ValueError, match="sample_offset -1 is out of range"):
            ldr2.validate_cursor(bad_offset)

        bad_fp = dict(cursor, corpus_fingerprint="0" * 64)
        with pytest.raises(ValueError, match="corpus_fingerprint mismatch"):
            ldr2.validate_cursor(bad_fp)

        bad_ver = dict(cursor, version=999)
        with pytest.raises(ValueError, match="shard cursor version"):
            ldr2.validate_cursor(bad_ver)

        with pytest.raises(ValueError, match="cannot be combined"):
            next(iter(ldr2.epoch(reseed=0, cursor=cursor)))


def test_elastic_cursor_multi_point_restart_multi_rank_and_double_checkpoint(tmp_path: Path) -> None:
    """#534: Multi-point restarts across mid-shard & shard-boundary offsets and 2 DP ranks are bit-exact."""
    import copy

    from hypothesis import given, settings
    from hypothesis import strategies as st

    corpus_dir = tmp_path / "prop_corpus"
    # 4 shards * 6 chunks = 24 chunks -> dp_size=2 => 12 chunks/rank => 6 batches/rank (batch_size=2)
    _make_sharded_corpus(corpus_dir, n_shards=4, chunks_per_shard=6, seq_len=8)
    uri = corpus_dir.as_uri()
    curriculum = LengthCurriculum.single(seq_len=8, batch_size=2, steps=10, grad_accum=1)

    # Precompute uninterrupted reference streams for rank 0 and rank 1 across 2 epochs (10 batches)
    refs: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
    for rank in (0, 1):
        created: list[R2ShardStreamLoader] = []
        try:
            def _mk_ref(sl: int, bs: int, r: int = rank) -> R2ShardStreamLoader:
                ldr = R2ShardStreamLoader(
                    uri, seq_len=sl, batch_size=bs, cache_dir=tmp_path / f"ref_r{r}",
                    max_cache_shards=2, shuffle=True, seed=53, dp_rank=r, dp_size=2,
                )
                created.append(ldr)
                return ldr

            s_ref = MicroBatchStream(curriculum, _mk_ref, seed=53)
            refs[rank] = [(x.copy(), y.copy()) for x, y in (next(s_ref) for _ in range(10))]
        finally:
            for ldr in created:
                ldr.close()

    @settings(max_examples=12, deadline=None)
    @given(
        rank=st.sampled_from([0, 1]),
        cut1=st.integers(min_value=1, max_value=5),
        cut2=st.integers(min_value=0, max_value=4),
    )
    def _check_multi_restart(rank: int, cut1: int, cut2: int) -> None:
        # cut2 == 0 exercises immediate double-checkpoint right after load_state_dict()
        run_id = uuid.uuid4().hex[:8]
        created: list[R2ShardStreamLoader] = []
        try:
            def _mk(tag: str):
                def _f(sl: int, bs: int) -> R2ShardStreamLoader:
                    ldr = R2ShardStreamLoader(
                        uri, seq_len=sl, batch_size=bs,
                        cache_dir=tmp_path / f"p_{run_id}_{tag}",
                        max_cache_shards=2, shuffle=True, seed=53, dp_rank=rank, dp_size=2,
                    )
                    created.append(ldr)
                    return ldr
                return _f

            s1 = MicroBatchStream(curriculum, _mk("s1"), seed=53)
            part1 = [(x.copy(), y.copy()) for x, y in (next(s1) for _ in range(cut1))]
            st1 = json.loads(json.dumps(s1.state_dict()))

            s2 = MicroBatchStream(curriculum, _mk("s2"), seed=53)
            s2.load_state_dict(st1)
            part2 = [(x.copy(), y.copy()) for x, y in (next(s2) for _ in range(cut2))]
            st2 = json.loads(json.dumps(s2.state_dict()))

            remaining = 10 - cut1 - cut2
            s3 = MicroBatchStream(curriculum, _mk("s3"), seed=53)
            s3.load_state_dict(st2)
            part3 = [(x.copy(), y.copy()) for x, y in (next(s3) for _ in range(remaining))]

            combined = part1 + part2 + part3
            assert len(combined) == len(refs[rank])
            for (rx, ry), (ax, ay) in zip(refs[rank], combined):
                assert np.array_equal(rx, ax)
                assert np.array_equal(ry, ay)
        finally:
            for ldr in created:
                ldr.close()

    _check_multi_restart()

    # Also test tampered/incompatible cursors all raise ValueError cleanly (never TypeError)
    with R2ShardStreamLoader(
        uri, seq_len=8, batch_size=2, cache_dir=tmp_path / "tamper_cache",
        max_cache_shards=2, shuffle=True, seed=53, dp_rank=0, dp_size=2,
    ) as ldr:
        it = iter(ldr.epoch(reseed=53))
        next(it)
        valid_cursor = ldr.cursor_state()
        it.close()

        tampered_cases = [
            ("wrong world_size", {**valid_cursor, "dp_size": 4}),
            ("wrong rank", {**valid_cursor, "dp_rank": 1}),
            ("negative sample_offset", {**valid_cursor, "sample_offset": -3}),
            ("sample_offset beyond rank_chunks", {**valid_cursor, "sample_offset": ldr.rank_chunks + 1}),
            ("missing rng_state", {k: v for k, v in valid_cursor.items() if k != "rng_state"}),
            ("corrupt rng_state", {**valid_cursor, "rng_state": {"bit_generator": "PCG64", "state": "corrupt"}}),
            ("changed corpus_fingerprint", {**valid_cursor, "corpus_fingerprint": "f" * 64}),
            ("wrong seq_len", {**valid_cursor, "seq_len": 16}),
            ("none dp_size", {**valid_cursor, "dp_size": None}),
            ("bool dp_rank", {**valid_cursor, "dp_rank": True}),
        ]
        for label, bad in tampered_cases:
            with pytest.raises(ValueError):
                ldr.validate_cursor(copy.deepcopy(bad))
            with pytest.raises(ValueError):
                next(iter(ldr.seek_cursor(copy.deepcopy(bad))))


def test_shared_rank0_state_dict_resumes_multi_dp_bit_exact(tmp_path: Path) -> None:
    """#534: Shared rank-0 dcp_meta data_state adapts cleanly for dp_rank > 0 with bit-exact parity."""
    from scripts.train_dist import _adapt_shared_data_state_for_dp_rank

    corpus_dir = tmp_path / "shared_dp_corpus"
    # 4 shards * 6 chunks = 24 chunks -> dp_size=2 => 12 chunks/rank => 6 batches/rank
    _make_sharded_corpus(corpus_dir, n_shards=4, chunks_per_shard=6, seq_len=8)
    uri = corpus_dir.as_uri()
    curriculum = LengthCurriculum.single(seq_len=8, batch_size=2, steps=10, grad_accum=1)

    created: list[R2ShardStreamLoader] = []

    def _mk(tag: str, dp_rank: int):
        def _f(sl: int, bs: int) -> R2ShardStreamLoader:
            ldr = R2ShardStreamLoader(
                uri,
                seq_len=sl,
                batch_size=bs,
                cache_dir=tmp_path / f"cache_{tag}_r{dp_rank}",
                max_cache_shards=2,
                shuffle=True,
                seed=61,
                dp_rank=dp_rank,
                dp_size=2,
            )
            created.append(ldr)
            return ldr

        return _f

    try:
        # Uninterrupted reference streams across 2 epochs (10 batches per rank)
        ref0 = MicroBatchStream(curriculum, _mk("ref", 0), seed=61)
        ref1 = MicroBatchStream(curriculum, _mk("ref", 1), seed=61)
        expected0 = [(x.copy(), y.copy()) for x, y in (next(ref0) for _ in range(10))]
        expected1 = [(x.copy(), y.copy()) for x, y in (next(ref1) for _ in range(10))]

        # Pod 1: both ranks consume 4 batches; only rank 0 persists shared data_state
        p1_r0 = MicroBatchStream(curriculum, _mk("p1", 0), seed=61)
        p1_r1 = MicroBatchStream(curriculum, _mk("p1", 1), seed=61)
        head0 = [(x.copy(), y.copy()) for x, y in (next(p1_r0) for _ in range(4))]
        head1 = [(x.copy(), y.copy()) for x, y in (next(p1_r1) for _ in range(4))]
        shared_rank0_state = json.loads(json.dumps(p1_r0.state_dict()))
        assert shared_rank0_state["shard_cursor"]["dp_rank"] == 0

        # Direct validate_cursor on dp_rank=1 MUST still reject raw rank-0 cursor
        direct_r1_loader = _mk("direct_val", 1)(8, 2)
        with pytest.raises(ValueError, match="dp_rank mismatch"):
            direct_r1_loader.validate_cursor(shared_rank0_state["shard_cursor"])

        # Pod 2: both ranks restore from the single shared rank-0 state_dict via train_dist helper
        p2_r0_factory = _mk("p2", 0)
        p2_r1_factory = _mk("p2", 1)
        p2_r0_loader = p2_r0_factory(8, 2)
        p2_r1_loader = p2_r1_factory(8, 2)

        state_for_r0 = _adapt_shared_data_state_for_dp_rank(
            shared_rank0_state,
            dp_rank=0,
            dp_size=2,
            train_loader=p2_r0_loader,
            curriculum=curriculum,
            loader_factory=p2_r0_factory,
        )
        state_for_r1 = _adapt_shared_data_state_for_dp_rank(
            shared_rank0_state,
            dp_rank=1,
            dp_size=2,
            train_loader=p2_r1_loader,
            curriculum=curriculum,
            loader_factory=p2_r1_factory,
        )
        assert state_for_r1 is not None
        assert state_for_r1["shard_cursor"]["dp_rank"] == 1
        assert state_for_r1["shard_cursor"]["sample_offset"] == shared_rank0_state["shard_cursor"]["sample_offset"]
        assert state_for_r1["shard_cursor"]["corpus_fingerprint"] == shared_rank0_state["shard_cursor"]["corpus_fingerprint"]

        p2_r0 = MicroBatchStream(curriculum, lambda _sl, _bs: p2_r0_loader, seed=61)
        p2_r1 = MicroBatchStream(curriculum, lambda _sl, _bs: p2_r1_loader, seed=61)
        p2_r0.load_state_dict(state_for_r0)
        p2_r1.load_state_dict(state_for_r1)

        tail0 = [(x.copy(), y.copy()) for x, y in (next(p2_r0) for _ in range(6))]
        tail1 = [(x.copy(), y.copy()) for x, y in (next(p2_r1) for _ in range(6))]

        for (rx, ry), (ax, ay) in zip(expected0, head0 + tail0):
            assert np.array_equal(rx, ax)
            assert np.array_equal(ry, ay)
        for (rx, ry), (ax, ay) in zip(expected1, head1 + tail1):
            assert np.array_equal(rx, ax)
            assert np.array_equal(ry, ay)
    finally:
        for ldr in created:
            ldr.close()


def test_legacy_v1_state_without_shard_cursor_immediate_resave_skips_zero_batches(tmp_path: Path) -> None:
    """#534: Legacy v1 resume (no shard_cursor) followed immediately by state_dict() must not skip 1 batch."""
    corpus_dir = tmp_path / "legacy_v1_corpus"
    # 4 shards * 4 chunks = 16 chunks; batch_size=2 => 2 batches/shard, 8 batches/epoch
    _make_sharded_corpus(corpus_dir, n_shards=4, chunks_per_shard=4, seq_len=8)
    uri = corpus_dir.as_uri()
    curriculum = LengthCurriculum.single(seq_len=8, batch_size=2, steps=8, grad_accum=1)

    created: list[R2ShardStreamLoader] = []

    def _mk(tag: str):
        def _f(sl: int, bs: int) -> R2ShardStreamLoader:
            ldr = R2ShardStreamLoader(
                uri,
                seq_len=sl,
                batch_size=bs,
                cache_dir=tmp_path / f"legacy_{tag}",
                max_cache_shards=2,
                shuffle=False,
                seed=19,
            )
            created.append(ldr)
            return ldr

        return _f

    try:
        # Consume 1 batch (mid-shard 0 -> next batch crosses shard 0 -> shard 1 boundary!)
        s1 = MicroBatchStream(curriculum, _mk("s1"), seed=19)
        _ = next(s1)
        legacy_state = json.loads(json.dumps(s1.state_dict()))
        legacy_state.pop("shard_cursor", None)  # Simulate pre-cursor STATE_VERSION = 1 bundle
        expected_tail = [(x.copy(), y.copy()) for x, y in (next(s1) for _ in range(5))]

        # Resume from legacy v1 state, then IMMEDIATELY save state_dict() before consuming _pending
        s2 = MicroBatchStream(curriculum, _mk("s2"), seed=19)
        s2.load_state_dict(legacy_state)
        resaved_state = json.loads(json.dumps(s2.state_dict()))
        assert resaved_state["shard_cursor"]["sample_offset"] == 2
        assert resaved_state["shard_cursor"]["shard_idx"] == 0

        # Resume from resaved_state and verify zero batches were skipped
        s3 = MicroBatchStream(curriculum, _mk("s3"), seed=19)
        s3.load_state_dict(resaved_state)
        actual_tail = [(x.copy(), y.copy()) for x, y in (next(s3) for _ in range(5))]

        assert len(actual_tail) == len(expected_tail)
        for (rx, ry), (ax, ay) in zip(expected_tail, actual_tail):
            assert np.array_equal(rx, ax)
            assert np.array_equal(ry, ay)
    finally:
        for ldr in created:
            ldr.close()


def test_elastic_8x_to_4x_gpu_resume_zero_duplicate_tokens(tmp_path: Path) -> None:
    """Elastic cursor resume across 8x -> 4x GPU count (doubled grad_accum) yields 0 duplicate/skipped tokens (#576)."""
    remote_dir = tmp_path / "r2_elastic"
    _make_sharded_corpus(remote_dir, n_shards=4, chunks_per_shard=16, seq_len=8)
    uri = str(remote_dir)
    cache_8 = tmp_path / "gorgon-cache-8"
    cache_4 = tmp_path / "gorgon-cache-4"

    # Collect all unique samples consumed by 8 ranks over 1 optimizer step (grad_accum=1, batch_size=2 -> 16 samples)
    seen_8x: list[tuple[int, ...]] = []
    cursors_8x: list[dict] = []
    loaders_8 = [
        R2ShardStreamLoader(
            uri, seq_len=8, batch_size=2, seed=101, dp_rank=r, dp_size=8,
            cache_dir=cache_8 / f"r{r}", max_cache_shards=2,
        )
        for r in range(8)
    ]
    try:
        for ldr in loaders_8:
            it = ldr.epoch()
            x, _y = next(it)
            for row in x:
                seen_8x.append(tuple(int(v) for v in row))
            cursors_8x.append(ldr.cursor_state())
    finally:
        for ldr in loaders_8:
            ldr.close()

    # Verify rank-0 cursor adapted from 8x -> 4x (doubled grad_accum=2) yields disjoint remaining samples
    # and covers the exact remaining corpus with 0 duplicates across the resumed 4x ranks.
    seen_4x: list[tuple[int, ...]] = []
    loaders_4 = [
        R2ShardStreamLoader(
            uri, seq_len=8, batch_size=2, seed=101, dp_rank=r, dp_size=4,
            cache_dir=cache_4 / f"r{r}", max_cache_shards=2,
        )
        for r in range(4)
    ]
    try:
        for r, ldr in enumerate(loaders_4):
            adapted = ldr.adapt_cursor_for_world_size(cursors_8x[0])
            for x, _y in ldr.seek_cursor(adapted):
                for row in x:
                    seen_4x.append(tuple(int(v) for v in row))
    finally:
        for ldr in loaders_4:
            ldr.close()

    assert len(seen_8x) == 16
    assert len(seen_4x) > 0
    assert len(set(seen_8x)) == len(seen_8x)
    assert len(set(seen_4x)) == len(seen_4x)
    assert set(seen_8x).isdisjoint(set(seen_4x)), "Resumed 4x ranks duplicated tokens already seen on 8x"

    # Verify scripts/train_dist.py::_adapt_shared_data_state_for_dp_rank wires elastic world_size changes
    # for BOTH dp_rank==0 and dp_rank>0 (previously skipped dp_rank==0 and failed on dp_size mismatch).
    from scripts.train_dist import _adapt_shared_data_state_for_dp_rank

    shared_state = {"epoch": 0, "stage_idx": 0, "shard_cursor": cursors_8x[0]}
    loaders_4_wire = [
        R2ShardStreamLoader(
            uri, seq_len=8, batch_size=2, seed=101, dp_rank=r, dp_size=4,
            cache_dir=cache_4 / f"wire_r{r}", max_cache_shards=2,
        )
        for r in range(4)
    ]
    try:
        for r, ldr in enumerate(loaders_4_wire):
            adapted_state = _adapt_shared_data_state_for_dp_rank(
                shared_state, dp_rank=r, dp_size=4, train_loader=ldr,
            )
            assert adapted_state["shard_cursor"]["dp_size"] == 4
            assert adapted_state["shard_cursor"]["dp_rank"] == r
            assert adapted_state["shard_cursor"]["sample_offset"] == cursors_8x[0]["sample_offset"] * 2
    finally:
        for ldr in loaders_4_wire:
            ldr.close()


def _write_memory_merged_stage(
    mem_fs,
    stage_uri: str,
    *,
    seq_len: int = 16,
    n_base_shards: int = 2,
    delta_prefix: str = "delta-569-stage1-part-",
    zero_overlap_verified: bool = True,
) -> dict:
    """Populate a merged memory:// stage manifest with aligned .bin, .bounds, .domains and SHA-256s."""
    import hashlib

    root = stage_uri.replace("memory://", "").rstrip("/")
    mem_fs.makedirs(root, exist_ok=True)
    n_tokens = (seq_len + 1) * 4

    def _put(name: str, dom_id: int, source: str) -> dict:
        toks = np.arange(n_tokens, dtype=np.uint16) % 256
        bin_bytes = toks.tobytes()
        bounds_bytes = np.zeros(n_tokens, dtype=np.uint8).tobytes()
        domains_bytes = np.full(n_tokens, dom_id, dtype=np.uint8).tobytes()
        with mem_fs.open(f"{root}/{name}.bin", "wb") as f:
            f.write(bin_bytes)
        with mem_fs.open(f"{root}/{name}.bounds", "wb") as f:
            f.write(bounds_bytes)
        with mem_fs.open(f"{root}/{name}.domains", "wb") as f:
            f.write(domains_bytes)
        return {
            "name": name,
            "source": source,
            "n_tokens": n_tokens,
            "bytes": len(bin_bytes),
            "size_bytes": len(bin_bytes),
            "sha256": hashlib.sha256(bin_bytes).hexdigest(),
            "bounds_sha256": hashlib.sha256(bounds_bytes).hexdigest(),
            "domains_sha256": hashlib.sha256(domains_bytes).hexdigest(),
        }

    shards = [_put(f"part-{i:05d}", 1, "stack-edu") for i in range(n_base_shards)]
    delta_name = f"{delta_prefix}00000"
    shards.append(_put(delta_name, 6, "official-docs"))
    manifest = {
        "dtype": "uint16",
        "seq_len": seq_len,
        "n_tokens": sum(s["n_tokens"] for s in shards),
        "has_domains": True,
        "domain_map": {"code": 1, "official_docs": 6},
        "decontamination": {
            "applied": True,
            "overlap_count": 0,
            "zero_overlap_verified": zero_overlap_verified,
        },
        "delta_merges": [
            {"stage_name": root.rsplit("/", 1)[-1], "added_shards": [delta_name], "added_tokens": n_tokens}
        ],
        "shards": shards,
    }
    with mem_fs.open(f"{root}/manifest.json", "wb") as f:
        f.write(json.dumps(manifest).encode("utf-8"))
    return manifest


def test_verify_merged_stage_shards_passes_across_all_three_stages(capsys) -> None:
    """verify_merged_stage_shards and CLI pass on valid merged memory:// stage1/stage2/stage3 manifests (#570)."""
    import uuid
    import fsspec
    from src.data.r2_shard_stream import main as r2_stream_main, verify_merged_stage_shards

    mem = fsspec.filesystem("memory")
    ns = f"verify_ok_{uuid.uuid4().hex}"
    stage_configs = (
        ("stage1-8k", 16, "delta-569-stage1-part-"),
        ("stage2-32k", 32, "delta-569-stage2-part-"),
        ("stage3-64k", 64, "delta-569-stage3-part-"),
    )
    for st_name, seq_len, prefix in stage_configs:
        uri = f"memory://{ns}/{st_name}"
        _write_memory_merged_stage(mem, uri, seq_len=seq_len, delta_prefix=prefix)
        summary = verify_merged_stage_shards(
            uri,
            seq_len=seq_len,
            batch_size=2,
            max_batches=2,
            max_cache_shards=2,
        )
        assert summary["batches_streamed"] == 2
        assert summary["has_domains"] is True
        assert summary["zero_overlap_verified"] is True
        assert summary["delta_shards_verified"] == [f"{prefix}00000"]
        assert "part-00000" in summary["verified_shards"]

    # CLI entrypoint --verify-uri smoke test
    cli_uri = f"memory://{ns}/stage1-8k"
    r2_stream_main(["--verify-uri", cli_uri, "--seq-len", "16", "--max-batches", "1", "--max-cache-shards", "2"])
    out = json.loads(capsys.readouterr().out)
    assert out["data_uri"] == cli_uri
    assert out["zero_overlap_verified"] is True


def test_verify_merged_stage_shards_failure_modes() -> None:
    """verify_merged_stage_shards rejects missing sidecars, length mismatch, bad checksums, and unverified overlap (#570)."""
    import uuid
    import fsspec
    from src.data.r2_shard_stream import verify_merged_stage_shards

    mem = fsspec.filesystem("memory")
    ns = f"verify_fail_{uuid.uuid4().hex}"

    # 1. Missing .bounds sidecar
    u1 = f"memory://{ns}/missing_bounds"
    _write_memory_merged_stage(mem, u1, seq_len=16)
    mem.rm(f"{ns}/missing_bounds/delta-569-stage1-part-00000.bounds")
    with pytest.raises(FileNotFoundError, match=r"delta-569-stage1-part-00000.*\.bounds"):
        verify_merged_stage_shards(u1, seq_len=16, max_batches=1)

    # 2. Missing .domains sidecar
    u2 = f"memory://{ns}/missing_domains"
    _write_memory_merged_stage(mem, u2, seq_len=16)
    mem.rm(f"{ns}/missing_domains/delta-569-stage1-part-00000.domains")
    with pytest.raises(FileNotFoundError, match=r"delta-569-stage1-part-00000.*\.domains"):
        verify_merged_stage_shards(u2, seq_len=16, max_batches=1)

    # 3. Length mismatch on .domains sidecar
    u3 = f"memory://{ns}/len_mismatch"
    _write_memory_merged_stage(mem, u3, seq_len=16)
    with mem.open(f"{ns}/len_mismatch/delta-569-stage1-part-00000.domains", "wb") as f:
        f.write(b"\x06" * 5)
    with pytest.raises(ValueError, match=r"\.domains byte length"):
        verify_merged_stage_shards(u3, seq_len=16, max_batches=1)

    # 4. Checksum mismatch on .bounds sidecar
    u4 = f"memory://{ns}/bad_sha"
    _write_memory_merged_stage(mem, u4, seq_len=16)
    bpath = f"{ns}/bad_sha/delta-569-stage1-part-00000.bounds"
    orig = mem.cat(bpath)
    with mem.open(bpath, "wb") as f:
        f.write(b"\x01" + orig[1:])
    with pytest.raises(ValueError, match=r"bounds_sha256 mismatch"):
        verify_merged_stage_shards(u4, seq_len=16, max_batches=1)

    # 5. decontamination.zero_overlap_verified: False
    u5 = f"memory://{ns}/bad_decon"
    _write_memory_merged_stage(mem, u5, seq_len=16, zero_overlap_verified=False)
    with pytest.raises(ValueError, match="zero_overlap_verified"):
        verify_merged_stage_shards(u5, seq_len=16, max_batches=1)

    # 6. Out-of-range .bounds flag (> 1) rejected even when bounds_sha256 is absent
    u6 = f"memory://{ns}/oob_bounds"
    m6 = _write_memory_merged_stage(mem, u6, seq_len=16)
    m6["shards"][0].pop("bounds_sha256", None)
    with mem.open(f"{ns}/oob_bounds/manifest.json", "wb") as f:
        f.write(json.dumps(m6).encode("utf-8"))
    b6_path = f"{ns}/oob_bounds/part-00000.bounds"
    orig6 = mem.cat(b6_path)
    with mem.open(b6_path, "wb") as f:
        f.write(b"\x02" + orig6[1:])
    with pytest.raises(ValueError, match=r"out-of-range flag value"):
        verify_merged_stage_shards(u6, seq_len=16, max_batches=1)

    # 7. Corrupted .domains checksum rejected
    u7 = f"memory://{ns}/bad_domains_sha"
    _write_memory_merged_stage(mem, u7, seq_len=16)
    d7_path = f"{ns}/bad_domains_sha/delta-569-stage1-part-00000.domains"
    orig7 = mem.cat(d7_path)
    with mem.open(d7_path, "wb") as f:
        f.write(b"\x09" + orig7[1:])
    with pytest.raises(ValueError, match=r"domains_sha256 mismatch"):
        verify_merged_stage_shards(u7, seq_len=16, max_batches=1)

    # 8. delta_merges.added_shards referencing a shard absent from manifest["shards"] rejected in both modes
    u8 = f"memory://{ns}/missing_recorded_delta"
    m8 = _write_memory_merged_stage(mem, u8, seq_len=16)
    m8["delta_merges"][0]["added_shards"].append("delta-569-stage1-part-99999")
    with mem.open(f"{ns}/missing_recorded_delta/manifest.json", "wb") as f:
        f.write(json.dumps(m8).encode("utf-8"))
    with pytest.raises(ValueError, match=r"absent from manifest\['shards'\]"):
        verify_merged_stage_shards(u8, seq_len=16, max_batches=1, verify_all_sidecars=False)
    with pytest.raises(ValueError, match=r"absent from manifest\['shards'\]"):
        verify_merged_stage_shards(u8, seq_len=16, max_batches=1, verify_all_sidecars=True)

    # 9. Non-uint16 manifest (e.g. uint32 with aligned sidecars) rejected by expected_dtype='uint16'
    import hashlib
    u9 = f"memory://{ns}/wrong_dtype"
    m9 = _write_memory_merged_stage(mem, u9, seq_len=16)
    m9["dtype"] = "uint32"
    for s in m9["shards"]:
        n_tok = s["n_tokens"]
        u32_bytes = (np.arange(n_tok, dtype=np.uint32) % 256).tobytes()
        with mem.open(f"{ns}/wrong_dtype/{s['name']}.bin", "wb") as f:
            f.write(u32_bytes)
        s["bytes"] = len(u32_bytes)
        s["size_bytes"] = len(u32_bytes)
        s["sha256"] = hashlib.sha256(u32_bytes).hexdigest()
    with mem.open(f"{ns}/wrong_dtype/manifest.json", "wb") as f:
        f.write(json.dumps(m9).encode("utf-8"))
    with pytest.raises(ValueError, match=r"dtype='uint16'"):
        verify_merged_stage_shards(u9, seq_len=16, max_batches=1)

    # 10. Legacy baseline shard missing bounds_sha256/domains_sha256 is reported explicitly in default mode
    #     and rejected under strict_sidecar_checksums=True; delta shard missing them is always rejected.
    u10 = f"memory://{ns}/legacy_baseline_no_sidecar_sha"
    m10 = _write_memory_merged_stage(mem, u10, seq_len=16)
    m10["shards"][0].pop("bounds_sha256", None)
    m10["shards"][0].pop("domains_sha256", None)
    with mem.open(f"{ns}/legacy_baseline_no_sidecar_sha/manifest.json", "wb") as f:
        f.write(json.dumps(m10).encode("utf-8"))
    s10 = verify_merged_stage_shards(u10, seq_len=16, max_batches=1)
    assert s10["skipped_baseline_sidecar_checksums"] == ["part-00000"]
    assert s10["missing_sidecar_checksums"] == 1
    assert "part-00000" not in s10["sidecar_checksums_verified"]
    assert "delta-569-stage1-part-00000" in s10["sidecar_checksums_verified"]
    with pytest.raises(ValueError, match=r"part-00000.*bounds_sha256"):
        verify_merged_stage_shards(u10, seq_len=16, max_batches=1, strict_sidecar_checksums=True)

    u11 = f"memory://{ns}/delta_no_sidecar_sha"
    m11 = _write_memory_merged_stage(mem, u11, seq_len=16)
    m11["shards"][-1].pop("domains_sha256", None)
    with mem.open(f"{ns}/delta_no_sidecar_sha/manifest.json", "wb") as f:
        f.write(json.dumps(m11).encode("utf-8"))
    with pytest.raises(ValueError, match=r"Delta shard 'delta-569-stage1-part-00000'.*domains_sha256"):
        verify_merged_stage_shards(u11, seq_len=16, max_batches=1)


def test_gorgon_io_vs_python_fallback_bit_identical_elastic_cursor_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#609: Rust MmapShardReader vs GORGON_DISABLE_RUST_IO=1 yield byte-identical batches across elastic cursor resume."""
    corpus_dir = tmp_path / "corpus_parity"
    seq_len, batch_size = 8, 3  # batch_size=3 forces cross-shard carryover batches (6 % 3 == 0; use 5 chunks/shard)
    _make_sharded_corpus(corpus_dir, n_shards=4, chunks_per_shard=5, seq_len=seq_len)
    uri = corpus_dir.as_uri()

    # Run full epoch under pure-Python fallback
    monkeypatch.setenv("GORGON_DISABLE_RUST_IO", "1")
    with R2ShardStreamLoader(
        uri,
        seq_len=seq_len,
        batch_size=batch_size,
        cache_dir=tmp_path / "cache_py_full",
        max_cache_shards=2,
        shuffle=True,
        seed=123,
        drop_last=False,
    ) as py_full:
        assert py_full._use_rust_mmap is False
        py_batches: list[tuple[np.ndarray, np.ndarray]] = []
        mid_cursor_py = None
        for i, (inp, tgt) in enumerate(py_full.epoch(reseed=123)):
            py_batches.append((inp.copy(), tgt.copy()))
            if i == 2:
                mid_cursor_py = py_full.cursor_state()
    assert mid_cursor_py is not None

    # Run full epoch under gorgon_io (if wheel is installed, exercises real Rust MmapShardReader)
    monkeypatch.delenv("GORGON_DISABLE_RUST_IO", raising=False)
    with R2ShardStreamLoader(
        uri,
        seq_len=seq_len,
        batch_size=batch_size,
        cache_dir=tmp_path / "cache_rs_full",
        max_cache_shards=2,
        shuffle=True,
        seed=123,
        drop_last=False,
    ) as rs_full:
        rs_batches: list[tuple[np.ndarray, np.ndarray]] = []
        mid_cursor_rs = None
        for i, (inp, tgt) in enumerate(rs_full.epoch(reseed=123)):
            rs_batches.append((inp.copy(), tgt.copy()))
            if i == 2:
                mid_cursor_rs = rs_full.cursor_state()
    assert mid_cursor_rs == mid_cursor_py
    assert len(rs_batches) == len(py_batches)
    for (pi, pt), (ri, rt) in zip(py_batches, rs_batches):
        assert np.array_equal(pi, ri)
        assert np.array_equal(pt, rt)

    # Cross-resume: cursor saved under Python resumed under gorgon_io, and vice versa
    monkeypatch.delenv("GORGON_DISABLE_RUST_IO", raising=False)
    with R2ShardStreamLoader(
        uri,
        seq_len=seq_len,
        batch_size=batch_size,
        cache_dir=tmp_path / "cache_rs_resume",
        max_cache_shards=2,
        shuffle=True,
        seed=999,
        drop_last=False,
    ) as rs_resumed:
        tail_rs = [(inp.copy(), tgt.copy()) for inp, tgt in rs_resumed.seek_cursor(mid_cursor_py)]

    monkeypatch.setenv("GORGON_DISABLE_RUST_IO", "1")
    with R2ShardStreamLoader(
        uri,
        seq_len=seq_len,
        batch_size=batch_size,
        cache_dir=tmp_path / "cache_py_resume",
        max_cache_shards=2,
        shuffle=True,
        seed=888,
        drop_last=False,
    ) as py_resumed:
        tail_py = [(inp.copy(), tgt.copy()) for inp, tgt in py_resumed.seek_cursor(mid_cursor_rs)]

    expected_tail = py_batches[3:]
    assert len(tail_rs) == len(tail_py) == len(expected_tail)
    for (ei, et), (ri, rt), (pi, pt) in zip(expected_tail, tail_rs, tail_py):
        assert np.array_equal(ei, ri) and np.array_equal(et, rt)
        assert np.array_equal(ei, pi) and np.array_equal(et, pt)


def test_gorgon_io_s3_bridge_and_kill_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#609: s3:// URIs route manifest + shard prefetch through gorgon_io unless GORGON_DISABLE_RUST_IO=1."""
    import shutil
    import types

    corpus_dir = tmp_path / "s3_corpus"
    seq_len, batch_size = 8, 2
    _make_sharded_corpus(corpus_dir, n_shards=3, chunks_per_shard=4, seq_len=seq_len)

    # Capture real MmapShardReader if installed so we exercise it end-to-end.
    try:
        import gorgon_io as real_gorgon_io  # type: ignore[import-not-found]
        mmap_cls = real_gorgon_io.MmapShardReader
    except ImportError:
        mmap_cls = None

    calls: list[tuple[str, str]] = []

    def fake_read_object_bytes(uri: str) -> bytes:
        calls.append(("read_object_bytes", uri))
        rel = uri.split("s3://gorgon-test/shards/", 1)[1]
        p = corpus_dir / rel
        if not p.is_file():
            raise FileNotFoundError(uri)
        return p.read_bytes()

    def fake_download_shard_verified(
        src_uri: str,
        dst_path: str,
        *,
        expected_size=None,
        expected_sha256=None,
    ):
        calls.append(("download_shard_verified", src_uri))
        rel = src_uri.split("s3://gorgon-test/shards/", 1)[1]
        src_file = corpus_dir / rel
        shutil.copyfile(src_file, dst_path)
        size = Path(dst_path).stat().st_size
        sha = sha256_file(dst_path)
        if expected_size is not None and size != expected_size:
            raise ValueError("size mismatch")
        if expected_sha256 is not None and sha != expected_sha256:
            raise ValueError("sha256 mismatch")
        return (size, sha)

    fake_mod_kwargs = {
        "read_object_bytes": fake_read_object_bytes,
        "download_shard_verified": fake_download_shard_verified,
    }
    if mmap_cls is not None:
        fake_mod_kwargs["MmapShardReader"] = mmap_cls
    fake_mod = types.SimpleNamespace(**fake_mod_kwargs)

    monkeypatch.setitem(sys.modules, "gorgon_io", fake_mod)
    monkeypatch.delenv("GORGON_DISABLE_RUST_IO", raising=False)

    with R2ShardStreamLoader(
        "s3://gorgon-test/shards",
        seq_len=seq_len,
        batch_size=batch_size,
        cache_dir=tmp_path / "cache_s3_rs",
        max_cache_shards=2,
        verify_checksums=True,
        shuffle=False,
        drop_last=False,
    ) as loader:
        assert loader._use_rust_s3 is True
        batches = [(i.copy(), t.copy()) for i, t in loader.epoch()]

    assert any(kind == "read_object_bytes" and uri.endswith("/manifest.json") for kind, uri in calls)
    assert sum(1 for kind, _ in calls if kind == "download_shard_verified") == 3
    assert len(batches) == (3 * 4) // batch_size

    # Kill-switch bypasses gorgon_io even for s3://
    monkeypatch.setenv("GORGON_DISABLE_RUST_IO", "1")
    import src.data.r2_shard_stream as shard_mod

    n_before = len(calls)
    orig_fs_for = shard_mod._fs_for
    monkeypatch.setattr(shard_mod, "_fs_for", lambda uri: orig_fs_for(corpus_dir.as_uri()))
    with R2ShardStreamLoader(
        "s3://gorgon-test/shards",
        seq_len=seq_len,
        batch_size=batch_size,
        cache_dir=tmp_path / "cache_s3_py",
        max_cache_shards=2,
        verify_checksums=True,
        shuffle=False,
        drop_last=False,
    ) as loader_py:
        assert loader_py._use_rust_s3 is False
        batches_py = [(i.copy(), t.copy()) for i, t in loader_py.epoch()]
    assert len(calls) == n_before
    assert len(batches_py) == len(batches)
    for (i1, t1), (i2, t2) in zip(batches, batches_py):
        assert np.array_equal(i1, i2) and np.array_equal(t1, t2)


def test_shared_node_cache_and_multi_worker_prefetch(tmp_path: Path) -> None:
    """Shared node-level cache with flock leases + prefetch_workers=2 survives concurrent eviction."""
    from concurrent.futures import ThreadPoolExecutor

    corpus_dir = tmp_path / "corpus"
    seq_len, batch_size = 8, 2
    _make_sharded_corpus(corpus_dir, n_shards=6, chunks_per_shard=6, seq_len=seq_len)

    local_loader = PackedLoader(corpus_dir, seq_len=seq_len, batch_size=batch_size, shuffle=False, drop_last=False)
    expected = set(_batch_chunks(list(local_loader.epoch())))
    local_loader.close()

    with pytest.raises(ValueError, match="prefetch_workers"):
        R2ShardStreamLoader(corpus_dir.as_uri(), seq_len=seq_len, batch_size=batch_size, prefetch_workers=0)

    shared_dir = tmp_path / "shared_cache"
    with (
        R2ShardStreamLoader(
            corpus_dir.as_uri(),
            seq_len=seq_len,
            batch_size=batch_size,
            cache_dir=shared_dir,
            max_cache_shards=2,
            verify_checksums=True,
            shuffle=True,
            seed=99,
            drop_last=False,
            dp_rank=0,
            dp_size=2,
            prefetch_workers=2,
            shared_cache=True,
        ) as r0,
        R2ShardStreamLoader(
            corpus_dir.as_uri(),
            seq_len=seq_len,
            batch_size=batch_size,
            cache_dir=shared_dir,
            max_cache_shards=2,
            verify_checksums=True,
            shuffle=True,
            seed=99,
            drop_last=False,
            dp_rank=1,
            dp_size=2,
            prefetch_workers=2,
            shared_cache=True,
        ) as r1,
    ):
        with ThreadPoolExecutor(max_workers=2) as pool:
            f0 = pool.submit(lambda: _batch_chunks(list(r0.epoch())))
            f1 = pool.submit(lambda: _batch_chunks(list(r1.epoch())))
            b0 = f0.result()
            b1 = f1.result()

    assert set(b0).isdisjoint(set(b1))
    assert set(b0) | set(b1) == expected


def test_elastic_8x_to_4x_with_changed_batch_size_and_grad_accum_zero_dups_zero_skips(
    tmp_path: Path,
) -> None:
    """#621: 8x -> 4x resume with derived (batch_size, grad_accum) yields 0 duplicates and 0 skips."""
    from src.train.curriculum import LengthCurriculum
    from src.train.stream import MicroBatchStream, adapt_state_dict_for_host, derive_host_batch_config

    seq_len = 8
    corpus_dir = tmp_path / "elastic_8x_4x"
    # 4 shards * 32 chunks = 128 chunks total
    _make_sharded_corpus(corpus_dir, n_shards=4, chunks_per_shard=32, seq_len=seq_len)
    uri = corpus_dir.as_uri()

    # Ground-truth full epoch chunk set (1-rank)
    with R2ShardStreamLoader(
        uri, seq_len=seq_len, batch_size=1, cache_dir=tmp_path / "ref",
        max_cache_shards=2, shuffle=True, seed=101, drop_last=False,
    ) as ref_ldr:
        expected_chunks = _batch_chunks(list(ref_ldr.epoch(reseed=101)))
    assert len(expected_chunks) == 128

    # Phase 1: 8x GPUs, bs=2, ga=2 -> 32 samples/step, gtps=256
    gtps = 2 * seq_len * 2 * 8
    c_8x = LengthCurriculum.single(seq_len=seq_len, batch_size=2, steps=4, grad_accum=2)
    loaders: list[R2ShardStreamLoader] = []

    def _mk(dp_rank: int, dp_size: int, tag: str):
        def _f(sl: int, bs: int) -> R2ShardStreamLoader:
            ldr = R2ShardStreamLoader(
                uri, seq_len=sl, batch_size=bs, cache_dir=tmp_path / f"{tag}_{dp_rank}",
                max_cache_shards=2, shuffle=True, seed=101, dp_rank=dp_rank, dp_size=dp_size,
            )
            loaders.append(ldr)
            return ldr
        return _f

    try:
        s8 = [MicroBatchStream(c_8x, _mk(r, 8, "p8"), seed=101) for r in range(8)]
        head_chunks: list[tuple[int, ...]] = []
        # 2 optimizer steps => 4 micro-batches per rank => 64 samples globally
        for _ in range(4):
            for s in s8:
                head_chunks.extend(_batch_chunks([next(s)]))
        assert len(head_chunks) == 64

        saved_rank0 = json.loads(json.dumps(s8[0].state_dict()))

        # Phase 2: 4x GPUs, preferred_batch_size=4 -> derives (bs=4, ga=2) preserving gtps=256
        bs4, ga4 = derive_host_batch_config(gtps, seq_len=seq_len, dp_size=4, preferred_batch_size=4)
        assert (bs4, ga4) == (4, 2)
        c_4x = LengthCurriculum.single(seq_len=seq_len, batch_size=bs4, steps=4, grad_accum=ga4)
        s4 = [MicroBatchStream(c_4x, _mk(r, 4, "p4"), seed=101) for r in range(4)]
        for s in s4:
            adapted = adapt_state_dict_for_host(
                saved_rank0,
                new_batch_size=bs4,
                new_grad_accum=ga4,
                new_dp_size=4,
                loader=s.loader(),
                global_tokens_per_step=gtps,
            )
            assert adapted["shard_cursor"]["batch_size"] == bs4
            s.load_state_dict(adapted)

        tail_chunks: list[tuple[int, ...]] = []
        # Remaining 2 optimizer steps => 4 micro-batches per rank * 4 samples * 4 ranks = 64 samples
        for _ in range(2 * ga4):
            for s in s4:
                tail_chunks.extend(_batch_chunks([next(s)]))
        assert len(tail_chunks) == 64

        combined = head_chunks + tail_chunks
        assert len(combined) == 128
        assert len(set(combined)) == 128
        assert set(combined) == set(expected_chunks)
    finally:
        for ldr in loaders:
            ldr.close()


def test_shared_cache_releases_flock_immediately_after_download(tmp_path: Path) -> None:
    """#629: --r2-cache-shared must release flock immediately after download/rename, never across yields."""
    import fcntl

    corpus_dir = tmp_path / "corpus"
    seq_len, batch_size = 8, 2
    _make_sharded_corpus(corpus_dir, n_shards=4, chunks_per_shard=4, seq_len=seq_len)

    shared_dir = tmp_path / "shared_cache"
    with R2ShardStreamLoader(
        corpus_dir.as_uri(),
        seq_len=seq_len,
        batch_size=batch_size,
        cache_dir=shared_dir,
        max_cache_shards=2,
        verify_checksums=True,
        shuffle=False,
        seed=7,
        drop_last=False,
        dp_rank=0,
        dp_size=1,
        prefetch=False,
        shared_cache=True,
    ) as loader:
        yielded = 0
        for _inp, _tgt in loader.epoch():
            yielded += 1
            # Every lock file created by shared_cache must be unlocked while the caller
            # executes a training step / NCCL collective between yields.
            lock_files = list(shared_dir.glob(".*.lock"))
            assert lock_files, "expected shard download lock file in shared cache"
            for lf in lock_files:
                with open(lf, "a+b") as probe:
                    fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(probe.fileno(), fcntl.LOCK_UN)
        assert yielded > 0
        assert not hasattr(loader, "_shared_leases")








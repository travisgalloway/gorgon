"""Object-storage sync (#80): mirror a locally-built artifact tree to/from an fsspec backend.

Exercised against `memory://` and `file://` so the round-trip is fully covered offline, with no
network or R2 credentials. The same code path resolves `s3://` to R2 on a real host — only the
backend differs.
"""

import pytest

pytest.importorskip("fsspec")

from src.data.r2_sync import download_dir, r2_endpoint, upload_dir


def _make_tree(root):
    (root / "corpus" / "tokenized" / "qwen25-1k").mkdir(parents=True)
    (root / "corpus" / "manifest.json").write_text('{"tokenizer": "qwen25"}')
    (root / "corpus" / "tokenized" / "qwen25-1k" / "part-00000.bin").write_bytes(b"\x01\x02\x03\x04")
    (root / "corpus" / "tokenized" / "qwen25-1k" / "part-00000.bounds").write_bytes(b"\x01\x00")
    return {
        "corpus/manifest.json": b'{"tokenizer": "qwen25"}',
        "corpus/tokenized/qwen25-1k/part-00000.bin": b"\x01\x02\x03\x04",
        "corpus/tokenized/qwen25-1k/part-00000.bounds": b"\x01\x00",
    }


def test_upload_then_download_roundtrip_memory(tmp_path):
    # Build a tree locally, push it to an in-memory store, pull it back elsewhere: byte-identical.
    src = tmp_path / "src"
    src.mkdir()
    expected = _make_tree(src)

    dst_uri = "memory://poc-distill"
    written = upload_dir(src, dst_uri)
    assert len(written) == len(expected)

    out = tmp_path / "out"
    got = download_dir(dst_uri, out)
    assert len(got) == len(expected)
    for rel, payload in expected.items():
        assert (out / rel).read_bytes() == payload


def test_upload_preserves_relative_tree_to_local_dir(tmp_path):
    # file:// destination: the relative structure under out-root is mirrored exactly.
    src = tmp_path / "src"
    src.mkdir()
    expected = _make_tree(src)
    dst = tmp_path / "remote"

    upload_dir(src, str(dst))
    for rel, payload in expected.items():
        assert (dst / rel).read_bytes() == payload


def test_upload_dir_rejects_missing_source(tmp_path):
    with pytest.raises(NotADirectoryError):
        upload_dir(tmp_path / "nope", "memory://x")


def test_r2_endpoint_reads_env(monkeypatch):
    monkeypatch.delenv("AWS_ENDPOINT_URL_S3", raising=False)
    monkeypatch.delenv("AWS_ENDPOINT_URL", raising=False)
    monkeypatch.delenv("R2_ENDPOINT", raising=False)
    assert r2_endpoint() is None
    monkeypatch.setenv("AWS_ENDPOINT_URL_S3", "https://acc.r2.cloudflarestorage.com")
    assert r2_endpoint() == "https://acc.r2.cloudflarestorage.com"


def test_r2_region_defaults_to_auto(monkeypatch):
    import fsspec.core
    monkeypatch.setenv("AWS_ENDPOINT_URL_S3", "https://acc.r2.cloudflarestorage.com")
    monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)

    captured_kwargs = {}
    orig_url_to_fs = fsspec.core.url_to_fs

    def mock_url_to_fs(url, **kwargs):
        captured_kwargs.update(kwargs)
        return orig_url_to_fs("memory://dummy")

    monkeypatch.setattr(fsspec.core, "url_to_fs", mock_url_to_fs)
    from src.data.r2_sync import _fs_for
    _fs_for("s3://bucket/dir")
    assert captured_kwargs.get("client_kwargs", {}).get("region_name") == "auto"


def test_upload_dir_publishes_payloads_before_latest(tmp_path):
    """#440: Payload files (even when lexicographically after 'LATEST') upload before LATEST."""
    src = tmp_path / "ckpt"
    (src / "slot-a").mkdir(parents=True)
    (src / "slot-b").mkdir(parents=True)
    (src / "LATEST").write_text("slot-b\n")
    (src / "COMMIT").write_text("step=100\n")
    (src / "slot-a" / "weights.safetensors").write_bytes(b"weights-a")
    (src / "slot-b" / "state.bin").write_bytes(b"state-b")

    written = upload_dir(src, "memory://ckpt-ordering-test")
    rel_order = [p.split("ckpt-ordering-test/", 1)[1] for p in written]

    assert rel_order == [
        "slot-a/weights.safetensors",
        "slot-b/state.bin",
        "COMMIT",
        "LATEST",
    ]


def test_upload_dir_aborts_before_latest_on_payload_failure(tmp_path, monkeypatch):
    """#440: A mid-sync payload failure must abort without uploading LATEST."""
    src = tmp_path / "ckpt-fail"
    (src / "slot-a").mkdir(parents=True)
    (src / "slot-b").mkdir(parents=True)
    (src / "LATEST").write_text("slot-b\n")
    (src / "slot-a" / "weights.safetensors").write_bytes(b"weights-a")
    (src / "slot-b" / "state.bin").write_bytes(b"state-b")

    import src.data.r2_sync as r2_sync

    fs, root = r2_sync._fs_for("memory://ckpt-failure-test")
    attempted: list[str] = []
    orig_put_file = fs.put_file

    def flaky_put_file(lpath, rpath, **kwargs):
        attempted.append(rpath)
        if rpath.endswith("slot-b/state.bin"):
            raise OSError("simulated network drop")
        return orig_put_file(lpath, rpath, **kwargs)

    monkeypatch.setattr(fs, "put_file", flaky_put_file)
    monkeypatch.setattr(r2_sync, "_fs_for", lambda uri: (fs, root))

    with pytest.raises(OSError, match="simulated network drop"):
        upload_dir(src, "memory://ckpt-failure-test")

    assert any(p.endswith("slot-a/weights.safetensors") for p in attempted)
    assert any(p.endswith("slot-b/state.bin") for p in attempted)
    assert not any(p.endswith("LATEST") for p in attempted)
    assert not fs.exists(f"{root.rstrip('/')}/LATEST")


def test_verify_shard_manifest_valid_missing_and_corrupted(tmp_path):
    """#430: pack_sequences records SHA-256 digests and verify_shard_manifest catches corruption."""
    from src.data.r2_sync import verify_shard_manifest
    from src.data.shard import pack_sequences

    shard_dir = tmp_path / "shards"
    docs = [[1, 2, 3, 4, 5, 6, 7, 8], [9, 10, 11, 12, 13, 14, 15, 16]]
    manifest = pack_sequences(docs, shard_dir, seq_len=8, shard_size_mb=1)
    assert manifest["shards"][0]["sha256"]
    assert manifest["shards"][0]["bounds_sha256"]
    assert manifest["shards"][0]["size_bytes"] == 32

    summary = verify_shard_manifest(shard_dir)
    assert summary["n_shards"] == 1
    assert summary["total_tokens"] == 16
    assert summary["verified_checksums"] == 1

    # Corrupt 1 byte in the .bin shard -> SHA-256 mismatch
    bin_path = shard_dir / "part-00000.bin"
    raw = bytearray(bin_path.read_bytes())
    raw[0] ^= 0xFF
    bin_path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_shard_manifest(shard_dir)

    # Delete the .bin shard -> FileNotFoundError
    bin_path.unlink()
    with pytest.raises(FileNotFoundError, match="Missing shard binary"):
        verify_shard_manifest(shard_dir)


def test_download_dir_if_exists_missing_vs_populated(tmp_path):
    """#431: Fresh-pod startup returns [] on empty/missing remote prefix and downloads when present."""
    from src.data.r2_sync import download_dir_if_exists

    dst_empty = tmp_path / "empty_out"
    assert download_dir_if_exists("memory://nonexistent-prefix-431", dst_empty) == []
    assert not dst_empty.exists()

    src = tmp_path / "src_ckpt"
    src.mkdir()
    (src / "LATEST").write_text("slot-a\n")
    (src / "slot-a").mkdir()
    (src / "slot-a" / "resume_meta.json").write_text('{"step": 5}')
    upload_dir(src, "memory://populated-prefix-431")

    dst_pop = tmp_path / "pop_out"
    got = download_dir_if_exists("memory://populated-prefix-431", dst_pop)
    assert len(got) == 2
    assert (dst_pop / "LATEST").read_text() == "slot-a\n"


def test_background_checkpoint_sync_coalesces_and_propagates_errors(tmp_path):
    """#431: BackgroundCheckpointSync coalesces rapid submissions and propagates worker errors."""
    import threading
    from src.data.r2_sync import BackgroundCheckpointSync

    gate = threading.Event()
    started = threading.Event()
    uploaded: list[str] = []

    def slow_upload(local_dir, dst_uri):
        uploaded.append(str(local_dir))
        if len(uploaded) == 1:
            started.set()
            gate.wait(timeout=5.0)
        return [dst_uri]

    d1, d2, d3 = tmp_path / "s1", tmp_path / "s2", tmp_path / "s3"
    for d in (d1, d2, d3):
        d.mkdir()

    with BackgroundCheckpointSync("memory://bg-coalesce", upload_fn=slow_upload) as sync:
        sync.submit(d1)
        assert started.wait(timeout=5.0)
        # Submit d2 then d3 while d1 is still in flight -> d2 is coalesced away
        sync.submit(d2)
        sync.submit(d3)
        gate.set()
        sync.wait_idle()
        assert sync.completed_uploads == 2

    assert uploaded == [str(d1), str(d3)]

    # Error propagation on close
    def failing_upload(local_dir, dst_uri):
        raise OSError("R2 503 transient failure")

    sync_err = BackgroundCheckpointSync("memory://bg-err", upload_fn=failing_upload)
    sync_err.submit(d1)
    with pytest.raises(OSError, match="R2 503 transient failure"):
        sync_err.close(drain=True)





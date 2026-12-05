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





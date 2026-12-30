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
    monkeypatch.delenv("R2_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("R2_SECRET_ACCESS_KEY", raising=False)
    monkeypatch.delenv("R2_ENDPOINT_URL_S3", raising=False)
    monkeypatch.delenv("R2_ENDPOINT", raising=False)
    monkeypatch.delenv("AWS_ENDPOINT_URL_S3", raising=False)
    monkeypatch.delenv("AWS_ENDPOINT_URL", raising=False)
    assert r2_endpoint() is None
    monkeypatch.setenv("AWS_ENDPOINT_URL_S3", "https://s3.amazonaws.com")
    assert r2_endpoint() == "https://s3.amazonaws.com"
    # Setting either R2_* credential blocks fallback to AWS_ENDPOINT_URL* so R2 creds never hit AWS.
    monkeypatch.setenv("R2_ACCESS_KEY_ID", "r2-key")
    assert r2_endpoint() is None
    monkeypatch.setenv("R2_ENDPOINT", "https://r2-alt.r2.cloudflarestorage.com")
    assert r2_endpoint() == "https://r2-alt.r2.cloudflarestorage.com"
    monkeypatch.setenv("R2_ENDPOINT_URL_S3", "https://acc.r2.cloudflarestorage.com")
    assert r2_endpoint() == "https://acc.r2.cloudflarestorage.com"


def test_r2_storage_options_and_boto3_client_prefer_r2_over_aws(monkeypatch):
    import sys
    import types
    import fsspec.core
    from src.data.r2_sync import _fs_for, r2_boto3_client, r2_storage_options

    monkeypatch.setenv("R2_ACCESS_KEY_ID", "r2-key")
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "r2-secret")
    monkeypatch.setenv("R2_ENDPOINT_URL_S3", "https://r2.r2.cloudflarestorage.com")
    monkeypatch.setenv("R2_DEFAULT_REGION", "auto")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "aws-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws-secret")
    monkeypatch.setenv("AWS_ENDPOINT_URL_S3", "https://s3.amazonaws.com")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")

    opts = r2_storage_options()
    assert opts == {
        "key": "r2-key",
        "secret": "r2-secret",
        "client_kwargs": {
            "endpoint_url": "https://r2.r2.cloudflarestorage.com",
            "region_name": "auto",
        },
    }

    captured_kwargs = {}
    orig_url_to_fs = fsspec.core.url_to_fs

    def mock_url_to_fs(url, **kwargs):
        captured_kwargs.update(kwargs)
        return orig_url_to_fs("memory://dummy")

    monkeypatch.setattr(fsspec.core, "url_to_fs", mock_url_to_fs)
    _fs_for("s3://gorgon-training/data")
    assert captured_kwargs == opts

    boto_calls = []

    def fake_boto_client(service, **kwargs):
        boto_calls.append((service, kwargs))
        return ("fake-r2-client", kwargs)

    monkeypatch.setitem(sys.modules, "boto3", types.SimpleNamespace(client=fake_boto_client))
    client = r2_boto3_client()
    assert client[0] == "fake-r2-client"
    assert boto_calls == [
        (
            "s3",
            {
                "aws_access_key_id": "r2-key",
                "aws_secret_access_key": "r2-secret",
                "endpoint_url": "https://r2.r2.cloudflarestorage.com",
                "region_name": "auto",
            },
        )
    ]


def test_r2_region_defaults_to_auto(monkeypatch):
    import fsspec.core
    monkeypatch.delenv("R2_ENDPOINT_URL_S3", raising=False)
    monkeypatch.delenv("R2_ENDPOINT", raising=False)
    monkeypatch.delenv("R2_DEFAULT_REGION", raising=False)
    monkeypatch.delenv("R2_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("R2_SECRET_ACCESS_KEY", raising=False)
    monkeypatch.setenv("AWS_ENDPOINT_URL_S3", "https://acc.r2.cloudflarestorage.com")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")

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

    sync_err = BackgroundCheckpointSync(
        "memory://bg-err", upload_fn=failing_upload, max_retries=0, retry_backoff_seconds=0.0
    )
    sync_err.submit(d1)
    with pytest.raises(OSError, match="R2 503 transient failure"):
        sync_err.close(drain=True)


def test_upload_dir_skips_tmp_swap_files(tmp_path):
    """#431: Interrupted local .tmp-* swap artifacts are never uploaded to R2."""
    from src.data.r2_sync import DEFAULT_R2_CKPT_URI

    assert DEFAULT_R2_CKPT_URI == "s3://gorgon-training/ckpt/mvp/"

    src = tmp_path / "ckpt-tmp"
    (src / "slot-a").mkdir(parents=True)
    (src / ".tmp-staging").mkdir(parents=True)
    (src / ".tmp-root.swap").write_bytes(b"torn-root")
    (src / "slot-a" / ".tmp-weights.safetensors").write_bytes(b"torn-weights")
    (src / ".tmp-staging" / "weights.safetensors").write_bytes(b"torn-dir-weights")
    (src / "slot-a" / "weights.safetensors").write_bytes(b"good-weights")
    (src / "LATEST").write_text("slot-a\n")

    written = upload_dir(src, "memory://ckpt-skip-tmp-431")
    rel_order = [p.split("ckpt-skip-tmp-431/", 1)[1] for p in written]
    assert rel_order == ["slot-a/weights.safetensors", "LATEST"]


def test_background_checkpoint_sync_retry_backoff_and_telemetry(tmp_path):
    """#431: BackgroundCheckpointSync retries transient failures with exponential backoff and exposes status()."""
    from src.data.r2_sync import BackgroundCheckpointSync

    d = tmp_path / "snap"
    d.mkdir()
    (d / "LATEST").write_text("slot-a\n")

    attempts = [0]
    sleeps: list[float] = []

    def flaky_then_ok(local_dir, dst_uri):
        attempts[0] += 1
        if attempts[0] <= 2:
            raise OSError(f"transient 503 #{attempts[0]}")
        return [dst_uri]

    with BackgroundCheckpointSync(
        "memory://bg-retry-ok",
        upload_fn=flaky_then_ok,
        max_retries=3,
        retry_backoff_seconds=0.25,
        sleep_fn=sleeps.append,
        wall_clock=lambda: 1700000123.5,
    ) as sync:
        sync.submit(d)
        sync.wait_idle()
        st = sync.status()
        assert st["dst_uri"] == "memory://bg-retry-ok"
        assert st["completed_uploads"] == 1
        assert st["failed_uploads"] == 0
        assert st["retry_count"] == 2
        assert st["in_flight"] is False
        assert st["has_pending"] is False
        assert st["last_sync_timestamp"] == pytest.approx(1700000123.5)
        assert st["last_error"] is None

    assert sleeps == [pytest.approx(0.25), pytest.approx(0.5)]

    # Exhausted retries record failed_uploads + last_error and propagate on close
    exhaust_sleeps: list[float] = []

    def always_fail(local_dir, dst_uri):
        raise RuntimeError("R2 unreachable")

    sync_fail = BackgroundCheckpointSync(
        "memory://bg-retry-fail",
        upload_fn=always_fail,
        max_retries=2,
        retry_backoff_seconds=0.1,
        sleep_fn=exhaust_sleeps.append,
    )
    sync_fail.submit(d)
    with pytest.raises(RuntimeError, match="R2 unreachable"):
        sync_fail.close(drain=True)
    st_fail = sync_fail.status()
    assert st_fail["completed_uploads"] == 0
    assert st_fail["failed_uploads"] == 1
    assert st_fail["retry_count"] == 2
    assert "RuntimeError: R2 unreachable" in (st_fail["last_error"] or "")
    assert exhaust_sleeps == [pytest.approx(0.1), pytest.approx(0.2)]

    # Validation
    with pytest.raises(ValueError, match="max_retries"):
        BackgroundCheckpointSync("memory://bad", max_retries=-1)
    with pytest.raises(ValueError, match="retry_backoff_seconds"):
        BackgroundCheckpointSync("memory://bad", retry_backoff_seconds=-0.1)


def test_remote_json_heartbeat_helpers():
    """#431: upload_json_atomic and read_json_if_exists round-trip heartbeat JSON cleanly."""
    from src.data.r2_sync import read_json_if_exists, upload_json_atomic

    missing_uri = "memory://hb-431-test/missing.json"
    assert read_json_if_exists(missing_uri) is None

    hb_uri = "memory://hb-431-test/run1/heartbeat.json"
    payload = {"status": "running", "step": 42, "timestamp": 1700000500.0}
    upload_json_atomic(payload, hb_uri)
    loaded = read_json_if_exists(hb_uri)
    assert loaded == payload


def test_remote_checkpoint_inspect_fetch_verify_and_cli(tmp_path, capsys):
    """#431: Stream only live slot portable weights, verify config/finiteness/keys, and expose CLI."""
    import json
    import numpy as np
    from src.data.r2_sync import (
        fetch_latest_weights,
        inspect_remote_checkpoint,
        main as r2_main,
        sha256_file,
        verify_remote_checkpoint,
    )
    from src.model.blocks import MambaConfig
    from src.train.checkpoint import CheckpointStore, save_weights

    cfg = MambaConfig(
        vocab_size=64, d_model=16, n_layers=1, d_state=4, d_conv=4,
        expand=2, head_dim=8, chunk_size=8, seq_len=16, precision="fp32",
    )
    sd_a = {"embed.weight": np.ones((64, 16), dtype=np.float32)}
    sd_b = {"embed.weight": np.full((64, 16), 2.5, dtype=np.float32)}

    local_ckpt = tmp_path / "local_ckpt"
    store = CheckpointStore(str(local_ckpt))
    store.save(
        step=10, loss_scale_state=None,
        weights_serializer=lambda p: save_weights(sd_a, p, config=cfg),
        optimizer_serializer=lambda p: (tmp_path / "unused").write_text("") if False else open(p, "w").write("opt-a"),
    )
    store.save(
        step=20, loss_scale_state=None,
        weights_serializer=lambda p: save_weights(sd_b, p, config=cfg),
        optimizer_serializer=lambda p: open(p, "w").write("opt-b"),
    )
    # Add simulated multi-GB DCP optimizer shard artifacts at root
    (local_ckpt / "__0_0.distcp").write_bytes(b"huge-dcp-shard-0")
    (local_ckpt / "dcp_meta.json").write_text('{"step": 20}')

    remote_uri = f"file://{tmp_path / 'remote_r2' / 'ckpt_mvp'}"
    upload_dir(local_ckpt, remote_uri)

    # 1. inspect_remote_checkpoint resolves LATEST -> slot-b
    info = inspect_remote_checkpoint(remote_uri)
    assert info["slot"] == "slot-b"
    assert info["step"] == 20
    assert info["has_weights"] is True
    assert info["has_config"] is True
    assert info["has_meta"] is True

    # 2. fetch_latest_weights downloads ONLY slot-b portable artifacts (never slot-a or DCP shards)
    dl_dir = tmp_path / "eval_cache"
    fetched = fetch_latest_weights(remote_uri, dl_dir)
    assert fetched["slot"] == "slot-b"
    assert fetched["step"] == 20
    assert (dl_dir / "slot-b" / "weights.safetensors").is_file()
    assert (dl_dir / "slot-b" / "weights.safetensors.config.json").is_file()
    assert (dl_dir / "slot-b" / "resume_meta.json").is_file()
    assert (dl_dir / "LATEST").read_text(encoding="utf-8").strip() == "slot-b"
    assert not (dl_dir / "slot-a").exists()
    assert not (dl_dir / "__0_0.distcp").exists()
    assert not (dl_dir / "slot-b" / "optimizer.bin").exists()

    # 3. verify_remote_checkpoint validates config, finiteness, expected_keys, and digests
    verified = verify_remote_checkpoint(
        remote_uri,
        local_dir=tmp_path / "verify_cache",
        expected_keys={"embed.weight": (64, 16)},
    )
    assert verified["slot"] == "slot-b"
    assert verified["step"] == 20
    assert verified["n_tensors"] == 1
    assert verified["total_params"] == 64 * 16
    assert verified["weights_sha256"] == sha256_file(dl_dir / "slot-b" / "weights.safetensors")
    assert verified["config_sha256"] == sha256_file(dl_dir / "slot-b" / "weights.safetensors.config.json")

    # Mismatched expected_keys fails
    with pytest.raises(ValueError, match="weight-key check failed"):
        verify_remote_checkpoint(remote_uri, expected_keys={"other.weight": (64, 16)})

    # 4. CLI verify-ckpt and fetch-weights
    r2_main(["verify-ckpt", remote_uri, "--json"])
    cli_ver = json.loads(capsys.readouterr().out)
    assert cli_ver["slot"] == "slot-b"
    assert cli_ver["weights_sha256"] == verified["weights_sha256"]

    cli_dl = tmp_path / "cli_dl"
    r2_main(["fetch-weights", remote_uri, str(cli_dl), "--json"])
    cli_fetched = json.loads(capsys.readouterr().out)
    assert cli_fetched["slot"] == "slot-b"
    assert (cli_dl / "slot-b" / "weights.safetensors").is_file()
    assert not (cli_dl / "__0_0.distcp").exists()

    # 5. Failure modes: missing LATEST, invalid LATEST, missing sidecar, NaN tensor
    with pytest.raises(FileNotFoundError, match="LATEST"):
        inspect_remote_checkpoint(f"file://{tmp_path / 'does_not_exist'}")

    bad_latest = tmp_path / "bad_latest"
    bad_latest.mkdir()
    (bad_latest / "LATEST").write_text("slot-z\n")
    with pytest.raises(ValueError, match="Invalid remote LATEST slot"):
        inspect_remote_checkpoint(f"file://{bad_latest}")

    no_cfg = tmp_path / "no_cfg"
    (no_cfg / "slot-a").mkdir(parents=True)
    save_weights(sd_a, str(no_cfg / "slot-a" / "weights.safetensors"), config=None)
    (no_cfg / "LATEST").write_text("slot-a\n")
    with pytest.raises(FileNotFoundError, match="Missing config sidecar"):
        verify_remote_checkpoint(f"file://{no_cfg}", require_config=True)

    nan_ckpt = tmp_path / "nan_ckpt"
    (nan_ckpt / "slot-a").mkdir(parents=True)
    bad_arr = np.ones((64, 16), dtype=np.float32)
    bad_arr[0, 0] = np.nan
    save_weights({"embed.weight": bad_arr}, str(nan_ckpt / "slot-a" / "weights.safetensors"), config=cfg)
    (nan_ckpt / "LATEST").write_text("slot-a\n")
    with pytest.raises(ValueError, match="Non-finite"):
        verify_remote_checkpoint(f"file://{nan_ckpt}")


def test_background_sync_close_nodrain_aborts_retries_and_burst_coalesce(tmp_path):
    """#431 adversarial: close(drain=False) aborts pending backoff retries promptly; transient last_error clears on recovery."""
    import threading
    import time
    from src.data.r2_sync import BackgroundCheckpointSync

    d = tmp_path / "snap"
    d.mkdir()
    (d / "LATEST").write_text("slot-a\n")

    # 1. close(drain=False) while sleeping on a long retry backoff must return immediately without extra retries
    first_failed = threading.Event()
    calls = [0]

    def always_transient(_local, _dst):
        calls[0] += 1
        first_failed.set()
        raise OSError("transient R2 503")

    sync = BackgroundCheckpointSync(
        "memory://bg-abort-retry",
        upload_fn=always_transient,
        max_retries=5,
        retry_backoff_seconds=30.0,
    )
    sync.submit(d)
    assert first_failed.wait(timeout=5.0)
    # Wait briefly until worker enters backoff sleep with retry_count == 1
    deadline = time.monotonic() + 2.0
    while sync.status()["retry_count"] < 1 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert "transient R2 503" in (sync.status()["last_error"] or "")

    t0 = time.monotonic()
    sync.close(drain=False, raise_on_error=False)
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0, f"close(drain=False) blocked for {elapsed:.2f}s waiting on retry backoff"
    assert calls[0] == 1
    assert sync.status()["failed_uploads"] == 1

    # 2. Transient failure sets last_error during retry, then subsequent success clears last_error
    observed_mid_retry_error: list[str | None] = []
    retry_gate = threading.Event()
    entered_sleep = threading.Event()
    attempts = [0]

    def fail_once_then_ok(_local, dst):
        attempts[0] += 1
        if attempts[0] == 1:
            raise OSError("ephemeral 502")
        return [dst]

    def gated_sleep(_delay: float) -> None:
        entered_sleep.set()
        retry_gate.wait(timeout=5.0)

    with BackgroundCheckpointSync(
        "memory://bg-clear-err",
        upload_fn=fail_once_then_ok,
        max_retries=2,
        retry_backoff_seconds=0.1,
        sleep_fn=gated_sleep,
    ) as sync_rec:
        sync_rec.submit(d)
        assert entered_sleep.wait(timeout=5.0)
        observed_mid_retry_error.append(sync_rec.status()["last_error"])
        retry_gate.set()
        sync_rec.wait_idle()
        st = sync_rec.status()
        assert st["completed_uploads"] == 1
        assert st["retry_count"] == 1
        assert st["last_error"] is None
    assert observed_mid_retry_error[0] is not None
    assert "ephemeral 502" in observed_mid_retry_error[0]

    # 3. Bursty coalescing: 50 rapid submits while first upload is blocked -> exactly 2 uploads (first + newest)
    burst_started = threading.Event()
    burst_release = threading.Event()
    uploaded: list[str] = []

    def slow_first(local_dir, dst_uri):
        uploaded.append(str(local_dir))
        if len(uploaded) == 1:
            burst_started.set()
            burst_release.wait(timeout=5.0)
        return [dst_uri]

    dirs = [tmp_path / f"b{i}" for i in range(51)]
    for bd in dirs:
        bd.mkdir()

    with BackgroundCheckpointSync("memory://bg-burst", upload_fn=slow_first) as sync_b:
        sync_b.submit(dirs[0])
        assert burst_started.wait(timeout=5.0)
        for bd in dirs[1:]:
            sync_b.submit(bd)
        burst_release.set()
        sync_b.wait_idle()
        assert sync_b.completed_uploads == 2
    assert uploaded == [str(dirs[0]), str(dirs[-1])]

    # 4. Permanent _error latches last_error even if a subsequent coalesced upload succeeds
    latch_started = threading.Event()
    latch_release = threading.Event()
    latch_calls = [0]

    def fail_first_succeed_second(_local, dst):
        latch_calls[0] += 1
        if latch_calls[0] == 1:
            latch_started.set()
            latch_release.wait(timeout=5.0)
            raise RuntimeError("permanent upload failure")
        return [dst]

    sync_latch = BackgroundCheckpointSync(
        "memory://bg-latch-err",
        upload_fn=fail_first_succeed_second,
        max_retries=0,
        retry_backoff_seconds=0.0,
    )
    sync_latch.submit(dirs[0])
    assert latch_started.wait(timeout=5.0)
    sync_latch.submit(dirs[1])
    latch_release.set()
    deadline = time.monotonic() + 5.0
    while (
        sync_latch.status()["completed_uploads"] < 1 or sync_latch.status()["in_flight"]
    ) and time.monotonic() < deadline:
        time.sleep(0.01)
    st_latch = sync_latch.status()
    assert st_latch["failed_uploads"] == 1
    assert st_latch["completed_uploads"] == 1
    assert "RuntimeError: permanent upload failure" in (st_latch["last_error"] or "")
    with pytest.raises(RuntimeError, match="permanent upload failure"):
        sync_latch.close(drain=True)


def test_remote_checkpoint_adversarial_traversal_corruption_and_cli_exits(tmp_path):
    """#431 adversarial: path traversal in LATEST, corrupt safetensors/config/meta, Inf tensors, and CLI exit codes."""
    import subprocess
    import sys
    import numpy as np
    from src.data.r2_sync import (
        fetch_latest_weights,
        inspect_remote_checkpoint,
        verify_remote_checkpoint,
    )
    from src.model.blocks import MambaConfig
    from src.train.checkpoint import save_weights

    cfg = MambaConfig(
        vocab_size=32, d_model=8, n_layers=1, d_state=4, d_conv=4,
        expand=2, head_dim=4, chunk_size=4, seq_len=8, precision="fp32",
    )

    # 1. Path traversal / unsafe slot names in LATEST are strictly rejected
    for bad_slot in ("../outside", "slot-a/../slot-b", "/etc/passwd", "", "slot-a/sub"):
        trav = tmp_path / f"trav_{abs(hash(bad_slot))}"
        trav.mkdir(parents=True, exist_ok=True)
        (trav / "LATEST").write_text(f"{bad_slot}\n")
        with pytest.raises(ValueError, match="Invalid remote LATEST slot"):
            inspect_remote_checkpoint(f"file://{trav}")
        with pytest.raises(ValueError, match="Invalid remote LATEST slot"):
            fetch_latest_weights(f"file://{trav}", tmp_path / "should_not_populate")

    # 2. Corrupted/truncated weights.safetensors raises descriptive ValueError
    corrupt_w = tmp_path / "corrupt_w"
    (corrupt_w / "slot-a").mkdir(parents=True)
    save_weights({"embed.weight": np.ones((32, 8), dtype=np.float32)}, str(corrupt_w / "slot-a" / "weights.safetensors"), config=cfg)
    (corrupt_w / "slot-a" / "weights.safetensors").write_bytes(b"not-a-valid-safetensors-header")
    (corrupt_w / "LATEST").write_text("slot-a\n")
    with pytest.raises(ValueError, match="Corrupted weights.safetensors"):
        verify_remote_checkpoint(f"file://{corrupt_w}")

    # 3. Inf tensor value fails verification with descriptive ValueError
    inf_ckpt = tmp_path / "inf_ckpt"
    (inf_ckpt / "slot-b").mkdir(parents=True)
    inf_arr = np.ones((32, 8), dtype=np.float32)
    inf_arr[1, 2] = -np.inf
    save_weights({"embed.weight": inf_arr}, str(inf_ckpt / "slot-b" / "weights.safetensors"), config=cfg)
    (inf_ckpt / "LATEST").write_text("slot-b\n")
    with pytest.raises(ValueError, match="Non-finite"):
        verify_remote_checkpoint(f"file://{inf_ckpt}")

    # 4. Malformed .config.json (JSON list instead of object) raises ValueError
    bad_cfg = tmp_path / "bad_cfg"
    (bad_cfg / "slot-a").mkdir(parents=True)
    save_weights({"embed.weight": np.ones((32, 8), dtype=np.float32)}, str(bad_cfg / "slot-a" / "weights.safetensors"), config=cfg)
    (bad_cfg / "slot-a" / "weights.safetensors.config.json").write_text("[1, 2, 3]", encoding="utf-8")
    (bad_cfg / "LATEST").write_text("slot-a\n")
    with pytest.raises(ValueError, match="Invalid config sidecar"):
        verify_remote_checkpoint(f"file://{bad_cfg}")

    # 5. Corrupted resume_meta.json, boolean step, or non-finite float step raises ValueError
    bad_meta = tmp_path / "bad_meta"
    (bad_meta / "slot-a").mkdir(parents=True)
    (bad_meta / "LATEST").write_text("slot-a\n")
    for bad_meta_json in ('{"step": true}', '{"step": Infinity}', '{"step": -Infinity}', '{"step": NaN}'):
        (bad_meta / "slot-a" / "resume_meta.json").write_text(bad_meta_json, encoding="utf-8")
        with pytest.raises(ValueError, match="Invalid step value"):
            inspect_remote_checkpoint(f"file://{bad_meta}")
    (bad_meta / "slot-a" / "resume_meta.json").write_text("{corrupt", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupted remote resume_meta.json"):
        inspect_remote_checkpoint(f"file://{bad_meta}")

    # 5b. Reusing local_dir across a checkpoint with config/meta followed by one missing them must not leak stale files
    with_cfg = tmp_path / "with_cfg_reuse"
    (with_cfg / "slot-a").mkdir(parents=True)
    save_weights({"embed.weight": np.ones((32, 8), dtype=np.float32)}, str(with_cfg / "slot-a" / "weights.safetensors"), config=cfg)
    (with_cfg / "slot-a" / "resume_meta.json").write_text('{"step": 5}', encoding="utf-8")
    (with_cfg / "LATEST").write_text("slot-a\n")

    without_cfg = tmp_path / "without_cfg_reuse"
    (without_cfg / "slot-a").mkdir(parents=True)
    save_weights({"embed.weight": np.full((32, 8), 2.0, dtype=np.float32)}, str(without_cfg / "slot-a" / "weights.safetensors"), config=None)
    (without_cfg / "LATEST").write_text("slot-a\n")

    shared_cache = tmp_path / "reused_verify_cache"
    v_ok = verify_remote_checkpoint(f"file://{with_cfg}", local_dir=shared_cache, require_config=True)
    assert v_ok["step"] == 5
    assert (shared_cache / "slot-a" / "weights.safetensors.config.json").is_file()
    assert (shared_cache / "slot-a" / "resume_meta.json").is_file()

    with pytest.raises(FileNotFoundError, match="Missing config sidecar"):
        verify_remote_checkpoint(f"file://{without_cfg}", local_dir=shared_cache, require_config=True)
    assert not (shared_cache / "slot-a" / "weights.safetensors.config.json").exists()
    assert not (shared_cache / "slot-a" / "resume_meta.json").exists()

    # 6. CLI subprocess exit codes: 0 on valid checkpoint, non-zero on corrupt/missing
    valid_ckpt = tmp_path / "valid_cli_ckpt"
    (valid_ckpt / "slot-a").mkdir(parents=True)
    save_weights({"embed.weight": np.ones((32, 8), dtype=np.float32)}, str(valid_ckpt / "slot-a" / "weights.safetensors"), config=cfg)
    (valid_ckpt / "LATEST").write_text("slot-a\n")

    ok_verify = subprocess.run(
        [sys.executable, "-m", "src.data.r2_sync", "verify-ckpt", f"file://{valid_ckpt}", "--json"],
        capture_output=True, text=True, check=False,
    )
    assert ok_verify.returncode == 0, ok_verify.stderr

    ok_fetch = subprocess.run(
        [sys.executable, "-m", "src.data.r2_sync", "fetch-weights", f"file://{valid_ckpt}", str(tmp_path / "cli_out")],
        capture_output=True, text=True, check=False,
    )
    assert ok_fetch.returncode == 0, ok_fetch.stderr

    bad_verify = subprocess.run(
        [sys.executable, "-m", "src.data.r2_sync", "verify-ckpt", f"file://{corrupt_w}"],
        capture_output=True, text=True, check=False,
    )
    assert bad_verify.returncode != 0

    bad_fetch = subprocess.run(
        [sys.executable, "-m", "src.data.r2_sync", "fetch-weights", f"file://{tmp_path / 'missing_ckpt'}", str(tmp_path / "cli_bad")],
        capture_output=True, text=True, check=False,
    )
    assert bad_fetch.returncode != 0


def test_sync_checkpoint_to_r2_atomic_order_and_retries(tmp_path, monkeypatch):
    """sync_checkpoint_to_r2 uploads payload before LATEST, retries transient errors, and validates args."""
    import src.data.r2_sync as r2_sync

    ckpt_dir = tmp_path / "ckpt"
    (ckpt_dir / "slot-a").mkdir(parents=True)
    (ckpt_dir / "slot-a" / "weights.safetensors").write_bytes(b"weights")
    (ckpt_dir / "LATEST").write_text("slot-a\n")

    dst_uri = f"file://{tmp_path / 'remote_ckpt'}"
    written = r2_sync.sync_checkpoint_to_r2(ckpt_dir, dst_uri, max_retries=1, retry_backoff_seconds=0.0)
    assert written[-1].endswith("/LATEST")
    assert (tmp_path / "remote_ckpt" / "LATEST").read_text() == "slot-a\n"
    assert (tmp_path / "remote_ckpt" / "slot-a" / "weights.safetensors").read_bytes() == b"weights"

    # Retry transient failure then succeed
    real_upload = r2_sync.upload_dir
    calls = {"n": 0}
    sleeps: list[float] = []

    def _flaky_upload(local, dst):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("transient R2 503")
        return real_upload(local, dst)

    monkeypatch.setattr(r2_sync, "upload_dir", _flaky_upload)
    written_retry = r2_sync.sync_checkpoint_to_r2(
        ckpt_dir,
        f"file://{tmp_path / 'remote_ckpt_retry'}",
        max_retries=2,
        retry_backoff_seconds=0.25,
        sleep_fn=sleeps.append,
    )
    assert calls["n"] == 2
    assert sleeps == [0.25]
    assert written_retry[-1].endswith("/LATEST")

    # Exhausted retries propagate the error
    def _always_fail(local, dst):
        raise RuntimeError("persistent R2 outage")

    monkeypatch.setattr(r2_sync, "upload_dir", _always_fail)
    with pytest.raises(RuntimeError, match="persistent R2 outage"):
        r2_sync.sync_checkpoint_to_r2(ckpt_dir, dst_uri, max_retries=1, retry_backoff_seconds=0.0)

    # Input validation
    with pytest.raises(ValueError, match="dst_uri"):
        r2_sync.sync_checkpoint_to_r2(ckpt_dir, "   ")
    with pytest.raises(NotADirectoryError):
        r2_sync.sync_checkpoint_to_r2(tmp_path / "missing_dir", dst_uri)


def test_upload_dir_active_slot_only_skips_inactive_slot(tmp_path):
    """#609: active_slot_only=True uploads only the active slot + pointers, skipping inactive slot and .tmp-*."""
    src = tmp_path / "ckpt_active"
    (src / "slot-a").mkdir(parents=True)
    (src / "slot-b").mkdir(parents=True)
    (src / "LATEST").write_text("slot-b\n", encoding="utf-8")
    (src / "COMMIT").write_text("step=50\n", encoding="utf-8")
    (src / "slot-a" / "stale.safetensors").write_bytes(b"stale")
    (src / "slot-b" / "weights.safetensors").write_bytes(b"fresh")
    (src / "slot-b" / ".tmp-partial").write_bytes(b"ignore")

    written = upload_dir(src, "memory://ckpt-active-slot-only", active_slot_only=True)
    rels = [p.split("ckpt-active-slot-only/", 1)[1] for p in written]
    assert rels == ["slot-b/weights.safetensors", "COMMIT", "LATEST"]


def test_gorgon_io_auto_detection_kill_switch_and_non_s3_fallback(tmp_path, monkeypatch):
    """#609: s3:// uses gorgon_io unless GORGON_DISABLE_RUST_IO=1; non-s3:// always uses fsspec."""
    import sys
    import types
    import src.data.r2_sync as r2_sync

    src = tmp_path / "ckpt"
    (src / "slot-a").mkdir(parents=True)
    (src / "slot-a" / "weights.safetensors").write_bytes(b"weights")
    (src / "LATEST").write_text("slot-a\n", encoding="utf-8")

    rust_calls: list[tuple[str, tuple, dict]] = []

    def fake_rust_upload(local_dir, dst_uri, *, active_slot_only=False):
        rust_calls.append(("upload_dir", (local_dir, dst_uri), {"active_slot_only": active_slot_only}))
        return ["gorgon/ckpt/slot-a/weights.safetensors", "gorgon/ckpt/LATEST"]

    def fake_rust_download(src_uri, local_dir):
        rust_calls.append(("download_dir", (src_uri, local_dir), {}))
        out_file = tmp_path / "dl_rust" / "LATEST"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text("slot-a\n", encoding="utf-8")
        return [str(out_file)]

    fake_mod = types.SimpleNamespace(
        upload_dir=fake_rust_upload,
        download_dir=fake_rust_download,
    )
    monkeypatch.setitem(sys.modules, "gorgon_io", fake_mod)
    monkeypatch.delenv("GORGON_DISABLE_RUST_IO", raising=False)

    # 1. s3:// dispatches to gorgon_io when enabled
    written = r2_sync.upload_dir(src, "s3://gorgon/ckpt", active_slot_only=True)
    assert written == ["gorgon/ckpt/slot-a/weights.safetensors", "gorgon/ckpt/LATEST"]
    assert rust_calls[-1] == ("upload_dir", (str(src), "s3://gorgon/ckpt"), {"active_slot_only": True})

    got = r2_sync.download_dir("s3://gorgon/ckpt", tmp_path / "dl_rust")
    assert len(got) == 1
    assert rust_calls[-1][0] == "download_dir"

    # 2. memory:// and local paths NEVER call gorgon_io
    n_before = len(rust_calls)
    r2_sync.upload_dir(src, "memory://non-s3-bypass")
    r2_sync.download_dir("memory://non-s3-bypass", tmp_path / "dl_mem")
    assert len(rust_calls) == n_before

    # 3. GORGON_DISABLE_RUST_IO=1 forces fsspec even for s3://
    monkeypatch.setenv("GORGON_DISABLE_RUST_IO", "1")
    fs, root = r2_sync._fs_for("memory://s3-kill-switch-target")
    monkeypatch.setattr(r2_sync, "_fs_for", lambda uri: (fs, root))
    written_py = r2_sync.upload_dir(src, "s3://gorgon/ckpt")
    assert len(rust_calls) == n_before
    assert written_py[-1].endswith("/LATEST")
    got_py = r2_sync.download_dir("s3://gorgon/ckpt", tmp_path / "dl_py")
    assert len(rust_calls) == n_before
    assert len(got_py) == 2


def test_gorgon_io_s3_fault_injection_propagates_before_latest(tmp_path, monkeypatch):
    """#609 + #440: Payload failure in gorgon_io aborts upload_dir and prevents LATEST publication."""
    import sys
    import types
    import src.data.r2_sync as r2_sync

    src = tmp_path / "ckpt_fault"
    (src / "slot-a").mkdir(parents=True)
    (src / "slot-a" / "weights.safetensors").write_bytes(b"weights")
    (src / "LATEST").write_text("slot-a\n", encoding="utf-8")

    published: list[str] = []

    def failing_rust_upload(local_dir, dst_uri, *, active_slot_only=False):
        raise OSError("injected multipart payload failure")

    monkeypatch.setitem(
        sys.modules,
        "gorgon_io",
        types.SimpleNamespace(upload_dir=failing_rust_upload),
    )
    monkeypatch.delenv("GORGON_DISABLE_RUST_IO", raising=False)

    with pytest.raises(OSError, match="injected multipart payload failure"):
        r2_sync.upload_dir(src, "s3://gorgon/ckpt-fault")
    assert not published


def test_background_sync_defaults_to_active_slot_only_and_parallel_payload(tmp_path):
    """BackgroundCheckpointSync defaults to active_slot_only=True and parallel upload_dir keeps LATEST last."""
    from src.data.r2_sync import BackgroundCheckpointSync, upload_dir

    src = tmp_path / "ckpt_slots"
    (src / "slot-a").mkdir(parents=True)
    (src / "slot-b").mkdir(parents=True)
    (src / "slot-a" / "weights.safetensors").write_bytes(b"active-weights")
    (src / "slot-b" / "weights.safetensors").write_bytes(b"stale-weights")
    (src / "__0_0.distcp").write_bytes(b"shard-0")
    (src / "__1_0.distcp").write_bytes(b"shard-1")
    (src / "dcp_meta.json").write_text('{"step": 100}\n', encoding="utf-8")
    (src / "LATEST").write_text("slot-a\n", encoding="utf-8")

    # 1. Parallel fsspec upload_dir with active_slot_only=True skips slot-b and writes pointers last
    written = upload_dir(src, "memory://parallel-active-slot", active_slot_only=True, max_workers=4)
    rels = [w.split("parallel-active-slot/", 1)[1] for w in written]
    assert "slot-a/weights.safetensors" in rels
    assert "slot-b/weights.safetensors" not in rels
    assert "__0_0.distcp" in rels and "__1_0.distcp" in rels
    assert rels[-2:] == ["dcp_meta.json", "LATEST"]

    # 2. BackgroundCheckpointSync defaults to active_slot_only=True when upload_fn is not overridden
    dst = tmp_path / "bg_dst"
    with BackgroundCheckpointSync(str(dst)) as sync:
        sync.submit(src)
        sync.wait_idle()
    assert (dst / "slot-a" / "weights.safetensors").is_file()
    assert not (dst / "slot-b" / "weights.safetensors").exists()
    assert (dst / "LATEST").read_text(encoding="utf-8").strip() == "slot-a"


def _make_dcp_commit_dir(root, *, step: int, payload: bytes = b"distcp-bytes", include_weights: bool = False):
    import json

    root.mkdir(parents=True, exist_ok=True)
    (root / ".metadata").write_bytes(b"dcp-metadata-" + str(step).encode())
    (root / "__0_0.distcp").write_bytes(payload + str(step).encode())
    (root / "dcp_meta.json").write_text(
        json.dumps({"step": step, "world_size": 8, "ep_size": 1}),
        encoding="utf-8",
    )
    if include_weights:
        (root / "weights.safetensors").write_bytes(b"portable-weights-" + str(step).encode())
    return root


def _sample_cursor(step: int) -> dict:
    return {
        "epoch": 0,
        "shard_idx": 1,
        "sample_offset": step * 4,
        "rng_state": {"bit_generator": "PCG64", "state": {"state": step}},
        "global_step": step,
        "tokens_seen": step * 524_288,
    }


def test_immutable_commit_publish_manifest_and_verify(tmp_path):
    """Immutable commit publishes SHA-256 manifest, metadata, and COMMIT_LATEST strictly last (#621)."""
    from src.data.r2_sync import (
        COMMIT_LATEST_FILENAME,
        COMMIT_MANIFEST_FILENAME,
        format_commit_id,
        parse_commit_id,
        publish_immutable_commit,
        sha256_file,
        verify_local_commit,
    )

    assert format_commit_id(1200, 3) == "commit-00001200-3"
    assert parse_commit_id("commit-00001200-3") == (1200, 3)
    assert parse_commit_id("dcp-slot-a") is None

    local_dir = _make_dcp_commit_dir(tmp_path / "local_1200", step=1200, include_weights=True)
    remote_root = tmp_path / "remote_r2"

    res = publish_immutable_commit(
        local_dir,
        str(remote_root),
        step=1200,
        fencing_token=3,
        tokens_seen=1200 * 524_288,
        global_tokens_per_step=524_288,
        data_cursor=_sample_cursor(1200),
    )

    assert res["commit_id"] == "commit-00001200-3"
    assert (remote_root / COMMIT_LATEST_FILENAME).read_text(encoding="utf-8").strip() == "commit-00001200-3"
    remote_commit = remote_root / "commit-00001200-3"
    assert (remote_commit / COMMIT_MANIFEST_FILENAME).is_file()
    verified = verify_local_commit(remote_commit, expected_commit_id="commit-00001200-3")
    assert verified["global_step"] == 1200
    assert verified["fencing_token"] == 3
    assert verified["tokens_seen"] == 1200 * 524_288
    assert verified["global_tokens_per_step"] == 524_288
    assert verified["data_cursor"]["sample_offset"] == 4800

    by_path = {entry["path"]: entry for entry in verified["files"]}
    for req in (".metadata", "__0_0.distcp", "dcp_meta.json", "data_cursor.json", "weights.safetensors"):
        assert req in by_path
        assert by_path[req]["sha256"] == sha256_file(remote_commit / req)
        assert by_path[req]["size_bytes"] == (remote_commit / req).stat().st_size


def test_immutable_commit_missing_or_truncated_remote_object_blocks_latest_flip(tmp_path):
    """Missing or truncated remote object fails verification and leaves COMMIT_LATEST untouched (#621)."""
    from src.data.r2_sync import (
        COMMIT_LATEST_FILENAME,
        publish_immutable_commit,
        upload_dir,
    )

    remote_root = tmp_path / "remote_r2"
    c1 = _make_dcp_commit_dir(tmp_path / "c100", step=100)
    publish_immutable_commit(
        c1,
        str(remote_root),
        step=100,
        fencing_token=1,
        tokens_seen=100 * 1024,
        global_tokens_per_step=1024,
        data_cursor=_sample_cursor(100),
    )
    assert (remote_root / COMMIT_LATEST_FILENAME).read_text(encoding="utf-8").strip() == "commit-00000100-1"

    # Case 1: missing object mid-upload
    c2 = _make_dcp_commit_dir(tmp_path / "c200", step=200)

    def _drop_distcp_upload(local_dir, dst_uri):
        written = upload_dir(local_dir, dst_uri)
        (remote_root / "commit-00000200-1" / "__0_0.distcp").unlink()
        return written

    with pytest.raises(FileNotFoundError, match="__0_0.distcp"):
        publish_immutable_commit(
            c2,
            str(remote_root),
            step=200,
            fencing_token=1,
            tokens_seen=200 * 1024,
            global_tokens_per_step=1024,
            data_cursor=_sample_cursor(200),
            upload_payload_fn=_drop_distcp_upload,
        )
    assert (remote_root / COMMIT_LATEST_FILENAME).read_text(encoding="utf-8").strip() == "commit-00000100-1"

    # Case 2: truncated object
    c3 = _make_dcp_commit_dir(tmp_path / "c300", step=300)

    def _truncate_distcp_upload(local_dir, dst_uri):
        written = upload_dir(local_dir, dst_uri)
        (remote_root / "commit-00000300-1" / "__0_0.distcp").write_bytes(b"short")
        return written

    with pytest.raises(ValueError, match="size mismatch"):
        publish_immutable_commit(
            c3,
            str(remote_root),
            step=300,
            fencing_token=1,
            tokens_seen=300 * 1024,
            global_tokens_per_step=1024,
            data_cursor=_sample_cursor(300),
            upload_payload_fn=_truncate_distcp_upload,
        )
    assert (remote_root / COMMIT_LATEST_FILENAME).read_text(encoding="utf-8").strip() == "commit-00000100-1"


def test_immutable_commit_stale_fencing_token_rejects_commit_latest_flip(tmp_path):
    """Partitioned zombie host with stale fencing_token cannot clobber COMMIT_LATEST (#621)."""
    from src.data.r2_sync import COMMIT_LATEST_FILENAME, publish_immutable_commit
    from src.ops.fleet import FencingTokenError, R2FencingLease

    now = [1000.0]
    remote_root = tmp_path / "remote_r2"
    lease_mgr = R2FencingLease(str(remote_root), clock=lambda: now[0])

    lease_a = lease_mgr.acquire("owner-a", "host-a", ttl_seconds=60.0)
    assert lease_a.fencing_token == 1

    # Host A partitions until expiry; Host B takes over with token=2 and commits step 200.
    now[0] += 120.0
    lease_b = lease_mgr.acquire("owner-b", "host-b", ttl_seconds=300.0)
    assert lease_b.fencing_token == 2

    c_b = _make_dcp_commit_dir(tmp_path / "host_b_200", step=200)
    publish_immutable_commit(
        c_b,
        str(remote_root),
        step=200,
        fencing_token=lease_b.fencing_token,
        tokens_seen=200 * 1024,
        global_tokens_per_step=1024,
        data_cursor=_sample_cursor(200),
        verify_fencing_fn=lambda: lease_mgr.verify(lease_b.owner_id, lease_b.fencing_token),
    )
    assert (remote_root / COMMIT_LATEST_FILENAME).read_text(encoding="utf-8").strip() == "commit-00000200-2"

    # Zombie Host A attempts to publish step 150 with stale fencing_token=1.
    c_a = _make_dcp_commit_dir(tmp_path / "host_a_150", step=150)
    with pytest.raises(FencingTokenError):
        publish_immutable_commit(
            c_a,
            str(remote_root),
            step=150,
            fencing_token=lease_a.fencing_token,
            tokens_seen=150 * 1024,
            global_tokens_per_step=1024,
            data_cursor=_sample_cursor(150),
            verify_fencing_fn=lambda: lease_mgr.verify(lease_a.owner_id, lease_a.fencing_token),
        )

    # COMMIT_LATEST still points to Host B's newer commit.
    assert (remote_root / COMMIT_LATEST_FILENAME).read_text(encoding="utf-8").strip() == "commit-00000200-2"


def test_immutable_commit_retention_and_milestone_tag_pinning(tmp_path):
    """Retention keeps last N=2 verified commits plus named milestone tags (0.1.0-stable-27B) (#621)."""
    from src.data.r2_sync import (
        list_milestone_tags,
        list_remote_commits,
        publish_immutable_commit,
    )

    # Without milestone tags: retain=2 prunes step 100 after steps 200 and 300.
    remote_untagged = tmp_path / "remote_untagged"
    for step in (100, 200, 300):
        cdir = _make_dcp_commit_dir(tmp_path / f"u_{step}", step=step)
        publish_immutable_commit(
            cdir,
            str(remote_untagged),
            step=step,
            fencing_token=1,
            tokens_seen=step * 1024,
            global_tokens_per_step=1024,
            data_cursor=_sample_cursor(step),
            retain_commits=2,
        )
    assert list_remote_commits(str(remote_untagged)) == ["commit-00000300-1", "commit-00000200-1"]

    # With milestone tag on step 100: all three remain preserved.
    remote_tagged = tmp_path / "remote_tagged"
    for step, tag in ((100, "0.1.0-stable-27B"), (200, None), (300, None)):
        cdir = _make_dcp_commit_dir(tmp_path / f"t_{step}", step=step)
        publish_immutable_commit(
            cdir,
            str(remote_tagged),
            step=step,
            fencing_token=1,
            tokens_seen=step * 1024,
            global_tokens_per_step=1024,
            data_cursor=_sample_cursor(step),
            retain_commits=2,
            milestone_tag=tag,
        )
    assert list_milestone_tags(str(remote_tagged)) == {"0.1.0-stable-27B": "commit-00000100-1"}
    assert list_remote_commits(str(remote_tagged)) == [
        "commit-00000300-1",
        "commit-00000200-1",
        "commit-00000100-1",
    ]


def test_restore_verified_commit_self_heals_local_and_falls_back_to_prior_remote(tmp_path):
    """Startup restore wipes corrupted local state and falls back to prior verified R2 commit (#621)."""
    from src.data.r2_sync import (
        COMMIT_LATEST_FILENAME,
        publish_immutable_commit,
        restore_verified_commit,
    )

    remote_root = tmp_path / "remote_r2"
    local_resume = tmp_path / "local_resume"

    # Empty remote -> returns None (legacy fallback).
    assert restore_verified_commit(str(remote_root), local_resume) is None

    # Publish step 100 and step 200.
    for step in (100, 200):
        cdir = _make_dcp_commit_dir(tmp_path / f"src_{step}", step=step)
        publish_immutable_commit(
            cdir,
            str(remote_root),
            step=step,
            fencing_token=1,
            tokens_seen=step * 1024,
            global_tokens_per_step=1024,
            data_cursor=_sample_cursor(step),
            retain_commits=2,
        )

    # Fresh empty local disk -> pulls commit-00000200-1.
    restored = restore_verified_commit(str(remote_root), local_resume)
    assert restored is not None
    assert restored["commit_id"] == "commit-00000200-1"
    assert restored["from_cache"] is False
    assert restored["fallback"] is False
    assert (local_resume / COMMIT_LATEST_FILENAME).read_text(encoding="utf-8").strip() == "commit-00000200-1"

    # Second restore with intact local state -> trusts local cache (from_cache=True).
    cached = restore_verified_commit(str(remote_root), local_resume)
    assert cached is not None
    assert cached["from_cache"] is True
    assert cached["commit_id"] == "commit-00000200-1"

    # Corrupt a local .distcp file -> wipes local dir and heals from R2.
    (local_resume / "commit-00000200-1" / "__0_0.distcp").write_bytes(b"corrupted-local")
    (local_resume / "stray-garbage.bin").write_bytes(b"stale")
    healed = restore_verified_commit(str(remote_root), local_resume)
    assert healed is not None
    assert healed["from_cache"] is False
    assert healed["fallback"] is False
    assert healed["commit_id"] == "commit-00000200-1"
    assert not (local_resume / "stray-garbage.bin").exists()

    # Now corrupt BOTH local and newest remote commit (commit-00000200-1) -> falls back to commit-00000100-1.
    (local_resume / "commit-00000200-1" / "__0_0.distcp").write_bytes(b"bad-local")
    (remote_root / "commit-00000200-1" / "__0_0.distcp").write_bytes(b"corrupted-remote-200")
    fallback = restore_verified_commit(str(remote_root), local_resume)
    assert fallback is not None
    assert fallback["commit_id"] == "commit-00000100-1"
    assert fallback["fallback"] is True
    assert fallback["manifest"]["global_step"] == 100
    assert (local_resume / COMMIT_LATEST_FILENAME).read_text(encoding="utf-8").strip() == "commit-00000100-1"


def test_background_sync_submit_commit_and_fail_fast_on_fencing_error(tmp_path):
    """BackgroundCheckpointSync.submit_commit executes callbacks and never retries FencingTokenError/LeaseConflictError (#621)."""
    from src.data.r2_sync import BackgroundCheckpointSync
    from src.ops.fleet import FencingTokenError, LeaseConflictError

    calls = []
    with BackgroundCheckpointSync(str(tmp_path / "dst"), max_retries=3, retry_backoff_seconds=0.0) as sync:
        sync.submit_commit(lambda: calls.append("ok"))
        sync.wait_idle()
        assert calls == ["ok"]
        assert sync.status()["completed_uploads"] == 1

    for exc_cls, msg in ((FencingTokenError, "stale token"), (LeaseConflictError, "active lease")):
        attempts = [0]

        def _fail(cls=exc_cls, m=msg):
            attempts[0] += 1
            raise cls(m)

        sync2 = BackgroundCheckpointSync(
            str(tmp_path / f"dst_{exc_cls.__name__}"), max_retries=3, retry_backoff_seconds=0.0
        )
        sync2.submit_commit(_fail)
        with pytest.raises(exc_cls, match=msg):
            sync2.wait_idle()
        sync2.close(drain=False, raise_on_error=False)
        assert attempts[0] == 1  # failed fast with zero retries


def test_verify_local_commit_rejects_partial_manifest_and_missing_metadata(tmp_path):
    """verify_local_commit rejects manifests missing required files or resume metadata (#621)."""
    import json
    from src.data.r2_sync import (
        COMMIT_MANIFEST_FILENAME,
        publish_immutable_commit,
        verify_local_commit,
    )

    remote_root = tmp_path / "remote"
    cdir = _make_dcp_commit_dir(tmp_path / "src_100", step=100)
    publish_immutable_commit(
        cdir,
        str(remote_root),
        step=100,
        fencing_token=1,
        tokens_seen=102_400,
        global_tokens_per_step=1024,
        data_cursor=_sample_cursor(100),
    )
    commit_dir = remote_root / "commit-00000100-1"
    mf_path = commit_dir / COMMIT_MANIFEST_FILENAME
    orig_mf = json.loads(mf_path.read_text(encoding="utf-8"))

    # Missing *.distcp from manifest["files"]
    no_distcp = dict(orig_mf)
    no_distcp["files"] = [e for e in orig_mf["files"] if not e["path"].endswith(".distcp")]
    mf_path.write_text(json.dumps(no_distcp), encoding="utf-8")
    with pytest.raises(ValueError, match=r"\*\.distcp"):
        verify_local_commit(commit_dir, expected_commit_id="commit-00000100-1")

    # Missing required metadata (global_tokens_per_step)
    no_gtps = dict(orig_mf)
    no_gtps.pop("global_tokens_per_step")
    mf_path.write_text(json.dumps(no_gtps), encoding="utf-8")
    with pytest.raises(ValueError, match="global_tokens_per_step"):
        verify_local_commit(commit_dir, expected_commit_id="commit-00000100-1")


def test_prune_and_restore_ignore_uncommitted_zombie_and_truncated_commits(tmp_path):
    """Uncommitted zombie/truncated commits never displace valid retained commits or get resurrected (#621)."""
    from src.data.r2_sync import (
        COMMIT_LATEST_FILENAME,
        list_remote_commits,
        prune_old_commits,
        publish_immutable_commit,
        restore_verified_commit,
    )
    from src.ops.fleet import FencingTokenError

    remote_root = tmp_path / "remote_r2"
    # Publish verified commits at step 100 and step 200 (token=2).
    for step in (100, 200):
        cdir = _make_dcp_commit_dir(tmp_path / f"v_{step}", step=step)
        publish_immutable_commit(
            cdir,
            str(remote_root),
            step=step,
            fencing_token=2,
            tokens_seen=step * 1024,
            global_tokens_per_step=1024,
            data_cursor=_sample_cursor(step),
            retain_commits=2,
        )
    assert (remote_root / COMMIT_LATEST_FILENAME).read_text(encoding="utf-8").strip() == "commit-00000200-2"

    # Zombie host with stale token=1 uploads a full commit at step 300, then fails fencing before flipping COMMIT_LATEST.
    z_dir = _make_dcp_commit_dir(tmp_path / "zombie_300", step=300)
    with pytest.raises(FencingTokenError, match="stale"):
        publish_immutable_commit(
            z_dir,
            str(remote_root),
            step=300,
            fencing_token=1,
            tokens_seen=300 * 1024,
            global_tokens_per_step=1024,
            data_cursor=_sample_cursor(300),
            verify_fencing_fn=lambda: (_ for _ in ()).throw(FencingTokenError("stale zombie token")),
        )
    assert (remote_root / COMMIT_LATEST_FILENAME).read_text(encoding="utf-8").strip() == "commit-00000200-2"
    assert (remote_root / "commit-00000300-1").is_dir()

    # Corrupt step 200 in R2 -> restore_verified_commit MUST fall back to step 100 (NOT zombie step 300!).
    (remote_root / "commit-00000200-2" / "__0_0.distcp").write_bytes(b"corrupted")
    restored = restore_verified_commit(str(remote_root), tmp_path / "local_restore")
    assert restored is not None
    assert restored["commit_id"] == "commit-00000100-2"
    assert restored["fallback"] is True

    # Repair step 200 and run prune_old_commits(retain=2): zombie step 300 is pruned, steps 100 and 200 survive.
    cdir200 = _make_dcp_commit_dir(tmp_path / "v_200_fix", step=200)
    publish_immutable_commit(
        cdir200,
        str(remote_root),
        step=200,
        fencing_token=2,
        tokens_seen=200 * 1024,
        global_tokens_per_step=1024,
        data_cursor=_sample_cursor(200),
        retain_commits=2,
    )
    assert list_remote_commits(str(remote_root)) == ["commit-00000200-2", "commit-00000100-2"]
    assert prune_old_commits(str(remote_root), retain=2) == []


def test_prune_old_commits_preserves_newer_fencing_token_and_rechecks_fencing(tmp_path):
    """prune_old_commits never deletes higher-fencing-token in-flight uploads; publish re-checks fencing before prune (#621)."""
    from src.data.r2_sync import (
        COMMIT_LATEST_FILENAME,
        list_remote_commits,
        prune_old_commits,
        publish_immutable_commit,
    )
    from src.ops.fleet import FencingTokenError

    remote_root = tmp_path / "remote_r2"
    c100 = _make_dcp_commit_dir(tmp_path / "c100", step=100)
    publish_immutable_commit(
        c100,
        str(remote_root),
        step=100,
        fencing_token=1,
        tokens_seen=100 * 1024,
        global_tokens_per_step=1024,
        data_cursor=_sample_cursor(100),
        retain_commits=1,
    )
    assert (remote_root / COMMIT_LATEST_FILENAME).read_text(encoding="utf-8").strip() == "commit-00000100-1"

    # Simulate a newer writer (fencing_token=2) uploading an in-flight commit before flipping COMMIT_LATEST.
    inflight_dir = remote_root / "commit-00000200-2"
    inflight_dir.mkdir(parents=True)
    (inflight_dir / "__0_0.distcp").write_bytes(b"in-flight-shard")

    # Even with retain=1, prune_old_commits MUST NOT delete commit-00000200-2 (token 2 > latest token 1).
    pruned = prune_old_commits(str(remote_root), retain=1)
    assert "commit-00000200-2" not in pruned
    assert inflight_dir.is_dir()

    # publish_immutable_commit must re-check verify_fencing_fn before pruning.
    c50 = _make_dcp_commit_dir(tmp_path / "c50", step=50)
    publish_immutable_commit(
        c50,
        str(remote_root),
        step=50,
        fencing_token=1,
        tokens_seen=50 * 1024,
        global_tokens_per_step=1024,
        data_cursor=_sample_cursor(50),
        retain_commits=None,
    )
    c150 = _make_dcp_commit_dir(tmp_path / "c150", step=150)
    verify_calls = [0]

    def _fail_on_second_verify():
        verify_calls[0] += 1
        if verify_calls[0] >= 2:
            raise FencingTokenError("lease lost before prune")

    with pytest.raises(FencingTokenError, match="lease lost before prune"):
        publish_immutable_commit(
            c150,
            str(remote_root),
            step=150,
            fencing_token=1,
            tokens_seen=150 * 1024,
            global_tokens_per_step=1024,
            data_cursor=_sample_cursor(150),
            verify_fencing_fn=_fail_on_second_verify,
            retain_commits=1,
        )
    assert verify_calls[0] == 2
    # Older commits were NOT pruned because the second fencing check aborted before prune_old_commits.
    assert "commit-00000050-1" in list_remote_commits(str(remote_root))


def test_remote_inspection_invalidates_fsspec_cache(tmp_path, monkeypatch):
    """Remote inspection/verification helpers invalidate fsspec cache before exists/size/ls (#621)."""
    import src.data.r2_sync as r2_sync

    remote_root = tmp_path / "remote_cache"
    c100 = _make_dcp_commit_dir(tmp_path / "c100", step=100)
    res = r2_sync.publish_immutable_commit(
        c100,
        str(remote_root),
        step=100,
        fencing_token=1,
        tokens_seen=100 * 1024,
        global_tokens_per_step=1024,
        data_cursor=_sample_cursor(100),
        milestone_tag="v0.1.0",
    )

    real_fs_for = r2_sync._fs_for
    invalidated: list[tuple[str, object]] = []

    class _TrackingFS:
        def __init__(self, inner):
            self._inner = inner

        def invalidate_cache(self, path=None):
            invalidated.append(("invalidate_cache", path))
            if hasattr(self._inner, "invalidate_cache"):
                self._inner.invalidate_cache(path)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    monkeypatch.setattr(
        r2_sync,
        "_fs_for",
        lambda uri: (_TrackingFS(real_fs_for(uri)[0]), real_fs_for(uri)[1]),
    )

    invalidated.clear()
    r2_sync.verify_remote_commit_objects(res["commit_uri"], res["manifest"])
    assert len(invalidated) >= 1

    invalidated.clear()
    assert r2_sync.list_remote_commits(str(remote_root)) == ["commit-00000100-1"]
    assert len(invalidated) >= 1

    invalidated.clear()
    assert r2_sync.list_milestone_tags(str(remote_root)) == {"v0.1.0": "commit-00000100-1"}
    assert len(invalidated) >= 1

    invalidated.clear()
    assert r2_sync._read_text_if_exists(f"{remote_root}/COMMIT_LATEST").strip() == "commit-00000100-1"
    assert len(invalidated) >= 1

    invalidated.clear()
    assert r2_sync.read_json_if_exists(f"{remote_root}/commit-00000100-1/commit_manifest.json")["global_step"] == 100
    assert len(invalidated) >= 1


def test_prune_local_commits_retains_newest_and_commit_latest(tmp_path):
    """prune_local_commits prunes old NVMe commit-* dirs beyond retain while preserving COMMIT_LATEST (#621)."""
    from src.data.r2_sync import COMMIT_LATEST_FILENAME, prune_local_commits

    resume_root = tmp_path / "resume"
    for cid in (
        "commit-00000100-1",
        "commit-00000200-1",
        "commit-00000300-1",
        "commit-00000400-1",
    ):
        (resume_root / cid).mkdir(parents=True)
        (resume_root / cid / "dcp_meta.json").write_text("{}", encoding="utf-8")
    # Non-commit directory must be untouched.
    (resume_root / "metrics_snapshot").mkdir(parents=True)
    # Point COMMIT_LATEST to commit-00000100-1 (older than newest 2) to verify it is always preserved.
    (resume_root / COMMIT_LATEST_FILENAME).write_text("commit-00000100-1\n", encoding="utf-8")

    pruned = prune_local_commits(resume_root, retain=2, keep_commit_id="commit-00000400-1")
    assert pruned == ["commit-00000200-1"]
    assert (resume_root / "commit-00000400-1").is_dir()
    assert (resume_root / "commit-00000300-1").is_dir()
    assert (resume_root / "commit-00000100-1").is_dir()
    assert not (resume_root / "commit-00000200-1").exists()
    assert (resume_root / "metrics_snapshot").is_dir()


def test_upload_file_multipart_boto3_uses_16_way_transfer_config(tmp_path, monkeypatch):
    """#629: Large s3:// uploads use 16-way multipart boto3 TransferConfig."""
    import sys
    import types
    import src.data.r2_sync as r2_sync

    payload = tmp_path / "weights.safetensors"
    payload.write_bytes(b"weights-payload")

    seen_calls: list[tuple[str, str, str, object]] = []

    class _FakeTransferConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class _FakeS3Client:
        def upload_file(self, filename, bucket, key, Config=None):
            seen_calls.append((filename, bucket, key, Config))

    fake_transfer_mod = types.SimpleNamespace(TransferConfig=_FakeTransferConfig)
    fake_s3_mod = types.SimpleNamespace(transfer=fake_transfer_mod)
    fake_boto3 = types.SimpleNamespace(s3=fake_s3_mod, client=lambda *a, **kw: _FakeS3Client())
    monkeypatch.setitem(sys.modules, "boto3", fake_boto3)
    monkeypatch.setitem(sys.modules, "boto3.s3", fake_s3_mod)
    monkeypatch.setitem(sys.modules, "boto3.s3.transfer", fake_transfer_mod)

    remote = r2_sync.upload_file_multipart_boto3(payload, "s3://gorgon-bucket/ckpt/weights.safetensors")
    assert remote == "gorgon-bucket/ckpt/weights.safetensors"
    assert len(seen_calls) == 1
    fname, bucket, key, cfg = seen_calls[0]
    assert fname == str(payload)
    assert bucket == "gorgon-bucket"
    assert key == "ckpt/weights.safetensors"
    assert cfg.kwargs["max_concurrency"] == 16
    assert cfg.kwargs["use_threads"] is True












"""Tests for JsonlLogger, TrackioLogger SQLite/Parquet snapshotting, and SkyPilot recipe (#534)."""

from __future__ import annotations

import builtins
import json
import sqlite3
import sys
import types
from pathlib import Path
from unittest import mock

import pytest

from src.train.logging import (
    CompositeLogger,
    JsonlLogger,
    TrackioLogger,
    create_logger,
    restore_trackio_db_from_snapshot,
)


def test_jsonl_logger_write_append_and_echo(tmp_path: Path, capsys) -> None:
    log_path = tmp_path / "metrics.jsonl"
    with JsonlLogger(log_path, echo=True, append=False) as log:
        log({"step": 1, "loss": 2.5, "lr": 1e-3, "moe_kill_triggered": False})
    captured = capsys.readouterr().out
    assert "step=1" in captured
    assert "loss=2.5" in captured
    assert "moe_kill_triggered=False" in captured

    # Append mode preserves prior lines
    with JsonlLogger(log_path, echo=False, append=True) as log:
        log({"step": 2, "loss": 2.1, "event": "stage", "seq_len": 4096})

    lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert lines[0]["step"] == 1
    assert lines[1]["step"] == 2
    assert lines[1]["event"] == "stage"


def test_trackio_logger_rank0_sqlite_wal_and_online_backup_integrity(tmp_path: Path) -> None:
    db_path = tmp_path / "trackio_metrics.sqlite"
    snap_dir = tmp_path / "resume" / "metrics_snapshot"

    with TrackioLogger(
        db_path,
        project="gorgon-test",
        run_name="spot-run-1",
        rank=0,
        append=False,
        enable_trackio=False,
    ) as tracker:
        # Confirm live DB is in WAL mode
        mode = tracker._conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert mode.lower() == "wal"

        for step in range(1, 6):
            tracker(
                {
                    "step": step,
                    "loss": 3.0 - 0.1 * step,
                    "lr": 3e-4,
                    "grad_norm": 0.8 + 0.05 * step,
                    "tokens_per_sec": 12000.0 + step,
                    "moe_kill_triggered": step == 5,
                    "event": "eval" if step == 5 else None,
                }
            )

        # Snapshot while the live WAL connection is still open
        meta = tracker.snapshot_metrics(snap_dir, export_parquet=True)

        assert meta["skipped"] is False
        assert meta["rank"] == 0
        assert meta["row_count"] == 5
        assert meta["latest_step"] == 5
        assert meta["sqlite_file"] == "metrics_snapshot.sqlite"

        # Zero leftover temp files or WAL/SHM sidecars in snapshot dir
        assert list(snap_dir.glob(".tmp-*")) == []
        assert not (snap_dir / "metrics_snapshot.sqlite-wal").exists()
        assert not (snap_dir / "metrics_snapshot.sqlite-shm").exists()

        # Frozen snapshot opens cleanly in read-only mode and passes integrity_check
        snap_db = snap_dir / "metrics_snapshot.sqlite"
        assert snap_db.is_file()
        with sqlite3.connect(f"file:{snap_db}?mode=ro", uri=True) as ro:
            integrity = ro.execute("PRAGMA integrity_check;").fetchone()[0]
            assert integrity == "ok"
            journal_mode = ro.execute("PRAGMA journal_mode;").fetchone()[0]
            assert journal_mode.lower() != "wal"
            rows = ro.execute("SELECT step, loss, event FROM metrics ORDER BY step ASC").fetchall()
            assert [r[0] for r in rows] == [1, 2, 3, 4, 5]
            assert rows[-1][2] == "eval"

        # Verify metadata JSON file matches return dict
        disk_meta = json.loads((snap_dir / "metrics_snapshot_meta.json").read_text(encoding="utf-8"))
        assert disk_meta == meta

        # If pyarrow is installed, verify Parquet readability and row count
        try:
            import pyarrow.parquet as pq
        except ImportError:
            assert meta["parquet_exported"] is False
            assert meta["parquet_reason"] == "pyarrow_unavailable"
            assert (snap_dir / "metrics_snapshot.jsonl").is_file()
        else:
            assert meta["parquet_exported"] is True
            assert meta["parquet_file"] == "metrics_snapshot.parquet"
            table = pq.read_table(snap_dir / "metrics_snapshot.parquet")
            assert table.num_rows == 5
            assert table.column("step").to_pylist() == [1, 2, 3, 4, 5]
            assert table.column("moe_kill_triggered").to_pylist() == [False, False, False, False, True]


def test_trackio_logger_nonzero_rank_is_strict_noop(tmp_path: Path) -> None:
    db_path = tmp_path / "never_created" / "trackio.sqlite"
    snap_dir = tmp_path / "never_created_snap"

    fake_trackio = types.ModuleType("trackio")
    init_calls = []
    fake_trackio.init = lambda **kwargs: init_calls.append(kwargs)
    fake_trackio.log = lambda *args, **kwargs: init_calls.append(("log", args, kwargs))
    fake_trackio.finish = lambda: init_calls.append("finish")

    with mock.patch.dict(sys.modules, {"trackio": fake_trackio}):
        with TrackioLogger(db_path, rank=1, enable_trackio=True) as tracker:
            tracker({"step": 1, "loss": 1.23})
            snap = tracker.snapshot_metrics(snap_dir)

    assert snap == {"rank": 1, "skipped": True}
    assert init_calls == []
    assert not db_path.exists()
    assert not db_path.parent.exists()
    assert not snap_dir.exists()


def test_trackio_logger_resume_append_preserves_history(tmp_path: Path) -> None:
    db_path = tmp_path / "resume_metrics.sqlite"
    snap_dir = tmp_path / "snap"

    # Simulated pod 1: steps 1..5
    with TrackioLogger(db_path, run_name="mvp", append=False, enable_trackio=False) as t1:
        for step in range(1, 6):
            t1({"step": step, "loss": 4.0 - 0.1 * step})

    # Simulated spot restart on pod 2: append=True, steps 6..10
    with TrackioLogger(db_path, run_name="mvp", append=True, enable_trackio=False) as t2:
        for step in range(6, 11):
            t2({"step": step, "loss": 4.0 - 0.1 * step})
        meta = t2.snapshot_metrics(snap_dir, export_parquet=False)

    assert meta["row_count"] == 10
    assert meta["latest_step"] == 10
    assert meta["parquet_exported"] is False
    assert meta["parquet_reason"] == "disabled"

    with sqlite3.connect(f"file:{snap_dir / 'metrics_snapshot.sqlite'}?mode=ro", uri=True) as ro:
        steps = [r[0] for r in ro.execute("SELECT step FROM metrics ORDER BY id ASC").fetchall()]
        assert steps == list(range(1, 11))


def test_trackio_logger_graceful_fallback_without_pyarrow(tmp_path: Path) -> None:
    db_path = tmp_path / "no_pyarrow.sqlite"
    snap_dir = tmp_path / "snap_no_pa"
    real_import_module = __import__("importlib").import_module

    def _block_pyarrow(name: str, package=None):
        if name == "pyarrow" or name.startswith("pyarrow."):
            raise ImportError("No module named 'pyarrow'")
        return real_import_module(name, package)

    with TrackioLogger(db_path, enable_trackio=False) as tracker:
        tracker({"step": 1, "loss": 2.0, "val_loss": 2.2})
        tracker({"step": 2, "loss": 1.8, "val_loss": 2.0})
        with mock.patch("src.train.logging.importlib.import_module", side_effect=_block_pyarrow):
            meta = tracker.snapshot_metrics(snap_dir, export_parquet=True)

    assert meta["skipped"] is False
    assert meta["row_count"] == 2
    assert meta["parquet_exported"] is False
    assert meta["parquet_file"] is None
    assert meta["parquet_reason"] == "pyarrow_unavailable"
    assert meta["fallback_jsonl"] == "metrics_snapshot.jsonl"
    assert (snap_dir / "metrics_snapshot.sqlite").is_file()
    fallback_lines = [
        json.loads(line)
        for line in (snap_dir / "metrics_snapshot.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [row["step"] for row in fallback_lines] == [1, 2]
    assert list(snap_dir.glob(".tmp-*")) == []


def test_trackio_logger_forwards_to_mocked_trackio_module(tmp_path: Path) -> None:
    db_path = tmp_path / "fwd.sqlite"
    events: list[tuple] = []

    fake_trackio = types.ModuleType("trackio")
    fake_trackio.init = lambda **kwargs: events.append(("init", kwargs))
    fake_trackio.log = lambda payload, step=None: events.append(("log", payload, step))
    fake_trackio.finish = lambda: events.append(("finish",))

    with mock.patch.dict(sys.modules, {"trackio": fake_trackio}):
        with TrackioLogger(
            db_path,
            project="gorgon-mvp",
            run_name="run-42",
            config={"seq_len": 4096},
            append=True,
            enable_trackio=True,
        ) as tracker:
            assert tracker.trackio_active is True
            tracker({"step": 10, "loss": 1.5, "lr": 1e-4, "nested": {"skip": 1}})

    assert events[0][0] == "init"
    assert events[0][1]["project"] == "gorgon-mvp"
    assert events[0][1]["name"] == "run-42"
    assert events[0][1]["resume"] == "allow"
    assert events[1] == ("log", {"loss": 1.5, "lr": 1e-4}, 10)
    assert events[2] == ("finish",)


def test_trackio_logger_require_trackio_raises_clear_error_when_missing(tmp_path: Path) -> None:
    real_import_module = __import__("importlib").import_module

    def _block_trackio(name: str, package=None):
        if name == "trackio":
            raise ImportError("No module named 'trackio'")
        return real_import_module(name, package)

    with mock.patch("src.train.logging.importlib.import_module", side_effect=_block_trackio):
        with pytest.raises(RuntimeError, match=r"pip install -e '\.\[logging\]'"):
            TrackioLogger(tmp_path / "req.sqlite", enable_trackio=True, require_trackio=True)


def test_create_logger_jsonl_trackio_and_nonzero_rank(tmp_path: Path) -> None:
    # 1. Default jsonl backend
    out_jsonl = tmp_path / "out_jsonl"
    log_j = create_logger(out_jsonl, backend="jsonl", rank=0, echo=False)
    assert isinstance(log_j, JsonlLogger)
    log_j({"step": 1, "loss": 1.0})
    log_j.close()
    assert (out_jsonl / "metrics.jsonl").is_file()

    # 2. Trackio backend composes JsonlLogger + TrackioLogger
    out_t = tmp_path / "out_trackio"
    log_t = create_logger(
        out_t,
        backend="trackio",
        rank=0,
        echo=False,
        project="gorgon",
        run_name="mvp-spot",
        enable_trackio=False,
    )
    assert isinstance(log_t, CompositeLogger)
    log_t({"step": 1, "loss": 2.5})
    snap = log_t.snapshot_metrics(out_t / "resume" / "metrics_snapshot", export_parquet=False)
    log_t.close()
    assert (out_t / "metrics.jsonl").is_file()
    assert (out_t / "trackio_metrics.sqlite").is_file()
    assert snap is not None and snap["row_count"] == 1

    # 3. Non-zero rank returns silent no-op
    out_r1 = tmp_path / "out_rank1"
    log_r1 = create_logger(out_r1, backend="trackio", rank=1, echo=False)
    log_r1({"step": 1, "loss": 2.5})
    assert log_r1.snapshot_metrics(out_r1 / "snap") == {"rank": 1, "skipped": True}
    log_r1.close()
    assert not out_r1.exists()

    # 4. Invalid backend rejected
    with pytest.raises(ValueError, match="Unsupported tracker backend"):
        create_logger(tmp_path / "bad", backend="mlflow")


def test_train_and_train_dist_cli_tracker_flags_and_r2_snapshot_sync(tmp_path: Path) -> None:
    import uuid

    from scripts.train import _parse_args as parse_train_args
    from scripts.train_dist import _parse_args as parse_dist_args
    from src.data.r2_sync import BackgroundCheckpointSync, download_dir_if_exists

    db_path = tmp_path / "custom.sqlite"
    with mock.patch.object(
        sys,
        "argv",
        [
            "train_dist.py",
            "--data",
            str(tmp_path),
            "--total-steps",
            "10",
            "--tracker",
            "trackio",
            "--trackio-project",
            "gorgon-spot",
            "--trackio-run-name",
            "mvp-1",
            "--trackio-db",
            str(db_path),
        ],
    ):
        dist_args = parse_dist_args()
    assert dist_args.tracker == "trackio"
    assert dist_args.trackio_project == "gorgon-spot"
    assert dist_args.trackio_run_name == "mvp-1"
    assert dist_args.trackio_db == db_path

    with mock.patch.object(
        sys,
        "argv",
        [
            "train.py",
            "--data",
            str(tmp_path),
            "--total-steps",
            "10",
            "--tracker",
            "trackio",
            "--trackio-project",
            "gorgon-local",
            "--trackio-run-name",
            "poc-1",
            "--trackio-db",
            str(db_path),
        ],
    ):
        train_args = parse_train_args()
    assert train_args.tracker == "trackio"
    assert train_args.trackio_project == "gorgon-local"
    assert train_args.trackio_run_name == "poc-1"
    assert train_args.trackio_db == db_path

    # End-to-end preemption-safe snapshot -> BackgroundCheckpointSync -> R2 memory:// round-trip
    out_dir = tmp_path / "run_out"
    resume_root = out_dir / "resume"
    resume_root.mkdir(parents=True, exist_ok=True)
    remote_uri = f"memory://gorgon_trackio_sync_{uuid.uuid4().hex}/ckpt/mvp"

    with create_logger(
        out_dir,
        backend="trackio",
        rank=0,
        echo=False,
        project="gorgon-spot",
        run_name="mvp-1",
        enable_trackio=False,
    ) as logger:
        logger({"step": 1, "loss": 3.2, "lr": 3e-4})
        logger({"step": 2, "loss": 2.9, "lr": 3e-4})
        meta = logger.snapshot_metrics(resume_root / "metrics_snapshot")
        assert meta is not None and meta["row_count"] == 2

        sync = BackgroundCheckpointSync(remote_uri)
        try:
            sync.submit(resume_root)
            sync.wait_idle()
        finally:
            sync.close(drain=True)

    restored = tmp_path / "restored_resume"
    pulled = download_dir_if_exists(remote_uri, restored)
    assert pulled
    restored_db = restored / "metrics_snapshot" / "metrics_snapshot.sqlite"
    assert restored_db.is_file()
    with sqlite3.connect(f"file:{restored_db}?mode=ro", uri=True) as ro:
        assert ro.execute("PRAGMA integrity_check;").fetchone()[0] == "ok"
        assert ro.execute("SELECT COUNT(*) FROM metrics").fetchone()[0] == 2


def test_skypilot_spot_pretrain_yaml_schema_and_secret_hygiene() -> None:
    """#534: Validate deploy/skypilot/gorgon-spot-pretrain.yaml Managed Jobs schema & zero secrets."""
    import re
    import shutil
    import subprocess

    import yaml

    repo_root = Path(__file__).resolve().parents[1]
    recipe_path = repo_root / "deploy" / "skypilot" / "gorgon-spot-pretrain.yaml"
    assert recipe_path.is_file(), f"Missing SkyPilot recipe: {recipe_path}"

    raw_text = recipe_path.read_text(encoding="utf-8")
    spec = yaml.safe_load(raw_text)
    assert isinstance(spec, dict)

    # Required Managed Jobs top-level keys
    for key in ("name", "num_nodes", "resources", "workdir", "envs", "setup", "run"):
        assert key in spec, f"SkyPilot recipe missing required key {key!r}"

    assert isinstance(spec["name"], str) and spec["name"]
    assert int(spec["num_nodes"]) >= 1

    resources = spec["resources"]
    assert isinstance(resources, dict)
    # RunPod retired Spot/Interruptible pods; RunPod-pinned recipes must keep use_spot=False
    # so `sky launch --dryrun` resolves cleanly (spot-capable clouds opt in via `--use-spot --cloud any`).
    if resources.get("cloud") == "runpod":
        assert resources.get("use_spot") is False
    else:
        assert isinstance(resources.get("use_spot"), bool)
    assert isinstance(resources.get("accelerators"), str) and ":" in resources["accelerators"]

    job_recovery = resources.get("job_recovery")
    if isinstance(job_recovery, dict):
        assert job_recovery.get("strategy") == "FAILOVER"
    else:
        assert job_recovery == "FAILOVER"

    envs = spec["envs"]
    assert isinstance(envs, dict)
    assert envs.get("GORGON_TRACKER") == "trackio"
    assert str(envs.get("GORGON_DATA_URI", "")).startswith("s3://")
    assert str(envs.get("GORGON_R2_CKPT_URI", "")).startswith("s3://")

    # Secret placeholders must stay empty (never hardcoded)
    for secret_key in ("R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_ENDPOINT_URL_S3", "HF_TOKEN"):
        assert secret_key in envs, f"SkyPilot recipe must declare secret placeholder {secret_key}"
        assert envs[secret_key] in ("", None), f"Secret {secret_key} must not be hardcoded in YAML"

    # Run command must invoke torchrun + scripts/train_dist.py stateless R2 flags + trackio
    run_cmd = str(spec["run"])
    for token in (
        "torchrun",
        "scripts/train_dist.py",
        "--stream-r2-shards",
        "--data-uri",
        "--r2-ckpt-uri",
        "--tracker",
        "--verify-manifest",
    ):
        assert token in run_cmd, f"SkyPilot run command missing {token!r}"

    # Zero hardcoded credential patterns in raw YAML
    forbidden_patterns = (
        r"AKIA[0-9A-Z]{16}",
        r"hf_[A-Za-z0-9]{20,}",
        r"rpa_[A-Za-z0-9]{20,}",
        r"-----BEGIN [A-Z ]+ PRIVATE KEY-----",
        r"https://[a-f0-9]{32}\.r2\.cloudflarestorage\.com",
    )
    for pat in forbidden_patterns:
        assert not re.search(pat, raw_text), f"Hardcoded secret pattern {pat!r} detected in SkyPilot YAML"

    # Parse the `run:` torchrun command and verify every CLI flag against scripts/train_dist.py
    import shlex
    from scripts.train_dist import _parse_args as parse_dist_args

    env_map = {k: str(v) for k, v in envs.items() if v is not None}
    env_map["SKYPILOT_NUM_GPUS_PER_NODE"] = "4"
    cmd_lines: list[str] = []
    collecting = False
    for line in run_cmd.splitlines():
        stripped = line.strip()
        if stripped.startswith("torchrun"):
            collecting = True
        if collecting:
            cmd_lines.append(stripped.rstrip("\\").strip())
            if not stripped.endswith("\\"):
                break
    assert cmd_lines, "SkyPilot run block must contain a torchrun invocation"
    expanded_cmd = " ".join(cmd_lines)
    for k, v in env_map.items():
        expanded_cmd = expanded_cmd.replace("${" + k + "}", v)
    tokens = shlex.split(expanded_cmd)
    script_idx = tokens.index("scripts/train_dist.py")
    dist_argv = ["train_dist.py"] + tokens[script_idx + 1 :]
    with mock.patch.object(sys, "argv", dist_argv):
        parsed = parse_dist_args()
    assert parsed.tracker == "trackio"
    assert parsed.stream_r2_shards is True
    assert parsed.verify_manifest is True
    assert parsed.r2_ckpt_uri == envs["GORGON_R2_CKPT_URI"]
    assert (repo_root / parsed.config).is_file(), f"Referenced config missing: {parsed.config}"

    # Optional dry-run validation when SkyPilot CLI is installed locally
    # (SkyPilot 0.15+: `--dryrun -y` resolves resources without provisioning).
    sky_bin = shutil.which("sky")
    if sky_bin is not None:
        proc = subprocess.run(
            [sky_bin, "launch", "--dryrun", "-y", str(recipe_path)],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, f"sky launch --dryrun -y failed:\n{proc.stderr}\n{proc.stdout}"


def test_trackio_logger_adversarial_payloads_wal_snapshots_and_close_idempotency(tmp_path: Path) -> None:
    """#534: Non-finite floats, numpy scalars, uncommitted WAL, repeated snapshots, and post-close no-ops."""
    import numpy as np

    out_dir = tmp_path / "adv_run"
    snap_dir = tmp_path / "adv_snap"

    def _reject_nonstandard_json(token: str):
        raise ValueError(f"Non-standard JSON constant: {token}")

    logger = create_logger(
        out_dir,
        backend="trackio",
        rank=0,
        echo=False,
        project="gorgon-adv",
        run_name="adv-1",
        enable_trackio=False,
    )
    assert isinstance(logger, CompositeLogger)
    trackio_logger = next(lg for lg in logger.loggers if isinstance(lg, TrackioLogger))

    # 1. Non-finite floats, numpy scalars, nested dicts/lists, and NaN step must never crash
    logger.log(
        {
            "step": np.int64(1),
            "loss": np.float32("nan"),
            "lr": np.float32("inf"),
            "grad_norm": float("-inf"),
            "tokens_per_sec": np.float64(12345.5),
            "flag": np.bool_(True),
            "nested": {"vals": [np.float32(1.25), float("nan"), float("inf")], "tag": "ok"},
        }
    )
    logger.log({"step": float("nan"), "loss": 1.5, "nested": [np.int64(3), {"k": float("-inf")}]})

    # Verify metrics.jsonl is strict RFC 8259 JSON
    jsonl_lines = (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(jsonl_lines) == 2
    rec0 = json.loads(jsonl_lines[0], parse_constant=_reject_nonstandard_json)
    assert rec0["step"] == 1
    assert rec0["loss"] is None
    assert rec0["lr"] is None
    assert rec0["grad_norm"] is None
    assert rec0["flag"] is True
    assert rec0["nested"]["vals"] == [1.25, None, None]

    # 2. Simulate uncommitted write in live WAL before snapshot_metrics()
    assert trackio_logger._conn is not None
    trackio_logger._conn.execute(
        """
        INSERT INTO metrics (run_id, step, timestamp, event, loss, metrics_json)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        ("adv-1", 2, 1000.0, "uncommitted", 2.0, json.dumps({"step": 2, "loss": 2.0})),
    )

    meta1 = logger.snapshot_metrics(snap_dir, export_parquet=True)
    assert meta1 is not None and meta1["row_count"] == 3
    assert list(snap_dir.glob(".tmp-*")) == []
    assert not (snap_dir / "metrics_snapshot.sqlite-wal").exists()
    assert not (snap_dir / "metrics_snapshot.sqlite-shm").exists()

    # Log one more step and call snapshot_metrics() a second time to the exact same directory
    logger.log({"step": 3, "loss": 1.25})
    meta2 = logger.snapshot_metrics(snap_dir, export_parquet=False)
    assert meta2 is not None and meta2["row_count"] == 4
    assert meta2["latest_step"] == 3
    assert list(snap_dir.glob(".tmp-*")) == []
    assert not (snap_dir / "metrics_snapshot.sqlite-wal").exists()
    assert not (snap_dir / "metrics_snapshot.sqlite-shm").exists()
    # Stale fallback JSONL / parquet from prior snapshot must not linger when disabled
    assert not (snap_dir / "metrics_snapshot.jsonl").exists()
    assert not (snap_dir / "metrics_snapshot.parquet").exists()

    with sqlite3.connect(f"file:{snap_dir / 'metrics_snapshot.sqlite'}?mode=ro", uri=True) as ro:
        assert ro.execute("PRAGMA integrity_check;").fetchone()[0] == "ok"
        rows = ro.execute("SELECT step, loss, metrics_json FROM metrics ORDER BY id ASC").fetchall()
        assert len(rows) == 4
        assert rows[0][1] is None  # NaN normalized to NULL
        for _, _, mj in rows:
            json.loads(mj, parse_constant=_reject_nonstandard_json)

    # 3. Idempotent close() and post-close log() no-ops
    logger.close()
    logger.close()
    logger.log({"step": 99, "loss": 0.1})
    logger({"step": 100, "loss": 0.05})
    assert len((out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()) == 3


def test_fresh_host_r2_failover_restores_trackio_db_and_preserves_full_history(tmp_path: Path) -> None:
    """#534: Stateless spot failover on a fresh host seeds local SQLite from R2 snapshot before append=True."""
    import contextlib
    import uuid

    from src.data.r2_sync import BackgroundCheckpointSync, download_dir_if_exists

    remote_uri = f"memory://gorgon_failover_{uuid.uuid4().hex}/ckpt/mvp"

    # --- Pod 1: steps 1..4, snapshot, upload to R2 ---
    pod1_out = tmp_path / "pod1_out"
    pod1_resume = pod1_out / "resume"
    pod1_resume.mkdir(parents=True, exist_ok=True)
    with create_logger(
        pod1_out,
        backend="trackio",
        rank=0,
        echo=False,
        append=False,
        project="gorgon-spot",
        run_name="failover-run",
        enable_trackio=False,
    ) as log1:
        for step in range(1, 5):
            log1({"step": step, "loss": 4.0 - 0.2 * step, "lr": 3e-4})
        meta1 = log1.snapshot_metrics(pod1_resume / "metrics_snapshot", export_parquet=True)
        assert meta1 is not None and meta1["row_count"] == 4

    sync1 = BackgroundCheckpointSync(remote_uri)
    try:
        sync1.submit(pod1_resume)
        sync1.wait_idle()
    finally:
        sync1.close(drain=True)

    # --- Fresh Host Pod 2: brand-new empty workspace, pull R2 resume dir ---
    pod2_out = tmp_path / "pod2_out"
    pod2_resume = pod2_out / "resume"
    pulled = download_dir_if_exists(remote_uri, pod2_resume)
    assert pulled

    pod2_db = pod2_out / "trackio_metrics.sqlite"
    assert not pod2_db.exists()

    # Seed local DB atomically from restored snapshot before create_logger(..., append=True)
    restored = restore_trackio_db_from_snapshot(pod2_resume / "metrics_snapshot", pod2_db)
    assert restored is True
    assert pod2_db.is_file()
    assert list(pod2_out.glob(".tmp-*")) == []
    # Calling again when local DB already exists is a safe no-op
    assert restore_trackio_db_from_snapshot(pod2_resume / "metrics_snapshot", pod2_db) is False

    with create_logger(
        pod2_out,
        backend="trackio",
        rank=0,
        echo=False,
        append=True,
        project="gorgon-spot",
        run_name="failover-run",
        db_path=pod2_db,
        enable_trackio=False,
    ) as log2:
        for step in range(5, 9):
            log2({"step": step, "loss": 4.0 - 0.2 * step, "lr": 2e-4})
        meta2 = log2.snapshot_metrics(pod2_resume / "metrics_snapshot", export_parquet=True)
        assert meta2 is not None and meta2["row_count"] == 8
        assert meta2["latest_step"] == 8

    sync2 = BackgroundCheckpointSync(remote_uri)
    try:
        sync2.submit(pod2_resume)
        sync2.wait_idle()
    finally:
        sync2.close(drain=True)

    # Verify local SQLite DB on Pod 2 has all 8 pre- + post-failover steps
    with contextlib.closing(sqlite3.connect(f"file:{pod2_db}?mode=ro", uri=True)) as ro_local:
        assert ro_local.execute("PRAGMA integrity_check;").fetchone()[0] == "ok"
        local_steps = [r[0] for r in ro_local.execute("SELECT step FROM metrics ORDER BY id ASC").fetchall()]
        assert local_steps == list(range(1, 9))

    # Verify next R2 snapshot pulled onto Pod 3 preserves all 8 steps in SQLite (and Parquet if installed)
    pod3_resume = tmp_path / "pod3_resume"
    assert download_dir_if_exists(remote_uri, pod3_resume)
    snap_db = pod3_resume / "metrics_snapshot" / "metrics_snapshot.sqlite"
    with contextlib.closing(sqlite3.connect(f"file:{snap_db}?mode=ro", uri=True)) as ro_r2:
        assert ro_r2.execute("PRAGMA integrity_check;").fetchone()[0] == "ok"
        r2_steps = [r[0] for r in ro_r2.execute("SELECT step FROM metrics ORDER BY id ASC").fetchall()]
        assert r2_steps == list(range(1, 9))

    try:
        import pyarrow.parquet as pq
    except ImportError:
        pass
    else:
        table = pq.read_table(pod3_resume / "metrics_snapshot" / "metrics_snapshot.parquet")
        assert table.column("step").to_pylist() == list(range(1, 9))


def test_trackio_init_failure_closes_conn_and_composite_close_closes_all_children(tmp_path: Path) -> None:
    """#534: TrackioLogger.__init__ closes SQLite conn on _init_trackio failure; CompositeLogger closes all children."""
    closed_conns: list[bool] = []
    real_connect = sqlite3.connect

    class _TrackingConn:
        def __init__(self, inner: sqlite3.Connection) -> None:
            self._inner = inner

        def execute(self, *args, **kwargs):
            return self._inner.execute(*args, **kwargs)

        def commit(self):
            return self._inner.commit()

        def close(self):
            closed_conns.append(True)
            return self._inner.close()

    with (
        mock.patch("src.train.logging.sqlite3.connect", side_effect=lambda *a, **kw: _TrackingConn(real_connect(*a, **kw))),
        mock.patch.object(TrackioLogger, "_init_trackio", side_effect=RuntimeError("trackio init boom")),
    ):
        with pytest.raises(RuntimeError, match="trackio init boom"):
            TrackioLogger(tmp_path / "fail_init.sqlite", enable_trackio=True)
    assert closed_conns == [True]

    # CompositeLogger.close() attempts all children and re-raises the first exception
    calls: list[str] = []

    class _Child:
        def __init__(self, name: str, err: Exception | None = None) -> None:
            self.name = name
            self.err = err

        def close(self) -> None:
            calls.append(self.name)
            if self.err is not None:
                raise self.err

    comp = CompositeLogger([
        _Child("first", RuntimeError("first close failed")),
        _Child("second", ValueError("second close failed")),
        _Child("third", None),
    ])
    with pytest.raises(RuntimeError, match="first close failed"):
        comp.close()
    assert calls == ["first", "second", "third"]





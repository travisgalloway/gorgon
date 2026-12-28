"""Tests for WSD cosine decay, MoE router-bias freeze, preemption recovery, and weight consolidation (#430-#432)."""

from __future__ import annotations

import json
import math
import os
import signal
from pathlib import Path

import numpy as np
import pytest

from src.data.loader import PackedLoader
from src.data.pack import pack_ids
from src.data.r2_sync import (
    BackgroundCheckpointSync,
    download_dir_if_exists,
    sha256_file,
    upload_dir,
)
from src.model.blocks import MambaConfig
from src.train.checkpoint import CheckpointStore, load_weights_dict, save_weights
from src.train.consolidate import consolidate_checkpoint
from src.train.loop import TrainConfig, train
from src.train.moe_balance import MoEBalancer
from src.train.preemption import PreemptionGuard
from src.train.schedule import WSDSchedule, make_schedule


def test_wsd_cosine_decay_curve_and_validation():
    """#432: WSDSchedule supports cosine decay across the trailing 20% window."""
    sched = WSDSchedule(
        base_lr=1e-3, warmup_steps=10, total_steps=100, decay_steps=20,
        min_lr_ratio=0.1, decay_shape="cosine",
    )
    # Plateau stays constant at base_lr
    assert sched.phase_at(10) == "stable"
    assert sched.lr_at(10) == pytest.approx(1e-3)
    assert sched.lr_at(79) == pytest.approx(1e-3)

    # Decay phase starts at step 80 and follows cosine down to floor
    assert sched.phase_at(80) == "decay"
    assert sched.lr_at(80) == pytest.approx(1e-3)
    # Midpoint of cosine decay (progress=0.5 -> factor=0.5 -> halfway between base_lr and floor)
    assert sched.lr_at(90) == pytest.approx(1e-4 + 0.5 * (1e-3 - 1e-4))
    assert sched.lr_at(100) == pytest.approx(1e-4)

    # make_schedule wires decay_shape from TrainConfig
    tcfg = TrainConfig(total_steps=100, base_lr=1e-3, warmup_steps=10,
                       lr_schedule="wsd", decay_frac=0.2, decay_shape="cosine")
    built = make_schedule(tcfg)
    assert isinstance(built, WSDSchedule)
    assert built.decay_shape == "cosine"

    with pytest.raises(ValueError, match="decay_shape"):
        WSDSchedule(base_lr=1e-3, warmup_steps=10, total_steps=100, decay_steps=20,
                    decay_shape="exponential")


def test_router_bias_freeze_during_wsd_decay(tmp_path):
    """#430: MoEBalancer updates biases during warmup/stable and freezes during WSD decay."""
    tokens = np.arange(200, dtype=np.uint16) % 64
    bin_path = tmp_path / "train.bin"
    pack_ids(tokens, bin_path)
    loader = PackedLoader(bin_path, seq_len=8, batch_size=2, shuffle=False)

    balancer = MoEBalancer(n_layers=1, n_experts=4, rate=0.01)
    bias_history: list[list[float]] = []

    def step_fn(_model, _micro, _lr):
        # Skewed expert load: expert 0 gets all tokens
        balancer.update([[10.0, 0.0, 0.0, 0.0]])
        bias_history.append(list(balancer.bias[0]))
        return {"loss": 1.0, "grad_norm": 0.5}

    tcfg = TrainConfig(
        total_steps=10, base_lr=1e-3, warmup_steps=2,
        lr_schedule="wsd", decay_frac=0.2, decay_shape="cosine",
        freeze_router_bias_at_decay=True,
        log_every=100, eval_every=100, ckpt_every=100,
    )
    train(None, loader, tcfg, step_fn, logger=lambda _: None, balancer=balancer)

    # Steps 0..7 are warmup+stable -> bias changes each step
    assert bias_history[7][0] < bias_history[0][0]
    # Steps 8..9 are decay (last 20%) -> bias is frozen at step 7's value
    assert bias_history[8] == bias_history[7]
    assert bias_history[9] == bias_history[7]


def test_preemption_guard_signal_and_budget_limit(tmp_path):
    """#431: PreemptionGuard handles SIGTERM, budget ceiling, and atomic heartbeats."""
    hb = tmp_path / "heartbeat.json"
    now = [100.0]

    with PreemptionGuard(
        heartbeat_path=hb,
        max_budget_usd=1.0,
        hourly_rate_usd=2.0,
        install_signals=True,
        clock=lambda: now[0],
        wall_clock=lambda: 1700000000.0,
    ) as guard:
        assert not guard.should_stop()
        guard.heartbeat(step=5, tokens_seen=1024, status="running")
        data = json.loads(hb.read_text(encoding="utf-8"))
        assert data["step"] == 5 and data["tokens_seen"] == 1024 and data["status"] == "running"

        # Advance 30 minutes at $2/hr -> $1.00 spend hits budget limit
        now[0] += 1800.0
        assert guard.should_stop()
        assert guard.stop_reason == "budget_limit"

    # Separate guard testing SIGTERM signal delivery
    with PreemptionGuard(install_signals=True) as sig_guard:
        assert not sig_guard.should_stop()
        os.kill(os.getpid(), signal.SIGTERM)
        assert sig_guard.should_stop()
        assert sig_guard.stop_reason == "signal:SIGTERM"


def test_preemption_guard_budget_validation_and_remote_heartbeat_mirroring(tmp_path):
    """#431: Reject max_budget_usd without hourly_rate_usd > 0; mirror heartbeats with non-fatal errors."""
    pytest.importorskip("fsspec")
    from src.data.r2_sync import read_json_if_exists

    # Budget limit without positive hourly rate fails fast
    with pytest.raises(ValueError, match="max_budget_usd requires hourly_rate_usd > 0"):
        PreemptionGuard(max_budget_usd=50.0, hourly_rate_usd=0.0, install_signals=False)

    # Non-finite, non-positive, or bool limits rejected
    for bad in (float("nan"), float("inf"), float("-inf"), 0.0, -5.0, True):
        with pytest.raises(ValueError, match="max_budget_usd"):
            PreemptionGuard(max_budget_usd=bad, hourly_rate_usd=1.0, install_signals=False)
        with pytest.raises(ValueError, match="max_runtime_seconds"):
            PreemptionGuard(max_runtime_seconds=bad, install_signals=False)
    for bad_rate in (float("nan"), float("inf"), float("-inf"), -1.0, True):
        with pytest.raises(ValueError, match="hourly_rate_usd"):
            PreemptionGuard(hourly_rate_usd=bad_rate, install_signals=False)

    # Remote heartbeat mirroring with enriched fields + r2_sync telemetry
    hb_local = tmp_path / "heartbeat.json"
    hb_remote_uri = f"file://{tmp_path / 'r2_hb' / 'heartbeat.json'}"
    now = [1000.0]
    guard = PreemptionGuard(
        heartbeat_path=hb_local,
        heartbeat_uri=hb_remote_uri,
        sync_status_fn=lambda: {"completed_uploads": 3, "in_flight": False, "retry_count": 1},
        max_budget_usd=10.0,
        hourly_rate_usd=4.0,
        install_signals=False,
        clock=lambda: now[0],
        wall_clock=lambda: 1700001000.0,
    )
    now[0] += 900.0  # 15 min -> 0.25h -> $1.00 spent, $9.00 remaining
    payload = guard.heartbeat(step=50, tokens_seen=50000, status="running")
    assert payload["elapsed_hours"] == pytest.approx(0.25)
    assert payload["estimated_cost_usd"] == pytest.approx(1.0)
    assert payload["budget_remaining_usd"] == pytest.approx(9.0)
    assert payload["r2_sync"]["completed_uploads"] == 3
    assert guard.last_remote_heartbeat_error is None

    # Exceeding budget clamps budget_remaining_usd at 0.0 (never negative)
    now[0] += 3600.0 * 5  # +5h -> $21.00 spent > $10.00 cap
    over_payload = guard.heartbeat(step=51, tokens_seen=51000, status="preempted")
    assert over_payload["estimated_cost_usd"] > 10.0
    assert over_payload["budget_remaining_usd"] == 0.0

    remote_data = read_json_if_exists(hb_remote_uri)
    assert remote_data == over_payload
    assert json.loads(hb_local.read_text(encoding="utf-8")) == over_payload

    # Transient remote heartbeat error is non-fatal, local heartbeat still updates, and subsequent success clears error
    fail_next = [True]

    def flaky_upload(_payload, _uri):
        if fail_next[0]:
            raise OSError("simulated R2 timeout")

    guard_flaky = PreemptionGuard(
        heartbeat_path=hb_local,
        heartbeat_uri="s3://fake/heartbeat.json",
        heartbeat_upload_fn=flaky_upload,
        install_signals=False,
        wall_clock=lambda: 1700002000.0,
    )
    p2 = guard_flaky.heartbeat(step=51, tokens_seen=51000, status="running")
    assert p2["step"] == 51
    assert json.loads(hb_local.read_text(encoding="utf-8"))["step"] == 51
    assert "simulated R2 timeout" in (guard_flaky.last_remote_heartbeat_error or "")

    fail_next[0] = False
    p3 = guard_flaky.heartbeat(step=52, tokens_seen=52000, status="running")
    assert p3["step"] == 52
    assert guard_flaky.last_remote_heartbeat_error is None


def test_simulated_preemption_teardown_and_r2_bit_exact_recovery(tmp_path):
    """#431: Spot termination + R2 restore resumes bit-exact weights and dataloader position."""
    pytest.importorskip("fsspec")

    tokens = np.arange(600, dtype=np.uint16) % 128
    bin_path = tmp_path / "train.bin"
    pack_ids(tokens, bin_path)

    # Deterministic toy model state: 1 weight vector updated deterministically from batch tokens
    def make_step(state: dict, trigger_guard=None, preempt_at: int | None = None):
        def _step(_model, micro, lr):
            x, y = micro[0]
            # Deterministic gradient from batch content + lr
            grad = (x.mean() + y.mean()) * 1e-4
            state["w"] = state["w"] - lr * grad
            state["batches"].append(x.copy())
            if trigger_guard is not None and preempt_at is not None and len(state["batches"]) == preempt_at:
                trigger_guard.request_stop("signal:SIGTERM")
            return {"loss": float(abs(state["w"][0])), "grad_norm": float(abs(grad))}
        return _step

    tcfg = TrainConfig(
        total_steps=6, base_lr=1e-2, warmup_steps=2,
        lr_schedule="wsd", decay_frac=0.34, decay_shape="cosine",
        log_every=1, eval_every=100, ckpt_every=10,
    )

    # 1. Reference uninterrupted 6-step run
    ref_state = {"w": np.array([1.0, 2.0, 3.0], dtype=np.float32), "batches": []}
    ref_loader = PackedLoader(bin_path, seq_len=8, batch_size=2, shuffle=True, seed=7)
    train(None, ref_loader, tcfg, make_step(ref_state), logger=lambda _: None)

    # 2. Preempted run: stops at step 3 via PreemptionGuard -> emergency checkpoint -> R2 sync
    r2_uri = "memory://mvp-preemption-recovery-test"
    pod1_resume = tmp_path / "pod1" / "resume"
    store1 = CheckpointStore(str(pod1_resume))
    part1_state = {"w": np.array([1.0, 2.0, 3.0], dtype=np.float32), "batches": []}
    guard1 = PreemptionGuard(heartbeat_path=tmp_path / "pod1" / "hb.json", install_signals=False)

    with BackgroundCheckpointSync(r2_uri) as bg:
        def on_ckpt_1(step: int, data_state=None):
            bg.wait_idle()
            store1.save(
                step=step,
                loss_scale_state=None,
                weights_serializer=lambda p: save_weights({"w": part1_state["w"]}, p),
                optimizer_serializer=lambda p: Path(p).write_text("opt"),
                data_state=data_state,
            )
            bg.submit(pod1_resume)

        loader1 = PackedLoader(bin_path, seq_len=8, batch_size=2, shuffle=True, seed=7)
        res1 = train(
            None, loader1, tcfg, make_step(part1_state, guard1, preempt_at=3),
            logger=lambda _: None, on_checkpoint=on_ckpt_1, stop_guard=guard1,
        )
    assert res1["stopped_early"] is True
    assert res1["stop_reason"] == "signal:SIGTERM"
    assert res1["step"] == 3

    # 3. Fresh pod with empty local disk pulls from R2 and resumes steps 3..6
    pod2_resume = tmp_path / "pod2" / "resume"
    restored_files = download_dir_if_exists(r2_uri, pod2_resume)
    assert restored_files
    store2 = CheckpointStore(str(pod2_resume))
    part2_state = {"w": np.zeros(3, dtype=np.float32), "batches": []}
    meta = store2.load(
        weights_deserializer=lambda p: part2_state.__setitem__("w", load_weights_dict(p)["w"]),
        optimizer_deserializer=lambda p: Path(p).read_text(),
    )
    assert meta["step"] == 3
    loader2 = PackedLoader(bin_path, seq_len=8, batch_size=2, shuffle=True, seed=7)
    res2 = train(
        None, loader2, tcfg, make_step(part2_state),
        logger=lambda _: None, start_step=meta["step"], start_data_state=meta["data_state"],
    )
    assert res2["step"] == 6
    assert res2["stopped_early"] is False
    assert np.allclose(part2_state["w"], ref_state["w"], atol=1e-7)
    combined_batches = part1_state["batches"] + part2_state["batches"]
    assert len(combined_batches) == len(ref_state["batches"])
    for a, b in zip(combined_batches, ref_state["batches"]):
        assert np.array_equal(a, b)


def test_consolidate_checkpoint_end_to_end_and_conformance_failure(tmp_path):
    """#432: Consolidate CheckpointStore slot -> canonical weights + backend verification + R2 publish."""
    pytest.importorskip("fsspec")
    from src.train.consolidate import available_backends

    backends = available_backends()
    if not backends:
        pytest.skip("No torch or mlx backend available on this host")

    from src.model.backend import get_backend

    cfg = MambaConfig(
        vocab_size=64, d_model=32, n_layers=2, d_state=8, d_conv=4,
        expand=2, head_dim=16, chunk_size=8, seq_len=16, precision="fp32",
    )
    backend = get_backend(backends[0])
    model = backend.model_cls(cfg)
    sd = model._portable_state_dict()

    # Write two slots so LATEST points to slot-b
    resume_dir = tmp_path / "resume"
    store = CheckpointStore(str(resume_dir))
    store.save(
        step=10, loss_scale_state=None,
        weights_serializer=lambda p: save_weights(sd, p, config=cfg),
        optimizer_serializer=lambda p: Path(p).write_text("opt-a"),
    )
    store.save(
        step=20, loss_scale_state=None,
        weights_serializer=lambda p: save_weights(sd, p, config=cfg),
        optimizer_serializer=lambda p: Path(p).write_text("opt-b"),
    )
    assert store.latest_slot() == "slot-b"

    out_dir = tmp_path / "baseline"
    publish_uri = "memory://mvp-baseline-publish-432"
    manifest = consolidate_checkpoint(
        resume_dir,
        out_dir,
        verify_backends=("auto",),
        publish_uri=publish_uri,
    )

    assert manifest["source"]["slot"] == "slot-b"
    assert manifest["source"]["step"] == 20
    assert manifest["weights_sha256"] == sha256_file(out_dir / "weights.safetensors")
    assert manifest["config_sha256"] == sha256_file(out_dir / "weights.safetensors.config.json")
    assert len(manifest["verified_backends"]) == len(backends)
    assert all(b["status"] == "passed" for b in manifest["verified_backends"])
    assert manifest["published_uri"] == publish_uri

    # Verify R2 published artifacts download cleanly
    dl_dir = tmp_path / "downloaded_baseline"
    got = download_dir_if_exists(publish_uri, dl_dir)
    assert len(got) == 3
    assert (dl_dir / "consolidation_manifest.json").is_file()

    # Corrupt checkpoint (missing a required tensor) MUST fail conformance and NOT publish
    bad_sd = dict(sd)
    removed_key = next(iter(bad_sd))
    bad_sd.pop(removed_key)
    bad_weights = tmp_path / "bad_weights.safetensors"
    save_weights(bad_sd, str(bad_weights), config=cfg)

    bad_out = tmp_path / "bad_out"
    bad_publish_uri = "memory://mvp-baseline-bad-432"
    with pytest.raises(ValueError, match="weight-key check failed"):
        consolidate_checkpoint(
            bad_weights,
            bad_out,
            verify_backends=(backends[0],),
            publish_uri=bad_publish_uri,
        )
    assert not (bad_out / "weights.safetensors").exists()
    assert download_dir_if_exists(bad_publish_uri, tmp_path / "bad_dl") == []


def test_train_dist_cli_parses_mvp_orchestration_flags(monkeypatch, tmp_path):
    """#430/#431/#432: scripts/train_dist.py exposes full MVP orchestration CLI without importing torch."""
    import sys
    import scripts.train_dist as train_dist

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_dist.py",
            "--config", "config/code-large-a.yaml",
            "--data", str(tmp_path / "shards"),
            "--data-uri", "s3://gorgon-training/data/shards/",
            "--verify-manifest",
            "--total-tokens", "50000000000",
            "--ep-size", "4",
            "--lr-schedule", "wsd",
            "--decay-frac", "0.2",
            "--decay-shape", "cosine",
            "--freeze-router-bias-at-decay",
            "--init", str(tmp_path / "upcycled.safetensors"),
            "--r2-ckpt-uri", "s3://gorgon-training/ckpt/mvp/",
            "--max-budget-usd", "250.0",
            "--hourly-rate-usd", "9.96",
        ],
    )
    args = train_dist._parse_args()
    assert args.data_uri == "s3://gorgon-training/data/shards/"
    assert args.verify_manifest is True
    assert args.lr_schedule == "wsd"
    assert args.decay_shape == "cosine"
    assert args.freeze_router_bias_at_decay is True
    assert args.r2_ckpt_uri == "s3://gorgon-training/ckpt/mvp/"
    assert args.max_budget_usd == pytest.approx(250.0)
    assert args.hourly_rate_usd == pytest.approx(9.96)
    # _resolve_train_data_path picks shard dir when train.bin is absent, or train.bin when present
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    assert train_dist._resolve_train_data_path(shard_dir) == shard_dir
    (shard_dir / "train.bin").write_bytes(b"\x00\x00")
    assert train_dist._resolve_train_data_path(shard_dir) == shard_dir / "train.bin"

    # #431 new CLI flags: --max-runtime-hours, --r2-heartbeat-uri, --r2-sync-retries, --r2-sync-backoff
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_dist.py",
            "--data", str(shard_dir),
            "--total-steps", "10",
            "--r2-ckpt-uri", "s3://gorgon-training/ckpt/mvp/",
            "--r2-heartbeat-uri", "s3://gorgon-training/ckpt/mvp/custom_hb.json",
            "--r2-sync-retries", "5",
            "--r2-sync-backoff", "0.5",
            "--max-runtime-hours", "12.0",
        ],
    )
    args2 = train_dist._parse_args()
    assert args2.r2_heartbeat_uri == "s3://gorgon-training/ckpt/mvp/custom_hb.json"
    assert args2.r2_sync_retries == 5
    assert args2.r2_sync_backoff == pytest.approx(0.5)
    assert args2.max_runtime_seconds == pytest.approx(43200.0)

    # Reject --max-budget-usd without positive --hourly-rate-usd (including NaN rate bypass attempt)
    for bad_args in (
        ["--max-budget-usd", "50.0"],
        ["--max-budget-usd", "50.0", "--hourly-rate-usd", "0"],
        ["--max-budget-usd", "50.0", "--hourly-rate-usd", "nan"],
        ["--max-budget-usd", "-10.0", "--hourly-rate-usd", "5.0"],
        ["--max-budget-usd", "nan", "--hourly-rate-usd", "5.0"],
        ["--hourly-rate-usd", "-1.0"],
        ["--hourly-rate-usd", "inf"],
        ["--max-runtime-seconds", "0"],
        ["--max-runtime-seconds", "-5"],
        ["--max-runtime-seconds", "nan"],
        ["--max-runtime-hours", "0"],
        ["--max-runtime-hours", "inf"],
        ["--r2-sync-retries", "-1"],
        ["--r2-sync-backoff", "-0.5"],
        ["--r2-sync-backoff", "nan"],
        ["--max-runtime-hours", "1.0", "--max-runtime-seconds", "3600"],
    ):
        monkeypatch.setattr(
            sys,
            "argv",
            ["train_dist.py", "--data", str(shard_dir), "--total-steps", "10", *bad_args],
        )
        with pytest.raises(SystemExit):
            train_dist._parse_args()


def test_real_model_slot_ab_r2_spot_teardown_bit_exact_resume_and_downstream_eval(tmp_path):
    """#431: Real backend model + optimizer, alternating Slot-A/Slot-B R2 sync, spot teardown, bit-exact resume, and downstream eval."""
    pytest.importorskip("fsspec")
    import shutil
    from src.data.r2_sync import (
        fetch_latest_weights,
        read_json_if_exists,
        verify_remote_checkpoint,
    )
    from src.eval.val_loss import evaluate
    from src.model.backend import get_backend
    from src.train.checkpoint import load_config_sidecar, load_weights
    from src.train.consolidate import available_backends

    backends = available_backends()
    if not backends:
        pytest.skip("No torch or mlx backend available on this host")
    backend = get_backend(backends[0])

    rng = np.random.default_rng(123)
    train_tokens = rng.integers(0, 64, size=1024, dtype=np.uint16)
    val_tokens = rng.integers(0, 64, size=256, dtype=np.uint16)
    train_bin = tmp_path / "train.bin"
    val_bin = tmp_path / "val.bin"
    pack_ids(train_tokens, train_bin)
    pack_ids(val_tokens, val_bin)

    cfg = MambaConfig(
        vocab_size=64, d_model=16, n_layers=2, d_state=4, d_conv=4,
        expand=2, head_dim=8, chunk_size=8, seq_len=16, precision="fp32",
    )
    tcfg = TrainConfig(
        total_steps=6, base_lr=1e-3, warmup_steps=2,
        lr_schedule="wsd", decay_frac=0.34, decay_shape="cosine",
        grad_clip=1.0, log_every=1, eval_every=100, ckpt_every=2,
    )

    # 1. Uninterrupted 6-step reference run
    backend.seed(42)
    ref_model = backend.model_cls(cfg)
    ref_opt = backend.make_optimizer(ref_model, tcfg.base_lr)
    ref_step_fn = backend.make_train_step(ref_model, ref_opt, grad_clip=tcfg.grad_clip)
    ref_losses: list[float] = []
    ref_loader = PackedLoader(train_bin, seq_len=cfg.seq_len, batch_size=2, shuffle=True, seed=9)
    train(
        ref_model, ref_loader, tcfg, ref_step_fn,
        logger=lambda row: ref_losses.append(float(row["loss"])) if "loss" in row else None,
    )
    ref_sd = ref_model._portable_state_dict()
    val_loader_ref = PackedLoader(val_bin, seq_len=cfg.seq_len, batch_size=2, shuffle=False, drop_last=False)
    ref_eval = evaluate(ref_model, val_loader_ref, to_numpy=backend.to_numpy)

    # 2. Pod 1: alternating Slot-A (step 2) -> Slot-B (step 4) -> SIGTERM at step 5 -> Slot-A emergency ckpt
    r2_uri = f"file://{tmp_path / 'r2_bucket' / 'ckpt_mvp'}"
    hb_uri = f"{r2_uri}/heartbeat.json"
    pod1_dir = tmp_path / "pod1"
    pod1_resume = pod1_dir / "resume"
    store1 = CheckpointStore(str(pod1_resume))

    backend.seed(42)
    model1 = backend.model_cls(cfg)
    opt1 = backend.make_optimizer(model1, tcfg.base_lr)
    raw_step1 = backend.make_train_step(model1, opt1, grad_clip=tcfg.grad_clip)
    pod1_losses: list[float] = []
    seen_slots: list[str] = []
    step_counter = [0]

    with BackgroundCheckpointSync(r2_uri, retry_backoff_seconds=0.0) as bg1:
        guard1 = PreemptionGuard(
            heartbeat_path=pod1_dir / "heartbeat.json",
            heartbeat_uri=hb_uri,
            sync_status_fn=bg1.status,
            install_signals=False,
        )

        def step1_with_preempt(m, micro, lr):
            out = raw_step1(m, micro, lr)
            step_counter[0] += 1
            if step_counter[0] == 5:
                guard1.request_stop("signal:SIGTERM")
            return out

        def on_ckpt_1(step: int, data_state=None):
            bg1.wait_idle()
            store1.save(
                step=step,
                loss_scale_state=None,
                weights_serializer=lambda p: save_weights(model1._portable_state_dict(), p, config=cfg),
                optimizer_serializer=lambda p: backend.save_optimizer(opt1, p),
                data_state=data_state,
            )
            seen_slots.append(store1.latest_slot() or "")
            bg1.submit(pod1_resume)

        loader1 = PackedLoader(train_bin, seq_len=cfg.seq_len, batch_size=2, shuffle=True, seed=9)
        res1 = train(
            model1, loader1, tcfg, step1_with_preempt,
            logger=lambda row: pod1_losses.append(float(row["loss"])) if "loss" in row else None,
            on_checkpoint=on_ckpt_1,
            stop_guard=guard1,
        )
        bg1.wait_idle()
        guard1.heartbeat(step=res1["step"], tokens_seen=res1["tokens_seen"], status="preempted")

    assert res1["stopped_early"] is True
    assert res1["stop_reason"] == "signal:SIGTERM"
    assert res1["step"] == 5
    # Verify Slot-A/Slot-B alternation: step 2 -> slot-a, step 4 -> slot-b, step 5 -> slot-a
    assert seen_slots == ["slot-a", "slot-b", "slot-a"]
    remote_hb = read_json_if_exists(hb_uri)
    assert remote_hb is not None
    assert remote_hb["status"] == "preempted"
    assert remote_hb["r2_sync"]["completed_uploads"] >= 1

    # Simulate total spot-instance local disk loss
    shutil.rmtree(pod1_dir)
    assert not pod1_dir.exists()

    # 3. Fresh Pod 2 restores from R2 and completes step 5..6
    pod2_resume = tmp_path / "pod2" / "resume"
    restored = download_dir_if_exists(r2_uri, pod2_resume)
    assert restored
    store2 = CheckpointStore(str(pod2_resume))
    assert store2.latest_slot() == "slot-a"

    backend.seed(999)  # intentionally different seed to prove weights come from R2
    model2 = backend.model_cls(cfg)
    opt2 = backend.make_optimizer(model2, tcfg.base_lr)
    meta2 = store2.load(
        weights_deserializer=lambda p: load_weights(model2, p),
        optimizer_deserializer=lambda p: backend.load_optimizer(opt2, p),
    )
    assert meta2["step"] == 5

    step2_fn = backend.make_train_step(model2, opt2, grad_clip=tcfg.grad_clip)
    pod2_losses: list[float] = []
    with BackgroundCheckpointSync(r2_uri, retry_backoff_seconds=0.0) as bg2:
        def on_ckpt_2(step: int, data_state=None):
            bg2.wait_idle()
            store2.save(
                step=step,
                loss_scale_state=None,
                weights_serializer=lambda p: save_weights(model2._portable_state_dict(), p, config=cfg),
                optimizer_serializer=lambda p: backend.save_optimizer(opt2, p),
                data_state=data_state,
            )
            bg2.submit(pod2_resume)

        loader2 = PackedLoader(train_bin, seq_len=cfg.seq_len, batch_size=2, shuffle=True, seed=9)
        res2 = train(
            model2, loader2, tcfg, step2_fn,
            logger=lambda row: pod2_losses.append(float(row["loss"])) if "loss" in row else None,
            on_checkpoint=on_ckpt_2,
            start_step=meta2["step"],
            start_data_state=meta2["data_state"],
        )

    assert res2["step"] == 6
    assert res2["stopped_early"] is False
    combined_losses = pod1_losses + pod2_losses
    assert len(combined_losses) == len(ref_losses) == 6
    np.testing.assert_allclose(combined_losses, ref_losses, rtol=1e-5, atol=1e-6)

    resumed_sd = model2._portable_state_dict()
    assert set(resumed_sd.keys()) == set(ref_sd.keys())
    for k in ref_sd:
        np.testing.assert_allclose(resumed_sd[k], ref_sd[k], rtol=1e-5, atol=1e-5, err_msg=f"mismatch on {k}")

    # 4. Downstream eval streams ONLY live slot (slot-b, step 6) from R2 and runs val_loss.evaluate()
    verified = verify_remote_checkpoint(r2_uri, expected_keys=ref_sd)
    assert verified["slot"] == "slot-b"
    assert verified["step"] == 6
    assert verified["n_tensors"] == len(ref_sd)
    assert verified["total_params"] > 0

    eval_cache = tmp_path / "downstream_eval_cache"
    fetched = fetch_latest_weights(r2_uri, eval_cache)
    assert fetched["slot"] == "slot-b"
    assert not (eval_cache / "slot-a").exists()
    assert not (eval_cache / "slot-b" / "optimizer.bin").exists()

    eval_cfg = load_config_sidecar(fetched["weights_path"])
    assert eval_cfg is not None
    eval_model = backend.model_cls(eval_cfg)
    load_weights(eval_model, fetched["weights_path"])
    val_loader_eval = PackedLoader(val_bin, seq_len=cfg.seq_len, batch_size=2, shuffle=False, drop_last=False)
    streamed_eval = evaluate(eval_model, val_loader_eval, to_numpy=backend.to_numpy)
    assert math.isfinite(streamed_eval["val_loss"])
    assert math.isfinite(streamed_eval["val_perplexity"])
    assert streamed_eval["val_loss"] == pytest.approx(ref_eval["val_loss"], rel=1e-5, abs=1e-5)


@pytest.mark.parametrize("limit_kind", ["budget_limit", "runtime_limit"])
def test_budget_and_runtime_limit_teardown_r2_sync_and_resume(tmp_path, limit_kind):
    """#431: Exceeding budget or runtime ceiling triggers cooperative checkpoint, R2 sync, and clean resume."""
    pytest.importorskip("fsspec")
    import shutil
    from src.data.r2_sync import read_json_if_exists

    tokens = np.arange(400, dtype=np.uint16) % 64
    bin_path = tmp_path / "train.bin"
    pack_ids(tokens, bin_path)

    tcfg = TrainConfig(
        total_steps=6, base_lr=1e-2, warmup_steps=2,
        lr_schedule="wsd", decay_frac=0.34, decay_shape="cosine",
        log_every=1, eval_every=100, ckpt_every=10,
    )

    def make_step(state: dict, clock_ref: list[float] | None = None):
        def _step(_model, micro, lr):
            x, y = micro[0]
            grad = (x.mean() + y.mean()) * 1e-4
            state["w"] = state["w"] - lr * grad
            if clock_ref is not None:
                # Advance 600s (10 min) per step
                clock_ref[0] += 600.0
            return {"loss": float(abs(state["w"][0])), "grad_norm": float(abs(grad))}
        return _step

    # Reference run
    ref_state = {"w": np.array([1.0, 2.0, 3.0], dtype=np.float32)}
    train(None, PackedLoader(bin_path, seq_len=8, batch_size=2, shuffle=True, seed=11), tcfg, make_step(ref_state), logger=lambda _: None)

    # Pod 1 hits budget ($1.00 @ $2/hr -> 1800s -> step 3) or runtime (1800s -> step 3)
    r2_uri = f"file://{tmp_path / f'r2_{limit_kind}'}"
    hb_uri = f"{r2_uri}/heartbeat.json"
    pod1_dir = tmp_path / f"pod1_{limit_kind}"
    pod1_resume = pod1_dir / "resume"
    store1 = CheckpointStore(str(pod1_resume))
    part1_state = {"w": np.array([1.0, 2.0, 3.0], dtype=np.float32)}
    mono = [0.0]

    guard_kwargs: dict = {
        "heartbeat_path": pod1_dir / "heartbeat.json",
        "heartbeat_uri": hb_uri,
        "install_signals": False,
        "clock": lambda: mono[0],
        "wall_clock": lambda: 1700000000.0 + mono[0],
    }
    if limit_kind == "budget_limit":
        guard_kwargs.update({"max_budget_usd": 1.0, "hourly_rate_usd": 2.0})
    else:
        guard_kwargs.update({"max_runtime_seconds": 1800.0})

    with BackgroundCheckpointSync(r2_uri, retry_backoff_seconds=0.0) as bg1:
        guard1 = PreemptionGuard(sync_status_fn=bg1.status, **guard_kwargs)

        def on_ckpt_1(step: int, data_state=None):
            bg1.wait_idle()
            store1.save(
                step=step, loss_scale_state=None,
                weights_serializer=lambda p: save_weights({"w": part1_state["w"]}, p),
                optimizer_serializer=lambda p: Path(p).write_text("opt"),
                data_state=data_state,
            )
            bg1.submit(pod1_resume)

        res1 = train(
            None,
            PackedLoader(bin_path, seq_len=8, batch_size=2, shuffle=True, seed=11),
            tcfg,
            make_step(part1_state, clock_ref=mono),
            logger=lambda _: None,
            on_checkpoint=on_ckpt_1,
            stop_guard=guard1,
        )

    assert res1["stopped_early"] is True
    assert res1["stop_reason"] == limit_kind
    assert res1["step"] == 3
    hb = read_json_if_exists(hb_uri)
    assert hb is not None
    assert hb["status"] == "preempted"
    assert hb["stop_reason"] == limit_kind

    # Wipe local disk and resume on fresh Pod 2
    shutil.rmtree(pod1_dir)
    pod2_resume = tmp_path / f"pod2_{limit_kind}" / "resume"
    assert download_dir_if_exists(r2_uri, pod2_resume)
    store2 = CheckpointStore(str(pod2_resume))
    part2_state = {"w": np.zeros(3, dtype=np.float32)}
    meta = store2.load(
        weights_deserializer=lambda p: part2_state.__setitem__("w", load_weights_dict(p)["w"]),
        optimizer_deserializer=lambda p: Path(p).read_text(),
    )
    assert meta["step"] == 3
    res2 = train(
        None,
        PackedLoader(bin_path, seq_len=8, batch_size=2, shuffle=True, seed=11),
        tcfg,
        make_step(part2_state),
        logger=lambda _: None,
        start_step=meta["step"],
        start_data_state=meta["data_state"],
    )
    assert res2["step"] == 6
    assert res2["stopped_early"] is False
    assert np.allclose(part2_state["w"], ref_state["w"], atol=1e-7)


def test_mid_sync_r2_failure_preserves_previous_latest_slot(tmp_path, monkeypatch):
    """#431: Exhausted upload failure on slot-b leaves previously committed slot-a LATEST intact on R2."""
    pytest.importorskip("fsspec")
    import src.data.r2_sync as r2_sync
    from src.data.r2_sync import inspect_remote_checkpoint, verify_remote_checkpoint

    cfg = MambaConfig(
        vocab_size=64, d_model=16, n_layers=1, d_state=4, d_conv=4,
        expand=2, head_dim=8, chunk_size=8, seq_len=16, precision="fp32",
    )
    sd_a = {"embed.weight": np.ones((64, 16), dtype=np.float32)}
    sd_b = {"embed.weight": np.full((64, 16), 3.0, dtype=np.float32)}

    local_resume = tmp_path / "resume"
    store = CheckpointStore(str(local_resume))
    store.save(
        step=2, loss_scale_state=None,
        weights_serializer=lambda p: save_weights(sd_a, p, config=cfg),
        optimizer_serializer=lambda p: Path(p).write_text("opt-a"),
    )

    remote_uri = f"file://{tmp_path / 'remote_safe'}"
    with BackgroundCheckpointSync(remote_uri, retry_backoff_seconds=0.0) as bg_ok:
        bg_ok.submit(local_resume)
        bg_ok.wait_idle()

    info1 = inspect_remote_checkpoint(remote_uri)
    assert info1["slot"] == "slot-a"
    assert info1["step"] == 2

    # Advance local CheckpointStore to slot-b (step 4), then fail every upload of slot-b/weights.safetensors
    store.save(
        step=4, loss_scale_state=None,
        weights_serializer=lambda p: save_weights(sd_b, p, config=cfg),
        optimizer_serializer=lambda p: Path(p).write_text("opt-b"),
    )
    assert store.latest_slot() == "slot-b"

    fs, root = r2_sync._fs_for(remote_uri)
    orig_put_file = fs.put_file

    def fail_slot_b_weights(lpath, rpath, **kwargs):
        if str(rpath).endswith("slot-b/weights.safetensors"):
            raise OSError("persistent R2 503 during slot-b upload")
        return orig_put_file(lpath, rpath, **kwargs)

    monkeypatch.setattr(fs, "put_file", fail_slot_b_weights)
    monkeypatch.setattr(r2_sync, "_fs_for", lambda uri: (fs, root))

    bg_fail = BackgroundCheckpointSync(remote_uri, max_retries=2, retry_backoff_seconds=0.0)
    bg_fail.submit(local_resume)
    with pytest.raises(OSError, match="persistent R2 503 during slot-b upload"):
        bg_fail.close(drain=True)

    st = bg_fail.status()
    assert st["failed_uploads"] == 1
    assert st["retry_count"] == 2

    # Restore real _fs_for and verify remote LATEST is still intact at slot-a (step 2)
    monkeypatch.undo()
    info_after = inspect_remote_checkpoint(remote_uri)
    assert info_after["slot"] == "slot-a"
    assert info_after["step"] == 2
    verified = verify_remote_checkpoint(remote_uri, expected_keys=sd_a)
    assert verified["slot"] == "slot-a"
    assert verified["step"] == 2


def test_spot_resume_prunes_stale_heartbeat_before_background_sync(tmp_path):
    """#431: Restoring from an R2 prefix with Pod 1's heartbeat must not clobber Pod 2's live remote heartbeat."""
    pytest.importorskip("fsspec")
    from scripts.train_dist import _prune_restored_heartbeat, _resolve_heartbeat_uri
    from src.data.r2_sync import read_json_if_exists

    r2_uri = f"file://{tmp_path / 'r2_spot_hb'}"
    default_hb_uri = _resolve_heartbeat_uri(r2_uri, None, False)
    assert default_hb_uri == f"{r2_uri}/heartbeat.json"
    assert _resolve_heartbeat_uri(r2_uri, None, True) is None
    custom_hb_uri = _resolve_heartbeat_uri(r2_uri, f"{r2_uri}/telemetry/custom_hb.json", False)
    assert custom_hb_uri == f"{r2_uri}/telemetry/custom_hb.json"

    # 1. Pod 1 writes a checkpoint and stale remote heartbeats (both default and custom relative path)
    pod1_resume = tmp_path / "pod1_resume"
    store1 = CheckpointStore(str(pod1_resume))
    store1.save(
        step=10,
        loss_scale_state=None,
        weights_serializer=lambda p: save_weights({"w": np.ones(4, dtype=np.float32)}, p),
        optimizer_serializer=lambda p: Path(p).write_text("opt-1"),
    )
    upload_dir(pod1_resume, r2_uri)

    pod1_guard = PreemptionGuard(
        heartbeat_path=tmp_path / "pod1_hb.json",
        heartbeat_uri=default_hb_uri,
        install_signals=False,
        wall_clock=lambda: 1700000100.0,
    )
    pod1_guard.heartbeat(step=10, tokens_seen=1000, status="preempted")

    pod1_custom_guard = PreemptionGuard(
        heartbeat_path=tmp_path / "pod1_custom_hb.json",
        heartbeat_uri=custom_hb_uri,
        install_signals=False,
        wall_clock=lambda: 1700000101.0,
    )
    pod1_custom_guard.heartbeat(step=10, tokens_seen=1000, status="preempted")

    # 2. Pod 2 restores from r2_uri and prunes restored heartbeat files before training/syncing
    pod2_resume = tmp_path / "pod2_resume"
    restored = download_dir_if_exists(r2_uri, pod2_resume)
    assert restored
    assert (pod2_resume / "heartbeat.json").is_file()
    assert (pod2_resume / "telemetry" / "custom_hb.json").is_file()

    _prune_restored_heartbeat(pod2_resume, r2_uri, custom_hb_uri)
    assert not (pod2_resume / "heartbeat.json").exists()
    assert not (pod2_resume / "telemetry" / "custom_hb.json").exists()

    # Path traversal outside resume_root must never be unlinked
    outside_sentinel = tmp_path / "outside.json"
    outside_sentinel.write_text('{"keep": true}', encoding="utf-8")
    _prune_restored_heartbeat(pod2_resume, r2_uri, f"{r2_uri}/../outside.json")
    assert outside_sentinel.is_file()

    # 3. Pod 2 emits live heartbeats and syncs a new checkpoint to r2_uri
    pod2_guard = PreemptionGuard(
        heartbeat_path=tmp_path / "pod2_hb.json",
        heartbeat_uri=default_hb_uri,
        install_signals=False,
        wall_clock=lambda: 1700000200.0,
    )
    live_default_hb = pod2_guard.heartbeat(step=20, tokens_seen=2000, status="running")

    pod2_custom_guard = PreemptionGuard(
        heartbeat_path=tmp_path / "pod2_custom_hb.json",
        heartbeat_uri=custom_hb_uri,
        install_signals=False,
        wall_clock=lambda: 1700000201.0,
    )
    live_custom_hb = pod2_custom_guard.heartbeat(step=20, tokens_seen=2000, status="running")

    store2 = CheckpointStore(str(pod2_resume))
    store2.save(
        step=20,
        loss_scale_state=None,
        weights_serializer=lambda p: save_weights({"w": np.full(4, 2.0, dtype=np.float32)}, p),
        optimizer_serializer=lambda p: Path(p).write_text("opt-2"),
    )
    with BackgroundCheckpointSync(r2_uri, retry_backoff_seconds=0.0) as bg2:
        bg2.submit(pod2_resume)
        bg2.wait_idle()

    # 4. Remote heartbeats still reflect Pod 2's live payloads (not Pod 1's stale step=10 preempted payload)
    assert read_json_if_exists(default_hb_uri) == live_default_hb
    assert read_json_if_exists(custom_hb_uri) == live_custom_hb


def _make_moe_model_checkpoint(tmp_path: Path):
    """Build a small real SSM+MoE checkpoint (with active moe_route_bias) using the first available backend."""
    from src.model.backend import get_backend
    from src.train.consolidate import available_backends

    backends = available_backends()
    if not backends:
        pytest.skip("No torch or mlx backend available on this host")
    backend = get_backend(backends[0])
    cfg = MambaConfig(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        d_state=8,
        d_conv=4,
        expand=2,
        head_dim=16,
        chunk_size=8,
        seq_len=16,
        precision="fp32",
        moe_every=2,
        n_experts=4,
        top_k=2,
        moe_balance_rate=0.01,
    )
    model = backend.model_cls(cfg)
    sd = model._portable_state_dict()
    # Attach an active route bias on MoE layer 1 (layer 0 is SSM, layer 1 is MoE)
    sd["moe_route_bias.1"] = np.array([0.01, -0.01, 0.02, -0.02], dtype=np.float32)
    return cfg, sd, backends


def test_portable_conformance_layout_dtype_bias_and_param_count_guards(tmp_path):
    """#432: verify_portable_conformance catches untransposed conv1d, bad dtype, extra lm_head, bad MoE bias, param count, and bad sidecar."""
    from src.train.consolidate import verify_portable_conformance

    cfg, sd, _ = _make_moe_model_checkpoint(tmp_path)
    wpath = tmp_path / "valid.safetensors"
    save_weights(sd, str(wpath), config=cfg)
    sidecar = Path(str(wpath) + ".config.json")

    res = verify_portable_conformance(sd, cfg, sidecar_path=sidecar)
    assert res["status"] == "passed"
    assert res["conv1d_tensors_checked"] >= 1
    assert res["moe_bias_layers"] == [1]
    assert res["total_parameters"] == cfg.num_parameters()

    # 1. Untransposed PyTorch conv1d (d_inner, 1, d_conv) rejected
    bad_conv = dict(sd)
    conv_key = next(k for k in bad_conv if k.endswith(".conv.weight"))
    bad_conv[conv_key] = np.transpose(bad_conv[conv_key], (0, 2, 1))
    with pytest.raises(ValueError, match="conv1d layout mismatch"):
        verify_portable_conformance(bad_conv, cfg)

    # 2. Non-portable float64 dtype rejected
    bad_dtype = dict(sd)
    bad_dtype["embedding.weight"] = bad_dtype["embedding.weight"].astype(np.float64)
    with pytest.raises(ValueError, match="non-portable floating dtype"):
        verify_portable_conformance(bad_dtype, cfg)

    # 3. Unexpected lm_head.weight when tie_embeddings=True rejected
    bad_head = dict(sd)
    bad_head["lm_head.weight"] = np.zeros((cfg.vocab_size, cfg.d_model), dtype=np.float32)
    with pytest.raises(ValueError, match="tie_embeddings=True forbids 'lm_head.weight'"):
        verify_portable_conformance(bad_head, cfg)

    # 4. moe_route_bias targeting non-MoE layer 0 rejected
    bad_bias_layer = dict(sd)
    bad_bias_layer["moe_route_bias.0"] = np.zeros((cfg.n_experts,), dtype=np.float32)
    with pytest.raises(ValueError, match="not an MoE layer"):
        verify_portable_conformance(bad_bias_layer, cfg)

    # 5. moe_route_bias with wrong shape rejected
    bad_bias_shape = dict(sd)
    bad_bias_shape["moe_route_bias.1"] = np.zeros((cfg.n_experts + 1,), dtype=np.float32)
    with pytest.raises(ValueError, match="shape mismatch"):
        verify_portable_conformance(bad_bias_shape, cfg)

    # 6. Parameter count mismatch caught even when verify_backends=()
    bad_count = dict(sd)
    bad_count["extra_phantom.weight"] = np.ones((4, 4), dtype=np.float32)
    bad_count_path = tmp_path / "bad_count.safetensors"
    save_weights(bad_count, str(bad_count_path), config=cfg)
    with pytest.raises(ValueError, match="parameter count mismatch"):
        consolidate_checkpoint(bad_count_path, tmp_path / "bad_count_out", verify_backends=())
    assert not (tmp_path / "bad_count_out" / "weights.safetensors").exists()

    # 7. Incomplete sidecar JSON missing a MambaConfig field rejected
    bad_sidecar = tmp_path / "incomplete.safetensors.config.json"
    raw = json.loads(sidecar.read_text(encoding="utf-8"))
    raw.pop("dt_rank")
    bad_sidecar.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="missing MambaConfig field"):
        verify_portable_conformance(sd, cfg, sidecar_path=bad_sidecar)


def test_swift_mlx_contract_and_live_verify_hook(tmp_path):
    """#432: verify_swift_mlx_contract enforces Config.swift + Checkpoint.swift invariants and supports live hook."""
    import sys
    from src.train.consolidate import verify_swift_mlx_contract

    cfg, sd, _ = _make_moe_model_checkpoint(tmp_path)
    wpath = tmp_path / "swift_ok.safetensors"
    save_weights(sd, str(wpath), config=cfg)
    sidecar = Path(str(wpath) + ".config.json")

    # 1. Hermetic check passes and explicitly reports live_verification="not_run" (anti-BLIND)
    res = verify_swift_mlx_contract(wpath, cfg)
    assert res["status"] == "passed"
    assert res["sidecar_keys_checked"] == 25
    assert res["live_verification"] == "not_run"

    # 2. Mock live Swift MLX verifier passes -> live_verification="passed"
    res_live = verify_swift_mlx_contract(
        wpath,
        cfg,
        swift_verify_cmd=[sys.executable, "-c", "import sys, pathlib; assert pathlib.Path(sys.argv[1]).is_file()"],
    )
    assert res_live["live_verification"] == "passed"

    # 3. Failing live Swift MLX verifier raises RuntimeError
    with pytest.raises(RuntimeError, match="Live Swift MLX verification command failed"):
        verify_swift_mlx_contract(
            wpath,
            cfg,
            swift_verify_cmd=[sys.executable, "-c", "import sys; sys.stderr.write('bad swift load'); sys.exit(3)"],
        )

    # 4. Sidecar violating Config.swift invariants fails with field name
    orig_sidecar_text = sidecar.read_text(encoding="utf-8")
    for field_name, bad_val, pattern in (
        ("dt_rank", "invalid_str", "dt_rank"),
        ("moe_impl", "unsupported_impl", "moe_impl"),
        ("long_ctx_factor", 0.5, "long_ctx_factor"),
        ("precision", "fp8", "precision"),
    ):
        mut = json.loads(orig_sidecar_text)
        mut[field_name] = bad_val
        sidecar.write_text(json.dumps(mut), encoding="utf-8")
        with pytest.raises(ValueError, match=pattern):
            verify_swift_mlx_contract(wpath, cfg)

    # Missing required CodingKey fails
    mut_missing = json.loads(orig_sidecar_text)
    mut_missing.pop("optimizer_8bit")
    sidecar.write_text(json.dumps(mut_missing), encoding="utf-8")
    with pytest.raises(ValueError, match="optimizer_8bit"):
        verify_swift_mlx_contract(wpath, cfg)

    # moe_route_bias.{i} validation uses parsed sidecar values (not cfg)
    mut_experts = json.loads(orig_sidecar_text)
    mut_experts["n_experts"] = 8
    sidecar.write_text(json.dumps(mut_experts), encoding="utf-8")
    with pytest.raises(ValueError, match="moe_route_bias.1 shape mismatch"):
        verify_swift_mlx_contract(wpath, cfg)
    sidecar.write_text(orig_sidecar_text, encoding="utf-8")


def test_consolidate_dcp_meta_completion_gate_cli_and_manifest_last_r2_publish(tmp_path, monkeypatch, capsys):
    """#432: dcp_meta provenance, completion gate block/pass, manifest-last R2 upload, and CLI flags."""
    pytest.importorskip("fsspec")
    import sys
    import src.data.r2_sync as r2_sync
    from scripts.consolidate_checkpoint import main as consolidate_cli_main
    from src.train.consolidate import DEFAULT_R2_BASELINE_URI
    from src.train.mvp_pretrain import CompletionThresholds
    from src.train.schedule import WSDSchedule

    assert DEFAULT_R2_BASELINE_URI == "s3://gorgon-training/baselines/mvp/"

    cfg, sd, backends = _make_moe_model_checkpoint(tmp_path)
    resume_dir = tmp_path / "dist_resume"
    store = CheckpointStore(str(resume_dir))
    store.save(
        step=20,
        loss_scale_state=None,
        weights_serializer=lambda p: save_weights(sd, p, config=cfg),
        optimizer_serializer=lambda p: Path(p).write_text("opt"),
    )
    # Write distributed dcp_meta.json alongside checkpoint store
    (resume_dir / "dcp_meta.json").write_text(
        json.dumps({"world_size": 4, "ep_size": 4, "step": 20}),
        encoding="utf-8",
    )

    # Build a passing 60B WSD cosine metrics.jsonl and a failing incomplete metrics.jsonl
    sched = WSDSchedule(
        base_lr=3e-4, warmup_steps=10, total_steps=100, decay_steps=20,
        min_lr_ratio=0.1, decay_shape="cosine",
    )
    ok_rows = [
        {
            "step": s,
            "tokens": int(60_000_000_000 * (s / 100)),
            "lr": sched.lr_at(s),
            "val_perplexity": 10.0 - 4.0 * (s / 100),
            "val_bpb": 1.10 - 0.25 * (s / 100),
            "grad_norm": 1.0,
        }
        for s in range(0, 101, 5)
    ]
    ok_metrics = tmp_path / "metrics_ok.jsonl"
    ok_metrics.write_text("\n".join(json.dumps(r) for r in ok_rows) + "\n", encoding="utf-8")

    bad_rows = [dict(r, tokens=int(20_000_000_000 * (r["step"] / 100))) for r in ok_rows]
    bad_metrics = tmp_path / "metrics_incomplete.jsonl"
    bad_metrics.write_text("\n".join(json.dumps(r) for r in bad_rows) + "\n", encoding="utf-8")

    # 1. Failing completion gate aborts consolidation, writes NO outputs, and does NOT publish
    blocked_out = tmp_path / "blocked_baseline"
    blocked_uri = f"file://{tmp_path / 'r2_blocked'}"
    with pytest.raises(ValueError, match="Completion verification gate failed"):
        consolidate_checkpoint(
            resume_dir,
            blocked_out,
            metrics_path=bad_metrics,
            require_completion=True,
            publish_uri=blocked_uri,
        )
    assert not blocked_out.exists()
    assert download_dir_if_exists(blocked_uri, tmp_path / "dl_blocked") == []

    # 2. Passing completion gate records provenance + distributed metadata + Swift MLX contract
    #    and uploads consolidation_manifest.json strictly LAST to R2
    upload_order: list[str] = []
    orig_upload_dir = r2_sync.upload_dir

    def spy_upload_dir(local_dir, dst_uri):
        written = orig_upload_dir(local_dir, dst_uri)
        upload_order.extend(Path(p).name for p in written)
        return written

    monkeypatch.setattr("src.train.consolidate.upload_dir", spy_upload_dir)

    out_dir = tmp_path / "verified_baseline"
    publish_uri = f"file://{tmp_path / 'r2_verified'}"
    manifest = consolidate_checkpoint(
        resume_dir,
        out_dir,
        verify_backends=("auto",),
        publish_uri=publish_uri,
        metrics_path=ok_metrics,
        completion_thresholds=CompletionThresholds(max_val_perplexity=7.0, max_val_bpb=0.90),
        require_completion=True,
        swift_verify_cmd=[sys.executable, "-c", "import sys; assert sys.argv[1].endswith('weights.safetensors')"],
    )

    assert manifest["distributed"] == {"world_size": 4, "ep_size": 4, "step": 20}
    assert manifest["portable_conformance"]["status"] == "passed"
    assert manifest["swift_mlx_contract"]["status"] == "passed"
    assert manifest["swift_mlx_contract"]["live_verification"] == "passed"
    assert any(b["backend"] == "swift-mlx" and b["status"] == "passed" for b in manifest["verified_backends"])
    assert any(b["backend"] == backends[0] and b["status"] == "passed" for b in manifest["verified_backends"])
    assert manifest["completion"]["passed"] is True
    assert manifest["completion"]["tokens_completed"] == 60_000_000_000
    assert manifest["completion"]["wsd_decay_verified"] is True
    assert manifest["completion"]["final_val_perplexity"] == pytest.approx(6.0)
    assert manifest["completion"]["final_val_bpb"] == pytest.approx(0.85)
    # Manifest MUST be uploaded strictly last (after weights.safetensors and .config.json)
    assert upload_order[-1] == "consolidation_manifest.json"
    assert set(upload_order[:-1]) == {"weights.safetensors", "weights.safetensors.config.json"}

    # 3. CLI end-to-end invocation with --metrics, --require-completion, --max-val-ppl, --max-val-bpb
    cli_out = tmp_path / "cli_baseline"
    rc = consolidate_cli_main(
        [
            "--source", str(resume_dir),
            "--out", str(cli_out),
            "--verify-backends", "auto",
            "--metrics", str(ok_metrics),
            "--require-completion",
            "--min-tokens", "50000000000",
            "--max-val-ppl", "7.0",
            "--max-val-bpb", "0.90",
        ]
    )
    assert rc == 0
    cli_manifest = json.loads(capsys.readouterr().out)
    assert cli_manifest["completion"]["passed"] is True
    assert cli_manifest["swift_mlx_contract"]["live_verification"] == "not_run"
    assert cli_manifest["distributed"]["ep_size"] == 4


def test_portable_conformance_adversarial_untied_fp16_gdn2_int32_bf16_and_nan(tmp_path):
    """#432: Untied embeddings, float16, GDN2 conv1d layout, int32/BF16/NaN/Inf rejection, and missing sidecar."""
    import struct
    from src.model.backend import get_backend
    from src.train.consolidate import available_backends, verify_portable_conformance, verify_swift_mlx_contract

    backends = available_backends()
    if not backends:
        pytest.skip("No torch or mlx backend available on this host")
    backend = get_backend(backends[0])

    # 1. Untied embeddings (tie_embeddings=False) passes when lm_head.weight present, fails when missing
    cfg_untied = MambaConfig(
        vocab_size=64, d_model=32, n_layers=2, d_state=8, d_conv=4,
        expand=2, head_dim=16, chunk_size=8, seq_len=16, precision="fp32",
        tie_embeddings=False,
    )
    sd_untied = backend.model_cls(cfg_untied)._portable_state_dict()
    assert "lm_head.weight" in sd_untied
    w_untied = tmp_path / "untied.safetensors"
    save_weights(sd_untied, str(w_untied), config=cfg_untied)
    assert verify_portable_conformance(sd_untied, cfg_untied, sidecar_path=f"{w_untied}.config.json")["status"] == "passed"
    assert verify_swift_mlx_contract(w_untied, cfg_untied)["status"] == "passed"

    sd_missing_head = dict(sd_untied)
    sd_missing_head.pop("lm_head.weight")
    with pytest.raises(ValueError, match="requires 'lm_head.weight'"):
        verify_portable_conformance(sd_missing_head, cfg_untied)
    w_missing_head = tmp_path / "missing_head.safetensors"
    save_weights(sd_missing_head, str(w_missing_head), config=cfg_untied)
    with pytest.raises(ValueError, match="requires 'lm_head.weight'"):
        verify_swift_mlx_contract(w_missing_head, cfg_untied)

    # 2. float16 portable weights pass; int32, NaN, and Inf rejected
    sd_fp16 = {k: v.astype(np.float16) for k, v in sd_untied.items()}
    res_fp16 = verify_portable_conformance(sd_fp16, cfg_untied)
    assert res_fp16["status"] == "passed"
    assert res_fp16["dtypes"] == ["float16"]

    sd_int32 = dict(sd_untied)
    sd_int32["embedding.weight"] = np.zeros((cfg_untied.vocab_size, cfg_untied.d_model), dtype=np.int32)
    with pytest.raises(ValueError, match="non-portable"):
        verify_portable_conformance(sd_int32, cfg_untied)

    for bad_scalar in (float("nan"), float("inf")):
        sd_nf = dict(sd_untied)
        arr = sd_nf["embedding.weight"].copy()
        arr[0, 0] = bad_scalar
        sd_nf["embedding.weight"] = arr
        with pytest.raises(ValueError, match="Non-finite"):
            verify_portable_conformance(sd_nf, cfg_untied)

    # 3. GDN2 recurrent mixer conv1d layout validated (and untransposed layout rejected)
    cfg_gdn = MambaConfig(
        vocab_size=64, d_model=32, n_layers=2, d_state=8, d_conv=4,
        expand=2, head_dim=16, chunk_size=8, seq_len=16, precision="fp32",
        recurrent_mixer="gdn2", gdn_conv_width=4,
    )
    sd_gdn = backend.model_cls(cfg_gdn)._portable_state_dict()
    res_gdn = verify_portable_conformance(sd_gdn, cfg_gdn)
    assert res_gdn["status"] == "passed"
    assert res_gdn["conv1d_tensors_checked"] >= 1
    gdn_conv_key = next(k for k in sd_gdn if k.endswith(".conv.weight"))
    bad_gdn = dict(sd_gdn)
    bad_gdn[gdn_conv_key] = np.transpose(bad_gdn[gdn_conv_key], (0, 2, 1))
    with pytest.raises(ValueError, match="conv1d layout mismatch"):
        verify_portable_conformance(bad_gdn, cfg_gdn)

    # 4. Raw BF16 safetensors file rejected cleanly by both verify_swift_mlx_contract and consolidate_checkpoint
    bf16_path = tmp_path / "bf16.safetensors"
    bf16_header = json.dumps({"embedding.weight": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}}).encode("utf-8")
    bf16_path.write_bytes(struct.pack("<Q", len(bf16_header)) + bf16_header + b"\x00" * 8)
    Path(f"{bf16_path}.config.json").write_text(Path(f"{w_untied}.config.json").read_text(encoding="utf-8"), encoding="utf-8")

    with pytest.raises(ValueError, match="bfloat16 tensor 'embedding.weight'"):
        verify_swift_mlx_contract(bf16_path, cfg_untied)

    bf16_out = tmp_path / "bf16_out"
    with pytest.raises(ValueError, match="bfloat16 tensor 'embedding.weight'"):
        consolidate_checkpoint(bf16_path, bf16_out, verify_backends=())
    assert not bf16_out.exists()

    # 5. Missing .config.json sidecar rejected
    w_no_sidecar = tmp_path / "no_sidecar.safetensors"
    save_weights(sd_untied, str(w_no_sidecar))
    with pytest.raises(ValueError, match="config sidecar not found"):
        verify_portable_conformance(sd_untied, cfg_untied, sidecar_path=f"{w_no_sidecar}.config.json")
    with pytest.raises(ValueError, match="missing config sidecar"):
        verify_swift_mlx_contract(w_no_sidecar, cfg_untied)


def test_consolidate_dcp_meta_malformed_and_swift_verify_cmd_edge_cases(tmp_path, monkeypatch, capsys):
    """#432: Malformed dcp_meta.json, missing dcp_meta.json, empty/missing swift_verify_cmd, CLI error exits, and single serialization."""
    pytest.importorskip("fsspec")
    import sys
    import src.train.consolidate as consolidate_mod
    from scripts.consolidate_checkpoint import main as consolidate_cli_main
    from src.train.consolidate import verify_swift_mlx_contract

    cfg, sd, _ = _make_moe_model_checkpoint(tmp_path)
    resume_dir = tmp_path / "resume_dcp"
    store = CheckpointStore(str(resume_dir))
    store.save(
        step=12,
        loss_scale_state=None,
        weights_serializer=lambda p: save_weights(sd, p, config=cfg),
        optimizer_serializer=lambda p: Path(p).write_text("opt"),
    )

    # 1. Missing dcp_meta.json succeeds cleanly with no 'distributed' key and serializes weights only once
    save_calls = [0]
    orig_save_weights = consolidate_mod.save_weights

    def counting_save_weights(*args, **kwargs):
        save_calls[0] += 1
        return orig_save_weights(*args, **kwargs)

    monkeypatch.setattr(consolidate_mod, "save_weights", counting_save_weights)
    no_dcp_out = tmp_path / "no_dcp_out"
    m_no_dcp = consolidate_checkpoint(resume_dir, no_dcp_out, verify_backends=())
    assert "distributed" not in m_no_dcp
    assert save_calls[0] == 1
    assert (no_dcp_out / "weights.safetensors").is_file()
    assert (no_dcp_out / "weights.safetensors.config.json").is_file()
    monkeypatch.undo()

    # 2. Malformed dcp_meta.json variants raise ValueError and leave out_dir untouched
    dcp_meta_path = resume_dir / "dcp_meta.json"
    for bad_text in (
        "{not valid json",
        "[]",
        json.dumps({"world_size": True, "ep_size": 4}),
        json.dumps({"world_size": 4, "ep_size": None}),
        json.dumps({"world_size": 0, "ep_size": 4}),
    ):
        dcp_meta_path.write_text(bad_text, encoding="utf-8")
        bad_out = tmp_path / "bad_dcp_out"
        with pytest.raises(ValueError, match="Malformed dcp_meta.json"):
            consolidate_checkpoint(resume_dir, bad_out, verify_backends=())
        assert not bad_out.exists()
    dcp_meta_path.unlink()

    # 3. swift_verify_cmd edge cases: empty list -> ValueError, missing binary -> RuntimeError, staging atomicity
    w_ok = no_dcp_out / "weights.safetensors"
    with pytest.raises(ValueError, match="non-empty command sequence"):
        verify_swift_mlx_contract(w_ok, cfg, swift_verify_cmd=[])

    with pytest.raises(RuntimeError, match="Failed to execute swift_verify_cmd"):
        verify_swift_mlx_contract(w_ok, cfg, swift_verify_cmd=["/nonexistent/gorgon-swift-verifier"])

    atomic_out = tmp_path / "atomic_out"
    atomic_uri = f"file://{tmp_path / 'r2_atomic_blocked'}"
    with pytest.raises(RuntimeError, match="Failed to execute swift_verify_cmd"):
        consolidate_checkpoint(
            resume_dir,
            atomic_out,
            verify_backends=(),
            publish_uri=atomic_uri,
            swift_verify_cmd=["/nonexistent/gorgon-swift-verifier"],
        )
    assert not atomic_out.exists()
    assert download_dir_if_exists(atomic_uri, tmp_path / "dl_atomic") == []

    # 4. CLI whitespace-only --swift-verify-cmd treated as unset (live_verification="not_run")
    ws_out = tmp_path / "ws_cli_out"
    rc = consolidate_cli_main(
        [
            "--source", str(resume_dir),
            "--out", str(ws_out),
            "--verify-backends", "none",
            "--swift-verify-cmd", "   ",
        ]
    )
    assert rc == 0
    _ = capsys.readouterr()
    ws_manifest = json.loads((ws_out / "consolidation_manifest.json").read_text(encoding="utf-8"))
    assert ws_manifest["swift_mlx_contract"]["live_verification"] == "not_run"

    # 5. CLI handles shlex ValueError, missing source FileNotFoundError (exit 2), and RuntimeError (exit 1)
    rc_quote = consolidate_cli_main(
        [
            "--source", str(resume_dir),
            "--out", str(tmp_path / "cli_quote_err"),
            "--verify-backends", "none",
            "--swift-verify-cmd", "'unterminated",
        ]
    )
    assert rc_quote == 2
    assert "Consolidation error:" in capsys.readouterr().err

    rc_missing = consolidate_cli_main(
        [
            "--source", str(tmp_path / "does_not_exist"),
            "--out", str(tmp_path / "cli_missing_err"),
            "--verify-backends", "none",
        ]
    )
    assert rc_missing == 2
    assert "Consolidation error:" in capsys.readouterr().err

    rc_runtime = consolidate_cli_main(
        [
            "--source", str(resume_dir),
            "--out", str(tmp_path / "cli_runtime_err"),
            "--verify-backends", "none",
            "--swift-verify-cmd", f"{sys.executable} -c 'import sys; sys.exit(4)'",
        ]
    )
    assert rc_runtime == 1
    assert "Consolidation verification error:" in capsys.readouterr().err


def test_wall_clock_checkpoint_cadence_and_sigterm_flush(tmp_path: Path) -> None:
    """15-min wall-clock cadence triggers on_checkpoint before ckpt_every, and SIGTERM flushes immediately (#576)."""
    import signal
    import numpy as np
    from src.train.loop import TrainConfig, train
    from src.train.preemption import PreemptionGuard

    now = [0.0]

    def fake_clock() -> float:
        return now[0]

    guard = PreemptionGuard(
        heartbeat_path=tmp_path / "heartbeat.json",
        ckpt_every_minutes=15.0,
        install_signals=False,
        clock=fake_clock,
    )

    class _DummyLoader:
        seq_len = 4
        batch_size = 2

        def __len__(self):
            return 100

        def epoch(self, reseed=None, skip_batches=0):
            for i in range(100):
                if i < skip_batches:
                    continue
                x = np.full((2, 4), i, dtype=np.int32)
                yield x, x

    saved_steps: list[int] = []

    def _train_step(_model, _mbs, _lr):
        # Advance 10 minutes per optimizer step: step 2 crosses 15 min, step 3 gets SIGTERM
        now[0] += 600.0
        if len(saved_steps) == 1:
            guard._handle_signal(signal.SIGTERM, None)
        return {"loss": 1.0, "grad_norm": 0.5}

    tcfg = TrainConfig(
        total_steps=10,
        base_lr=1e-3,
        warmup_steps=1,
        grad_accum=1,
        ckpt_every=100,  # large step cadence so wall-clock cadence must fire first
        ckpt_every_minutes=15.0,
        log_every=1,
        eval_every=100,
        out_dir=str(tmp_path),
    )

    result = train(
        model=object(),
        train_loader=_DummyLoader(),
        cfg=tcfg,
        train_step=_train_step,
        on_checkpoint=lambda s, ds: saved_steps.append(s),
        stop_guard=guard,
    )

    assert result["stopped_early"] is True
    assert result["stop_reason"] == "signal:SIGTERM"
    # Step 2 saved via 15-min wall-clock timer (20m >= 15m); step 3 saved via SIGTERM
    assert saved_steps == [2, 3]
    hb = json.loads((tmp_path / "heartbeat.json").read_text(encoding="utf-8"))
    assert hb["status"] == "preempted"
    assert hb["stop_reason"] == "signal:SIGTERM"


def test_preemption_guard_periodic_lease_renewal_and_collective_fencing_error(tmp_path):
    """#621: PreemptionGuard renews fencing lease at ttl/3 and propagates FencingTokenError across ranks."""
    from src.ops.fleet import FencingTokenError

    for bad in (0.0, -10.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="lease_renew_interval_seconds"):
            PreemptionGuard(lease_renew_interval_seconds=bad, install_signals=False)

    now = [1000.0]
    renew_calls: list[float] = []

    def _renew_ok():
        renew_calls.append(now[0])

    guard = PreemptionGuard(
        heartbeat_path=tmp_path / "hb.json",
        lease_renew_fn=_renew_ok,
        lease_renew_interval_seconds=200.0,  # ttl=600 / 3
        install_signals=False,
        clock=lambda: now[0],
    )

    # Before ttl/3: neither heartbeat nor should_stop renews.
    now[0] += 199.0
    guard.heartbeat(step=1, tokens_seen=100, status="running")
    assert guard.should_stop() is False
    assert renew_calls == []

    # Reaching ttl/3 via running heartbeat renews once and resets timer.
    now[0] += 1.0
    guard.heartbeat(step=2, tokens_seen=200, status="running")
    assert renew_calls == [1200.0]
    assert guard.should_stop() is False
    assert renew_calls == [1200.0]

    # mark_lease_renewed() resets the interval (e.g. after checkpoint-time renewal).
    now[0] += 150.0
    guard.mark_lease_renewed()
    now[0] += 150.0
    assert guard.should_stop() is False
    assert renew_calls == [1200.0]

    # Reaching ttl/3 via should_stop() also renews even without a heartbeat.
    now[0] += 50.0
    assert guard.should_stop() is False
    assert renew_calls == [1200.0, 1550.0]

    # Non-running heartbeat (e.g. completed on primary in finally) never invokes collective renewal.
    now[0] += 500.0
    guard.heartbeat(step=3, tokens_seen=300, status="completed")
    assert renew_calls == [1200.0, 1550.0]

    # Collective FencingTokenError propagation: rank 0 raises FencingTokenError, peer raises RuntimeError.
    now_err = [2000.0]

    def _renew_fail():
        raise FencingTokenError("lease stolen by host-b")

    guard_r0 = PreemptionGuard(
        lease_renew_fn=_renew_fail,
        lease_renew_interval_seconds=100.0,
        install_signals=False,
        clock=lambda: now_err[0],
        distributed_reduce=lambda flag: flag,
    )
    now_err[0] += 100.0
    with pytest.raises(FencingTokenError, match="lease stolen"):
        guard_r0.maybe_renew_lease()

    # Peer rank sees distributed_reduce return True for both due and error flags.
    guard_r1 = PreemptionGuard(
        lease_renew_fn=lambda: None,
        lease_renew_interval_seconds=100.0,
        install_signals=False,
        clock=lambda: now_err[0],
        distributed_reduce=lambda _flag: True,
    )
    with pytest.raises(RuntimeError, match="periodic fencing lease renewal failed"):
        guard_r1.maybe_renew_lease()





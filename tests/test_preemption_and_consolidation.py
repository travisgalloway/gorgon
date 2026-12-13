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
            "--data-uri", "s3://monica-training/data/shards/",
            "--verify-manifest",
            "--total-tokens", "50000000000",
            "--ep-size", "4",
            "--lr-schedule", "wsd",
            "--decay-frac", "0.2",
            "--decay-shape", "cosine",
            "--freeze-router-bias-at-decay",
            "--init", str(tmp_path / "upcycled.safetensors"),
            "--r2-ckpt-uri", "s3://monica-training/ckpt/mvp/",
            "--max-budget-usd", "250.0",
            "--hourly-rate-usd", "9.96",
        ],
    )
    args = train_dist._parse_args()
    assert args.data_uri == "s3://monica-training/data/shards/"
    assert args.verify_manifest is True
    assert args.lr_schedule == "wsd"
    assert args.decay_shape == "cosine"
    assert args.freeze_router_bias_at_decay is True
    assert args.r2_ckpt_uri == "s3://monica-training/ckpt/mvp/"
    assert args.max_budget_usd == pytest.approx(250.0)
    assert args.hourly_rate_usd == pytest.approx(9.96)
    # _resolve_train_data_path picks shard dir when train.bin is absent, or train.bin when present
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    assert train_dist._resolve_train_data_path(shard_dir) == shard_dir
    (shard_dir / "train.bin").write_bytes(b"\x00\x00")
    assert train_dist._resolve_train_data_path(shard_dir) == shard_dir / "train.bin"


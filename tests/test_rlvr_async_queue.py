"""Tests for portable bounded async RLVR verifier queue (#533)."""

from __future__ import annotations

import threading
import time

import pytest

from src.train.async_rlvr import (
    AsyncRolloutTask,
    AsyncVerifierQueue,
    AsyncVerifierQueueConfig,
    derive_task_seed,
)


def _rlvr_worker_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name.startswith("rlvr-verifier-")]


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"max_queue_size": 0}, "max_queue_size"),
        ({"max_queue_size": -1}, "max_queue_size"),
        ({"max_queue_size": True}, "max_queue_size"),
        ({"num_workers": 0}, "num_workers"),
        ({"num_workers": -2}, "num_workers"),
        ({"num_workers": False}, "num_workers"),
        ({"max_staleness": -1}, "max_staleness"),
        ({"max_staleness": True}, "max_staleness"),
        ({"enqueue_timeout_s": 0.0}, "enqueue_timeout_s"),
        ({"enqueue_timeout_s": float("nan")}, "enqueue_timeout_s"),
        ({"shutdown_timeout_s": -1.0}, "shutdown_timeout_s"),
        ({"shutdown_timeout_s": float("inf")}, "shutdown_timeout_s"),
        ({"base_seed": True}, "base_seed"),
    ],
)
def test_invalid_queue_config_rejected_before_spawning_workers(kwargs, match):
    threads_before = set(threading.enumerate())
    with pytest.raises(ValueError, match=match):
        AsyncVerifierQueue(reward_fn=lambda c, r=None: 1.0, **kwargs)
    assert set(threading.enumerate()) == threads_before


def test_bounded_queue_enforces_backpressure():
    gate = threading.Event()
    worker_entered = threading.Event()

    def slow_reward(completion: str, reference=None) -> float:
        worker_entered.set()
        gate.wait(timeout=2.0)
        return 1.0

    cfg = AsyncVerifierQueueConfig(max_queue_size=2, num_workers=1, max_staleness=4)
    with AsyncVerifierQueue(reward_fn=slow_reward, config=cfg) as q:
        # Task 0 is picked up by the single worker and blocks on `gate`.
        assert q.submit(AsyncRolloutTask(step_idx=0, policy_version=0, completions=["a"])) is True
        assert worker_entered.wait(timeout=1.0)
        # Fill the bounded pending queue of size 2 with tasks 1 and 2.
        assert q.try_submit(AsyncRolloutTask(step_idx=1, policy_version=0, completions=["b"])) is True
        assert q.try_submit(AsyncRolloutTask(step_idx=2, policy_version=0, completions=["c"])) is True
        # Queue is now saturated: non-blocking and timed submits must reject cleanly.
        assert q.try_submit(AsyncRolloutTask(step_idx=3, policy_version=0, completions=["d"])) is False
        assert (
            q.submit(
                AsyncRolloutTask(step_idx=4, policy_version=0, completions=["e"]),
                block=True,
                timeout=0.05,
            )
            is False
        )
        t_mid = q.telemetry()
        assert t_mid["backpressure_events"] >= 2
        assert t_mid["max_queue_depth"] <= cfg.max_queue_size

        gate.set()
        got = []
        for _ in range(3):
            b = q.get_ready(current_policy_version=0, timeout=2.0)
            assert b is not None
            got.append(b.step_idx)
        assert sorted(got) == [0, 1, 2]

    t_end = q.telemetry()
    assert t_end["n_submitted"] == 3
    assert t_end["n_consumed"] == 3
    assert t_end["max_queue_depth"] <= cfg.max_queue_size


def test_policy_version_staleness_guard_drops_stale_batches():
    def fast_reward(completion: str, reference=None) -> float:
        return 1.0 if completion == reference else 0.0

    cfg = AsyncVerifierQueueConfig(max_queue_size=8, num_workers=2, max_staleness=1)
    with AsyncVerifierQueue(reward_fn=fast_reward, config=cfg) as q:
        # Submit batches at policy versions 0, 1, 2, 3
        for v in range(4):
            assert q.submit(
                AsyncRolloutTask(
                    step_idx=v,
                    policy_version=v,
                    completions=["ok", "bad"],
                    reference="ok",
                )
            )
        # Wait until all 4 are verified into the ready queue
        deadline = time.monotonic() + 2.0
        while q.telemetry()["n_completed"] < 4 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert q.telemetry()["n_completed"] == 4

        # Trainer is now at policy_version=3 with max_staleness=1:
        # versions 0 (staleness 3) and 1 (staleness 2) MUST be dropped;
        # versions 2 (staleness 1) and 3 (staleness 0) MUST be yielded.
        fresh = q.drain_ready(current_policy_version=3)
        versions = sorted(b.policy_version for b in fresh)
        assert versions == [2, 3]
        for b in fresh:
            assert 0 <= (3 - b.policy_version) <= cfg.max_staleness
            assert b.rewards == [1.0, 0.0]

        t = q.telemetry()
        assert t["n_dropped_stale"] == 2
        assert t["n_consumed"] == 2
        assert t["max_observed_staleness"] == 1
        assert t["in_flight"] == 0


def test_deterministic_per_task_seeding_invariant_to_worker_completion_order():
    # Higher-latency earlier tasks finish AFTER later tasks under 4 workers.
    def variable_latency_reward(completion: str, reference=None) -> float:
        idx = int(completion)
        time.sleep(0.03 * (5 - idx))
        return float(idx)

    seeds_seq: dict[int, int] = {}
    with AsyncVerifierQueue(
        reward_fn=lambda c, r=None: float(c),
        max_queue_size=8,
        num_workers=1,
        max_staleness=10,
        base_seed=42,
    ) as q1:
        for i in range(6):
            q1.submit(AsyncRolloutTask(step_idx=i, policy_version=0, completions=[str(i)], task_id=f"p{i}"))
        for _ in range(6):
            b = q1.get_ready(current_policy_version=0, timeout=2.0)
            assert b is not None
            seeds_seq[b.step_idx] = b.seed

    seeds_par: dict[int, int] = {}
    completion_order: list[int] = []
    with AsyncVerifierQueue(
        reward_fn=variable_latency_reward,
        max_queue_size=8,
        num_workers=4,
        max_staleness=10,
        base_seed=42,
    ) as q4:
        for i in range(6):
            q4.submit(AsyncRolloutTask(step_idx=i, policy_version=0, completions=[str(i)], task_id=f"p{i}"))
        for _ in range(6):
            b = q4.get_ready(current_policy_version=0, timeout=3.0)
            assert b is not None
            seeds_par[b.step_idx] = b.seed
            completion_order.append(b.step_idx)

    assert seeds_par == seeds_seq
    for i in range(6):
        assert seeds_par[i] == derive_task_seed(42, i, f"p{i}")
    # Seeds across distinct tasks should be distinct
    assert len(set(seeds_par.values())) == 6
    # Confirm out-of-order completion occurred in the parallel run
    assert completion_order != [0, 1, 2, 3, 4, 5]


def test_verifier_exception_is_isolated_and_workers_continue():
    def flaky_reward(completion: str, reference=None) -> float:
        if completion == "boom":
            raise RuntimeError("sandbox exploded")
        return 1.0

    with AsyncVerifierQueue(reward_fn=flaky_reward, max_queue_size=4, num_workers=2) as q:
        q.submit(AsyncRolloutTask(step_idx=0, policy_version=0, completions=["boom"]))
        q.submit(AsyncRolloutTask(step_idx=1, policy_version=0, completions=["ok", "ok"]))

        results = {}
        for _ in range(2):
            b = q.get_ready(current_policy_version=0, timeout=2.0)
            assert b is not None
            results[b.step_idx] = b

        assert isinstance(results[0].error, RuntimeError)
        assert "sandbox exploded" in str(results[0].error)
        assert results[0].rewards == []
        assert results[1].error is None
        assert results[1].rewards == [1.0, 1.0]
        assert q.telemetry()["n_errors"] == 1


def test_context_manager_teardown_joins_all_workers_and_is_idempotent():
    before = len(_rlvr_worker_threads())

    # Normal exit
    q = AsyncVerifierQueue(reward_fn=lambda c, r=None: 1.0, max_queue_size=4, num_workers=3)
    with q:
        q.submit(AsyncRolloutTask(step_idx=0, policy_version=0, completions=["x"]))
        b = q.get_ready(current_policy_version=0, timeout=2.0)
        assert b is not None
    assert q.closed is True
    assert len(_rlvr_worker_threads()) == before
    # Idempotent double-close
    q.close()
    assert q.closed is True
    with pytest.raises(RuntimeError, match="closed"):
        q.submit(AsyncRolloutTask(step_idx=1, policy_version=0, completions=["y"]))

    # Exception exit inside context manager (even with saturated queues)
    with pytest.raises(ValueError, match="caller failure"):
        with AsyncVerifierQueue(
            reward_fn=lambda c, r=None: 1.0, max_queue_size=2, num_workers=2
        ) as q_err:
            q_err.submit(AsyncRolloutTask(step_idx=0, policy_version=0, completions=["x"]))
            raise ValueError("caller failure")
    assert len(_rlvr_worker_threads()) == before


def test_rlvr_cli_async_queue_tis_router_drift_and_r3_kl_delta_e2e(tmp_path):
    """Backend-guarded E2E CLI test for scripts/rlvr.py with async queue, TIS, and router drift (#533)."""
    import importlib.util
    import json
    import subprocess
    import sys
    from pathlib import Path

    if importlib.util.find_spec("mlx") is None and importlib.util.find_spec("torch") is None:
        pytest.skip("test requires either mlx or torch backend")

    from src.model.backend import get_backend
    from src.model.blocks import load_config

    repo_root = Path(__file__).resolve().parents[1]
    cfg_path = repo_root / "config" / "toy-moe.yaml"
    cfg = load_config(str(cfg_path))
    backend = get_backend()
    model = backend.model_cls(cfg)

    init_path = tmp_path / "init.safetensors"
    model.save(str(init_path))

    problems_path = tmp_path / "problems.jsonl"
    problems_path.write_text(
        '{"id": "p0", "prompt": "Calculate 2 + 2", "answer": "4"}\n'
        '{"id": "p1", "prompt": "Calculate 3 + 5", "answer": "8"}\n',
        encoding="utf-8",
    )

    out_dir = tmp_path / "rlvr_async_out"
    cmd = [
        sys.executable,
        str(repo_root / "scripts" / "rlvr.py"),
        "--config", str(cfg_path),
        "--init", str(init_path),
        "--problems", str(problems_path),
        "--reward", "math",
        "--steps", "3",
        "--group-size", "4",
        "--verifier-workers", "2",
        "--async-verifier-queue",
        "--async-queue-size", "4",
        "--max-staleness", "2",
        "--use-gspo",
        "--use-r3",
        "--use-tis",
        "--tis-cap", "2.0",
        "--track-router-drift",
        "--measure-r3-kl-delta",
        "--log-every", "1",
        "--byte-fallback",
        "--max-new-tokens", "6",
        "--out", str(out_dir),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(repo_root))
    assert res.returncode == 0, f"rlvr async failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert (out_dir / "weights.safetensors").exists()
    assert (out_dir / "telemetry.json").exists()

    telemetry = json.loads((out_dir / "telemetry.json").read_text(encoding="utf-8"))
    assert "async_queue" in telemetry
    aq = telemetry["async_queue"]
    assert aq["n_submitted"] == 3
    assert aq["n_completed"] == 3
    assert aq["max_queue_depth"] <= 4
    assert aq["n_errors"] == 0

    grpo = telemetry["grpo"]
    assert grpo["use_tis"] is True
    assert grpo["tis_cap"] == pytest.approx(2.0)
    assert "tis_mean_weight" in grpo and grpo["tis_max_weight"] <= 2.0 + 1e-5
    assert "tis_ess" in grpo and grpo["tis_ess"] > 0.0
    assert grpo["track_router_drift"] is True
    assert "router_agreement_pct" in grpo and 0.0 <= grpo["router_agreement_pct"] <= 100.0
    assert "router_exact_match_pct" in grpo and 0.0 <= grpo["router_exact_match_pct"] <= 100.0
    assert "router_agreement_per_layer" in grpo and len(grpo["router_agreement_per_layer"]) > 0
    assert "train_rollout_kl_with_r3" in grpo
    assert "train_rollout_kl_no_r3" in grpo
    assert "r3_kl_delta" in grpo
    assert "router_agree" in res.stdout
    assert "r3_kl_delta" in res.stdout


def test_close_unblocks_blocked_submit_and_full_result_queue_without_deadlock():
    """Adversarial concurrency stress: close() during blocked submit() and full _ready queue."""
    before = len(_rlvr_worker_threads())

    # Case A: close() called while submit(block=True, timeout=10.0) is blocked on full _pending.
    gate = threading.Event()
    entered = threading.Event()

    def slow_reward(completion: str, reference=None) -> float:
        entered.set()
        gate.wait(timeout=2.0)
        return 1.0

    cfg_a = AsyncVerifierQueueConfig(
        max_queue_size=1, num_workers=1, max_staleness=1, shutdown_timeout_s=1.0
    )
    q_a = AsyncVerifierQueue(reward_fn=slow_reward, config=cfg_a)
    try:
        assert q_a.submit(AsyncRolloutTask(step_idx=0, policy_version=0, completions=["a"])) is True
        assert entered.wait(timeout=1.0)
        assert q_a.submit(AsyncRolloutTask(step_idx=1, policy_version=0, completions=["b"])) is True

        submit_outcome: list[tuple] = []

        def blocked_submitter() -> None:
            t0 = time.monotonic()
            try:
                res = q_a.submit(
                    AsyncRolloutTask(step_idx=2, policy_version=0, completions=["c"]),
                    block=True,
                    timeout=10.0,
                )
                submit_outcome.append(("returned", res, time.monotonic() - t0))
            except Exception as exc:
                submit_outcome.append(("raised", type(exc), str(exc), time.monotonic() - t0))

        t_sub = threading.Thread(target=blocked_submitter)
        t_sub.start()
        time.sleep(0.08)

        gate.set()
        t_close0 = time.monotonic()
        q_a.close()
        close_elapsed = time.monotonic() - t_close0
        t_sub.join(timeout=2.0)

        assert not t_sub.is_alive(), "blocked submit() hung after close()"
        assert close_elapsed < 1.0
        assert len(submit_outcome) == 1
        assert submit_outcome[0][0] == "raised"
        assert submit_outcome[0][1] is RuntimeError
        assert "closed" in submit_outcome[0][2].lower()
        assert submit_outcome[0][3] < 1.0
        assert q_a.telemetry()["n_submitted"] == 2
    finally:
        gate.set()
        q_a.close()
    assert len(_rlvr_worker_threads()) == before

    # Case B: close() called while multiple workers are blocked pushing to a full _ready queue.
    cfg_b = AsyncVerifierQueueConfig(
        max_queue_size=1, num_workers=3, max_staleness=2, shutdown_timeout_s=1.0
    )
    q_b = AsyncVerifierQueue(reward_fn=lambda c, r=None: 1.0, config=cfg_b)
    try:
        # Submit 4 tasks without draining _ready (capacity 1) so workers block on _ready.put()
        submitted = 0
        for i in range(4):
            if q_b.submit(
                AsyncRolloutTask(step_idx=i, policy_version=0, completions=[str(i)]),
                block=True,
                timeout=0.2,
            ):
                submitted += 1
        assert submitted >= 2
        # Give workers time to complete and block on full _ready queue
        deadline = time.monotonic() + 1.0
        while q_b.telemetry()["n_completed"] < 2 and time.monotonic() < deadline:
            time.sleep(0.01)

        t_close0 = time.monotonic()
        q_b.close()
        assert (time.monotonic() - t_close0) < 1.0
    finally:
        q_b.close()
    assert len(_rlvr_worker_threads()) == before


def test_staleness_boundary_exact_and_negative_never_leak():
    """Verify exact boundary v_now - v_rollout == max_staleness is accepted while > max_staleness and < 0 drop."""
    cfg = AsyncVerifierQueueConfig(max_queue_size=8, num_workers=2, max_staleness=2)
    with AsyncVerifierQueue(reward_fn=lambda c, r=None: 1.0, config=cfg) as q:
        # Policy versions: 0 (stale by 3), 1 (exact boundary stale by 2), 2 (stale by 1),
        # 3 (fresh, stale by 0), 4 (future, negative staleness -1)
        for idx, v in enumerate([0, 1, 2, 3, 4]):
            assert q.submit(AsyncRolloutTask(step_idx=idx, policy_version=v, completions=["x"]))

        deadline = time.monotonic() + 2.0
        while q.telemetry()["n_completed"] < 5 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert q.telemetry()["n_completed"] == 5

        got = q.drain_ready(current_policy_version=3)
        versions = sorted(b.policy_version for b in got)
        assert versions == [1, 2, 3]
        for b in got:
            assert 0 <= (3 - b.policy_version) <= cfg.max_staleness
        t = q.telemetry()
        assert t["n_dropped_stale"] == 2
        assert t["n_consumed"] == 3
        assert t["in_flight"] == 0


def test_rlvr_inprocess_async_queue_zero_leaked_threads_and_finite_telemetry(tmp_path):
    """Run scripts/rlvr.py::main in-process with async queue + TIS + R3 + router drift and assert 0 leaked threads."""
    import importlib.util
    import json
    import math
    from pathlib import Path

    if importlib.util.find_spec("mlx") is None and importlib.util.find_spec("torch") is None:
        pytest.skip("test requires either mlx or torch backend")

    import scripts.rlvr as rlvr_mod
    from src.model.backend import get_backend
    from src.model.blocks import load_config

    before = len(_rlvr_worker_threads())
    repo_root = Path(__file__).resolve().parents[1]
    cfg_path = repo_root / "config" / "toy-moe.yaml"
    cfg = load_config(str(cfg_path))
    backend = get_backend()
    model = backend.model_cls(cfg)

    init_path = tmp_path / "init.safetensors"
    model.save(str(init_path))
    problems_path = tmp_path / "problems.jsonl"
    problems_path.write_text(
        '{"id": "p0", "prompt": "1 + 1", "answer": "2"}\n'
        '{"id": "p1", "prompt": "2 + 3", "answer": "5"}\n',
        encoding="utf-8",
    )
    out_dir = tmp_path / "inproc_out"

    rlvr_mod.main([
        "--config", str(cfg_path),
        "--init", str(init_path),
        "--problems", str(problems_path),
        "--reward", "math",
        "--steps", "3",
        "--group-size", "4",
        "--verifier-workers", "2",
        "--async-verifier-queue",
        "--async-queue-size", "4",
        "--max-staleness", "1",
        "--use-gspo",
        "--use-r3",
        "--use-tis",
        "--tis-cap", "2.0",
        "--track-router-drift",
        "--measure-r3-kl-delta",
        "--log-every", "1",
        "--byte-fallback",
        "--max-new-tokens", "5",
        "--out", str(out_dir),
    ])

    assert len(_rlvr_worker_threads()) == before
    telemetry = json.loads((out_dir / "telemetry.json").read_text(encoding="utf-8"))
    grpo = telemetry["grpo"]
    for key in (
        "router_agreement_pct",
        "router_exact_match_pct",
        "r3_kl_delta",
        "train_rollout_kl_with_r3",
        "train_rollout_kl_no_r3",
        "tis_mean_weight",
        "tis_max_weight",
        "tis_trunc_frac",
        "tis_ess",
    ):
        assert key in grpo and math.isfinite(grpo[key]), f"missing or non-finite {key}: {grpo.get(key)}"
    assert telemetry["async_queue"]["closed"] is False or telemetry["async_queue"]["n_submitted"] == 3
    assert telemetry["async_queue"]["n_submitted"] == 3
    assert telemetry["async_queue"]["n_errors"] == 0


def test_concurrent_submit_and_get_ready_in_flight_returns_to_zero():
    """Verify _in_flight accounting returns to 0 under concurrent producer/consumer submit() + get_ready()."""
    n_tasks = 120
    cfg = AsyncVerifierQueueConfig(max_queue_size=8, num_workers=4, max_staleness=1)
    consumed: list[int] = []
    producer_done = threading.Event()
    observed_negative = False

    with AsyncVerifierQueue(reward_fn=lambda c, r=None: 1.0, config=cfg) as q:
        def producer() -> None:
            for i in range(n_tasks):
                # Mix fresh (policy_version=2) and stale (policy_version=0) tasks
                # so both decrement paths in get_ready() are exercised concurrently.
                pv = 2 if (i % 4 != 0) else 0
                task = AsyncRolloutTask(step_idx=i, policy_version=pv, completions=["x"])
                while not q.submit(task, block=True, timeout=0.05):
                    pass
            producer_done.set()

        def consumer() -> None:
            nonlocal observed_negative
            while True:
                if q.in_flight < 0:
                    observed_negative = True
                b = q.get_ready(current_policy_version=2, block=True, timeout=0.02)
                if b is not None:
                    consumed.append(b.step_idx)
                elif producer_done.is_set() and q.in_flight == 0:
                    # One final non-blocking check after producer finished and in_flight hit 0.
                    tail = q.get_ready(current_policy_version=2, block=False)
                    if tail is not None:
                        consumed.append(tail.step_idx)
                    else:
                        break

        t_prod = threading.Thread(target=producer)
        t_cons = threading.Thread(target=consumer)
        t_prod.start()
        t_cons.start()
        t_prod.join(timeout=10.0)
        t_cons.join(timeout=10.0)
        assert not t_prod.is_alive(), "producer hung"
        assert not t_cons.is_alive(), "consumer hung"

        t = q.telemetry()
        assert not observed_negative
        assert t["n_submitted"] == n_tasks
        assert t["n_consumed"] + t["n_dropped_stale"] == n_tasks
        assert len(consumed) == t["n_consumed"]
        assert t["n_dropped_stale"] == n_tasks // 4
        assert q.in_flight == 0
        assert t["in_flight"] == 0


def test_block_true_zero_timeout_performs_single_non_blocking_attempt():
    """Verify block=True, timeout=0.0 matches queue.Queue single non-blocking attempt semantics."""
    gate = threading.Event()
    entered = threading.Event()

    def gated_reward(completion: str, reference=None) -> float:
        entered.set()
        gate.wait(timeout=2.0)
        return 1.0

    cfg = AsyncVerifierQueueConfig(max_queue_size=1, num_workers=1, max_staleness=2)
    with AsyncVerifierQueue(reward_fn=gated_reward, config=cfg) as q:
        # Empty ready queue: get_ready(block=True, timeout=0.0) returns None immediately.
        assert q.get_ready(current_policy_version=0, block=True, timeout=0.0) is None

        # Pending queue has space: submit(block=True, timeout=0.0) succeeds.
        assert q.submit(
            AsyncRolloutTask(step_idx=0, policy_version=0, completions=["a"]),
            block=True,
            timeout=0.0,
        ) is True
        assert entered.wait(timeout=1.0)

        # Fill the 1-slot pending queue with block=True, timeout=0.0.
        assert q.submit(
            AsyncRolloutTask(step_idx=1, policy_version=0, completions=["b"]),
            block=True,
            timeout=0.0,
        ) is True

        # Pending queue is now full: submit(block=True, timeout=0.0) returns False and counts backpressure.
        bp_before = q.telemetry()["backpressure_events"]
        assert q.submit(
            AsyncRolloutTask(step_idx=2, policy_version=0, completions=["c"]),
            block=True,
            timeout=0.0,
        ) is False
        assert q.telemetry()["backpressure_events"] == bp_before + 1

        # Release worker and wait until the first batch is in _ready.
        gate.set()
        deadline = time.monotonic() + 2.0
        while q.telemetry()["ready_depth"] < 1 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert q.telemetry()["ready_depth"] == 1

        # Ready queue is populated: get_ready(block=True, timeout=0.0) returns ready batch immediately.
        b0 = q.get_ready(current_policy_version=0, block=True, timeout=0.0)
        assert b0 is not None

        # Wait for the second batch to land in _ready (capacity 1) and fetch with timeout=0.0.
        deadline = time.monotonic() + 2.0
        while q.telemetry()["ready_depth"] < 1 and time.monotonic() < deadline:
            time.sleep(0.01)
        b1 = q.get_ready(current_policy_version=0, block=True, timeout=0.0)
        assert b1 is not None
        assert sorted([b0.step_idx, b1.step_idx]) == [0, 1]
        assert q.get_ready(current_policy_version=0, block=True, timeout=0.0) is None
        assert q.in_flight == 0


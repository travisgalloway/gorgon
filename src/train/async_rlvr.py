"""Bounded asynchronous rollout & verifier worker queue for RLVR (#533).

Portable stdlib + numpy module (ABOVE THE SEAM — zero `mlx`, `torch`, or `bitsandbytes`
imports; registered in `tests/test_import_guard.py::PORTABLE_MODULES`).

Borrows the decoupled TransferQueue / Orchestrator overlap pattern from `verl`/`AReaL`/`prime-rl`
without introducing Ray, vLLM, or multi-node RPC:
- Bounded submission and result queues (`queue.Queue(maxsize=max_queue_size)`) enforce
  deterministic backpressure when CPU/IO-bound verifiers (Docker sandboxes, `src/lsp/`
  diagnostics, AST mutation testing) saturate.
- Policy-version staleness guard drops verified batches where
  `current_policy_version - task.policy_version > max_staleness` before returning to the
  trainer, tracking `n_dropped_stale`.
- Deterministic per-task seeding (`derive_task_seed`) depends only on `(base_seed, step_idx,
  task_id)` and is invariant to worker thread scheduling or completion order.
- Per-task exception isolation ensures a failing verifier call never crashes or deadlocks
  background worker threads.
- Context-manager teardown cleanly joins all worker threads with bounded shutdown timeout
  and is idempotent on repeated `close()` calls.
"""

from __future__ import annotations

import hashlib
import math
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

_STOP = object()


def derive_task_seed(base_seed: int, step_idx: int, task_id: Optional[str] = None) -> int:
    """Derive a deterministic 31-bit non-negative seed for one rollout verification task.

    Depends strictly on `(base_seed, step_idx, task_id)` so the derived seed is completely
    invariant to worker thread scheduling, concurrency level, or completion order.
    """
    if isinstance(base_seed, bool) or not isinstance(base_seed, int):
        raise ValueError(f"base_seed must be an integer, got {base_seed!r}")
    if isinstance(step_idx, bool) or not isinstance(step_idx, int) or step_idx < 0:
        raise ValueError(f"step_idx must be a non-negative integer, got {step_idx!r}")
    key = f"{base_seed}:{step_idx}:{'' if task_id is None else str(task_id)}".encode("utf-8")
    digest = hashlib.sha256(key).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFFFFFF


@dataclass(frozen=True)
class AsyncVerifierQueueConfig:
    """Validated configuration for `AsyncVerifierQueue` (#533)."""

    max_queue_size: int = 8
    num_workers: int = 4
    max_staleness: int = 1
    enqueue_timeout_s: float = 30.0
    shutdown_timeout_s: float = 5.0
    base_seed: int = 0

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if isinstance(self.max_queue_size, bool) or not isinstance(self.max_queue_size, int) or self.max_queue_size < 1:
            raise ValueError(f"max_queue_size must be an integer >= 1, got {self.max_queue_size!r}")
        if isinstance(self.num_workers, bool) or not isinstance(self.num_workers, int) or self.num_workers < 1:
            raise ValueError(f"num_workers must be an integer >= 1, got {self.num_workers!r}")
        if isinstance(self.max_staleness, bool) or not isinstance(self.max_staleness, int) or self.max_staleness < 0:
            raise ValueError(f"max_staleness must be an integer >= 0, got {self.max_staleness!r}")
        if (
            isinstance(self.enqueue_timeout_s, bool)
            or not isinstance(self.enqueue_timeout_s, (int, float))
            or not math.isfinite(self.enqueue_timeout_s)
            or self.enqueue_timeout_s <= 0.0
        ):
            raise ValueError(
                f"enqueue_timeout_s must be finite and > 0.0, got {self.enqueue_timeout_s!r}"
            )
        if (
            isinstance(self.shutdown_timeout_s, bool)
            or not isinstance(self.shutdown_timeout_s, (int, float))
            or not math.isfinite(self.shutdown_timeout_s)
            or self.shutdown_timeout_s <= 0.0
        ):
            raise ValueError(
                f"shutdown_timeout_s must be finite and > 0.0, got {self.shutdown_timeout_s!r}"
            )
        if isinstance(self.base_seed, bool) or not isinstance(self.base_seed, int):
            raise ValueError(f"base_seed must be an integer, got {self.base_seed!r}")


@dataclass
class AsyncRolloutTask:
    """One rollout group queued for asynchronous background verification (#533)."""

    step_idx: int
    policy_version: int
    completions: Sequence[str]
    reference: Optional[str] = None
    reward_fn: Optional[Callable[..., float]] = None
    payload: Any = None
    task_id: Optional[str] = None
    seed: Optional[int] = None
    submitted_at: float = field(default_factory=time.monotonic)


@dataclass
class VerifiedRolloutBatch:
    """Verified rollout group produced by a background verifier worker (#533)."""

    task: AsyncRolloutTask
    rewards: List[float]
    seed: int
    verify_wall_s: float
    completed_at: float
    error: Optional[BaseException] = None

    @property
    def policy_version(self) -> int:
        return self.task.policy_version

    @property
    def step_idx(self) -> int:
        return self.task.step_idx

    @property
    def payload(self) -> Any:
        return self.task.payload


class AsyncVerifierQueue:
    """Bounded stdlib-only worker pool overlapping rollout verification with GPU updates (#533)."""

    def __init__(
        self,
        reward_fn: Optional[Callable[..., float]] = None,
        config: Optional[AsyncVerifierQueueConfig] = None,
        *,
        max_queue_size: Optional[int] = None,
        num_workers: Optional[int] = None,
        max_staleness: Optional[int] = None,
        enqueue_timeout_s: Optional[float] = None,
        shutdown_timeout_s: Optional[float] = None,
        base_seed: Optional[int] = None,
    ) -> None:
        base_cfg = config if config is not None else AsyncVerifierQueueConfig()
        self.config = AsyncVerifierQueueConfig(
            max_queue_size=base_cfg.max_queue_size if max_queue_size is None else max_queue_size,
            num_workers=base_cfg.num_workers if num_workers is None else num_workers,
            max_staleness=base_cfg.max_staleness if max_staleness is None else max_staleness,
            enqueue_timeout_s=base_cfg.enqueue_timeout_s if enqueue_timeout_s is None else enqueue_timeout_s,
            shutdown_timeout_s=base_cfg.shutdown_timeout_s if shutdown_timeout_s is None else shutdown_timeout_s,
            base_seed=base_cfg.base_seed if base_seed is None else base_seed,
        )
        self._default_reward_fn = reward_fn
        self._pending: queue.Queue = queue.Queue(maxsize=self.config.max_queue_size)
        self._ready: queue.Queue = queue.Queue(maxsize=self.config.max_queue_size)
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._closed = False

        # Telemetry counters (protected by self._lock)
        self._n_submitted = 0
        self._n_completed = 0
        self._n_consumed = 0
        self._n_dropped_stale = 0
        self._n_errors = 0
        self._backpressure_events = 0
        self._max_queue_depth = 0
        self._max_observed_staleness = 0
        self._in_flight = 0
        self._total_verify_wall_s = 0.0

        self._workers: List[threading.Thread] = []
        for idx in range(self.config.num_workers):
            t = threading.Thread(
                target=self._worker_loop,
                name=f"rlvr-verifier-{idx}",
                daemon=True,
            )
            t.start()
            self._workers.append(t)

    def __enter__(self) -> AsyncVerifierQueue:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    @property
    def in_flight(self) -> int:
        with self._lock:
            return max(0, self._in_flight)

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    def _score_task(self, task: AsyncRolloutTask) -> List[float]:
        fn = task.reward_fn if task.reward_fn is not None else self._default_reward_fn
        if fn is None:
            raise ValueError(
                "No reward_fn configured on AsyncVerifierQueue or AsyncRolloutTask"
            )
        return [float(fn(c, task.reference)) for c in task.completions]

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                item = self._pending.get(timeout=0.05)
            except queue.Empty:
                continue
            if item is _STOP:
                return
            task: AsyncRolloutTask = item
            task_seed = (
                task.seed
                if task.seed is not None
                else derive_task_seed(self.config.base_seed, task.step_idx, task.task_id)
            )
            t0 = time.monotonic()
            rewards: List[float] = []
            err: Optional[BaseException] = None
            try:
                rewards = self._score_task(task)
            except Exception as exc:
                err = exc
            elapsed = time.monotonic() - t0
            completed_at = time.monotonic()
            batch = VerifiedRolloutBatch(
                task=task,
                rewards=rewards,
                seed=task_seed,
                verify_wall_s=elapsed,
                completed_at=completed_at,
                error=err,
            )
            with self._lock:
                self._n_completed += 1
                self._total_verify_wall_s += elapsed
                if err is not None:
                    self._n_errors += 1

            # Put into bounded result queue without deadlocking during close()
            while not self._stop_event.is_set():
                try:
                    self._ready.put(batch, timeout=0.05)
                    break
                except queue.Full:
                    continue

    def submit(
        self,
        task: AsyncRolloutTask,
        *,
        block: bool = True,
        timeout: Optional[float] = None,
    ) -> bool:
        """Enqueue a rollout group for background verification.

        Returns `True` if accepted, or `False` if rejected due to backpressure
        (`block=False` on full queue or `timeout` expired).
        """
        with self._lock:
            if self._closed or self._stop_event.is_set():
                raise RuntimeError("Cannot submit to a closed AsyncVerifierQueue")

        if task.seed is None:
            task.seed = derive_task_seed(self.config.base_seed, task.step_idx, task.task_id)

        if not block:
            try:
                self._pending.put_nowait(task)
            except queue.Full:
                with self._lock:
                    self._backpressure_events += 1
                    self._max_queue_depth = max(self._max_queue_depth, self.config.max_queue_size)
                return False
        else:
            effective_timeout = (
                self.config.enqueue_timeout_s if timeout is None else float(timeout)
            )
            if not math.isfinite(effective_timeout) or effective_timeout < 0.0:
                raise ValueError(
                    f"timeout must be finite and >= 0.0, got {effective_timeout!r}"
                )
            if effective_timeout == 0.0:
                try:
                    self._pending.put_nowait(task)
                except queue.Full:
                    with self._lock:
                        self._backpressure_events += 1
                        self._max_queue_depth = max(
                            self._max_queue_depth, self.config.max_queue_size
                        )
                    return False
            else:
                deadline = time.monotonic() + effective_timeout
                counted_bp = False
                while True:
                    if self._stop_event.is_set() or self._closed:
                        raise RuntimeError("Cannot submit to a closed AsyncVerifierQueue")
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        if not counted_bp:
                            with self._lock:
                                self._backpressure_events += 1
                                self._max_queue_depth = max(
                                    self._max_queue_depth, self.config.max_queue_size
                                )
                        return False
                    wait_s = min(remaining, 0.05)
                    try:
                        self._pending.put(task, block=True, timeout=wait_s)
                        break
                    except queue.Full:
                        if not counted_bp:
                            with self._lock:
                                self._backpressure_events += 1
                                self._max_queue_depth = max(
                                    self._max_queue_depth, self.config.max_queue_size
                                )
                            counted_bp = True
                        continue

        depth = min(self._pending.qsize(), self.config.max_queue_size)
        with self._lock:
            if self._closed or self._stop_event.is_set():
                # close() raced with put(); discard pending items and reject cleanly.
                while True:
                    try:
                        self._pending.get_nowait()
                    except queue.Empty:
                        break
                raise RuntimeError("Cannot submit to a closed AsyncVerifierQueue")
            self._n_submitted += 1
            self._in_flight += 1
            if depth > self._max_queue_depth:
                self._max_queue_depth = depth
        return True

    def try_submit(self, task: AsyncRolloutTask) -> bool:
        """Non-blocking submit; returns `False` and increments `backpressure_events` if full."""
        return self.submit(task, block=False)

    def get_ready(
        self,
        current_policy_version: int,
        *,
        block: bool = True,
        timeout: Optional[float] = None,
    ) -> Optional[VerifiedRolloutBatch]:
        """Return the next verified batch within `max_staleness` of `current_policy_version`.

        Any verified batch with `current_policy_version - task.policy_version > max_staleness`
        is dropped before returning, incrementing `n_dropped_stale`.
        Returns `None` if no fresh verified batch is available within `timeout`.
        """
        if block and timeout is not None:
            effective_timeout: Optional[float] = float(timeout)
            if not math.isfinite(effective_timeout) or effective_timeout < 0.0:
                raise ValueError(
                    f"timeout must be finite and >= 0.0, got {effective_timeout!r}"
                )
        else:
            effective_timeout = None

        non_blocking = (not block) or (effective_timeout == 0.0)
        deadline = (
            None
            if (non_blocking or effective_timeout is None)
            else time.monotonic() + effective_timeout
        )
        while True:
            if non_blocking:
                try:
                    batch: VerifiedRolloutBatch = self._ready.get_nowait()
                except queue.Empty:
                    return None
            else:
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        return None
                    wait_s = min(remaining, 0.05)
                else:
                    wait_s = 0.05
                try:
                    batch = self._ready.get(block=True, timeout=wait_s)
                except queue.Empty:
                    if self._stop_event.is_set() and self._ready.empty():
                        return None
                    if deadline is not None and time.monotonic() >= deadline:
                        return None
                    continue

            staleness = int(current_policy_version) - int(batch.task.policy_version)
            if staleness < 0 or staleness > self.config.max_staleness:
                with self._lock:
                    self._n_dropped_stale += 1
                    self._in_flight -= 1
                continue

            with self._lock:
                self._n_consumed += 1
                self._in_flight -= 1
                if staleness > self._max_observed_staleness:
                    self._max_observed_staleness = staleness
            return batch

    def drain_ready(self, current_policy_version: int) -> List[VerifiedRolloutBatch]:
        """Non-blocking drain of all currently ready non-stale verified batches."""
        batches: List[VerifiedRolloutBatch] = []
        while True:
            batch = self.get_ready(current_policy_version, block=False)
            if batch is None:
                break
            batches.append(batch)
        return batches

    def telemetry(self) -> Dict[str, Any]:
        """Return a snapshot of queue depth, backpressure, staleness, and timing metrics."""
        with self._lock:
            n_comp = self._n_completed
            return {
                "max_queue_size": self.config.max_queue_size,
                "num_workers": self.config.num_workers,
                "max_staleness": self.config.max_staleness,
                "n_submitted": self._n_submitted,
                "n_completed": n_comp,
                "n_consumed": self._n_consumed,
                "n_dropped_stale": self._n_dropped_stale,
                "n_errors": self._n_errors,
                "backpressure_events": self._backpressure_events,
                "max_queue_depth": self._max_queue_depth,
                "max_observed_staleness": self._max_observed_staleness,
                "in_flight": max(0, self._in_flight),
                "pending_depth": self._pending.qsize(),
                "ready_depth": self._ready.qsize(),
                "total_verify_wall_s": float(self._total_verify_wall_s),
                "mean_verify_wall_s": (
                    float(self._total_verify_wall_s / n_comp) if n_comp > 0 else 0.0
                ),
                "closed": self._closed,
            }

    def close(self, *, timeout: Optional[float] = None) -> None:
        """Signal workers to stop, drain queues to prevent deadlocks, and join all threads."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._stop_event.set()

        # Drain both queues so any worker blocked on _ready.put() or _pending.get() wakes up.
        for q in (self._pending, self._ready):
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break

        for _ in self._workers:
            try:
                self._pending.put_nowait(_STOP)
            except queue.Full:
                break

        join_budget = (
            self.config.shutdown_timeout_s if timeout is None else max(0.0, float(timeout))
        )
        deadline = time.monotonic() + join_budget
        for worker in self._workers:
            remaining = max(0.0, deadline - time.monotonic())
            worker.join(timeout=remaining)

"""Cooperative preemption, lifecycle heartbeat, and budget guard (#431).

ABOVE THE SEAM — pure stdlib, zero `mlx`/`torch` imports.

Used by `src/train/loop.py` and `scripts/train_dist.py` to:
  1. Catch `SIGTERM` / `SIGINT` during spot-instance preemption so the training loop
     finishes the current optimizer step, saves an emergency checkpoint, flushes R2
     sync, and exits cleanly with zero lost progress.
  2. Emit atomic JSON heartbeat files (`heartbeat.json`) with step, tokens, elapsed
     wall time, and estimated cumulative cost.
  3. Enforce `max_budget_usd` and `max_runtime_seconds` guard limits.
"""

from __future__ import annotations

import json
import math
import os
import signal
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-hb-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


class PreemptionGuard:
    """Cooperative signal + wall-time + USD budget guard with atomic heartbeats.

    Can be used as a context manager (`with PreemptionGuard(...) as guard:`) so original
    process signal handlers are cleanly restored on exit.
    """

    def __init__(
        self,
        *,
        heartbeat_path: Optional[Path | str] = None,
        heartbeat_uri: Optional[str] = None,
        heartbeat_upload_fn: Optional[Callable[[dict, str], Any]] = None,
        sync_status_fn: Optional[Callable[[], dict]] = None,
        max_budget_usd: Optional[float] = None,
        hourly_rate_usd: float = 0.0,
        max_runtime_seconds: Optional[float] = None,
        ckpt_every_minutes: Optional[float] = None,
        lease_renew_fn: Optional[Callable[[], Any]] = None,
        lease_renew_interval_seconds: Optional[float] = None,
        install_signals: bool = True,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
        distributed_reduce: Optional[Callable[[bool], bool]] = None,
    ) -> None:
        if max_budget_usd is not None and (
            isinstance(max_budget_usd, bool)
            or not math.isfinite(float(max_budget_usd))
            or float(max_budget_usd) <= 0.0
        ):
            raise ValueError(f"max_budget_usd must be finite and > 0, got {max_budget_usd}")
        if (
            isinstance(hourly_rate_usd, bool)
            or not math.isfinite(float(hourly_rate_usd))
            or float(hourly_rate_usd) < 0.0
        ):
            raise ValueError(f"hourly_rate_usd must be finite and >= 0, got {hourly_rate_usd}")
        if max_budget_usd is not None and float(hourly_rate_usd) <= 0.0:
            raise ValueError("max_budget_usd requires hourly_rate_usd > 0")
        if max_runtime_seconds is not None and (
            isinstance(max_runtime_seconds, bool)
            or not math.isfinite(float(max_runtime_seconds))
            or float(max_runtime_seconds) <= 0.0
        ):
            raise ValueError(
                f"max_runtime_seconds must be finite and > 0, got {max_runtime_seconds}"
            )
        if ckpt_every_minutes is not None and (
            isinstance(ckpt_every_minutes, bool)
            or not math.isfinite(float(ckpt_every_minutes))
            or float(ckpt_every_minutes) <= 0.0
        ):
            raise ValueError(
                f"ckpt_every_minutes must be finite and > 0, got {ckpt_every_minutes}"
            )
        if lease_renew_interval_seconds is not None and (
            isinstance(lease_renew_interval_seconds, bool)
            or not math.isfinite(float(lease_renew_interval_seconds))
            or float(lease_renew_interval_seconds) <= 0.0
        ):
            raise ValueError(
                "lease_renew_interval_seconds must be finite and > 0, "
                f"got {lease_renew_interval_seconds}"
            )

        self.heartbeat_path = Path(heartbeat_path) if heartbeat_path is not None else None
        self.heartbeat_uri = str(heartbeat_uri) if heartbeat_uri else None
        self._heartbeat_upload_fn = heartbeat_upload_fn
        self._sync_status_fn = sync_status_fn
        self.last_remote_heartbeat_error: Optional[str] = None
        self.max_budget_usd = float(max_budget_usd) if max_budget_usd is not None else None
        self.hourly_rate_usd = float(hourly_rate_usd)
        self.max_runtime_seconds = (
            float(max_runtime_seconds) if max_runtime_seconds is not None else None
        )
        self.ckpt_every_minutes = (
            float(ckpt_every_minutes) if ckpt_every_minutes is not None else None
        )
        self._lease_renew_fn = lease_renew_fn
        self._lease_renew_interval_seconds = (
            float(lease_renew_interval_seconds)
            if lease_renew_interval_seconds is not None
            else None
        )
        self._install_signals = bool(install_signals)
        self._clock = clock
        self._wall_clock = wall_clock
        self._distributed_reduce = distributed_reduce
        self._start_mono = self._clock()
        self._last_ckpt_mono = self._start_mono
        self._last_lease_renew_mono = self._start_mono
        self._lock = threading.Lock()
        self._stop_requested = False
        self._stop_reason: Optional[str] = None
        # Lock-free slot written only by _handle_signal on the main thread (never acquires _lock).
        self._signal_reason: Optional[str] = None
        self._prev_handlers: dict[int, Any] = {}

    @property
    def stop_reason(self) -> Optional[str]:
        sig_reason = self._signal_reason
        with self._lock:
            if self._stop_reason is None and sig_reason is not None:
                self._stop_requested = True
                self._stop_reason = sig_reason
            return self._stop_reason

    def elapsed_seconds(self) -> float:
        return max(0.0, self._clock() - self._start_mono)

    def should_checkpoint_now(self) -> bool:
        """Return True when wall-clock time since the last checkpoint reaches `ckpt_every_minutes`."""
        if self.ckpt_every_minutes is None:
            return False
        local_due = (self._clock() - self._last_ckpt_mono) >= (self.ckpt_every_minutes * 60.0)
        if self._distributed_reduce is not None:
            return bool(self._distributed_reduce(local_due))
        return local_due

    def mark_checkpoint_committed(self) -> None:
        """Record that an atomic checkpoint was just committed."""
        self._last_ckpt_mono = self._clock()

    def mark_lease_renewed(self) -> None:
        """Record that the fencing lease was just renewed."""
        self._last_lease_renew_mono = self._clock()

    def maybe_renew_lease(self) -> bool:
        """Renew the fencing lease when `lease_renew_interval_seconds` has elapsed.

        Collective-safe across multi-rank training: reduces the due flag and any
        rank-0 renewal error (such as `FencingTokenError`) across all ranks via
        `distributed_reduce` so peer ranks fail fast instead of deadlocking.
        """
        if self._lease_renew_fn is None or self._lease_renew_interval_seconds is None:
            return False
        due_local = (self._clock() - self._last_lease_renew_mono) >= self._lease_renew_interval_seconds
        due = (
            bool(self._distributed_reduce(due_local))
            if self._distributed_reduce is not None
            else due_local
        )
        if not due:
            return False
        renew_err: Optional[BaseException] = None
        try:
            self._lease_renew_fn()
        except BaseException as exc:  # noqa: BLE001
            renew_err = exc
        failed = (
            bool(self._distributed_reduce(renew_err is not None))
            if self._distributed_reduce is not None
            else (renew_err is not None)
        )
        if failed:
            if renew_err is not None:
                raise renew_err
            raise RuntimeError("Rank 0 periodic fencing lease renewal failed")
        self._last_lease_renew_mono = self._clock()
        return True

    def estimated_cost_usd(self) -> float:
        return (self.elapsed_seconds() / 3600.0) * self.hourly_rate_usd

    def request_stop(self, reason: str) -> None:
        """Record a stop request (e.g. from a signal handler or external controller)."""
        with self._lock:
            if not self._stop_requested:
                self._stop_requested = True
                self._stop_reason = reason

    def _handle_signal(self, signum: int, _frame: Any) -> None:
        try:
            name = signal.Signals(signum).name
        except ValueError:
            name = str(signum)
        # Lock-free assignment prevents main-thread self-deadlock if signal interrupts _lock.
        if self._signal_reason is None:
            self._signal_reason = f"signal:{name}"

    def install(self) -> None:
        """Install SIGTERM and SIGINT handlers when running on the main thread."""
        if not self._install_signals:
            return
        if threading.current_thread() is not threading.main_thread():
            return
        for sig in (signal.SIGTERM, signal.SIGINT):
            if sig not in self._prev_handlers:
                self._prev_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, self._handle_signal)

    def uninstall(self) -> None:
        """Restore any previously installed signal handlers."""
        if threading.current_thread() is not threading.main_thread():
            return
        for sig, prev in list(self._prev_handlers.items()):
            signal.signal(sig, prev)
            self._prev_handlers.pop(sig, None)

    def should_stop(self) -> bool:
        """Return True if a signal, runtime limit, or USD budget limit triggered.

        When `distributed_reduce` is supplied (multi-rank training), reduces the local
        stop flag across all ranks so every rank stops on the exact same step before
        entering collective checkpointing.
        """
        self.maybe_renew_lease()
        sig_reason = self._signal_reason
        with self._lock:
            if not self._stop_requested and sig_reason is not None:
                self._stop_requested = True
                self._stop_reason = sig_reason
            local_stop = self._stop_requested
            if not local_stop:
                elapsed = self.elapsed_seconds()
                if self.max_runtime_seconds is not None and elapsed >= self.max_runtime_seconds:
                    self._stop_requested = True
                    self._stop_reason = "runtime_limit"
                    local_stop = True
                elif (
                    self.max_budget_usd is not None
                    and self.hourly_rate_usd > 0.0
                    and self.estimated_cost_usd() >= self.max_budget_usd
                ):
                    self._stop_requested = True
                    self._stop_reason = "budget_limit"
                    local_stop = True

        if self._distributed_reduce is not None:
            global_stop = bool(self._distributed_reduce(local_stop))
            if global_stop and not local_stop:
                self.request_stop("peer_rank_stop")
            return global_stop
        return local_stop

    def heartbeat(
        self,
        *,
        step: int,
        tokens_seen: int,
        status: str = "running",
        extra: Optional[dict] = None,
    ) -> dict:
        """Build and atomically write a lifecycle heartbeat locally and (optionally) to R2."""
        elapsed = self.elapsed_seconds()
        cost = self.estimated_cost_usd()
        payload: dict[str, Any] = {
            "status": status,
            "step": int(step),
            "tokens_seen": int(tokens_seen),
            "elapsed_seconds": round(elapsed, 3),
            "elapsed_hours": round(elapsed / 3600.0, 6),
            "estimated_cost_usd": round(cost, 6),
            "timestamp": self._wall_clock(),
            "stop_reason": self.stop_reason,
        }
        if self.max_budget_usd is not None:
            payload["budget_remaining_usd"] = round(max(0.0, self.max_budget_usd - cost), 6)
        if self._sync_status_fn is not None:
            payload["r2_sync"] = self._sync_status_fn()
        if extra:
            payload.update(extra)
        if self.heartbeat_path is not None:
            _atomic_write_json(self.heartbeat_path, payload)
        if self.heartbeat_uri is not None:
            try:
                upload_fn = self._heartbeat_upload_fn
                if upload_fn is None:
                    from ..data.r2_sync import upload_json_atomic
                    upload_fn = upload_json_atomic
                upload_fn(payload, self.heartbeat_uri)
                self.last_remote_heartbeat_error = None
            except Exception as exc:  # noqa: BLE001
                self.last_remote_heartbeat_error = f"{type(exc).__name__}: {exc}"
        if status == "running":
            self.maybe_renew_lease()
        return payload

    def __enter__(self) -> "PreemptionGuard":
        self.install()
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.uninstall()

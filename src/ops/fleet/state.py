"""Durable R2-backed fleet state schema and atomic state store (#623).

Persists `fleet_state.json` atomically to R2 (or local/file:// fsspec URIs) so the
preemptible fleet runner can recover idempotently from `SIGKILL` or controller restarts
with monotonic USD spend tracking, 72h host quarantine, and advisor audit logging.

ABOVE THE SEAM — no `mlx`, `torch`, `bitsandbytes`, `fla`, or `triton` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import json
import math
import time
from typing import Any, Mapping, Optional

from src.data.r2_sync import read_json_if_exists, upload_json_atomic

FLEET_STATE_VERSION = 1
DEFAULT_STATE_FILENAME = "fleet_state.json"
DEFAULT_QUARANTINE_HOURS = 72.0


class FleetPhase(str, Enum):
    """Lifecycle phases for the preemptible GPU fleet runner."""

    IDLE = "IDLE"
    PROVISIONING = "PROVISIONING"
    PREFLIGHT = "PREFLIGHT"
    SYNCING_DATA = "SYNCING_DATA"
    TRAINING = "TRAINING"
    DRAINING = "DRAINING"
    COMPLETED = "COMPLETED"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"
    HALTED = "HALTED"


TERMINAL_PHASES: frozenset[FleetPhase] = frozenset(
    {
        FleetPhase.COMPLETED,
        FleetPhase.BUDGET_EXHAUSTED,
        FleetPhase.HALTED,
    }
)

ALLOWED_TRANSITIONS: dict[FleetPhase, frozenset[FleetPhase]] = {
    FleetPhase.IDLE: frozenset(
        {
            FleetPhase.PROVISIONING,
            FleetPhase.PREFLIGHT,
            FleetPhase.SYNCING_DATA,
            FleetPhase.TRAINING,
            FleetPhase.COMPLETED,
            FleetPhase.BUDGET_EXHAUSTED,
            FleetPhase.HALTED,
        }
    ),
    FleetPhase.PROVISIONING: frozenset(
        {
            FleetPhase.PROVISIONING,
            FleetPhase.PREFLIGHT,
            FleetPhase.BUDGET_EXHAUSTED,
            FleetPhase.HALTED,
        }
    ),
    FleetPhase.PREFLIGHT: frozenset(
        {
            FleetPhase.SYNCING_DATA,
            FleetPhase.PROVISIONING,
            FleetPhase.BUDGET_EXHAUSTED,
            FleetPhase.HALTED,
        }
    ),
    FleetPhase.SYNCING_DATA: frozenset(
        {
            FleetPhase.TRAINING,
            FleetPhase.PROVISIONING,
            FleetPhase.BUDGET_EXHAUSTED,
            FleetPhase.HALTED,
        }
    ),
    FleetPhase.TRAINING: frozenset(
        {
            FleetPhase.DRAINING,
            FleetPhase.PROVISIONING,
            FleetPhase.COMPLETED,
            FleetPhase.BUDGET_EXHAUSTED,
            FleetPhase.HALTED,
        }
    ),
    FleetPhase.DRAINING: frozenset(
        {
            FleetPhase.COMPLETED,
            FleetPhase.BUDGET_EXHAUSTED,
            FleetPhase.HALTED,
        }
    ),
    FleetPhase.COMPLETED: frozenset(),
    FleetPhase.BUDGET_EXHAUSTED: frozenset(),
    FleetPhase.HALTED: frozenset(),
}


class InvalidTransitionError(ValueError):
    """Raised when attempting an illegal fleet state-machine transition."""


def _require_non_empty_str(data: Mapping[str, Any], key: str) -> str:
    val = data.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"invalid {key}: {val!r}")
    return val


def _require_finite_float(data: Mapping[str, Any], key: str, *, min_value: Optional[float] = None) -> float:
    raw = data.get(key)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"invalid {key}: {raw!r}")
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"non-finite {key}: {raw!r}")
    if min_value is not None and val < min_value:
        raise ValueError(f"{key} must be >= {min_value}, got {val}")
    return val


def _optional_finite_float(data: Mapping[str, Any], key: str, *, min_value: Optional[float] = None) -> Optional[float]:
    raw = data.get(key)
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"invalid {key}: {raw!r}")
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"non-finite {key}: {raw!r}")
    if min_value is not None and val < min_value:
        raise ValueError(f"{key} must be >= {min_value}, got {val}")
    return val


def _require_int(data: Mapping[str, Any], key: str, *, min_value: int = 0) -> int:
    raw = data.get(key)
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"invalid {key}: {raw!r}")
    if raw < min_value:
        raise ValueError(f"{key} must be >= {min_value}, got {raw}")
    return raw


def _optional_int(data: Mapping[str, Any], key: str, *, min_value: int = 0) -> Optional[int]:
    raw = data.get(key)
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"invalid {key}: {raw!r}")
    if raw < min_value:
        raise ValueError(f"{key} must be >= {min_value}, got {raw}")
    return raw


def _validate_finite_float(name: str, value: float, *, min_value: Optional[float] = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be finite, got {value!r}")
    val = float(value)
    if min_value is not None and val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {val}")
    return val


@dataclass
class ActiveHostRecord:
    """Metadata for the currently active provisioned cloud GPU host."""

    provider: str
    instance_id: str
    name: str
    machine_id: str
    gpu_type: str
    gpu_count: int
    sku_key: str
    hourly_rate_usd: float
    started_at: float
    billed_usd: float = 0.0
    fencing_token: Optional[int] = None
    owner_id: Optional[str] = None
    ssh_host: Optional[str] = None
    ssh_port: Optional[int] = None
    ssh_user: str = "root"
    training_started_at: Optional[float] = None
    last_heartbeat_at: Optional[float] = None
    step_start: int = 0
    launch_flags: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.provider, str) or not self.provider.strip():
            raise ValueError(f"provider must be non-empty, got {self.provider!r}")
        if not isinstance(self.instance_id, str) or not self.instance_id.strip():
            raise ValueError(f"instance_id must be non-empty, got {self.instance_id!r}")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"name must be non-empty, got {self.name!r}")
        if not isinstance(self.machine_id, str) or not self.machine_id.strip():
            raise ValueError(f"machine_id must be non-empty, got {self.machine_id!r}")
        if isinstance(self.gpu_count, bool) or self.gpu_count < 1:
            raise ValueError(f"gpu_count must be >= 1, got {self.gpu_count!r}")
        self.hourly_rate_usd = _validate_finite_float("hourly_rate_usd", self.hourly_rate_usd, min_value=0.0)
        self.started_at = _validate_finite_float("started_at", self.started_at, min_value=0.0)
        self.billed_usd = _validate_finite_float("billed_usd", self.billed_usd, min_value=0.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": str(self.provider),
            "instance_id": str(self.instance_id),
            "name": str(self.name),
            "machine_id": str(self.machine_id),
            "gpu_type": str(self.gpu_type),
            "gpu_count": int(self.gpu_count),
            "sku_key": str(self.sku_key),
            "hourly_rate_usd": float(self.hourly_rate_usd),
            "started_at": float(self.started_at),
            "billed_usd": float(self.billed_usd),
            "fencing_token": int(self.fencing_token) if self.fencing_token is not None else None,
            "owner_id": str(self.owner_id) if self.owner_id is not None else None,
            "ssh_host": str(self.ssh_host) if self.ssh_host is not None else None,
            "ssh_port": int(self.ssh_port) if self.ssh_port is not None else None,
            "ssh_user": str(self.ssh_user),
            "training_started_at": (
                float(self.training_started_at) if self.training_started_at is not None else None
            ),
            "last_heartbeat_at": (
                float(self.last_heartbeat_at) if self.last_heartbeat_at is not None else None
            ),
            "step_start": int(self.step_start),
            "launch_flags": dict(self.launch_flags),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ActiveHostRecord":
        if not isinstance(data, Mapping):
            raise ValueError(f"active_host must be a JSON object, got {type(data).__name__}")
        raw_flags = data.get("launch_flags") or {}
        if not isinstance(raw_flags, Mapping):
            raise ValueError("active_host.launch_flags must be a JSON object")
        return cls(
            provider=_require_non_empty_str(data, "provider"),
            instance_id=_require_non_empty_str(data, "instance_id"),
            name=_require_non_empty_str(data, "name"),
            machine_id=_require_non_empty_str(data, "machine_id"),
            gpu_type=_require_non_empty_str(data, "gpu_type"),
            gpu_count=_require_int(data, "gpu_count", min_value=1),
            sku_key=_require_non_empty_str(data, "sku_key"),
            hourly_rate_usd=_require_finite_float(data, "hourly_rate_usd", min_value=0.0),
            started_at=_require_finite_float(data, "started_at", min_value=0.0),
            billed_usd=_require_finite_float(data, "billed_usd", min_value=0.0),
            fencing_token=_optional_int(data, "fencing_token", min_value=1),
            owner_id=str(data["owner_id"]) if data.get("owner_id") is not None else None,
            ssh_host=str(data["ssh_host"]) if data.get("ssh_host") is not None else None,
            ssh_port=_optional_int(data, "ssh_port", min_value=1),
            ssh_user=str(data.get("ssh_user") or "root"),
            training_started_at=_optional_finite_float(data, "training_started_at", min_value=0.0),
            last_heartbeat_at=_optional_finite_float(data, "last_heartbeat_at", min_value=0.0),
            step_start=_require_int({"step_start": data.get("step_start", 0)}, "step_start", min_value=0),
            launch_flags=dict(raw_flags),
        )


@dataclass(frozen=True)
class HostHistoryEntry:
    """Completed or terminated host record persisted in `fleet_state.json`."""

    provider: str
    instance_id: str
    machine_id: str
    sku_key: str
    started_at: float
    ended_at: float
    billed_usd: float
    exit_reason: str
    step_start: int = 0
    step_end: int = 0
    measured_tok_per_sec: Optional[float] = None
    fencing_token: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": str(self.provider),
            "instance_id": str(self.instance_id),
            "machine_id": str(self.machine_id),
            "sku_key": str(self.sku_key),
            "started_at": float(self.started_at),
            "ended_at": float(self.ended_at),
            "billed_usd": float(self.billed_usd),
            "exit_reason": str(self.exit_reason),
            "step_start": int(self.step_start),
            "step_end": int(self.step_end),
            "measured_tok_per_sec": (
                float(self.measured_tok_per_sec) if self.measured_tok_per_sec is not None else None
            ),
            "fencing_token": int(self.fencing_token) if self.fencing_token is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "HostHistoryEntry":
        if not isinstance(data, Mapping):
            raise ValueError(f"host_history entry must be a JSON object, got {type(data).__name__}")
        return cls(
            provider=_require_non_empty_str(data, "provider"),
            instance_id=_require_non_empty_str(data, "instance_id"),
            machine_id=_require_non_empty_str(data, "machine_id"),
            sku_key=_require_non_empty_str(data, "sku_key"),
            started_at=_require_finite_float(data, "started_at", min_value=0.0),
            ended_at=_require_finite_float(data, "ended_at", min_value=0.0),
            billed_usd=_require_finite_float(data, "billed_usd", min_value=0.0),
            exit_reason=_require_non_empty_str(data, "exit_reason"),
            step_start=_require_int({"step_start": data.get("step_start", 0)}, "step_start", min_value=0),
            step_end=_require_int({"step_end": data.get("step_end", 0)}, "step_end", min_value=0),
            measured_tok_per_sec=_optional_finite_float(data, "measured_tok_per_sec", min_value=0.0),
            fencing_token=_optional_int(data, "fencing_token", min_value=1),
        )


@dataclass(frozen=True)
class QuarantineEntry:
    """72-hour (configurable) host quarantine entry keyed by `(provider, machine_id)`."""

    provider: str
    machine_id: str
    reason: str
    quarantined_at: float
    expires_at: float

    @property
    def key(self) -> tuple[str, str]:
        return (self.provider.strip().lower(), self.machine_id.strip())

    def is_expired(self, now: float) -> bool:
        return float(now) >= float(self.expires_at)

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": str(self.provider).strip().lower(),
            "machine_id": str(self.machine_id).strip(),
            "reason": str(self.reason),
            "quarantined_at": float(self.quarantined_at),
            "expires_at": float(self.expires_at),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "QuarantineEntry":
        if not isinstance(data, Mapping):
            raise ValueError(f"quarantine entry must be a JSON object, got {type(data).__name__}")
        return cls(
            provider=_require_non_empty_str(data, "provider").strip().lower(),
            machine_id=_require_non_empty_str(data, "machine_id").strip(),
            reason=_require_non_empty_str(data, "reason"),
            quarantined_at=_require_finite_float(data, "quarantined_at", min_value=0.0),
            expires_at=_require_finite_float(data, "expires_at", min_value=0.0),
        )


@dataclass(frozen=True)
class AdvisorAuditEntry:
    """Immutable audit record of every bounded escalation advisor decision."""

    timestamp: float
    trigger: str
    action: str
    rationale: str
    invoked_model: Optional[str] = None
    payload: dict[str, Any] = field(default_factory=dict)
    fallback: bool = False
    fallback_reason: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": float(self.timestamp),
            "trigger": str(self.trigger),
            "action": str(self.action),
            "rationale": str(self.rationale),
            "invoked_model": str(self.invoked_model) if self.invoked_model is not None else None,
            "payload": dict(self.payload),
            "fallback": bool(self.fallback),
            "fallback_reason": str(self.fallback_reason) if self.fallback_reason is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AdvisorAuditEntry":
        if not isinstance(data, Mapping):
            raise ValueError(f"advisor_audit_log entry must be a JSON object, got {type(data).__name__}")
        raw_payload = data.get("payload") or {}
        if not isinstance(raw_payload, Mapping):
            raise ValueError("advisor_audit_log.payload must be a JSON object")
        return cls(
            timestamp=_require_finite_float(data, "timestamp", min_value=0.0),
            trigger=_require_non_empty_str(data, "trigger"),
            action=_require_non_empty_str(data, "action"),
            rationale=str(data.get("rationale") or ""),
            invoked_model=str(data["invoked_model"]) if data.get("invoked_model") is not None else None,
            payload=dict(raw_payload),
            fallback=bool(data.get("fallback", False)),
            fallback_reason=(
                str(data["fallback_reason"]) if data.get("fallback_reason") is not None else None
            ),
        )


@dataclass
class FleetState:
    """Durable state of a preemptible multi-provider fleet training run."""

    run_id: str
    phase: FleetPhase = FleetPhase.IDLE
    cumulative_usd: float = 0.0
    step: int = 0
    tokens_seen: int = 0
    attempt: int = 0
    crash_streak: int = 0
    active_host: Optional[ActiveHostRecord] = None
    host_history: list[HostHistoryEntry] = field(default_factory=list)
    quarantine: list[QuarantineEntry] = field(default_factory=list)
    advisor_audit_log: list[AdvisorAuditEntry] = field(default_factory=list)
    sku_throughput_priors: dict[str, float] = field(default_factory=dict)
    launch_flags: dict[str, Any] = field(default_factory=dict)
    last_commit_id: Optional[str] = None
    halt_reason: Optional[str] = None
    updated_at: float = 0.0
    version: int = FLEET_STATE_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.run_id, str) or not self.run_id.strip():
            raise ValueError(f"run_id must be non-empty, got {self.run_id!r}")
        if not isinstance(self.phase, FleetPhase):
            self.phase = FleetPhase(str(self.phase))
        self.cumulative_usd = _validate_finite_float("cumulative_usd", self.cumulative_usd, min_value=0.0)
        self.updated_at = _validate_finite_float("updated_at", self.updated_at, min_value=0.0)
        if isinstance(self.step, bool) or self.step < 0:
            raise ValueError(f"step must be >= 0, got {self.step!r}")
        if isinstance(self.tokens_seen, bool) or self.tokens_seen < 0:
            raise ValueError(f"tokens_seen must be >= 0, got {self.tokens_seen!r}")
        if isinstance(self.attempt, bool) or self.attempt < 0:
            raise ValueError(f"attempt must be >= 0, got {self.attempt!r}")
        if isinstance(self.crash_streak, bool) or self.crash_streak < 0:
            raise ValueError(f"crash_streak must be >= 0, got {self.crash_streak!r}")

    def is_terminal(self) -> bool:
        """Return True when the fleet run is in a terminal phase."""
        return self.phase in TERMINAL_PHASES

    def transition(
        self,
        target: FleetPhase,
        *,
        now: Optional[float] = None,
        halt_reason: Optional[str] = None,
    ) -> None:
        """Validate and apply a phase transition."""
        if not isinstance(target, FleetPhase):
            target = FleetPhase(str(target))
        allowed = ALLOWED_TRANSITIONS.get(self.phase, frozenset())
        if target not in allowed:
            raise InvalidTransitionError(
                f"Illegal fleet state transition: {self.phase.value} -> {target.value}"
            )
        self.phase = target
        if halt_reason is not None:
            self.halt_reason = str(halt_reason)
        if now is not None:
            self.updated_at = _validate_finite_float("now", now, min_value=0.0)

    def accrue_active_host_spend(self, now: float) -> float:
        """Monotonically bill elapsed spend for `active_host` into `cumulative_usd`.

        Returns the non-negative USD delta added to `cumulative_usd`.
        """
        ts = _validate_finite_float("now", now, min_value=0.0)
        if self.active_host is None:
            return 0.0
        elapsed_s = max(0.0, ts - self.active_host.started_at)
        elapsed_usd = (elapsed_s / 3600.0) * self.active_host.hourly_rate_usd
        new_billed = max(self.active_host.billed_usd, elapsed_usd)
        delta = max(0.0, new_billed - self.active_host.billed_usd)
        self.active_host.billed_usd = new_billed
        self.cumulative_usd = self.cumulative_usd + delta
        self.updated_at = max(self.updated_at, ts)
        return delta

    def prune_expired_quarantine(self, now: float) -> int:
        """Remove expired quarantine entries and return the number removed."""
        ts = _validate_finite_float("now", now, min_value=0.0)
        before = len(self.quarantine)
        self.quarantine = [entry for entry in self.quarantine if not entry.is_expired(ts)]
        return before - len(self.quarantine)

    def add_quarantine(
        self,
        provider: str,
        machine_id: str,
        reason: str,
        *,
        now: float,
        duration_seconds: float = DEFAULT_QUARANTINE_HOURS * 3600.0,
    ) -> QuarantineEntry:
        """Quarantine `(provider, machine_id)` until `now + duration_seconds`."""
        ts = _validate_finite_float("now", now, min_value=0.0)
        dur = _validate_finite_float("duration_seconds", duration_seconds, min_value=0.0)
        entry = QuarantineEntry(
            provider=provider.strip().lower(),
            machine_id=machine_id.strip(),
            reason=str(reason),
            quarantined_at=ts,
            expires_at=ts + dur,
        )
        key = entry.key
        self.quarantine = [q for q in self.quarantine if q.key != key and not q.is_expired(ts)]
        self.quarantine.append(entry)
        return entry

    def active_quarantine_keys(self, now: float) -> set[tuple[str, str]]:
        """Return active (non-expired) `(provider, machine_id)` quarantine keys."""
        ts = _validate_finite_float("now", now, min_value=0.0)
        return {q.key for q in self.quarantine if not q.is_expired(ts)}

    def is_quarantined(self, provider: str, machine_id: str, *, now: float) -> bool:
        """Return True if `(provider, machine_id)` is currently quarantined."""
        return (provider.strip().lower(), machine_id.strip()) in self.active_quarantine_keys(now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": int(self.version),
            "run_id": str(self.run_id),
            "phase": self.phase.value,
            "cumulative_usd": float(self.cumulative_usd),
            "step": int(self.step),
            "tokens_seen": int(self.tokens_seen),
            "attempt": int(self.attempt),
            "crash_streak": int(self.crash_streak),
            "active_host": self.active_host.to_dict() if self.active_host is not None else None,
            "host_history": [entry.to_dict() for entry in self.host_history],
            "quarantine": [entry.to_dict() for entry in self.quarantine],
            "advisor_audit_log": [entry.to_dict() for entry in self.advisor_audit_log],
            "sku_throughput_priors": {
                str(k): _validate_finite_float(f"sku_throughput_priors[{k!r}]", v, min_value=0.0)
                for k, v in sorted(self.sku_throughput_priors.items())
            },
            "launch_flags": dict(self.launch_flags),
            "last_commit_id": str(self.last_commit_id) if self.last_commit_id is not None else None,
            "halt_reason": str(self.halt_reason) if self.halt_reason is not None else None,
            "updated_at": float(self.updated_at),
        }

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        """Serialize state to strict RFC 8259 JSON (rejecting NaN/Infinity)."""
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FleetState":
        if not isinstance(data, Mapping):
            raise ValueError(f"fleet state must be a JSON object, got {type(data).__name__}")
        version = data.get("version", FLEET_STATE_VERSION)
        if isinstance(version, bool) or not isinstance(version, int) or version != FLEET_STATE_VERSION:
            raise ValueError(
                f"unsupported fleet state version {version!r} (expected {FLEET_STATE_VERSION})"
            )
        raw_phase = _require_non_empty_str(data, "phase")
        try:
            phase = FleetPhase(raw_phase)
        except ValueError as exc:
            raise ValueError(f"unknown fleet phase: {raw_phase!r}") from exc

        raw_active = data.get("active_host")
        active_host = ActiveHostRecord.from_dict(raw_active) if raw_active is not None else None

        raw_history = data.get("host_history") or []
        if not isinstance(raw_history, list):
            raise ValueError("host_history must be a JSON list")
        host_history = [HostHistoryEntry.from_dict(item) for item in raw_history]

        raw_quarantine = data.get("quarantine") or []
        if not isinstance(raw_quarantine, list):
            raise ValueError("quarantine must be a JSON list")
        quarantine = [QuarantineEntry.from_dict(item) for item in raw_quarantine]

        raw_audit = data.get("advisor_audit_log") or []
        if not isinstance(raw_audit, list):
            raise ValueError("advisor_audit_log must be a JSON list")
        advisor_audit_log = [AdvisorAuditEntry.from_dict(item) for item in raw_audit]

        raw_priors = data.get("sku_throughput_priors") or {}
        if not isinstance(raw_priors, Mapping):
            raise ValueError("sku_throughput_priors must be a JSON object")
        priors: dict[str, float] = {}
        for k, v in raw_priors.items():
            priors[str(k)] = _validate_finite_float(f"sku_throughput_priors[{k!r}]", v, min_value=0.0)

        raw_flags = data.get("launch_flags") or {}
        if not isinstance(raw_flags, Mapping):
            raise ValueError("launch_flags must be a JSON object")

        return cls(
            version=version,
            run_id=_require_non_empty_str(data, "run_id"),
            phase=phase,
            cumulative_usd=_require_finite_float(data, "cumulative_usd", min_value=0.0),
            step=_require_int({"step": data.get("step", 0)}, "step", min_value=0),
            tokens_seen=_require_int({"tokens_seen": data.get("tokens_seen", 0)}, "tokens_seen", min_value=0),
            attempt=_require_int({"attempt": data.get("attempt", 0)}, "attempt", min_value=0),
            crash_streak=_require_int({"crash_streak": data.get("crash_streak", 0)}, "crash_streak", min_value=0),
            active_host=active_host,
            host_history=host_history,
            quarantine=quarantine,
            advisor_audit_log=advisor_audit_log,
            sku_throughput_priors=priors,
            launch_flags=dict(raw_flags),
            last_commit_id=str(data["last_commit_id"]) if data.get("last_commit_id") is not None else None,
            halt_reason=str(data["halt_reason"]) if data.get("halt_reason") is not None else None,
            updated_at=_require_finite_float(
                {"updated_at": data.get("updated_at", 0.0)}, "updated_at", min_value=0.0
            ),
        )


class FleetStateStore:
    """Atomic R2/fsspec store for `<state_uri>/fleet_state.json`."""

    def __init__(
        self,
        state_uri: str,
        *,
        state_filename: str = DEFAULT_STATE_FILENAME,
        clock: Any = time.time,
    ) -> None:
        if not isinstance(state_uri, str) or not state_uri.strip():
            raise ValueError("state_uri must be a non-empty URI")
        cleaned = state_uri.strip().rstrip("/")
        if cleaned.endswith(".json"):
            self.state_uri = cleaned
        else:
            if not isinstance(state_filename, str) or not state_filename.strip() or "/" in state_filename:
                raise ValueError(f"invalid state_filename: {state_filename!r}")
            self.state_uri = f"{cleaned}/{state_filename}"
        self._clock = clock

    def load(self) -> Optional[FleetState]:
        """Load `fleet_state.json` if present, or return `None`."""
        data = read_json_if_exists(self.state_uri)
        if data is None:
            return None
        return FleetState.from_dict(data)

    def save(self, state: FleetState) -> str:
        """Validate strict RFC 8259 JSON and atomically persist `fleet_state.json`."""
        payload = state.to_dict()
        # Strict RFC 8259 check before upload (rejects NaN/Infinity).
        json.dumps(payload, allow_nan=False)
        return upload_json_atomic(payload, self.state_uri)

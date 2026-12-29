"""Crash-safe preemptible GPU fleet runner state machine (#623).

Orchestrates multi-provider provisioning (`#614`), single-writer R2 fencing leases
(`#621`), 15-second GPU pre-flight gating (`#622`), R2 heartbeat staleness monitoring,
hard USD budget enforcement, and bounded Gemini escalation.

ABOVE THE SEAM — no `mlx`, `torch`, `bitsandbytes`, `fla`, or `triton` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import re
import shlex
import subprocess
import time
from typing import Any, Callable, Mapping, Optional, Protocol, runtime_checkable

from src.data.r2_sync import read_json_if_exists
from src.ops.cloud.models import (
    INACTIVE_INSTANCE_STATUSES,
    InstanceInfo,
    InstanceSpec,
)
from src.ops.cloud.protocol import ComputeProvider

from .advisor import (
    AdvisorAction,
    EscalationAdvisor,
    WHITELISTED_LAUNCH_FLAGS,
    should_escalate,
)
from .lease import DEFAULT_LEASE_TTL_SECONDS, FencingTokenError, LeaseConflictError, R2FencingLease
from .preflight import PreflightFailureCode, PreflightVerdict
from .scheduler import (
    FleetScheduler,
    extract_machine_id,
    sku_key_for_offer,
    update_sku_prior,
)
from .state import (
    ActiveHostRecord,
    DEFAULT_QUARANTINE_HOURS,
    FleetPhase,
    FleetState,
    FleetStateStore,
    HostHistoryEntry,
)

DEFAULT_HEARTBEAT_TIMEOUT_SECONDS = 20.0 * 60.0  # 20 minutes
_COMMIT_ID_RE = re.compile(r"^commit-\d+-\d+$")


class HostExecutionError(RuntimeError):
    """Structured error raised by a `HostExecutor` operation."""

    def __init__(
        self,
        message: str,
        *,
        failure_code: str = "UNCLASSIFIED_HOST_ERROR",
        diagnostics: Optional[Mapping[str, Any]] = None,
        loss_diverged: bool = False,
    ) -> None:
        super().__init__(message)
        self.failure_code = failure_code
        self.diagnostics = dict(diagnostics or {"error": message})
        self.loss_diverged = bool(loss_diverged)


@runtime_checkable
class HostExecutor(Protocol):
    """Abstracts remote host execution (pre-flight, shard sync, launch, drain)."""

    def run_preflight(self, host: ActiveHostRecord, instance: InstanceInfo) -> PreflightVerdict:
        """Execute the `#622` 15-second GPU pre-flight gate on the provisioned host."""
        ...

    def sync_data(self, host: ActiveHostRecord, instance: InstanceInfo) -> None:
        """Synchronize training dataset shards onto the host's local NVMe."""
        ...

    def launch_training(
        self,
        host: ActiveHostRecord,
        instance: InstanceInfo,
        *,
        fencing_token: int,
        owner_id: str,
        launch_flags: Mapping[str, Any],
        resume_commit_id: Optional[str] = None,
    ) -> None:
        """Launch training on the host with the active fencing token and flags."""
        ...

    def drain_and_checkpoint(
        self,
        host: ActiveHostRecord,
        instance: InstanceInfo,
    ) -> Optional[str]:
        """Request graceful stop + final checkpoint commit; return commit ID if any."""
        ...


class SSHHostExecutor:
    """Portable stdlib SSH executor invoking Gorgon scripts on remote GPU hosts."""

    def __init__(
        self,
        *,
        remote_repo_dir: str = "/workspace/gorgon",
        train_cmd_template: Optional[str] = None,
        sync_cmd: Optional[str] = None,
        ssh_key_path: Optional[str] = None,
        ssh_timeout_seconds: float = 120.0,
    ) -> None:
        self.remote_repo_dir = remote_repo_dir
        self.train_cmd_template = train_cmd_template
        self.sync_cmd = sync_cmd
        self.ssh_key_path = ssh_key_path
        self.ssh_timeout_seconds = float(ssh_timeout_seconds)

    def _ssh_exec(self, instance: InstanceInfo, command: str, *, timeout: Optional[float] = None) -> subprocess.CompletedProcess[str]:
        if not instance.ssh_host:
            raise HostExecutionError(
                f"Instance {instance.instance_id} has no ssh_host",
                failure_code="SSH_UNAVAILABLE",
            )
        cmd = [
            "ssh",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=15",
        ]
        if self.ssh_key_path:
            cmd.extend(["-i", self.ssh_key_path])
        if instance.ssh_port:
            cmd.extend(["-p", str(instance.ssh_port)])
        cmd.append(f"{instance.ssh_user}@{instance.ssh_host}")
        cmd.append(command)
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout or self.ssh_timeout_seconds,
        )

    def run_preflight(self, host: ActiveHostRecord, instance: InstanceInfo) -> PreflightVerdict:
        cmd = (
            f"cd {shlex.quote(self.remote_repo_dir)} && "
            f"python3 scripts/preflight_gpu.py --json --expected-gpus {int(host.gpu_count)}"
        )
        try:
            res = self._ssh_exec(instance, cmd, timeout=90.0)
        except HostExecutionError as exc:
            if exc.failure_code == "SSH_UNAVAILABLE":
                raise
            return PreflightVerdict(
                passed=False,
                failure_code=PreflightFailureCode.PREFLIGHT_CUDA_ERROR,
                details={"error": str(exc)[:400]},
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            return PreflightVerdict(
                passed=False,
                failure_code=PreflightFailureCode.PREFLIGHT_CUDA_ERROR,
                details={"error": f"{type(exc).__name__}: {exc}"[:400]},
            )
        lines = [line.strip() for line in (res.stdout or "").splitlines() if line.strip()]
        for line in reversed(lines):
            if line.startswith("{") and line.endswith("}"):
                try:
                    return PreflightVerdict.from_dict(json.loads(line))
                except (json.JSONDecodeError, ValueError):
                    break
        return PreflightVerdict(
            passed=False,
            failure_code=PreflightFailureCode.PREFLIGHT_CUDA_ERROR,
            details={"error": (res.stderr or res.stdout or f"preflight exit {res.returncode}")[:400]},
        )

    def sync_data(self, host: ActiveHostRecord, instance: InstanceInfo) -> None:
        if not self.sync_cmd:
            return
        res = self._ssh_exec(instance, self.sync_cmd, timeout=600.0)
        if res.returncode != 0:
            raise HostExecutionError(
                f"data sync failed (exit {res.returncode}): {res.stderr[:300]}",
                failure_code="DATA_SYNC_FAILED",
                diagnostics={"returncode": res.returncode, "stderr": res.stderr[:500]},
            )

    def launch_training(
        self,
        host: ActiveHostRecord,
        instance: InstanceInfo,
        *,
        fencing_token: int,
        owner_id: str,
        launch_flags: Mapping[str, Any],
        resume_commit_id: Optional[str] = None,
    ) -> None:
        if not self.train_cmd_template:
            raise HostExecutionError(
                "No train_cmd_template configured on SSHHostExecutor",
                failure_code="TRAIN_CMD_UNCONFIGURED",
            )
        env_parts = [
            f"GORGON_FENCING_TOKEN={int(fencing_token)}",
            f"GORGON_LEASE_OWNER={shlex.quote(str(owner_id))}",
        ]
        if resume_commit_id:
            env_parts.append(f"GORGON_RESUME_COMMIT={shlex.quote(str(resume_commit_id))}")
        if launch_flags:
            flags_dict = dict(launch_flags)
            env_parts.append(
                f"GORGON_LAUNCH_FLAGS_JSON={shlex.quote(json.dumps(flags_dict, sort_keys=True, allow_nan=False))}"
            )
            for key in sorted(flags_dict):
                if key in WHITELISTED_LAUNCH_FLAGS:
                    env_parts.append(f"GORGON_{key.upper()}={shlex.quote(str(flags_dict[key]))}")
        extra_env = " ".join(env_parts) + " "
        cmd = f"cd {shlex.quote(self.remote_repo_dir)} && {extra_env}{self.train_cmd_template}"
        res = self._ssh_exec(instance, cmd, timeout=60.0)
        if res.returncode != 0:
            raise HostExecutionError(
                f"training launch failed (exit {res.returncode}): {res.stderr[:300]}",
                failure_code="TRAIN_LAUNCH_FAILED",
                diagnostics={
                    "returncode": res.returncode,
                    "stderr": res.stderr[:500],
                    "launch_flags": dict(launch_flags),
                },
            )

    def drain_and_checkpoint(
        self,
        host: ActiveHostRecord,
        instance: InstanceInfo,
    ) -> Optional[str]:
        try:
            self._ssh_exec(instance, "pkill -TERM -f train_dist.py || true", timeout=30.0)
        except Exception:  # noqa: BLE001
            pass
        return None


@dataclass(frozen=True)
class FleetRunnerConfig:
    """Configuration for `FleetRunner`."""

    run_id: str
    state_uri: str
    ckpt_uri: str
    heartbeat_uri: Optional[str] = None
    max_budget_usd: float = 100.0
    heartbeat_timeout_seconds: float = DEFAULT_HEARTBEAT_TIMEOUT_SECONDS
    quarantine_hours: float = DEFAULT_QUARANTINE_HOURS
    lease_ttl_seconds: float = DEFAULT_LEASE_TTL_SECONDS
    target_steps: Optional[int] = None
    target_tokens: Optional[int] = None
    image: str = "pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel"
    disk_gb: int = 400
    volume_gb: int = 0
    global_tokens_per_step: Optional[int] = None
    seq_len: Optional[int] = None
    initial_launch_flags: dict[str, Any] = field(default_factory=dict)
    poll_interval_seconds: float = 30.0
    max_ticks: Optional[int] = None
    dry_run: bool = False
    name_prefix: str = "gorgon-fleet"

    def __post_init__(self) -> None:
        if not isinstance(self.run_id, str) or not self.run_id.strip():
            raise ValueError(f"run_id must be non-empty, got {self.run_id!r}")
        if not isinstance(self.state_uri, str) or not self.state_uri.strip():
            raise ValueError(f"state_uri must be non-empty, got {self.state_uri!r}")
        if not isinstance(self.ckpt_uri, str) or not self.ckpt_uri.strip():
            raise ValueError(f"ckpt_uri must be non-empty, got {self.ckpt_uri!r}")
        if (
            isinstance(self.max_budget_usd, bool)
            or not isinstance(self.max_budget_usd, (int, float))
            or not math.isfinite(float(self.max_budget_usd))
            or float(self.max_budget_usd) <= 0.0
        ):
            raise ValueError(f"max_budget_usd must be finite and > 0, got {self.max_budget_usd!r}")
        if (
            isinstance(self.heartbeat_timeout_seconds, bool)
            or not isinstance(self.heartbeat_timeout_seconds, (int, float))
            or not math.isfinite(float(self.heartbeat_timeout_seconds))
            or float(self.heartbeat_timeout_seconds) <= 0.0
        ):
            raise ValueError(
                f"heartbeat_timeout_seconds must be finite and > 0, got {self.heartbeat_timeout_seconds!r}"
            )
        if (
            isinstance(self.quarantine_hours, bool)
            or not isinstance(self.quarantine_hours, (int, float))
            or not math.isfinite(float(self.quarantine_hours))
            or float(self.quarantine_hours) < 0.0
        ):
            raise ValueError(
                f"quarantine_hours must be finite and >= 0, got {self.quarantine_hours!r}"
            )

    @property
    def resolved_heartbeat_uri(self) -> str:
        if self.heartbeat_uri:
            return self.heartbeat_uri
        base = self.state_uri.strip().rstrip("/")
        if base.endswith(".json"):
            base = base.rsplit("/", 1)[0]
        return f"{base}/heartbeat.json"


class FleetRunner:
    """Deterministic, crash-safe multi-provider GPU fleet state machine."""

    def __init__(
        self,
        config: FleetRunnerConfig,
        *,
        scheduler: FleetScheduler,
        state_store: Optional[FleetStateStore] = None,
        lease: Optional[R2FencingLease] = None,
        executor: Optional[HostExecutor] = None,
        advisor: Optional[EscalationAdvisor] = None,
        clock: Callable[[], float] = time.time,
        sleep_fn: Callable[[float], None] = time.sleep,
        heartbeat_reader: Optional[Callable[[str], Optional[dict[str, Any]]]] = None,
    ) -> None:
        self.config = config
        self.scheduler = scheduler
        self.state_store = state_store or FleetStateStore(config.state_uri, clock=clock)
        self.lease = lease or R2FencingLease(config.ckpt_uri, clock=clock)
        self.executor: HostExecutor = executor or SSHHostExecutor()
        self.advisor = advisor or EscalationAdvisor(clock=clock)
        self._clock = clock
        self._sleep = sleep_fn
        self._heartbeat_reader = heartbeat_reader or read_json_if_exists
        self._providers: dict[str, ComputeProvider] = {
            p.name.strip().lower(): p for p in self.scheduler.providers
        }

    def _run_instance_prefix(self) -> str:
        return f"{self.config.name_prefix}-{self.config.run_id}-"

    def _instance_name(self, attempt: int) -> str:
        return f"{self._run_instance_prefix()}{attempt}"

    def _get_provider(self, name: str) -> Optional[ComputeProvider]:
        return self._providers.get(name.strip().lower())

    def _save(self, state: FleetState) -> None:
        state.updated_at = max(state.updated_at, float(self._clock()))
        if not self.config.dry_run:
            self.state_store.save(state)

    def _target_reached(self, state: FleetState) -> bool:
        if self.config.target_steps is not None and state.step >= self.config.target_steps:
            return True
        if self.config.target_tokens is not None and state.tokens_seen >= self.config.target_tokens:
            return True
        return False

    def _lookup_live_instance(self, host: ActiveHostRecord) -> Optional[InstanceInfo]:
        provider = self._get_provider(host.provider)
        if provider is None:
            return None
        inst = provider.get_instance(host.instance_id)
        if inst is None:
            inst = provider.find_active_by_name(host.name)
        return inst

    def _is_instance_active(self, instance: Optional[InstanceInfo]) -> bool:
        return instance is not None and instance.status not in INACTIVE_INSTANCE_STATUSES

    def _terminate_active_host(
        self,
        state: FleetState,
        *,
        now: float,
        exit_reason: str,
        release_lease: bool = True,
        measured_tok_per_sec: Optional[float] = None,
    ) -> None:
        host = state.active_host
        if host is None:
            return
        state.accrue_active_host_spend(now)
        provider = self._get_provider(host.provider)
        if provider is not None and not self.config.dry_run:
            try:
                provider.terminate_instance(host.instance_id)
            except Exception:  # noqa: BLE001
                pass
        if release_lease and host.owner_id and host.fencing_token is not None and not self.config.dry_run:
            try:
                self.lease.release(host.owner_id, host.fencing_token, now=now)
            except Exception:  # noqa: BLE001
                pass
        if measured_tok_per_sec is not None and math.isfinite(measured_tok_per_sec) and measured_tok_per_sec > 0.0:
            update_sku_prior(state.sku_throughput_priors, host.sku_key, measured_tok_per_sec)
        state.host_history.append(
            HostHistoryEntry(
                provider=host.provider,
                instance_id=host.instance_id,
                machine_id=host.machine_id,
                sku_key=host.sku_key,
                started_at=host.started_at,
                ended_at=now,
                billed_usd=host.billed_usd,
                exit_reason=exit_reason,
                step_start=host.step_start,
                step_end=state.step,
                measured_tok_per_sec=measured_tok_per_sec,
                fencing_token=host.fencing_token,
            )
        )
        state.active_host = None

    def _find_orphaned_instance(self) -> Optional[InstanceInfo]:
        prefix = self._run_instance_prefix()
        for provider in self.scheduler.providers:
            try:
                instances = provider.list_instances()
            except Exception:  # noqa: BLE001
                continue
            for inst in instances:
                if (
                    inst.name.startswith(prefix)
                    and inst.name[len(prefix) :].isdigit()
                    and self._is_instance_active(inst)
                ):
                    return inst
        return None

    def reconcile(self) -> FleetState:
        """Load `fleet_state.json` and reconcile live provider state idempotently."""
        now = float(self._clock())
        loaded = self.state_store.load()
        if loaded is None:
            state = FleetState(
                run_id=self.config.run_id,
                phase=FleetPhase.IDLE,
                launch_flags=dict(self.config.initial_launch_flags),
                updated_at=now,
            )
        else:
            state = loaded

        state.prune_expired_quarantine(now)
        if state.is_terminal():
            return state

        if state.active_host is not None:
            if self._get_provider(state.active_host.provider) is None:
                raise RuntimeError(
                    f"Cannot reconcile active host {state.active_host.instance_id!r}: "
                    f"provider {state.active_host.provider!r} is not configured"
                )
            live = self._lookup_live_instance(state.active_host)
            if self._is_instance_active(live):
                assert live is not None
                if live.ssh_host:
                    state.active_host.ssh_host = live.ssh_host
                if live.ssh_port:
                    state.active_host.ssh_port = live.ssh_port
                if live.ssh_user:
                    state.active_host.ssh_user = live.ssh_user
                state.accrue_active_host_spend(now)
                if state.phase == FleetPhase.IDLE:
                    target_phase = (
                        FleetPhase.TRAINING
                        if state.active_host.training_started_at is not None
                        else FleetPhase.PREFLIGHT
                    )
                    state.transition(target_phase, now=now)
                elif state.phase == FleetPhase.PROVISIONING:
                    state.transition(FleetPhase.PREFLIGHT, now=now)
                self._save(state)
                return state

            # Active host disappeared or terminated while runner was offline.
            self._terminate_active_host(
                state,
                now=now,
                exit_reason="PREEMPTED_DURING_OUTAGE",
                release_lease=True,
            )
            if state.phase == FleetPhase.DRAINING:
                if self._target_reached(state):
                    state.transition(FleetPhase.COMPLETED, now=now)
                elif state.cumulative_usd >= self.config.max_budget_usd:
                    state.transition(
                        FleetPhase.BUDGET_EXHAUSTED,
                        now=now,
                        halt_reason="max_budget_usd_reached",
                    )
                else:
                    state.transition(
                        FleetPhase.HALTED,
                        now=now,
                        halt_reason="host_lost_during_draining",
                    )
            elif state.cumulative_usd >= self.config.max_budget_usd:
                state.transition(
                    FleetPhase.BUDGET_EXHAUSTED,
                    now=now,
                    halt_reason="max_budget_usd_reached",
                )
            elif state.phase != FleetPhase.PROVISIONING:
                state.transition(FleetPhase.PROVISIONING, now=now)
            self._save(state)
            return state

        # No active_host in fleet_state.json: check for an orphaned instance created right before SIGKILL.
        orphan = self._find_orphaned_instance()
        if orphan is not None:
            prefix = self._run_instance_prefix()
            suffix = orphan.name[len(prefix) :]
            if orphan.name.startswith(prefix) and suffix.isdigit():
                state.attempt = max(state.attempt, int(suffix))
            started_at = max(0.0, now - max(0.0, float(orphan.uptime_seconds)))
            sku_key = sku_key_for_offer(orphan.gpu, orphan.gpu_count)
            state.active_host = ActiveHostRecord(
                provider=orphan.provider,
                instance_id=orphan.instance_id,
                name=orphan.name,
                machine_id=extract_machine_id(orphan),
                gpu_type=orphan.gpu,
                gpu_count=orphan.gpu_count,
                sku_key=sku_key,
                hourly_rate_usd=max(0.0, float(orphan.cost_per_hr)),
                started_at=started_at,
                ssh_host=orphan.ssh_host,
                ssh_port=orphan.ssh_port,
                ssh_user=orphan.ssh_user,
                step_start=state.step,
                launch_flags=dict(state.launch_flags),
            )
            state.accrue_active_host_spend(now)
            if state.phase in (FleetPhase.IDLE, FleetPhase.PROVISIONING):
                state.transition(FleetPhase.PREFLIGHT, now=now)
            self._save(state)
            return state

        if self._target_reached(state):
            state.transition(FleetPhase.COMPLETED, now=now)
            self._save(state)
            return state

        if state.cumulative_usd >= self.config.max_budget_usd:
            state.transition(
                FleetPhase.BUDGET_EXHAUSTED,
                now=now,
                halt_reason="max_budget_usd_reached",
            )
            self._save(state)
            return state

        if state.phase == FleetPhase.IDLE:
            state.transition(FleetPhase.PROVISIONING, now=now)
            self._save(state)
        return state

    def _enforce_budget(self, state: FleetState, *, now: float) -> bool:
        """Accrue active spend and auto-terminate into `BUDGET_EXHAUSTED` if cap is reached."""
        if state.active_host is not None:
            state.accrue_active_host_spend(now)
        if state.cumulative_usd < self.config.max_budget_usd:
            return False

        if state.active_host is not None:
            if state.phase == FleetPhase.TRAINING:
                state.transition(FleetPhase.DRAINING, now=now)
                self._save(state)
                live = self._lookup_live_instance(state.active_host)
                if self._is_instance_active(live) and live is not None and not self.config.dry_run:
                    try:
                        commit_id = self.executor.drain_and_checkpoint(state.active_host, live)
                        if commit_id:
                            state.last_commit_id = commit_id
                    except Exception:  # noqa: BLE001
                        pass
            self._terminate_active_host(state, now=now, exit_reason="BUDGET_EXHAUSTED")

        state.transition(
            FleetPhase.BUDGET_EXHAUSTED,
            now=now,
            halt_reason="max_budget_usd_reached",
        )
        self._save(state)
        return True

    def _handle_failure(
        self,
        state: FleetState,
        *,
        failure_code: str,
        diagnostics: Mapping[str, Any],
        now: float,
        loss_diverged: bool = False,
    ) -> FleetState:
        state.crash_streak += 1
        trigger = should_escalate(
            failure_code,
            crash_streak=state.crash_streak,
            crash_loop_threshold=self.advisor.config.crash_loop_threshold,
            loss_diverged=loss_diverged,
        )
        if trigger is None:
            self._terminate_active_host(state, now=now, exit_reason=failure_code)
            if state.cumulative_usd >= self.config.max_budget_usd:
                state.transition(
                    FleetPhase.BUDGET_EXHAUSTED,
                    now=now,
                    halt_reason="max_budget_usd_reached",
                )
            elif state.phase != FleetPhase.PROVISIONING:
                state.transition(FleetPhase.PROVISIONING, now=now)
            self._save(state)
            return state

        dp_size = (
            state.active_host.gpu_count
            if state.active_host is not None
            else self.scheduler.config.gpu_count
        )
        decision = self.advisor.consult(
            trigger=trigger,
            diagnostics=diagnostics,
            current_flags=state.launch_flags,
            global_tokens_per_step=self.config.global_tokens_per_step,
            seq_len=self.config.seq_len,
            dp_size=dp_size,
            audit_log=state.advisor_audit_log,
            now=now,
        )
        state.advisor_audit_log.append(decision.to_audit_entry(now))

        if decision.action == AdvisorAction.QUARANTINE_HOST_AND_RETRY:
            if state.active_host is not None:
                state.add_quarantine(
                    state.active_host.provider,
                    state.active_host.machine_id,
                    f"advisor:{trigger.value}",
                    now=now,
                    duration_seconds=self.config.quarantine_hours * 3600.0,
                )
            self._terminate_active_host(state, now=now, exit_reason=f"ADVISOR_QUARANTINE:{failure_code}")
            if state.cumulative_usd >= self.config.max_budget_usd:
                state.transition(
                    FleetPhase.BUDGET_EXHAUSTED,
                    now=now,
                    halt_reason="max_budget_usd_reached",
                )
            elif state.phase != FleetPhase.PROVISIONING:
                state.transition(FleetPhase.PROVISIONING, now=now)
            self._save(state)
            return state

        if decision.action == AdvisorAction.ADJUST_LAUNCH_FLAGS:
            state.launch_flags = dict(decision.adjusted_flags)
            self._terminate_active_host(state, now=now, exit_reason=f"ADVISOR_ADJUST_FLAGS:{failure_code}")
            if state.cumulative_usd >= self.config.max_budget_usd:
                state.transition(
                    FleetPhase.BUDGET_EXHAUSTED,
                    now=now,
                    halt_reason="max_budget_usd_reached",
                )
            elif state.phase != FleetPhase.PROVISIONING:
                state.transition(FleetPhase.PROVISIONING, now=now)
            self._save(state)
            return state

        if decision.action == AdvisorAction.ROLLBACK_CHECKPOINT:
            state.last_commit_id = decision.target_commit_id
            self._terminate_active_host(state, now=now, exit_reason=f"ADVISOR_ROLLBACK:{failure_code}")
            if state.cumulative_usd >= self.config.max_budget_usd:
                state.transition(
                    FleetPhase.BUDGET_EXHAUSTED,
                    now=now,
                    halt_reason="max_budget_usd_reached",
                )
            elif state.phase != FleetPhase.PROVISIONING:
                state.transition(FleetPhase.PROVISIONING, now=now)
            self._save(state)
            return state

        # HALT_AND_ALERT (explicit or fail-safe fallback)
        self._terminate_active_host(state, now=now, exit_reason=f"HALT_AND_ALERT:{failure_code}")
        state.transition(
            FleetPhase.HALTED,
            now=now,
            halt_reason=decision.fallback_reason or decision.rationale,
        )
        self._save(state)
        return state

    def _step_provisioning(self, state: FleetState, *, now: float) -> FleetState:
        if state.active_host is not None:
            state.transition(FleetPhase.PREFLIGHT, now=now)
            self._save(state)
            return state

        rankings = self.scheduler.rank_offers(
            now=now,
            quarantine=state.quarantine,
            sku_priors=state.sku_throughput_priors,
        )
        if not rankings:
            state.transition(FleetPhase.HALTED, now=now, halt_reason="no_eligible_offers")
            self._save(state)
            return state

        if self.config.dry_run:
            return state

        candidate = rankings[0]
        provider = self._get_provider(candidate.offer.provider)
        if provider is None:
            state.transition(
                FleetPhase.HALTED,
                now=now,
                halt_reason=f"provider_not_registered:{candidate.offer.provider}",
            )
            self._save(state)
            return state

        state.attempt += 1
        offer_id_raw = candidate.offer.raw.get("offer_id") or candidate.offer.raw.get("id")
        spec = InstanceSpec(
            name=self._instance_name(state.attempt),
            gpu_type=candidate.offer.gpu_id or candidate.offer.gpu_type,
            gpu_count=candidate.offer.gpu_count,
            image=self.config.image,
            cloud_type=candidate.offer.cloud_type,
            disk_gb=max(int(self.config.disk_gb), int(math.ceil(self.scheduler.config.min_nvme_gb))),
            volume_gb=int(self.config.volume_gb),
            region=candidate.offer.region,
            offer_id=str(offer_id_raw) if offer_id_raw is not None else None,
        )
        try:
            inst = provider.create_instance(spec)
        except Exception as exc:  # noqa: BLE001
            state.add_quarantine(
                candidate.offer.provider,
                candidate.machine_id,
                f"provision_failed:{type(exc).__name__}",
                now=now,
                duration_seconds=min(3600.0, self.config.quarantine_hours * 3600.0),
            )
            self._save(state)
            return state

        state.active_host = ActiveHostRecord(
            provider=candidate.offer.provider,
            instance_id=inst.instance_id,
            name=inst.name,
            machine_id=candidate.machine_id,
            gpu_type=candidate.offer.gpu_type,
            gpu_count=candidate.offer.gpu_count,
            sku_key=candidate.sku_key,
            hourly_rate_usd=candidate.offer.hourly_rate_usd,
            started_at=now,
            billed_usd=0.0,
            ssh_host=inst.ssh_host,
            ssh_port=inst.ssh_port,
            ssh_user=inst.ssh_user,
            step_start=state.step,
            launch_flags=dict(state.launch_flags),
        )
        state.transition(FleetPhase.PREFLIGHT, now=now)
        self._save(state)
        return state

    def _step_preflight(self, state: FleetState, *, now: float) -> FleetState:
        host = state.active_host
        if host is None:
            state.transition(FleetPhase.PROVISIONING, now=now)
            self._save(state)
            return state

        live = self._lookup_live_instance(host)
        if not self._is_instance_active(live) or live is None:
            self._terminate_active_host(state, now=now, exit_reason="PREFLIGHT_HOST_LOST")
            if self._enforce_budget(state, now=now):
                return state
            state.transition(FleetPhase.PROVISIONING, now=now)
            self._save(state)
            return state

        if live.status == "PENDING":
            self._save(state)
            return state

        if live.ssh_host:
            host.ssh_host = live.ssh_host
        if live.ssh_port:
            host.ssh_port = live.ssh_port

        try:
            verdict = self.executor.run_preflight(host, live)
        except HostExecutionError as exc:
            if exc.failure_code == "SSH_UNAVAILABLE":
                self._save(state)
                return state
            verdict = PreflightVerdict(
                passed=False,
                failure_code=PreflightFailureCode.PREFLIGHT_CUDA_ERROR,
                details={"error": str(exc)[:400]},
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            verdict = PreflightVerdict(
                passed=False,
                failure_code=PreflightFailureCode.PREFLIGHT_CUDA_ERROR,
                details={"error": f"{type(exc).__name__}: {exc}"[:400]},
            )
        after_now = float(self._clock())
        state.accrue_active_host_spend(after_now)

        if not verdict.passed:
            reason = verdict.failure_code.value
            state.add_quarantine(
                host.provider,
                host.machine_id,
                reason,
                now=after_now,
                duration_seconds=self.config.quarantine_hours * 3600.0,
            )
            self._terminate_active_host(state, now=after_now, exit_reason=reason)
            if state.cumulative_usd >= self.config.max_budget_usd:
                state.transition(
                    FleetPhase.BUDGET_EXHAUSTED,
                    now=after_now,
                    halt_reason="max_budget_usd_reached",
                )
            else:
                state.transition(FleetPhase.PROVISIONING, now=after_now)
            self._save(state)
            return state

        if self._enforce_budget(state, now=after_now):
            return state

        state.transition(FleetPhase.SYNCING_DATA, now=after_now)
        self._save(state)
        return state

    def _step_syncing_data(self, state: FleetState, *, now: float) -> FleetState:
        host = state.active_host
        if host is None:
            state.transition(FleetPhase.PROVISIONING, now=now)
            self._save(state)
            return state

        live = self._lookup_live_instance(host)
        if not self._is_instance_active(live) or live is None:
            self._terminate_active_host(state, now=now, exit_reason="SYNC_HOST_LOST")
            if self._enforce_budget(state, now=now):
                return state
            state.transition(FleetPhase.PROVISIONING, now=now)
            self._save(state)
            return state

        try:
            self.executor.sync_data(host, live)
        except HostExecutionError as exc:
            return self._handle_failure(
                state,
                failure_code=exc.failure_code,
                diagnostics=exc.diagnostics,
                now=float(self._clock()),
                loss_diverged=exc.loss_diverged,
            )
        except Exception as exc:  # noqa: BLE001
            return self._handle_failure(
                state,
                failure_code="DATA_SYNC_ERROR",
                diagnostics={"error": f"{type(exc).__name__}: {exc}"},
                now=float(self._clock()),
            )

        lease_now = float(self._clock())
        if self._enforce_budget(state, now=lease_now):
            return state
        owner_id = f"{self.config.run_id}:{host.instance_id}"
        try:
            lease_rec = self.lease.acquire(
                owner_id,
                host.machine_id,
                ttl_seconds=self.config.lease_ttl_seconds,
                now=lease_now,
            )
        except LeaseConflictError:
            self._save(state)
            return state
        host.owner_id = lease_rec.owner_id
        host.fencing_token = lease_rec.fencing_token

        try:
            self.executor.launch_training(
                host,
                live,
                fencing_token=lease_rec.fencing_token,
                owner_id=lease_rec.owner_id,
                launch_flags=state.launch_flags,
                resume_commit_id=state.last_commit_id,
            )
        except HostExecutionError as exc:
            return self._handle_failure(
                state,
                failure_code=exc.failure_code,
                diagnostics=exc.diagnostics,
                now=float(self._clock()),
                loss_diverged=exc.loss_diverged,
            )
        except Exception as exc:  # noqa: BLE001
            return self._handle_failure(
                state,
                failure_code="TRAIN_LAUNCH_ERROR",
                diagnostics={"error": f"{type(exc).__name__}: {exc}"},
                now=float(self._clock()),
            )

        train_now = float(self._clock())
        host.training_started_at = train_now
        host.last_heartbeat_at = train_now
        host.step_start = state.step
        host.launch_flags = dict(state.launch_flags)
        state.transition(FleetPhase.TRAINING, now=train_now)
        self._save(state)
        return state

    def _step_training(self, state: FleetState, *, now: float) -> FleetState:
        host = state.active_host
        if host is None:
            state.transition(FleetPhase.PROVISIONING, now=now)
            self._save(state)
            return state

        live = self._lookup_live_instance(host)
        hb = self._heartbeat_reader(self.config.resolved_heartbeat_uri)
        measured_tps: Optional[float] = None

        if isinstance(hb, Mapping):
            # Ignore zombie-host heartbeats carrying a missing, stale, or malformed fencing token.
            hb_token = hb.get("fencing_token")
            if host.fencing_token is None:
                token_matches = True
            elif isinstance(hb_token, int) and not isinstance(hb_token, bool):
                token_matches = hb_token == int(host.fencing_token)
            else:
                token_matches = False
            if token_matches:
                hb_step = hb.get("step")
                if isinstance(hb_step, int) and not isinstance(hb_step, bool) and hb_step > state.step:
                    state.step = hb_step
                    state.crash_streak = 0
                hb_tokens = hb.get("tokens_seen")
                if isinstance(hb_tokens, int) and not isinstance(hb_tokens, bool) and hb_tokens > state.tokens_seen:
                    state.tokens_seen = hb_tokens

                raw_tps = hb.get("tokens_per_second")
                if (
                    isinstance(raw_tps, (int, float))
                    and not isinstance(raw_tps, bool)
                    and math.isfinite(float(raw_tps))
                    and float(raw_tps) > 0.0
                ):
                    measured_tps = float(raw_tps)
                    update_sku_prior(state.sku_throughput_priors, host.sku_key, measured_tps)

                hb_ts = hb.get("timestamp")
                if hb_ts is None:
                    hb_ts = hb.get("updated_at")
                if isinstance(hb_ts, (int, float)) and not isinstance(hb_ts, bool) and math.isfinite(float(hb_ts)):
                    host.last_heartbeat_at = max(host.last_heartbeat_at or 0.0, float(hb_ts))

                commit_id = hb.get("commit_id")
                if isinstance(commit_id, str) and _COMMIT_ID_RE.match(commit_id.strip()):
                    cleaned_commit_id = commit_id.strip()
                    if host.owner_id and host.fencing_token is not None:
                        try:
                            self.lease.verify(host.owner_id, host.fencing_token, now=now)
                            state.last_commit_id = cleaned_commit_id
                        except FencingTokenError:
                            pass
                    else:
                        state.last_commit_id = cleaned_commit_id

                # Check for loss divergence or unclassified training error reported in heartbeat.
                hb_loss = hb.get("loss")
                loss_nan = (
                    isinstance(hb_loss, (int, float))
                    and not isinstance(hb_loss, bool)
                    and not math.isfinite(float(hb_loss))
                )
                if hb.get("loss_diverged") or str(hb.get("status") or "").lower() == "loss_nan" or loss_nan:
                    return self._handle_failure(
                        state,
                        failure_code="LOSS_NAN_DIVERGENCE",
                        diagnostics={"heartbeat": dict(hb), "host": host.to_dict()},
                        now=now,
                        loss_diverged=True,
                    )

                err_code = hb.get("error_code")
                if err_code or str(hb.get("status") or "").lower() == "error":
                    return self._handle_failure(
                        state,
                        failure_code=str(err_code or "UNCLASSIFIED_TRAINING_ERROR"),
                        diagnostics={"heartbeat": dict(hb), "host": host.to_dict()},
                        now=now,
                    )

        # Target completion check.
        if self._target_reached(state):
            state.transition(FleetPhase.DRAINING, now=now)
            self._save(state)
            if self._is_instance_active(live) and live is not None and not self.config.dry_run:
                try:
                    commit_id = self.executor.drain_and_checkpoint(host, live)
                    if commit_id:
                        state.last_commit_id = commit_id
                except Exception:  # noqa: BLE001
                    pass
            self._terminate_active_host(
                state,
                now=now,
                exit_reason="COMPLETED",
                measured_tok_per_sec=measured_tps,
            )
            state.transition(FleetPhase.COMPLETED, now=now)
            self._save(state)
            return state

        # Provider-side spot preemption / termination check.
        if not self._is_instance_active(live):
            self._terminate_active_host(
                state,
                now=now,
                exit_reason="PREEMPTED",
                measured_tok_per_sec=measured_tps,
            )
            if state.cumulative_usd >= self.config.max_budget_usd:
                state.transition(
                    FleetPhase.BUDGET_EXHAUSTED,
                    now=now,
                    halt_reason="max_budget_usd_reached",
                )
            else:
                state.transition(FleetPhase.PROVISIONING, now=now)
            self._save(state)
            return state

        # Heartbeat staleness check (> 20 min default -> silent preemption or GPU hang).
        last_seen = (
            host.last_heartbeat_at
            if host.last_heartbeat_at is not None
            else (host.training_started_at if host.training_started_at is not None else host.started_at)
        )
        if (now - last_seen) > self.config.heartbeat_timeout_seconds:
            self._terminate_active_host(
                state,
                now=now,
                exit_reason="HEARTBEAT_STALE",
                measured_tok_per_sec=measured_tps,
            )
            if state.cumulative_usd >= self.config.max_budget_usd:
                state.transition(
                    FleetPhase.BUDGET_EXHAUSTED,
                    now=now,
                    halt_reason="max_budget_usd_reached",
                )
            else:
                state.transition(FleetPhase.PROVISIONING, now=now)
            self._save(state)
            return state

        # Keep active fencing lease renewed while the host is live and healthy.
        if host.owner_id and host.fencing_token is not None and not self.config.dry_run:
            try:
                current_lease = self.lease.read()
                if (
                    current_lease is not None
                    and current_lease.owner_id == host.owner_id
                    and current_lease.fencing_token == host.fencing_token
                    and not current_lease.is_expired(now)
                ):
                    self.lease.renew(
                        current_lease,
                        ttl_seconds=self.config.lease_ttl_seconds,
                        now=now,
                    )
            except FencingTokenError:
                pass

        self._save(state)
        return state

    def step_once(self, state: FleetState) -> FleetState:
        """Advance the fleet state machine by one deterministic tick."""
        now = float(self._clock())
        state.prune_expired_quarantine(now)
        if state.is_terminal():
            return state

        if self._enforce_budget(state, now=now):
            return state

        if state.phase == FleetPhase.IDLE:
            return self.reconcile()
        if state.phase == FleetPhase.PROVISIONING:
            return self._step_provisioning(state, now=now)
        if state.phase == FleetPhase.PREFLIGHT:
            return self._step_preflight(state, now=now)
        if state.phase == FleetPhase.SYNCING_DATA:
            return self._step_syncing_data(state, now=now)
        if state.phase == FleetPhase.TRAINING:
            return self._step_training(state, now=now)
        if state.phase == FleetPhase.DRAINING:
            self._terminate_active_host(state, now=now, exit_reason="DRAINED")
            if self._target_reached(state):
                state.transition(FleetPhase.COMPLETED, now=now)
            elif state.cumulative_usd >= self.config.max_budget_usd:
                state.transition(
                    FleetPhase.BUDGET_EXHAUSTED,
                    now=now,
                    halt_reason="max_budget_usd_reached",
                )
            else:
                state.transition(FleetPhase.HALTED, now=now, halt_reason="drained_without_target")
            self._save(state)
            return state
        return state

    def run(self, *, once: bool = False) -> FleetState:
        """Reconcile and drive the fleet state machine until terminal (or one tick with `once=True`)."""
        state = self.reconcile()
        if state.is_terminal():
            return state
        if once:
            return self.step_once(state)

        ticks = 0
        while not state.is_terminal():
            prev_phase = state.phase
            state = self.step_once(state)
            ticks += 1
            if self.config.max_ticks is not None and ticks >= self.config.max_ticks:
                break
            if self.config.dry_run:
                break
            if not state.is_terminal() and state.phase == prev_phase and self.config.poll_interval_seconds > 0:
                self._sleep(self.config.poll_interval_seconds)
        return state

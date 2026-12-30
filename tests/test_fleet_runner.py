"""Hermetic unit and simulation tests for the preemptible fleet runner (#623).

Covers:
  - Durable `fleet_state.json` schema, atomic `file://` persistence, monotonic spend,
    quarantine expiry, and strict state transitions (`src/ops/fleet/state.py`).
  - Deterministic `$/B tok` multi-provider scheduling, NVMe/price/quarantine filtering,
    and EMA throughput prior updates (`src/ops/fleet/scheduler.py`).
  - Bounded `google-genai` escalation advisor trigger filtering, secret redaction,
    `global_tokens_per_step` invariant validation, call caps/cooldowns, and fail-safe
    `HALT_AND_ALERT` fallbacks (`src/ops/fleet/advisor.py`).
  - End-to-end hermetic simulations (`src/ops/fleet/runner.py`, `scripts/fleet_runner.py`):
    mid-training `SIGKILL` recovery with zero duplicate launches, zombie fencing
    rejection via `R2FencingLease`, 72h pre-flight quarantine, hard budget exhaustion
    including failed pre-flight spend, and >20m stale R2 heartbeat recovery.
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import shlex
import subprocess
from typing import Any, Mapping, Optional

import pytest

from src.data.r2_sync import upload_json_atomic
from src.ops.cloud.models import GpuOffer, InstanceInfo, InstanceSpec, ProviderCapabilities
from src.ops.fleet.advisor import (
    AdvisorAction,
    AdvisorConfig,
    AdvisorTrigger,
    DEFAULT_ADVISOR_MODEL,
    EscalationAdvisor,
    scrub_secrets,
    should_escalate,
    validate_launch_flag_adjustment,
)
from src.ops.fleet.lease import FencingTokenError, R2FencingLease
from src.ops.fleet.preflight import PreflightFailureCode, PreflightVerdict
from src.ops.fleet.runner import (
    FleetRunner,
    FleetRunnerConfig,
    HostExecutionError,
    SSHHostExecutor,
)
from src.ops.fleet.scheduler import (
    FleetScheduler,
    SchedulerConfig,
    estimate_cost_per_billion_tokens,
    extract_machine_id,
    sku_key_for_offer,
    update_sku_prior,
)
from src.ops.fleet.state import (
    ActiveHostRecord,
    AdvisorAuditEntry,
    FleetPhase,
    FleetState,
    FleetStateStore,
    InvalidTransitionError,
    QuarantineEntry,
)


# ---------------------------------------------------------------------------
# Hermetic fakes for clock, compute providers, and remote host executor
# ---------------------------------------------------------------------------


class FakeClock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += float(seconds)
        return self.now


class FakeProvider:
    """In-memory `ComputeProvider` for hermetic fleet simulations."""

    def __init__(
        self,
        name: str,
        offers: list[GpuOffer],
        *,
        fail_list_prices: bool = False,
    ) -> None:
        self.name = name
        self.capabilities = ProviderCapabilities()
        self._offers = list(offers)
        self._fail_list_prices = fail_list_prices
        self.instances: dict[str, InstanceInfo] = {}
        self.created_specs: list[InstanceSpec] = []
        self.terminated_ids: list[str] = []
        self._counter = 0

    def list_prices(
        self,
        gpu_filter: Optional[str] = None,
        *,
        gpu_count: int = 1,
        cloud_type: str = "ALL",
        in_stock_only: bool = False,
    ) -> list[GpuOffer]:
        if self._fail_list_prices:
            raise RuntimeError(f"{self.name} API temporarily unavailable")
        return list(self._offers)

    def find_active_by_name(self, name: str) -> Optional[InstanceInfo]:
        for inst in self.instances.values():
            if inst.name == name and inst.status not in ("TERMINATED", "EXITED", "STOPPED", "FAILED"):
                return inst
        return None

    def create_instance(self, spec: InstanceSpec) -> InstanceInfo:
        self._counter += 1
        self.created_specs.append(spec)
        inst_id = f"{self.name}-inst-{self._counter}"
        matched_offer = next(
            (o for o in self._offers if (o.raw.get("offer_id") == spec.offer_id or o.gpu_id == spec.gpu_type)),
            self._offers[0] if self._offers else None,
        )
        raw = dict(matched_offer.raw) if matched_offer else {}
        rate = matched_offer.hourly_rate_usd if matched_offer else 1.0
        inst = InstanceInfo(
            provider=self.name,
            instance_id=inst_id,
            name=spec.name,
            status="RUNNING",
            gpu=matched_offer.gpu_type if matched_offer else spec.gpu_type,
            gpu_count=spec.gpu_count,
            cost_per_hr=rate,
            ssh_host=f"10.0.0.{self._counter}",
            ssh_port=22,
            raw=raw,
        )
        self.instances[inst_id] = inst
        return inst

    def get_instance(self, instance_id: str) -> Optional[InstanceInfo]:
        return self.instances.get(instance_id)

    def list_instances(self) -> list[InstanceInfo]:
        return list(self.instances.values())

    def stop_instance(self, instance_id: str) -> dict[str, Any]:
        inst = self.instances.get(instance_id)
        if inst is not None:
            self.instances[instance_id] = replace(inst, status="STOPPED")
        return {"id": instance_id, "status": "STOPPED"}

    def terminate_instance(self, instance_id: str) -> dict[str, Any]:
        self.terminated_ids.append(instance_id)
        inst = self.instances.get(instance_id)
        if inst is not None:
            self.instances[instance_id] = replace(inst, status="TERMINATED")
        return {"id": instance_id, "status": "TERMINATED"}

    def build_self_terminate_hook(self, *, verify_terminated: bool = True) -> str:
        return "true"


class FakeExecutor:
    """Controllable `HostExecutor` recording calls and injecting faults."""

    def __init__(
        self,
        *,
        clock: FakeClock,
        preflight_by_machine: Optional[dict[str, PreflightVerdict]] = None,
        preflight_duration_s: float = 15.0,
        sync_error: Optional[Exception] = None,
        launch_error: Optional[Exception] = None,
    ) -> None:
        self._clock = clock
        self._preflight_by_machine = dict(preflight_by_machine or {})
        self._preflight_duration_s = float(preflight_duration_s)
        self.sync_error = sync_error
        self.launch_error = launch_error
        self.preflight_calls: list[str] = []
        self.sync_calls: list[str] = []
        self.launch_calls: list[dict[str, Any]] = []
        self.drain_calls: list[str] = []

    def run_preflight(self, host: ActiveHostRecord, instance: InstanceInfo) -> PreflightVerdict:
        self.preflight_calls.append(host.machine_id)
        self._clock.advance(self._preflight_duration_s)
        if host.machine_id in self._preflight_by_machine:
            return self._preflight_by_machine[host.machine_id]
        return PreflightVerdict(
            passed=True,
            failure_code=PreflightFailureCode.PASS,
            gpu_name=host.gpu_type,
            gpu_count=host.gpu_count,
            min_power_limit_w=700.0,
            free_nvme_gb=800.0,
            nccl_busbw_gbps=280.0,
        )

    def sync_data(self, host: ActiveHostRecord, instance: InstanceInfo) -> None:
        self.sync_calls.append(host.machine_id)
        if self.sync_error is not None:
            raise self.sync_error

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
        self.launch_calls.append(
            {
                "machine_id": host.machine_id,
                "instance_id": host.instance_id,
                "fencing_token": fencing_token,
                "owner_id": owner_id,
                "launch_flags": dict(launch_flags),
                "resume_commit_id": resume_commit_id,
            }
        )
        if self.launch_error is not None:
            raise self.launch_error

    def drain_and_checkpoint(self, host: ActiveHostRecord, instance: InstanceInfo) -> Optional[str]:
        self.drain_calls.append(host.instance_id)
        return f"commit-999-{host.fencing_token or 1}"


# ---------------------------------------------------------------------------
# 1.2 State schema, transitions, monotonic spend, quarantine, atomic store
# ---------------------------------------------------------------------------


def test_state_round_trip_and_atomic_store(tmp_path: Path) -> None:
    store = FleetStateStore(f"file://{tmp_path}/fleet")
    assert store.load() is None

    state = FleetState(
        run_id="run-42",
        phase=FleetPhase.TRAINING,
        cumulative_usd=12.5,
        step=500,
        tokens_seen=1_000_000,
        attempt=2,
        active_host=ActiveHostRecord(
            provider="runpod",
            instance_id="rp-1",
            name="gorgon-fleet-run-42-2",
            machine_id="mach-a",
            gpu_type="NVIDIA H100 SXM",
            gpu_count=8,
            sku_key="h100-sxm:8x",
            hourly_rate_usd=20.0,
            started_at=1000.0,
            billed_usd=2.5,
            fencing_token=3,
            owner_id="run-42:rp-1",
            training_started_at=1020.0,
            last_heartbeat_at=1300.0,
        ),
        sku_throughput_priors={"h100-sxm:8x": 950_000.0},
        launch_flags={"micro_batch_size": 4, "grad_accum_steps": 8},
        last_commit_id="commit-500-3",
        updated_at=1300.0,
    )
    state.add_quarantine("vast", "bad-99", "PREFLIGHT_LOW_NCCL", now=1000.0, duration_seconds=72 * 3600.0)
    store.save(state)

    loaded = store.load()
    assert loaded is not None
    assert loaded.to_dict() == state.to_dict()
    assert loaded.active_host is not None
    assert loaded.active_host.fencing_token == 3
    assert loaded.is_quarantined("vast", "bad-99", now=1000.0 + 3600.0)
    assert not loaded.is_quarantined("vast", "bad-99", now=1000.0 + 72 * 3600.0)


def test_state_monotonic_spend_and_quarantine_pruning() -> None:
    state = FleetState(
        run_id="run-spend",
        phase=FleetPhase.TRAINING,
        cumulative_usd=5.0,
        active_host=ActiveHostRecord(
            provider="vast",
            instance_id="v-1",
            name="gorgon-fleet-run-spend-1",
            machine_id="m-1",
            gpu_type="RTX 4090",
            gpu_count=1,
            sku_key="rtx 4090:1x",
            hourly_rate_usd=3.6,  # $0.001 / sec
            started_at=1000.0,
        ),
    )
    d1 = state.accrue_active_host_spend(1100.0)
    assert d1 == pytest.approx(0.1)
    assert state.cumulative_usd == pytest.approx(5.1)

    # Backwards clock jitter must never decrease or double-count spend.
    d2 = state.accrue_active_host_spend(1050.0)
    assert d2 == 0.0
    assert state.cumulative_usd == pytest.approx(5.1)

    d3 = state.accrue_active_host_spend(1250.0)
    assert d3 == pytest.approx(0.15)
    assert state.cumulative_usd == pytest.approx(5.25)

    state.add_quarantine("vast", "m-expired", "PREFLIGHT_LOW_POWER", now=100.0, duration_seconds=50.0)
    state.add_quarantine("vast", "m-active", "PREFLIGHT_LOW_NCCL", now=100.0, duration_seconds=500.0)
    pruned = state.prune_expired_quarantine(200.0)
    assert pruned == 1
    assert state.active_quarantine_keys(200.0) == {("vast", "m-active")}


def test_state_rejects_invalid_transitions_and_non_finite_json(tmp_path: Path) -> None:
    state = FleetState(run_id="run-tr", phase=FleetPhase.IDLE)
    with pytest.raises(InvalidTransitionError):
        state.transition(FleetPhase.DRAINING)

    state.transition(FleetPhase.COMPLETED)
    assert state.is_terminal()
    with pytest.raises(InvalidTransitionError):
        state.transition(FleetPhase.PROVISIONING)

    bad_state = FleetState(run_id="run-nan")
    bad_state.sku_throughput_priors["h100:1x"] = float("nan")
    store = FleetStateStore(f"file://{tmp_path}/bad")
    with pytest.raises(ValueError):
        store.save(bad_state)


# ---------------------------------------------------------------------------
# 2.2 Deterministic $/B tok scheduler, filtering, quarantine, EMA priors
# ---------------------------------------------------------------------------


def test_scheduler_filters_ranks_and_updates_ema_priors() -> None:
    now = 10_000.0
    rp_offers = [
        GpuOffer(
            provider="runpod",
            gpu_type="NVIDIA H100 SXM",
            gpu_id="H100-SXM",
            gpu_count=8,
            hourly_rate_usd=24.0,
            in_stock=True,
            raw={"machine_id": "rp-fast", "nvme_gb": 1000},
        ),
        GpuOffer(
            provider="runpod",
            gpu_type="NVIDIA H100 SXM",
            gpu_id="H100-SXM",
            gpu_count=8,
            hourly_rate_usd=22.0,
            in_stock=True,
            raw={"machine_id": "rp-small-disk", "nvme_gb": 120},  # below 400 GB
        ),
        GpuOffer(
            provider="runpod",
            gpu_type="NVIDIA H100 SXM",
            gpu_id="H100-SXM",
            gpu_count=8,
            hourly_rate_usd=35.0,  # exceeds max_hourly_usd=30
            in_stock=True,
            raw={"machine_id": "rp-expensive", "nvme_gb": 1000},
        ),
    ]
    vast_offers = [
        GpuOffer(
            provider="vast",
            gpu_type="NVIDIA H100 PCIe",
            gpu_id="H100-PCIE",
            gpu_count=8,
            hourly_rate_usd=18.0,
            in_stock=True,
            raw={"machine_id": "vast-pcie-1", "disk_space": 800},
        ),
        GpuOffer(
            provider="vast",
            gpu_type="NVIDIA H100 SXM",
            gpu_id="H100-SXM",
            gpu_count=8,
            hourly_rate_usd=19.0,
            in_stock=True,
            raw={"machine_id": "vast-quarantined", "disk_space": 800},
        ),
        GpuOffer(
            provider="vast",
            gpu_type="NVIDIA H100 SXM",
            gpu_id="H100-SXM",
            gpu_count=8,
            hourly_rate_usd=20.0,
            in_stock=False,  # out of stock
            raw={"machine_id": "vast-oos", "disk_space": 800},
        ),
    ]
    broken_provider = FakeProvider("shadeform", [], fail_list_prices=True)

    scheduler = FleetScheduler(
        [FakeProvider("runpod", rp_offers), FakeProvider("vast", vast_offers), broken_provider],
        SchedulerConfig(
            gpu_filter="H100",
            gpu_count=8,
            min_nvme_gb=400.0,
            max_hourly_usd=30.0,
            in_stock_only=True,
        ),
    )

    quarantine = [
        QuarantineEntry(
            provider="vast",
            machine_id="vast-quarantined",
            reason="PREFLIGHT_LOW_NCCL",
            quarantined_at=now - 100.0,
            expires_at=now + 72 * 3600.0,
        )
    ]

    ranked = scheduler.rank_offers(now=now, quarantine=quarantine)
    assert "shadeform" in scheduler.last_provider_errors
    assert [r.machine_id for r in ranked] == ["rp-fast", "vast-pcie-1"]
    assert ranked[0].estimated_usd_per_b_tokens < ranked[1].estimated_usd_per_b_tokens

    # Once quarantine expires, vast-quarantined ($19/hr H100 SXM) becomes top ranked.
    after_expiry = now + 72 * 3600.0 + 1.0
    ranked_after = scheduler.rank_offers(now=after_expiry, quarantine=quarantine)
    assert ranked_after[0].machine_id == "vast-quarantined"

    # Measured throughput prior update via EMA shifts ranking deterministically.
    priors: dict[str, float] = {}
    sxm_key = sku_key_for_offer("NVIDIA H100 SXM", 8)
    pcie_key = sku_key_for_offer("NVIDIA H100 PCIe", 8)
    assert update_sku_prior(priors, sxm_key, 500_000.0) == pytest.approx(500_000.0)
    assert update_sku_prior(priors, sxm_key, 400_000.0, alpha=0.3) == pytest.approx(470_000.0)
    update_sku_prior(priors, pcie_key, 700_000.0)

    ranked_with_priors = scheduler.rank_offers(now=now, quarantine=quarantine, sku_priors=priors)
    assert ranked_with_priors[0].machine_id == "vast-pcie-1"
    assert estimate_cost_per_billion_tokens(18.0, 700_000.0) == pytest.approx(
        ranked_with_priors[0].estimated_usd_per_b_tokens
    )
    assert extract_machine_id(rp_offers[0]) == "rp-fast"


# ---------------------------------------------------------------------------
# 3.2 Bounded Gemini escalation advisor
# ---------------------------------------------------------------------------


def test_advisor_trigger_gate_bypasses_deterministic_failures() -> None:
    assert should_escalate("PREFLIGHT_LOW_NCCL") is None
    assert should_escalate("PREFLIGHT_NO_GCC", crash_streak=10) is None
    assert should_escalate("BUDGET_EXHAUSTED", crash_streak=10) is None
    assert should_escalate("PREEMPTED", crash_streak=1, crash_loop_threshold=3) is None
    assert should_escalate("HEARTBEAT_STALE", crash_streak=1, crash_loop_threshold=3) is None

    assert should_escalate("LOSS_NAN") == AdvisorTrigger.LOSS_NAN_DIVERGENCE
    assert should_escalate("PREEMPTED", crash_streak=3, crash_loop_threshold=3) == AdvisorTrigger.REPEATED_CRASH_LOOP
    assert should_escalate("MYSTERY_SEGFAULT", crash_streak=1) == AdvisorTrigger.UNCLASSIFIED_ERROR


def test_advisor_scrubs_all_secrets_before_invocation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "r2-super-secret-value")
    monkeypatch.setenv("HF_TOKEN", "hf_secret_token_99999")
    monkeypatch.setenv("RUNPOD_API_KEY", "rp_live_key_123456")

    captured: list[dict[str, Any]] = []

    def fake_client(payload: dict[str, Any], cfg: AdvisorConfig) -> dict[str, Any]:
        captured.append(payload)
        return {"action": "HALT_AND_ALERT", "rationale": "inspected"}

    advisor = EscalationAdvisor(AdvisorConfig(model=DEFAULT_ADVISOR_MODEL), client_fn=fake_client)
    diagnostics = {
        "env": {
            "R2_SECRET_ACCESS_KEY": "r2-super-secret-value",
            "AWS_SECRET_ACCESS_KEY": "aws-secret-abc",
            "HF_TOKEN": "hf_secret_token_99999",
            "RUNPOD_API_KEY": "rp_live_key_123456",
            "SAFE_VAR": "ok",
        },
        "log": (
            "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.secret\n"
            "https://admin:hunter2@storage.example.com/bucket?api_key=leak123\n"
            "R2_ACCESS_KEY_ID=r2key999 AWS_SESSION_TOKEN=tok888\n"
            "leaked raw: r2-super-secret-value"
        ),
    }
    decision = advisor.consult(
        trigger=AdvisorTrigger.UNCLASSIFIED_ERROR,
        diagnostics=diagnostics,
        now=1000.0,
    )
    assert decision.action == AdvisorAction.HALT_AND_ALERT
    assert len(captured) == 1
    serialized = str(captured[0])
    for secret in (
        "r2-super-secret-value",
        "aws-secret-abc",
        "hf_secret_token_99999",
        "rp_live_key_123456",
        "eyJhbGciOiJIUzI1NiJ9.secret",
        "hunter2",
        "leak123",
        "r2key999",
        "tok888",
    ):
        assert secret not in serialized
    assert captured[0]["diagnostics"]["env"]["SAFE_VAR"] == "ok"
    assert scrub_secrets("x-api-key: secretval") == "x-api-key: [REDACTED]"


def test_advisor_launch_flag_invariant_and_fail_safe_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    current = {"micro_batch_size": 4, "grad_accum_steps": 8, "seq_len": 2048}
    global_tps = 4 * 8 * 2048 * 8  # 524,288 tokens/step across 8 GPUs

    ok, _, merged = validate_launch_flag_adjustment(
        current,
        {"micro_batch_size": 2, "grad_accum_steps": 16, "activation_checkpointing": True},
        global_tokens_per_step=global_tps,
        seq_len=2048,
        dp_size=8,
    )
    assert ok is True
    assert merged["micro_batch_size"] == 2
    assert merged["grad_accum_steps"] == 16
    assert merged["activation_checkpointing"] is True

    # Changing global_tokens_per_step must be rejected.
    ok_bad, reason_bad, _ = validate_launch_flag_adjustment(
        current,
        {"micro_batch_size": 2, "grad_accum_steps": 8},
        global_tokens_per_step=global_tps,
        seq_len=2048,
        dp_size=8,
    )
    assert ok_bad is False
    assert "global_tokens_per_step" in reason_bad

    # Non-whitelisted flag must be rejected.
    ok_unknown, reason_unknown, _ = validate_launch_flag_adjustment(
        current,
        {"learning_rate": 1e-5},
        global_tokens_per_step=global_tps,
        seq_len=2048,
        dp_size=8,
    )
    assert ok_unknown is False
    assert "non-whitelisted" in reason_unknown

    # Unknown action -> fail-safe HALT_AND_ALERT.
    adv_unknown = EscalationAdvisor(
        client_fn=lambda _p, _c: {"action": "RUN_ARBITRARY_SHELL", "rationale": "bad"}
    )
    d_unknown = adv_unknown.consult(trigger=AdvisorTrigger.UNCLASSIFIED_ERROR, diagnostics={}, now=100.0)
    assert d_unknown.action == AdvisorAction.HALT_AND_ALERT
    assert d_unknown.fallback is True
    assert d_unknown.fallback_reason is not None and "invalid_action" in d_unknown.fallback_reason

    # Timeout -> fail-safe HALT_AND_ALERT.
    def raise_timeout(_p: dict[str, Any], _c: AdvisorConfig) -> Any:
        raise TimeoutError("timed out")

    adv_timeout = EscalationAdvisor(client_fn=raise_timeout)
    d_timeout = adv_timeout.consult(trigger=AdvisorTrigger.LOSS_NAN_DIVERGENCE, diagnostics={}, now=100.0)
    assert d_timeout.action == AdvisorAction.HALT_AND_ALERT
    assert d_timeout.fallback is True
    assert d_timeout.fallback_reason == "advisor_timeout"

    # Missing API key (real path without client_fn and without google-genai needed) -> HALT_AND_ALERT.
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    adv_nokey = EscalationAdvisor()
    d_nokey = adv_nokey.consult(trigger=AdvisorTrigger.UNCLASSIFIED_ERROR, diagnostics={}, now=100.0)
    assert d_nokey.action == AdvisorAction.HALT_AND_ALERT
    assert d_nokey.fallback is True
    assert d_nokey.fallback_reason == "missing_api_key"

    # Cooldown and max_advisor_calls enforcement.
    adv_capped = EscalationAdvisor(
        AdvisorConfig(max_advisor_calls=2, cooldown_seconds=900.0),
        client_fn=lambda _p, _c: {"action": "QUARANTINE_HOST_AND_RETRY", "rationale": "retry"},
    )
    prior_log = [
        AdvisorAuditEntry(
            timestamp=1000.0,
            trigger="UNCLASSIFIED_ERROR",
            action="QUARANTINE_HOST_AND_RETRY",
            rationale="first",
            invoked_model=DEFAULT_ADVISOR_MODEL,
        )
    ]
    d_cool = adv_capped.consult(
        trigger=AdvisorTrigger.UNCLASSIFIED_ERROR,
        diagnostics={},
        audit_log=prior_log,
        now=1200.0,  # only 200s elapsed < 900s cooldown
    )
    assert d_cool.action == AdvisorAction.HALT_AND_ALERT
    assert d_cool.fallback_reason == "cooldown_active"

    prior_log.append(
        AdvisorAuditEntry(
            timestamp=2500.0,
            trigger="UNCLASSIFIED_ERROR",
            action="QUARANTINE_HOST_AND_RETRY",
            rationale="second",
            invoked_model=DEFAULT_ADVISOR_MODEL,
        )
    )
    d_cap = adv_capped.consult(
        trigger=AdvisorTrigger.UNCLASSIFIED_ERROR,
        diagnostics={},
        audit_log=prior_log,
        now=5000.0,
    )
    assert d_cap.action == AdvisorAction.HALT_AND_ALERT
    assert d_cap.fallback_reason == "max_advisor_calls_reached"


# ---------------------------------------------------------------------------
# 4.3 End-to-end hermetic simulation scenarios (#623 acceptance criteria)
# ---------------------------------------------------------------------------


def test_simulation_sigkill_reconcile_zero_duplicate_launches(tmp_path: Path) -> None:
    clock = FakeClock(1_700_000_000.0)
    state_uri = f"file://{tmp_path}/state"
    ckpt_uri = f"file://{tmp_path}/ckpt"
    hb_uri = f"file://{tmp_path}/state/heartbeat.json"

    offer = GpuOffer(
        provider="runpod",
        gpu_type="NVIDIA H100 SXM",
        gpu_id="H100-SXM",
        gpu_count=8,
        hourly_rate_usd=20.0,
        raw={"machine_id": "rp-h100-1", "nvme_gb": 1000},
    )
    provider = FakeProvider("runpod", [offer])
    executor = FakeExecutor(clock=clock)
    cfg = FleetRunnerConfig(
        run_id="sim-sigkill",
        state_uri=state_uri,
        ckpt_uri=ckpt_uri,
        heartbeat_uri=hb_uri,
        max_budget_usd=500.0,
        target_steps=100,
    )
    scheduler = FleetScheduler([provider], SchedulerConfig(gpu_count=8, min_nvme_gb=400.0))
    runner1 = FleetRunner(cfg, scheduler=scheduler, executor=executor, clock=clock)

    # Drive Runner 1 into TRAINING.
    state = runner1.reconcile()
    state = runner1.step_once(state)  # PROVISIONING -> PREFLIGHT
    state = runner1.step_once(state)  # PREFLIGHT -> SYNCING_DATA
    state = runner1.step_once(state)  # SYNCING_DATA -> TRAINING
    assert state.phase == FleetPhase.TRAINING
    assert len(provider.created_specs) == 1
    first_inst_id = state.active_host.instance_id  # type: ignore[union-attr]
    first_token = state.active_host.fencing_token  # type: ignore[union-attr]

    # Simulate SIGKILL of Runner 1 while host is still RUNNING and healthy.
    clock.advance(60.0)
    upload_json_atomic(
        {
            "step": 50,
            "tokens_seen": 500_000,
            "tokens_per_second": 960_000.0,
            "fencing_token": first_token,
            "commit_id": f"commit-50-{first_token}",
            "timestamp": clock.now,
        },
        hb_uri,
    )

    runner2 = FleetRunner(cfg, scheduler=scheduler, executor=executor, clock=clock)
    reconciled = runner2.reconcile()
    assert reconciled.phase == FleetPhase.TRAINING
    assert reconciled.active_host is not None
    assert reconciled.active_host.instance_id == first_inst_id
    assert len(provider.created_specs) == 1  # Zero duplicate launches!

    reconciled = runner2.step_once(reconciled)
    assert reconciled.step == 50
    assert reconciled.last_commit_id == f"commit-50-{first_token}"

    # Now simulate host termination while Runner 2 is SIGKILL'd, then Runner 3 recovers.
    provider.instances[first_inst_id] = replace(provider.instances[first_inst_id], status="TERMINATED")
    clock.advance(120.0)

    runner3 = FleetRunner(cfg, scheduler=scheduler, executor=executor, clock=clock)
    reconciled3 = runner3.reconcile()
    assert reconciled3.phase == FleetPhase.PROVISIONING
    assert reconciled3.active_host is None
    assert len(reconciled3.host_history) == 1

    # Runner 3 provisions exactly ONE replacement host and resumes from commit-50-1.
    reconciled3 = runner3.step_once(reconciled3)  # PROVISIONING -> PREFLIGHT
    reconciled3 = runner3.step_once(reconciled3)  # PREFLIGHT -> SYNCING_DATA
    reconciled3 = runner3.step_once(reconciled3)  # SYNCING_DATA -> TRAINING
    assert reconciled3.phase == FleetPhase.TRAINING
    assert len(provider.created_specs) == 2
    assert executor.launch_calls[-1]["resume_commit_id"] == f"commit-50-{first_token}"
    assert executor.launch_calls[-1]["fencing_token"] == first_token + 1

    # Reach target_steps=100 -> COMPLETED, and restarting does not provision.
    clock.advance(60.0)
    upload_json_atomic(
        {
            "step": 100,
            "tokens_seen": 1_000_000,
            "fencing_token": first_token + 1,
            "commit_id": f"commit-100-{first_token + 1}",
            "timestamp": clock.now,
        },
        hb_uri,
    )
    final_state = runner3.step_once(reconciled3)
    assert final_state.phase == FleetPhase.COMPLETED
    assert final_state.active_host is None

    runner4 = FleetRunner(cfg, scheduler=scheduler, executor=executor, clock=clock)
    assert runner4.run(once=True).phase == FleetPhase.COMPLETED
    assert len(provider.created_specs) == 2


def test_simulation_orphan_adoption_after_pre_save_sigkill(tmp_path: Path) -> None:
    clock = FakeClock(1_700_000_000.0)
    offer = GpuOffer(
        provider="runpod",
        gpu_type="NVIDIA H100 SXM",
        gpu_id="H100-SXM",
        gpu_count=8,
        hourly_rate_usd=20.0,
        raw={"machine_id": "rp-orphan", "nvme_gb": 1000},
    )
    provider = FakeProvider("runpod", [offer])
    # Simulate an instance that was created on the provider right before SIGKILL
    # prior to fleet_state.json being saved.
    provider.create_instance(
        InstanceSpec(name="gorgon-fleet-sim-orphan-1", gpu_type="H100-SXM", gpu_count=8)
    )
    assert len(provider.created_specs) == 1

    cfg = FleetRunnerConfig(
        run_id="sim-orphan",
        state_uri=f"file://{tmp_path}/state",
        ckpt_uri=f"file://{tmp_path}/ckpt",
        max_budget_usd=100.0,
    )
    scheduler = FleetScheduler([provider], SchedulerConfig(gpu_count=8))
    runner = FleetRunner(cfg, scheduler=scheduler, executor=FakeExecutor(clock=clock), clock=clock)

    state = runner.reconcile()
    assert state.phase == FleetPhase.PREFLIGHT
    assert state.active_host is not None
    assert state.active_host.name == "gorgon-fleet-sim-orphan-1"
    assert len(provider.created_specs) == 1  # Adopted without creating a duplicate!


def test_simulation_zombie_host_rejected_by_fencing_lease(tmp_path: Path) -> None:
    clock = FakeClock(1_700_000_000.0)
    ckpt_uri = f"file://{tmp_path}/ckpt"
    hb_uri = f"file://{tmp_path}/state/heartbeat.json"
    lease = R2FencingLease(ckpt_uri, clock=clock)

    offer = GpuOffer(
        provider="vast",
        gpu_type="NVIDIA H100 SXM",
        gpu_id="H100-SXM",
        gpu_count=4,
        hourly_rate_usd=10.0,
        raw={"machine_id": "vast-1", "disk_space": 800},
    )
    provider = FakeProvider("vast", [offer])
    executor = FakeExecutor(clock=clock)
    cfg = FleetRunnerConfig(
        run_id="sim-zombie",
        state_uri=f"file://{tmp_path}/state",
        ckpt_uri=ckpt_uri,
        heartbeat_uri=hb_uri,
        max_budget_usd=100.0,
        target_steps=500,
    )
    runner = FleetRunner(
        cfg,
        scheduler=FleetScheduler([provider], SchedulerConfig(gpu_count=4)),
        lease=lease,
        executor=executor,
        clock=clock,
    )

    # Host A starts training with fencing_token=1.
    state = runner.reconcile()
    for _ in range(3):
        state = runner.step_once(state)
    assert state.phase == FleetPhase.TRAINING
    host_a = state.active_host
    assert host_a is not None and host_a.fencing_token == 1
    host_a_owner = host_a.owner_id
    assert host_a_owner is not None

    # Host A is preempted; Host B replaces it and acquires fencing_token=2.
    provider.instances[host_a.instance_id] = replace(provider.instances[host_a.instance_id], status="TERMINATED")
    clock.advance(30.0)
    state = runner.step_once(state)  # TRAINING -> PROVISIONING
    for _ in range(3):
        state = runner.step_once(state)  # -> PREFLIGHT -> SYNCING_DATA -> TRAINING
    assert state.phase == FleetPhase.TRAINING
    host_b = state.active_host
    assert host_b is not None and host_b.fencing_token == 2

    # Zombie Host A attempts to publish with stale fencing_token=1 -> rejected by R2FencingLease!
    with pytest.raises(FencingTokenError):
        lease.verify(host_a_owner, 1, now=clock.now)

    # Zombie Host A writes a stale heartbeat with fencing_token=1 -> ignored by FleetRunner!
    upload_json_atomic(
        {
            "step": 400,
            "tokens_seen": 9_999_999,
            "fencing_token": 1,
            "commit_id": "commit-400-1",
            "timestamp": clock.now,
        },
        hb_uri,
    )
    state = runner.step_once(state)
    assert state.step == 0
    assert state.last_commit_id is None

    # Host B writes a valid heartbeat with fencing_token=2 -> accepted!
    upload_json_atomic(
        {
            "step": 120,
            "tokens_seen": 240_000,
            "fencing_token": 2,
            "commit_id": "commit-120-2",
            "timestamp": clock.now,
        },
        hb_uri,
    )
    state = runner.step_once(state)
    assert state.step == 120
    assert state.last_commit_id == "commit-120-2"


def test_simulation_preflight_failure_terminates_and_quarantines_72h(tmp_path: Path) -> None:
    clock = FakeClock(1_700_000_000.0)
    offers = [
        GpuOffer(
            provider="vast",
            gpu_type="NVIDIA H100 SXM",
            gpu_id="H100-SXM",
            gpu_count=8,
            hourly_rate_usd=18.0,  # cheapest, but crippled NCCL
            raw={"machine_id": "crippled-node", "disk_space": 1000, "offer_id": "off-1"},
        ),
        GpuOffer(
            provider="vast",
            gpu_type="NVIDIA H100 SXM",
            gpu_id="H100-SXM",
            gpu_count=8,
            hourly_rate_usd=20.0,  # healthy backup
            raw={"machine_id": "healthy-node", "disk_space": 1000, "offer_id": "off-2"},
        ),
    ]
    provider = FakeProvider("vast", offers)
    advisor_called = False

    def fail_if_called(_p: dict[str, Any], _c: AdvisorConfig) -> dict[str, Any]:
        nonlocal advisor_called
        advisor_called = True
        return {"action": "HALT_AND_ALERT", "rationale": "should not be called"}

    executor = FakeExecutor(
        clock=clock,
        preflight_by_machine={
            "crippled-node": PreflightVerdict(
                passed=False,
                failure_code=PreflightFailureCode.PREFLIGHT_LOW_NCCL,
                nccl_busbw_gbps=12.4,
            )
        },
        preflight_duration_s=36.0,  # 0.01 hr * $18/hr = $0.18
    )
    cfg = FleetRunnerConfig(
        run_id="sim-pf",
        state_uri=f"file://{tmp_path}/state",
        ckpt_uri=f"file://{tmp_path}/ckpt",
        max_budget_usd=100.0,
        quarantine_hours=72.0,
    )
    runner = FleetRunner(
        cfg,
        scheduler=FleetScheduler([provider], SchedulerConfig(gpu_count=8)),
        executor=executor,
        advisor=EscalationAdvisor(client_fn=fail_if_called),
        clock=clock,
    )

    state = runner.reconcile()
    state = runner.step_once(state)  # PROVISIONING -> PREFLIGHT (crippled-node)
    assert state.active_host is not None and state.active_host.machine_id == "crippled-node"

    state = runner.step_once(state)  # PREFLIGHT fails -> terminate + 72h quarantine -> PROVISIONING
    assert state.phase == FleetPhase.PROVISIONING
    assert state.active_host is None
    assert "crippled-node" not in executor.sync_calls  # Terminated BEFORE shard sync!
    assert len(provider.terminated_ids) == 1
    assert state.cumulative_usd == pytest.approx(0.18)
    assert len(state.quarantine) == 1
    assert state.quarantine[0].machine_id == "crippled-node"
    assert state.quarantine[0].expires_at == pytest.approx(clock.now + 72.0 * 3600.0)
    assert advisor_called is False  # PREFLIGHT_* bypasses advisor!

    # Next provisioning picks healthy-node and reaches TRAINING.
    state = runner.step_once(state)  # PROVISIONING -> PREFLIGHT (healthy-node)
    assert state.active_host is not None and state.active_host.machine_id == "healthy-node"
    state = runner.step_once(state)  # PREFLIGHT -> SYNCING_DATA
    state = runner.step_once(state)  # SYNCING_DATA -> TRAINING
    assert state.phase == FleetPhase.TRAINING
    assert executor.sync_calls == ["healthy-node"]


def test_simulation_budget_exhaustion_includes_failed_preflight_spend(tmp_path: Path) -> None:
    clock = FakeClock(1_700_000_000.0)
    offers = [
        GpuOffer(
            provider="runpod",
            gpu_type="NVIDIA H100 SXM",
            gpu_id="H100-SXM",
            gpu_count=8,
            hourly_rate_usd=36.0,  # $0.01 / sec
            raw={"machine_id": "bad-pf", "nvme_gb": 1000, "offer_id": "off-bad"},
        ),
        GpuOffer(
            provider="runpod",
            gpu_type="NVIDIA H100 SXM",
            gpu_id="H100-SXM",
            gpu_count=8,
            hourly_rate_usd=36.0,
            raw={"machine_id": "good-node", "nvme_gb": 1000, "offer_id": "off-good"},
        ),
    ]
    provider = FakeProvider("runpod", offers)
    executor = FakeExecutor(
        clock=clock,
        preflight_by_machine={
            "bad-pf": PreflightVerdict(
                passed=False,
                failure_code=PreflightFailureCode.PREFLIGHT_LOW_POWER,
                min_power_limit_w=100.0,
            )
        },
        preflight_duration_s=40.0,  # $0.40 per preflight
    )
    cfg = FleetRunnerConfig(
        run_id="sim-budget",
        state_uri=f"file://{tmp_path}/state",
        ckpt_uri=f"file://{tmp_path}/ckpt",
        max_budget_usd=1.00,
    )
    runner = FleetRunner(
        cfg,
        scheduler=FleetScheduler([provider], SchedulerConfig(gpu_count=8)),
        executor=executor,
        clock=clock,
    )

    state = runner.reconcile()
    state = runner.step_once(state)  # provision bad-pf
    state = runner.step_once(state)  # bad-pf fails preflight -> $0.40 spent
    assert state.cumulative_usd == pytest.approx(0.40)
    assert state.phase == FleetPhase.PROVISIONING

    state = runner.step_once(state)  # provision good-node
    state = runner.step_once(state)  # good-node passes preflight -> $0.80 spent
    state = runner.step_once(state)  # SYNCING_DATA -> TRAINING
    assert state.phase == FleetPhase.TRAINING
    assert state.cumulative_usd == pytest.approx(0.80)

    # Advance 25 seconds ($0.25) -> total $1.05 >= $1.00 cap -> auto-terminate into BUDGET_EXHAUSTED.
    clock.advance(25.0)
    state = runner.step_once(state)
    assert state.phase == FleetPhase.BUDGET_EXHAUSTED
    assert state.active_host is None
    assert state.cumulative_usd >= 1.00
    assert len(provider.terminated_ids) == 2
    assert len(executor.drain_calls) == 1

    # Subsequent run must NOT provision another host.
    assert runner.run(once=True).phase == FleetPhase.BUDGET_EXHAUSTED
    assert len(provider.created_specs) == 2


def test_simulation_stale_heartbeat_recovery_and_bounded_advisor_escalation(tmp_path: Path) -> None:
    clock = FakeClock(1_700_000_000.0)
    hb_uri = f"file://{tmp_path}/state/heartbeat.json"
    offer = GpuOffer(
        provider="shadeform",
        gpu_type="NVIDIA H100 SXM",
        gpu_id="H100-SXM",
        gpu_count=8,
        hourly_rate_usd=20.0,
        raw={"machine_id": "sf-1", "nvme_gb": 1000},
    )
    provider = FakeProvider("shadeform", [offer])
    executor = FakeExecutor(clock=clock)

    advisor_calls: list[dict[str, Any]] = []

    def advisor_client(payload: dict[str, Any], _cfg: AdvisorConfig) -> dict[str, Any]:
        advisor_calls.append(payload)
        if len(advisor_calls) == 1:
            return {
                "action": "ADJUST_LAUNCH_FLAGS",
                "rationale": "Halve micro-batch and double grad-accum to stabilize memory/loss",
                "adjusted_flags": {"micro_batch_size": 2, "grad_accum_steps": 16},
            }
        raise RuntimeError("upstream Gemini 503")

    cfg = FleetRunnerConfig(
        run_id="sim-hb-adv",
        state_uri=f"file://{tmp_path}/state",
        ckpt_uri=f"file://{tmp_path}/ckpt",
        heartbeat_uri=hb_uri,
        max_budget_usd=500.0,
        heartbeat_timeout_seconds=1200.0,  # 20 minutes
        global_tokens_per_step=4 * 8 * 2048 * 8,
        seq_len=2048,
        initial_launch_flags={"micro_batch_size": 4, "grad_accum_steps": 8},
    )
    runner = FleetRunner(
        cfg,
        scheduler=FleetScheduler([provider], SchedulerConfig(gpu_count=8)),
        executor=executor,
        advisor=EscalationAdvisor(
            AdvisorConfig(max_advisor_calls=3, cooldown_seconds=60.0),
            client_fn=advisor_client,
            clock=clock,
        ),
        clock=clock,
    )

    # Boot into TRAINING.
    state = runner.reconcile()
    for _ in range(3):
        state = runner.step_once(state)
    assert state.phase == FleetPhase.TRAINING
    first_host_id = state.active_host.instance_id  # type: ignore[union-attr]

    # Advance 21 minutes with NO heartbeat update -> silent stall recovery without calling advisor.
    clock.advance(21 * 60.0)
    state = runner.step_once(state)
    assert state.phase == FleetPhase.PROVISIONING
    assert first_host_id in provider.terminated_ids
    assert state.host_history[-1].exit_reason == "HEARTBEAT_STALE"
    assert len(advisor_calls) == 0

    # Re-provision replacement host and enter TRAINING.
    for _ in range(3):
        state = runner.step_once(state)
    assert state.phase == FleetPhase.TRAINING
    token2 = state.active_host.fencing_token  # type: ignore[union-attr]

    # Heartbeat reports LOSS_NAN divergence -> advisor adjusts launch flags preserving global_tokens_per_step.
    clock.advance(30.0)
    upload_json_atomic(
        {
            "step": 10,
            "tokens_seen": 100_000,
            "fencing_token": token2,
            "status": "loss_nan",
            "loss_diverged": True,
            "timestamp": clock.now,
        },
        hb_uri,
    )
    state = runner.step_once(state)
    assert state.phase == FleetPhase.PROVISIONING
    assert len(advisor_calls) == 1
    assert state.launch_flags["micro_batch_size"] == 2
    assert state.launch_flags["grad_accum_steps"] == 16
    assert state.advisor_audit_log[-1].action == "ADJUST_LAUNCH_FLAGS"

    # Re-provision with adjusted flags, then hit an unclassified error after cooldown -> advisor 503 -> HALTED.
    for _ in range(3):
        state = runner.step_once(state)
    assert executor.launch_calls[-1]["launch_flags"]["micro_batch_size"] == 2
    assert executor.launch_calls[-1]["launch_flags"]["grad_accum_steps"] == 16

    clock.advance(120.0)
    token3 = state.active_host.fencing_token  # type: ignore[union-attr]
    upload_json_atomic(
        {
            "step": 10,
            "tokens_seen": 100_000,
            "fencing_token": token3,
            "status": "error",
            "error_code": "UNCLASSIFIED_KERNEL_TRAP",
            "timestamp": clock.now,
        },
        hb_uri,
    )
    state = runner.step_once(state)
    assert state.phase == FleetPhase.HALTED
    assert state.active_host is None
    assert state.advisor_audit_log[-1].action == "HALT_AND_ALERT"
    assert state.advisor_audit_log[-1].fallback is True


def test_fleet_runner_cli_exits_cleanly_on_terminal_state(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import scripts.fleet_runner as fleet_cli

    state_uri = f"file://{tmp_path}/cli-state"
    ckpt_uri = f"file://{tmp_path}/cli-ckpt"
    store = FleetStateStore(state_uri)
    store.save(
        FleetState(
            run_id="cli-done",
            phase=FleetPhase.COMPLETED,
            cumulative_usd=4.25,
            step=100,
            tokens_seen=1_000_000,
            updated_at=1_700_000_000.0,
        )
    )

    monkeypatch.setattr(fleet_cli, "_resolve_providers", lambda _spec: [])
    rc = fleet_cli.main(
        [
            "--run-id",
            "cli-done",
            "--state-uri",
            state_uri,
            "--ckpt-uri",
            ckpt_uri,
            "--once",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["phase"] == "COMPLETED"
    assert payload["step"] == 100
    assert payload["cumulative_usd"] == pytest.approx(4.25)


# ---------------------------------------------------------------------------
# Adversarial regression tests (reconcile edge cases, budget, lease, advisor)
# ---------------------------------------------------------------------------


def test_adversarial_reconcile_edge_cases_fail_closed_and_no_duplicates(tmp_path: Path) -> None:
    clock = FakeClock(1_700_000_000.0)
    offer = GpuOffer(
        provider="runpod",
        gpu_type="NVIDIA H100 SXM",
        gpu_id="H100-SXM",
        gpu_count=8,
        hourly_rate_usd=20.0,
        raw={"machine_id": "rp-1", "nvme_gb": 1000},
    )
    provider = FakeProvider("runpod", [offer])
    inst = provider.create_instance(
        InstanceSpec(name="gorgon-fleet-run-1", gpu_type="H100-SXM", gpu_count=8)
    )
    # Sibling run with overlapping prefix (`run-2` vs `run`) must NEVER be adopted as orphan.
    provider.create_instance(
        InstanceSpec(name="gorgon-fleet-run-2-1", gpu_type="H100-SXM", gpu_count=8)
    )
    assert len(provider.created_specs) == 2

    # 1. Missing provider for active_host must fail closed (raise) instead of launching duplicate.
    state_uri_missing = f"file://{tmp_path}/missing-prov"
    store_missing = FleetStateStore(state_uri_missing)
    store_missing.save(
        FleetState(
            run_id="run",
            phase=FleetPhase.TRAINING,
            active_host=ActiveHostRecord(
                provider="runpod",
                instance_id=inst.instance_id,
                name=inst.name,
                machine_id="rp-1",
                gpu_type="NVIDIA H100 SXM",
                gpu_count=8,
                sku_key="h100-sxm:8x",
                hourly_rate_usd=20.0,
                started_at=clock.now - 60.0,
            ),
            updated_at=clock.now,
        )
    )
    vast_only = FakeProvider("vast", [])
    runner_missing = FleetRunner(
        FleetRunnerConfig(
            run_id="run",
            state_uri=state_uri_missing,
            ckpt_uri=f"file://{tmp_path}/ckpt-missing",
        ),
        scheduler=FleetScheduler([vast_only], SchedulerConfig(gpu_count=8)),
        executor=FakeExecutor(clock=clock),
        clock=clock,
    )
    with pytest.raises(RuntimeError, match="not configured"):
        runner_missing.reconcile()
    assert len(vast_only.created_specs) == 0

    # 2. Restarting with phase=PROVISIONING and a live active_host transitions to PREFLIGHT (no duplicate).
    state_uri_prov = f"file://{tmp_path}/mid-prov"
    store_prov = FleetStateStore(state_uri_prov)
    store_prov.save(
        FleetState(
            run_id="run",
            phase=FleetPhase.PROVISIONING,
            active_host=ActiveHostRecord(
                provider="runpod",
                instance_id=inst.instance_id,
                name=inst.name,
                machine_id="rp-1",
                gpu_type="NVIDIA H100 SXM",
                gpu_count=8,
                sku_key="h100-sxm:8x",
                hourly_rate_usd=20.0,
                started_at=clock.now - 10.0,
            ),
            updated_at=clock.now,
        )
    )
    runner_prov = FleetRunner(
        FleetRunnerConfig(
            run_id="run",
            state_uri=state_uri_prov,
            ckpt_uri=f"file://{tmp_path}/ckpt-prov",
        ),
        scheduler=FleetScheduler([provider], SchedulerConfig(gpu_count=8)),
        executor=FakeExecutor(clock=clock),
        clock=clock,
    )
    rec_prov = runner_prov.reconcile()
    assert rec_prov.phase == FleetPhase.PREFLIGHT
    assert len(provider.created_specs) == 2

    # 3. Orphan scan for `run_id="run"` ignores sibling `gorgon-fleet-run-2-1` once `run-1` is terminated.
    provider.instances[inst.instance_id] = replace(inst, status="TERMINATED")
    runner_orphan = FleetRunner(
        FleetRunnerConfig(
            run_id="run",
            state_uri=f"file://{tmp_path}/orphan-check",
            ckpt_uri=f"file://{tmp_path}/ckpt-orphan",
        ),
        scheduler=FleetScheduler([provider], SchedulerConfig(gpu_count=8)),
        executor=FakeExecutor(clock=clock),
        clock=clock,
    )
    rec_orphan = runner_orphan.reconcile()
    assert rec_orphan.phase == FleetPhase.PROVISIONING
    assert rec_orphan.active_host is None

    # 4. Restarting mid-DRAINING after host terminated transitions cleanly to COMPLETED (no InvalidTransitionError).
    state_uri_drain = f"file://{tmp_path}/mid-drain"
    store_drain = FleetStateStore(state_uri_drain)
    store_drain.save(
        FleetState(
            run_id="run",
            phase=FleetPhase.DRAINING,
            step=100,
            active_host=ActiveHostRecord(
                provider="runpod",
                instance_id=inst.instance_id,
                name=inst.name,
                machine_id="rp-1",
                gpu_type="NVIDIA H100 SXM",
                gpu_count=8,
                sku_key="h100-sxm:8x",
                hourly_rate_usd=20.0,
                started_at=clock.now - 30.0,
            ),
            updated_at=clock.now,
        )
    )
    runner_drain = FleetRunner(
        FleetRunnerConfig(
            run_id="run",
            state_uri=state_uri_drain,
            ckpt_uri=f"file://{tmp_path}/ckpt-drain",
            target_steps=100,
        ),
        scheduler=FleetScheduler([provider], SchedulerConfig(gpu_count=8)),
        executor=FakeExecutor(clock=clock),
        clock=clock,
    )
    rec_drain = runner_drain.reconcile()
    assert rec_drain.phase == FleetPhase.COMPLETED
    assert rec_drain.active_host is None


def test_adversarial_budget_after_preflight_and_lease_renewal_during_long_training(
    tmp_path: Path,
) -> None:
    clock = FakeClock(1_700_000_000.0)
    hb_uri = f"file://{tmp_path}/long-hb.json"
    offer = GpuOffer(
        provider="runpod",
        gpu_type="NVIDIA H100 SXM",
        gpu_id="H100-SXM",
        gpu_count=8,
        hourly_rate_usd=36.0,  # $0.01/sec
        raw={"machine_id": "rp-long", "nvme_gb": 1000},
    )

    # Passing preflight that pushes cumulative_usd >= max_budget_usd terminates immediately.
    prov_cap = FakeProvider("runpod", [offer])
    exec_cap = FakeExecutor(clock=clock, preflight_duration_s=15.0)  # $0.15
    runner_cap = FleetRunner(
        FleetRunnerConfig(
            run_id="budget-pf-pass",
            state_uri=f"file://{tmp_path}/budget-pf-pass",
            ckpt_uri=f"file://{tmp_path}/ckpt-pf-pass",
            max_budget_usd=0.10,
        ),
        scheduler=FleetScheduler([prov_cap], SchedulerConfig(gpu_count=8)),
        executor=exec_cap,
        clock=clock,
    )
    st_cap = runner_cap.reconcile()
    st_cap = runner_cap.step_once(st_cap)  # PROVISIONING -> PREFLIGHT
    st_cap = runner_cap.step_once(st_cap)  # PREFLIGHT passes, spend $0.15 >= $0.10 -> BUDGET_EXHAUSTED
    assert st_cap.phase == FleetPhase.BUDGET_EXHAUSTED
    assert st_cap.active_host is None
    assert exec_cap.sync_calls == []

    # Long training (> lease_ttl_seconds=600) renews lease and ignores malformed bool fencing_token.
    prov_long = FakeProvider("runpod", [offer])
    exec_long = FakeExecutor(clock=clock, preflight_duration_s=15.0)
    lease = R2FencingLease(f"file://{tmp_path}/ckpt-long", clock=clock)
    runner_long = FleetRunner(
        FleetRunnerConfig(
            run_id="long-train",
            state_uri=f"file://{tmp_path}/state-long",
            ckpt_uri=f"file://{tmp_path}/ckpt-long",
            heartbeat_uri=hb_uri,
            max_budget_usd=500.0,
            lease_ttl_seconds=600.0,
            target_steps=1000,
        ),
        scheduler=FleetScheduler([prov_long], SchedulerConfig(gpu_count=8)),
        lease=lease,
        executor=exec_long,
        clock=clock,
    )
    st = runner_long.reconcile()
    for _ in range(3):
        st = runner_long.step_once(st)
    assert st.phase == FleetPhase.TRAINING
    token = st.active_host.fencing_token  # type: ignore[union-attr]
    assert token == 1

    # Malformed boolean fencing_token=True (which equals int(1)) MUST be ignored!
    clock.advance(60.0)
    upload_json_atomic({"step": 999, "fencing_token": True, "timestamp": clock.now}, hb_uri)
    st = runner_long.step_once(st)
    assert st.step == 0

    # Advance 400s twice (800s total > 600s initial TTL); lease renewal keeps commit verification valid.
    for step_num in (100, 200):
        clock.advance(400.0)
        upload_json_atomic(
            {
                "step": step_num,
                "fencing_token": token,
                "commit_id": f"commit-{step_num}-{token}",
                "timestamp": clock.now,
            },
            hb_uri,
        )
        st = runner_long.step_once(st)
        assert st.step == step_num
        assert st.last_commit_id == f"commit-{step_num}-{token}"


def test_adversarial_scheduler_and_advisor_guards() -> None:
    # Scheduler skips 0.0 hourly_rate_usd and tie-breaks deterministically across identical $/B tok.
    offers = [
        GpuOffer(
            provider="vast",
            gpu_type="NVIDIA H100 SXM",
            gpu_id="H100-SXM",
            gpu_count=8,
            hourly_rate_usd=0.0,
            raw={"machine_id": "bad-zero"},
        ),
        GpuOffer(
            provider="vast",
            gpu_type="NVIDIA H100 SXM",
            gpu_id="H100-SXM",
            gpu_count=8,
            hourly_rate_usd=20.0,
            region="us-west",
            raw={"machine_id": "good-b"},
        ),
        GpuOffer(
            provider="vast",
            gpu_type="NVIDIA H100 SXM",
            gpu_id="H100-SXM",
            gpu_count=8,
            hourly_rate_usd=20.0,
            region="us-east",
            raw={"machine_id": "good-a"},
        ),
    ]
    sched = FleetScheduler([FakeProvider("vast", offers)], SchedulerConfig(gpu_count=8))
    ranked = sched.rank_offers(now=1000.0)
    assert [r.machine_id for r in ranked] == ["good-a", "good-b"]

    priors: dict[str, float] = {}
    for bad_tps in (float("nan"), float("inf"), 0.0, -5.0, True):
        with pytest.raises(ValueError):
            update_sku_prior(priors, "h100-sxm:8x", bad_tps)  # type: ignore[arg-type]

    # Advisor batch-math invariant holds even when global_tokens_per_step is None.
    ok_same, _, _ = validate_launch_flag_adjustment(
        {"micro_batch_size": 4, "grad_accum_steps": 8},
        {"micro_batch_size": 2, "grad_accum_steps": 16},
        global_tokens_per_step=None,
    )
    assert ok_same is True

    ok_changed, reason_changed, _ = validate_launch_flag_adjustment(
        {"micro_batch_size": 4, "grad_accum_steps": 8},
        {"micro_batch_size": 2},
        global_tokens_per_step=None,
    )
    assert ok_changed is False
    assert "global_tokens_per_step" in reason_changed

    ok_missing_base, _, _ = validate_launch_flag_adjustment(
        {},
        {"micro_batch_size": 2, "grad_accum_steps": 16},
        global_tokens_per_step=None,
    )
    assert ok_missing_base is False

    # scrub_secrets redacts JSON-quoted keys, Basic auth, and nested structures.
    scrubbed = scrub_secrets(
        {
            "lines": [
                '{"GEMINI_API_KEY": "AIzaSySecret123", "Authorization": "Basic dXNlcjpwYXNz"}',
                {"nested": [{"R2_SECRET_ACCESS_KEY": "r2-sec", "ok": "visible"}]},
            ]
        }
    )
    serialized = str(scrubbed)
    assert "AIzaSySecret123" not in serialized
    assert "dXNlcjpwYXNz" not in serialized
    assert "r2-sec" not in serialized
    assert scrubbed["lines"][1]["nested"][0]["ok"] == "visible"


def test_ssh_executor_shell_quoting_and_launch_flags_export(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_cmds: list[str] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured_cmds.append(cmd[-1])
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=json.dumps({"passed": True, "failure_code": "PASS"}),
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)

    repo_dir = "/workspace/my dir; rm -rf /"
    executor = SSHHostExecutor(
        remote_repo_dir=repo_dir,
        train_cmd_template="bash scripts/train.sh",
    )
    host = ActiveHostRecord(
        provider="runpod",
        instance_id="inst-1",
        name="gorgon-fleet-r1-1",
        machine_id="rp-1",
        gpu_type="NVIDIA H100 SXM",
        gpu_count=8,
        sku_key="h100-sxm:8x",
        hourly_rate_usd=20.0,
        started_at=1000.0,
    )
    inst = InstanceInfo(
        provider="runpod",
        instance_id="inst-1",
        name="gorgon-fleet-r1-1",
        status="RUNNING",
        gpu="NVIDIA H100 SXM",
        gpu_count=8,
        cost_per_hr=20.0,
        ssh_host="10.0.0.1",
        ssh_port=22,
    )

    verdict = executor.run_preflight(host, inst)
    assert verdict.passed is True
    assert f"cd {shlex.quote(repo_dir)} && " in captured_cmds[0]

    owner_id = "run-1; whoami"
    resume_commit = "commit-10-1; touch /tmp/pwn"
    flags = {
        "micro_batch_size": 2,
        "grad_accum_steps": 16,
        "custom_unlisted": "a;b",
    }
    executor.launch_training(
        host,
        inst,
        fencing_token=7,
        owner_id=owner_id,
        launch_flags=flags,
        resume_commit_id=resume_commit,
    )
    launch_cmd = captured_cmds[1]
    assert f"cd {shlex.quote(repo_dir)} && " in launch_cmd
    assert f"GORGON_FENCING_TOKEN=7" in launch_cmd
    assert f"GORGON_LEASE_OWNER={shlex.quote(owner_id)}" in launch_cmd
    assert f"GORGON_RESUME_COMMIT={shlex.quote(resume_commit)}" in launch_cmd
    expected_json = json.dumps(flags, sort_keys=True, allow_nan=False)
    assert f"GORGON_LAUNCH_FLAGS_JSON={shlex.quote(expected_json)}" in launch_cmd
    assert "GORGON_MICRO_BATCH_SIZE=2" in launch_cmd
    assert "GORGON_GRAD_ACCUM_STEPS=16" in launch_cmd
    assert "GORGON_CUSTOM_UNLISTED=" not in launch_cmd


def test_training_rejects_omitted_fencing_token_and_invalid_commit_id(tmp_path: Path) -> None:
    clock = FakeClock(1_700_000_000.0)
    hb_uri = f"file://{tmp_path}/hb.json"
    offer = GpuOffer(
        provider="runpod",
        gpu_type="NVIDIA H100 SXM",
        gpu_id="H100-SXM",
        gpu_count=8,
        hourly_rate_usd=20.0,
        raw={"machine_id": "rp-fence", "nvme_gb": 1000},
    )
    provider = FakeProvider("runpod", [offer])
    executor = FakeExecutor(clock=clock)
    runner = FleetRunner(
        FleetRunnerConfig(
            run_id="fence-strict",
            state_uri=f"file://{tmp_path}/state",
            ckpt_uri=f"file://{tmp_path}/ckpt",
            heartbeat_uri=hb_uri,
            max_budget_usd=200.0,
            target_steps=500,
        ),
        scheduler=FleetScheduler([provider], SchedulerConfig(gpu_count=8)),
        executor=executor,
        clock=clock,
    )
    state = runner.reconcile()
    for _ in range(3):
        state = runner.step_once(state)
    assert state.phase == FleetPhase.TRAINING
    assert state.active_host is not None
    token = state.active_host.fencing_token
    assert token == 1
    initial_hb_ts = state.active_host.last_heartbeat_at

    # Heartbeat omitting fencing_token MUST be ignored when host.fencing_token is set.
    clock.advance(60.0)
    upload_json_atomic(
        {"step": 250, "tokens_seen": 9999, "commit_id": "commit-250-1", "timestamp": clock.now},
        hb_uri,
    )
    state = runner.step_once(state)
    assert state.step == 0
    assert state.tokens_seen == 0
    assert state.last_commit_id is None
    assert state.active_host is not None
    assert state.active_host.last_heartbeat_at == initial_hb_ts

    # Heartbeat with valid fencing_token but injected/malformed commit_id MUST ignore commit_id.
    clock.advance(60.0)
    upload_json_atomic(
        {
            "step": 100,
            "fencing_token": token,
            "commit_id": "commit-100-1; rm -rf /",
            "timestamp": clock.now,
        },
        hb_uri,
    )
    state = runner.step_once(state)
    assert state.step == 100
    assert state.last_commit_id is None

    # Valid commit_id matching ^commit-\d+-\d+$ is accepted.
    clock.advance(60.0)
    upload_json_atomic(
        {
            "step": 120,
            "fencing_token": token,
            "commit_id": "commit-120-1",
            "timestamp": clock.now,
        },
        hb_uri,
    )
    state = runner.step_once(state)
    assert state.step == 120
    assert state.last_commit_id == "commit-120-1"


def test_preflight_handles_ssh_unavailable_timeout_and_lease_conflict(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = FakeClock(1_700_000_000.0)
    offer_a = GpuOffer(
        provider="runpod",
        gpu_type="NVIDIA H100 SXM",
        gpu_id="H100-SXM",
        gpu_count=8,
        hourly_rate_usd=20.0,
        raw={"machine_id": "rp-a", "nvme_gb": 1000, "offer_id": "off-a"},
    )
    offer_b = GpuOffer(
        provider="runpod",
        gpu_type="NVIDIA H100 SXM",
        gpu_id="H100-SXM",
        gpu_count=8,
        hourly_rate_usd=22.0,
        raw={"machine_id": "rp-b", "nvme_gb": 1000, "offer_id": "off-b"},
    )

    # 1. SSHHostExecutor.run_preflight converts TimeoutExpired/OSError into a failed verdict.
    def raise_timeout(*args: Any, **kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd=["ssh"], timeout=90.0)

    monkeypatch.setattr(subprocess, "run", raise_timeout)
    ssh_exec = SSHHostExecutor()
    dummy_host = ActiveHostRecord(
        provider="runpod",
        instance_id="inst-t",
        name="gorgon-fleet-t-1",
        machine_id="rp-a",
        gpu_type="NVIDIA H100 SXM",
        gpu_count=8,
        sku_key="h100-sxm:8x",
        hourly_rate_usd=20.0,
        started_at=clock.now,
    )
    dummy_inst = InstanceInfo(
        provider="runpod",
        instance_id="inst-t",
        name="gorgon-fleet-t-1",
        status="RUNNING",
        gpu="NVIDIA H100 SXM",
        gpu_count=8,
        cost_per_hr=20.0,
        ssh_host="10.0.0.1",
        ssh_port=22,
    )
    timeout_verdict = ssh_exec.run_preflight(dummy_host, dummy_inst)
    assert timeout_verdict.passed is False
    assert timeout_verdict.failure_code == PreflightFailureCode.PREFLIGHT_CUDA_ERROR

    # 2. _step_preflight stays in PREFLIGHT on SSH_UNAVAILABLE, and quarantines on TimeoutExpired.
    class FlakyPreflightExecutor(FakeExecutor):
        def __init__(self, *, clock: FakeClock) -> None:
            super().__init__(clock=clock)
            self.mode = "ssh_unavailable"

        def run_preflight(self, host: ActiveHostRecord, instance: InstanceInfo) -> PreflightVerdict:
            if self.mode == "ssh_unavailable":
                raise HostExecutionError("no ssh host yet", failure_code="SSH_UNAVAILABLE")
            if self.mode == "timeout":
                raise subprocess.TimeoutExpired(cmd=["ssh"], timeout=90.0)
            return super().run_preflight(host, instance)

    provider = FakeProvider("runpod", [offer_a, offer_b])
    flaky_exec = FlakyPreflightExecutor(clock=clock)
    lease = R2FencingLease(f"file://{tmp_path}/ckpt", clock=clock)
    runner = FleetRunner(
        FleetRunnerConfig(
            run_id="resilient",
            state_uri=f"file://{tmp_path}/state",
            ckpt_uri=f"file://{tmp_path}/ckpt",
            max_budget_usd=200.0,
            lease_ttl_seconds=60.0,
        ),
        scheduler=FleetScheduler([provider], SchedulerConfig(gpu_count=8)),
        lease=lease,
        executor=flaky_exec,
        clock=clock,
    )
    state = runner.reconcile()
    state = runner.step_once(state)  # PROVISIONING -> PREFLIGHT (rp-a)
    assert state.phase == FleetPhase.PREFLIGHT

    # SSH_UNAVAILABLE keeps host in PREFLIGHT without quarantining or terminating.
    state = runner.step_once(state)
    assert state.phase == FleetPhase.PREFLIGHT
    assert state.active_host is not None
    assert state.active_host.machine_id == "rp-a"
    assert state.quarantine == []

    # TimeoutExpired quarantines rp-a and returns to PROVISIONING without raising.
    flaky_exec.mode = "timeout"
    state = runner.step_once(state)
    assert state.phase == FleetPhase.PROVISIONING
    assert state.active_host is None
    assert any(q.machine_id == "rp-a" for q in state.quarantine)

    # 3. _step_syncing_data retries cleanly on LeaseConflictError until prior lease expires.
    flaky_exec.mode = "pass"
    state = runner.step_once(state)  # PROVISIONING -> PREFLIGHT (rp-b)
    state = runner.step_once(state)  # PREFLIGHT -> SYNCING_DATA
    assert state.phase == FleetPhase.SYNCING_DATA

    # Another owner holds an unexpired lease for 60s.
    lease.acquire("other-owner:inst-old", "rp-old", ttl_seconds=60.0, now=clock.now)
    state = runner.step_once(state)
    assert state.phase == FleetPhase.SYNCING_DATA
    assert flaky_exec.launch_calls == []

    # Once prior lease expires, next tick acquires lease and transitions to TRAINING.
    clock.advance(61.0)
    state = runner.step_once(state)
    assert state.phase == FleetPhase.TRAINING
    assert len(flaky_exec.launch_calls) == 1


def test_orphan_adoption_advances_attempt_counter(tmp_path: Path) -> None:
    clock = FakeClock(1_700_000_000.0)
    offer = GpuOffer(
        provider="runpod",
        gpu_type="NVIDIA H100 SXM",
        gpu_id="H100-SXM",
        gpu_count=8,
        hourly_rate_usd=20.0,
        raw={"machine_id": "rp-1", "nvme_gb": 1000},
    )
    provider = FakeProvider("runpod", [offer])
    orphan = InstanceInfo(
        provider="runpod",
        instance_id="runpod-orphan-5",
        name="gorgon-fleet-orphan-att-5",
        status="RUNNING",
        gpu="NVIDIA H100 SXM",
        gpu_count=8,
        cost_per_hr=20.0,
        ssh_host="10.0.0.5",
        ssh_port=22,
        raw={"machine_id": "rp-1"},
    )
    provider.instances[orphan.instance_id] = orphan

    runner = FleetRunner(
        FleetRunnerConfig(
            run_id="orphan-att",
            state_uri=f"file://{tmp_path}/state",
            ckpt_uri=f"file://{tmp_path}/ckpt",
            max_budget_usd=200.0,
        ),
        scheduler=FleetScheduler([provider], SchedulerConfig(gpu_count=8)),
        executor=FakeExecutor(clock=clock),
        clock=clock,
    )
    state = runner.reconcile()
    assert state.active_host is not None
    assert state.active_host.instance_id == "runpod-orphan-5"
    assert state.attempt == 5

    # If the adopted orphan is lost and runner provisions a replacement, attempt advances to 6.
    provider.instances[orphan.instance_id] = replace(orphan, status="TERMINATED")
    state = runner.step_once(state)  # PREFLIGHT -> PROVISIONING
    assert state.phase == FleetPhase.PROVISIONING
    state = runner.step_once(state)  # PROVISIONING -> PREFLIGHT (attempt 6)
    assert state.attempt == 6
    assert state.active_host is not None
    assert state.active_host.name == "gorgon-fleet-orphan-att-6"


def test_empty_advisor_model_env_falls_back_to_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scripts.fleet_runner as fleet_cli

    for raw_val in ("", "   "):
        monkeypatch.setenv("GORGON_ADVISOR_MODEL", raw_val)
        cfg = AdvisorConfig()
        assert cfg.model == DEFAULT_ADVISOR_MODEL
        args = fleet_cli.build_parser().parse_args(
            ["--run-id", "r1", "--state-uri", "file:///tmp/s", "--ckpt-uri", "file:///tmp/c"]
        )
        assert args.advisor_model == DEFAULT_ADVISOR_MODEL


def test_default_bad_host_denylist_skips_verified_broken_machines() -> None:
    """#629: fleet_runner loads default bad-host denylist (Vast 140139/161177/162125, RunPod caamjkifeh6u) and skips them."""
    import scripts.fleet_runner as fleet_cli
    from src.ops.cloud.models import GpuOffer
    from src.ops.fleet.scheduler import DEFAULT_BAD_HOST_DENYLIST, FleetScheduler, SchedulerConfig

    default_deny = fleet_cli._resolve_denylist(None, include_defaults=True)
    for pair in (
        ("vast", "140139"),
        ("vast", "161177"),
        ("vast", "162125"),
        ("runpod", "caamjkifeh6u"),
    ):
        assert pair in DEFAULT_BAD_HOST_DENYLIST
        assert pair in default_deny

    class _StubProvider:
        def __init__(self, name: str, offers: list[GpuOffer]) -> None:
            self.name = name
            self._offers = offers

        def list_prices(self, **_kw: object) -> list[GpuOffer]:
            return list(self._offers)

    vast_offers = [
        GpuOffer(provider="vast", gpu_type="H200", gpu_id="bad1", gpu_count=8, hourly_rate_usd=10.0, raw={"machine_id": 140139, "disk_space": 600}),
        GpuOffer(provider="vast", gpu_type="H200", gpu_id="bad2", gpu_count=8, hourly_rate_usd=10.5, raw={"machine_id": 161177, "disk_space": 600}),
        GpuOffer(provider="vast", gpu_type="H200", gpu_id="bad3", gpu_count=8, hourly_rate_usd=11.0, raw={"machine_id": 162125, "disk_space": 600}),
        GpuOffer(provider="vast", gpu_type="H200", gpu_id="good1", gpu_count=8, hourly_rate_usd=12.0, raw={"machine_id": 999999, "disk_space": 600}),
    ]
    rp_offers = [
        GpuOffer(provider="runpod", gpu_type="H200", gpu_id="bad-rp", gpu_count=8, hourly_rate_usd=9.0, raw={"machineId": "caamjkifeh6u", "disk_space": 600}),
        GpuOffer(provider="runpod", gpu_type="H200", gpu_id="good-rp", gpu_count=8, hourly_rate_usd=13.0, raw={"machineId": "healthy-rp-1", "disk_space": 600}),
    ]

    sched = FleetScheduler(
        [_StubProvider("vast", vast_offers), _StubProvider("runpod", rp_offers)],  # type: ignore[list-item]
        SchedulerConfig(gpu_filter="H200", gpu_count=8, min_nvme_gb=400.0, denylist=default_deny),
    )
    ranked = sched.rank_offers(now=1_700_000_000.0)
    assert [(r.offer.provider, r.machine_id) for r in ranked] == [
        ("vast", "999999"),
        ("runpod", "healthy-rp-1"),
    ]




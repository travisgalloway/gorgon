# Proposal

## Why

Multi-day pretraining runs across preemptible cloud GPU providers (RunPod, Shadeform, Vast.ai) still require manual intervention to recover from spot preemptions, silent host stalls, crippled hardware, and budget tracking across host replacements. Now that Phase 0 (`#614` `ComputeProvider` adapters), Phase 1 (`#621` immutable R2 commits + `R2FencingLease`), and Phase 2 (`#622` 15-second GPU pre-flight gate) are merged, Phase 3 (`#623`) closes the loop with a deterministic, crash-safe fleet runner and a strictly bounded escalation advisor.

## What Changes

- **Durable Fleet State Machine (`src/ops/fleet/state.py`, `src/ops/fleet/runner.py`, `scripts/fleet_runner.py`):**
  - Implement a portable, above-the-seam state machine with states `IDLE -> PROVISIONING -> PREFLIGHT -> SYNCING_DATA -> TRAINING -> DRAINING -> COMPLETED | BUDGET_EXHAUSTED | HALTED`.
  - Persist `fleet_state.json` atomically in R2 (`cumulative_usd`, `step`, `tokens_seen`, `active_host`, `host_history`, `quarantine`, `advisor_audit_log`, `sku_throughput_priors`) so restarting `scripts/fleet_runner.py` after crashes or `SIGKILL` reconciles live provider state idempotently with zero duplicate launches.
  - Integrate with `R2FencingLease` (`#621`) and R2 heartbeat staleness monitoring (`> 20 min` default) to detect silent preemptions/stalls and prevent zombie hosts from corrupting checkpoints.
- **Deterministic `$/B tok` Scheduler & Quarantine (`src/ops/fleet/scheduler.py`):**
  - Query `#614` `ComputeProvider`s (`RunPodProvider`, `ShadeformProvider`, `VastProvider`), filter offers by topology/GPU count, local NVMe capacity, hourly rate cap, and active quarantine, and rank deterministically by estimated `$/B tokens` using per-SKU `tok/s` priors updated from measured runs.
  - Gate every provisioned host with the `#622` 15-second pre-flight check before shard synchronization; terminate failing hosts and quarantine `(provider, machine_id)` for 72 hours.
  - Enforce a hard `max_budget_usd` cap that accounts for all billed compute, including failed pre-flight spend, and auto-terminates active hosts upon exhaustion.
- **Bounded Gemini Escalation Advisor (`src/ops/fleet/advisor.py`):**
  - Invoke ONLY on unclassified errors, repeated crash loops, or loss-NaN/divergence (never on deterministic failure classes such as `PREFLIGHT_*`, `BUDGET_EXHAUSTED`, or single-occurrence preemption).
  - Use the official `google-genai` SDK imported lazily so portable imports and mocked tests work without `google-genai` installed, with centralized model configuration (`DEFAULT_ADVISOR_MODEL = "gemini-2.5-flash"`) and strict Pydantic/JSON `response_schema` constrained to a closed action allowlist: `QUARANTINE_HOST_AND_RETRY`, `ADJUST_LAUNCH_FLAGS` (whitelisted flags only, validated in Python to preserve `global_tokens_per_step`), `ROLLBACK_CHECKPOINT`, and `HALT_AND_ALERT`.
  - Scrub all secrets (`R2_*`, `AWS_*`, `HF_TOKEN`, `*_API_KEY`, bearer tokens, URL credentials) before sending diagnostics, enforce `max_advisor_calls` and cooldown windows, and fail safely to `HALT_AND_ALERT` on timeout, SDK/network error, missing API key, or invalid/non-allowlisted output.
- **Hardware-Seam Guard, Hermetic Simulation Tests & Living Docs:**
  - Register all new `src/ops/fleet/` modules (`state`, `scheduler`, `advisor`, `runner`) in `tests/test_import_guard.py::PORTABLE_MODULES`.
  - Add hermetic simulation tests covering mid-training `SIGKILL` recovery, zombie fencing rejection, 72h pre-flight quarantine, budget exhaustion auto-termination (including failed pre-flight spend), and bounded advisor invariants.
  - Update `docs/infrastructure.md`, `docs/feature-matrix.md`, and `docs/test-plan.md`.

### Scope & Non-Goals

- **In Scope (`#623`):** Portable fleet orchestration modules under `src/ops/fleet/`, `scripts/fleet_runner.py` CLI, R2-persisted `fleet_state.json`, deterministic `$/B tok` ranking and 72h quarantine, heartbeat staleness and budget enforcement, bounded `google-genai` escalation advisor, hermetic simulation tests, seam-guard registration, and documentation updates.
- **Non-Goals:**
  - Modifying hardware backends (`torch`/`mlx`), `src/ops/cloud/` provider protocols (`#614`), `R2FencingLease` (`#621`), or `scripts/preflight_gpu.py` (`#622`) contracts.
  - Multi-node (cross-host) distributed training orchestration (single-host multi-GPU topology per active lease).
  - Unbounded agentic shell execution or automatic arbitrary flag/code mutation by the advisor.
  - Live paid cloud provisioning in CI (all fleet scenarios are verified hermetically via mocked providers, clocks, and R2 stores).

## Capabilities

### New Capabilities

- `cloud-ops/preemptible-fleet-runner`: Durable R2-backed preemptible GPU fleet state machine, deterministic `$/B tok` multi-provider scheduler with 72h pre-flight quarantine and hard USD budget enforcement, and bounded `google-genai` escalation advisor with secret redaction and strict action/invariant validation.

### Modified Capabilities

<!-- None: #614 multi-provider-compute, #621 fleet-fencing-lease, and #622 gpu-preflight-gate requirements remain unchanged. -->

## Impact

- **Affected Issues:** Closes `#623`; builds directly on merged `#614`, `#621`, and `#622`.
- **New Code:** `src/ops/fleet/state.py`, `src/ops/fleet/scheduler.py`, `src/ops/fleet/advisor.py`, `src/ops/fleet/runner.py`, `scripts/fleet_runner.py`, `tests/test_fleet_runner.py`.
- **Modified Code & Docs:** `src/ops/fleet/__init__.py`, `tests/test_import_guard.py`, `pyproject.toml` (optional `advisor` extra for `google-genai` if desired; lazy-imported so zero hard runtime dependency), `docs/infrastructure.md`, `docs/feature-matrix.md`, `docs/test-plan.md`.
- **Architectural Invariants:** All `src/ops/fleet/*` modules remain strictly above the hardware seam (`tests/test_import_guard.py`) with zero `torch`/`mlx`/`bitsandbytes`/`fla`/`triton` imports.

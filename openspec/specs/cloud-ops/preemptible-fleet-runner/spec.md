# cloud-ops/preemptible-fleet-runner Specification

## Purpose

Provide a deterministic, crash-idempotent, budget-bounded preemptible GPU fleet runner (`src/ops/fleet/`, `scripts/fleet_runner.py`) backed by an R2 state ledger, `$/B tok` multi-provider scheduling, 72h pre-flight quarantine, fencing lease coordination, and a strictly bounded `google-genai` escalation advisor.

## Requirements

### Requirement: Durable R2-backed fleet state machine and crash-idempotent reconciliation
The fleet runner SHALL manage lifecycle states (`IDLE`, `PROVISIONING`, `PREFLIGHT`, `SYNCING_DATA`, `TRAINING`, `DRAINING`, `COMPLETED`, `BUDGET_EXHAUSTED`, `HALTED`) and persist `fleet_state.json` atomically in R2. On startup or restart after `SIGKILL`, the runner MUST reconcile live compute provider instances against `fleet_state.json` before provisioning so no duplicate hosts are launched.

#### Scenario: Restart after mid-training SIGKILL reconciles live host without duplicate launches
- **WHEN** the fleet runner process is killed abruptly (`SIGKILL`) while an instance is in `TRAINING` and `fleet_state.json` records that `active_host`
- **THEN** a restarted runner loads `fleet_state.json`, queries the recorded compute provider for `active_host`, resumes monitoring if the host is still `RUNNING` and healthy, or transitions cleanly to re-provision a single replacement host if the prior host was terminated, launching zero duplicate instances

#### Scenario: Terminal states halt further provisioning
- **WHEN** `fleet_state.json` is in `COMPLETED`, `BUDGET_EXHAUSTED`, or `HALTED`
- **THEN** the runner performs no new provisioning and exits cleanly with a status reflecting the terminal state

#### Scenario: Active fencing lease prevents zombie host corruption across replacement
- **WHEN** host A holds an older fencing token, is preempted or partitioned, and host B is provisioned and acquires a higher fencing token from `lease.json`
- **THEN** any delayed checkpoint publication from zombie host A is rejected by fencing verification and the fleet state advances solely from host B's verified commits

### Requirement: Deterministic dollar-per-billion-tokens multi-provider scheduler
The scheduler SHALL query configured providers (`runpod`, `shadeform`, `vast`), filter offers by GPU topology/count, local NVMe capacity, hourly price cap, stock, and active quarantine, and rank remaining offers deterministically by estimated `$/B tokens` using per-SKU `tok/s` priors updated from measured runs.

#### Scenario: Candidates are filtered and ranked deterministically by estimated $/B tokens
- **WHEN** multiple providers return offers with varying GPU counts, hourly rates, and SKU throughput priors
- **THEN** offers violating GPU count, NVMe, hourly cap, stock, or active quarantine constraints are excluded and the remaining offers are ordered deterministically by ascending estimated `$/B tokens` with stable tie-breaking

#### Scenario: Measured training throughput updates per-SKU priors
- **WHEN** an active host completes training intervals with measured `tokens_per_second`
- **THEN** the runner updates that SKU's throughput prior in `fleet_state.json` so subsequent scheduling rounds reflect observed hardware speed

### Requirement: Pre-flight gate enforcement and 72-hour host quarantine
Before synchronizing dataset shards or launching training, the runner MUST run the 15-second GPU pre-flight gate. On any non-`PASS` verdict, the runner MUST terminate the host, add its elapsed cost to `cumulative_usd`, and quarantine `(provider, machine_id)` for 72 hours in `fleet_state.json`.

#### Scenario: Crippled host failing pre-flight is terminated and quarantined for 72 hours
- **WHEN** a freshly provisioned host fails pre-flight with `PREFLIGHT_LOW_NCCL` or `PREFLIGHT_LOW_POWER`
- **THEN** the runner terminates the instance immediately before shard sync, adds its elapsed pre-flight cost to `cumulative_usd`, records `(provider, machine_id)` in `quarantine` with `expires_at == now + 72h`, and selects the next ranked non-quarantined candidate

#### Scenario: Expired quarantine entry becomes eligible again
- **WHEN** the current timestamp passes a quarantined `(provider, machine_id)` entry's `expires_at`
- **THEN** the scheduler purges or ignores the expired quarantine entry and allows that machine to be considered again

### Requirement: Hard USD budget cap and silent preemption heartbeat monitoring
The runner MUST track `cumulative_usd` across all hosts—including failed pre-flight spend—and auto-terminate active hosts into `BUDGET_EXHAUSTED` once `max_budget_usd` is reached. During `TRAINING`, the runner MUST detect silent preemption or stalls when the R2 heartbeat is stale beyond `20 minutes` (configurable) and replace the host.

#### Scenario: Budget exhaustion including failed pre-flight spend triggers auto-termination
- **WHEN** cumulative spend from prior runs, failed pre-flight hosts, and the active host reaches `max_budget_usd`
- **THEN** the runner terminates the active host, records final spend in `fleet_state.json`, transitions to `BUDGET_EXHAUSTED`, and does not provision another host

#### Scenario: Stale R2 heartbeat beyond 20 minutes triggers stall recovery
- **WHEN** an active host in `TRAINING` has not updated its R2 heartbeat for more than `20 minutes`
- **THEN** the runner classifies the host as stalled/silently preempted, terminates the instance via its provider API, records the incident in `host_history`, and transitions back to `PROVISIONING` if budget remains

### Requirement: Bounded escalation advisor with secret redaction and invariant validation
The advisor SHALL run ONLY on unclassified errors, repeated crash loops, or loss-NaN/divergence (never on `PREFLIGHT_*`, `BUDGET_EXHAUSTED`, or single preemption). It MUST scrub all secrets before dispatch, constrain outputs to `QUARANTINE_HOST_AND_RETRY`, `ADJUST_LAUNCH_FLAGS` (preserving `global_tokens_per_step`), `ROLLBACK_CHECKPOINT`, or `HALT_AND_ALERT`, enforce call limits and cooldowns, and fail safely to `HALT_AND_ALERT`.

#### Scenario: Known deterministic failures bypass the escalation advisor
- **WHEN** a host fails with `PREFLIGHT_LOW_NCCL`, hits `BUDGET_EXHAUSTED`, or experiences a single spot preemption
- **THEN** the escalation advisor is not invoked and deterministic state-machine rules handle recovery or termination

#### Scenario: Diagnostics are scrubbed of all secrets before advisor invocation
- **WHEN** diagnostic logs or environment snippets contain `R2_SECRET_ACCESS_KEY`, `AWS_SECRET_ACCESS_KEY`, `HF_TOKEN`, `RUNPOD_API_KEY`, `Authorization: Bearer ...`, or `https://user:pass@host` credentials
- **THEN** all sensitive values are replaced with `[REDACTED]` before leaving the process

#### Scenario: Flag adjustment preserving global_tokens_per_step is accepted and invariant violation is rejected
- **WHEN** the advisor returns `ADJUST_LAUNCH_FLAGS` with whitelisted flags that preserve `global_tokens_per_step` (for example halving `micro_batch_size` and doubling `grad_accum_steps`)
- **THEN** validation accepts the action; conversely, if the proposed flags alter `global_tokens_per_step` or include a non-whitelisted flag, validation rejects the response and falls back to `HALT_AND_ALERT`

#### Scenario: Advisor call cap, cooldown, missing key, timeout, or invalid action fail safe to HALT_AND_ALERT
- **WHEN** `max_advisor_calls` is reached, the cooldown window is active, the API key is missing, the backend times out or raises an error, or the response contains an unknown action
- **THEN** the advisor deterministically returns `HALT_AND_ALERT`, records the outcome in `advisor_audit_log`, and the runner transitions to `HALTED`

### Requirement: Hardware-seam isolation for fleet runner modules
All new portable fleet runner modules (`src.ops.fleet.state`, `src.ops.fleet.scheduler`, `src.ops.fleet.advisor`, `src.ops.fleet.runner`) MUST reside strictly above the hardware seam with zero imports of `torch`, `mlx`, `bitsandbytes`, `fla`, or `triton`, MUST import optional advisor SDK dependencies lazily, and MUST be registered in `tests/test_import_guard.py::PORTABLE_MODULES`.

#### Scenario: Importing fleet runner modules in a fresh interpreter leaks no backend libraries
- **WHEN** `src.ops.fleet`, `src.ops.fleet.state`, `src.ops.fleet.scheduler`, `src.ops.fleet.advisor`, and `src.ops.fleet.runner` are imported in a clean Python subprocess without `google-genai` or GPU libraries installed
- **THEN** import succeeds and none of `torch`, `mlx`, `bitsandbytes`, `fla`, or `triton` appear in `sys.modules`

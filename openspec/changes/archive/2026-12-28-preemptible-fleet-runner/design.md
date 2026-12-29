# Design

## Context

See `proposal.md` for motivation and scope (`#623`). This change completes Phase 3 of the deterministic preemptible fleet runner by composing three already-merged portable foundations above the hardware seam (`src/model/interface.py`):

- **Phase 0 (`#614` — `src/ops/cloud/`):** `ComputeProvider` protocol (`list_prices`, `find_active_by_name`, `create_instance`, `get_instance`, `list_instances`, `stop_instance`, `terminate_instance`), normalized `GpuOffer` / `InstanceInfo` / `InstanceSpec` models, and `get_provider` / `list_configured_providers` registry (`RunPodProvider`, `ShadeformProvider`, `VastProvider`).
- **Phase 1 (`#621` — `src/ops/fleet/lease.py`, `src/data/r2_sync.py`):** `R2FencingLease` (`acquire`, `renew`, `verify`, `release` against `<ckpt_uri>/lease.json`), atomic JSON R2 helpers (`upload_json_atomic`, `read_json_if_exists`), immutable `commit-<step>-<token>/` manifests, and `COMMIT_LATEST` publication.
- **Phase 2 (`#622` — `src/ops/fleet/preflight.py`, `scripts/preflight_gpu.py`):** 15-second fail-fast GPU pre-flight gate emitting `PreflightVerdict` (`PASS`, `PREFLIGHT_NO_GCC`, `PREFLIGHT_CUDA_ERROR`, `PREFLIGHT_LOW_POWER`, `PREFLIGHT_LOW_DISK`, `PREFLIGHT_LOW_NCCL`).
- **Preemption & Heartbeats (`#431` — `src/train/preemption.py`):** `PreemptionGuard` writes atomic `heartbeat.json` locally and mirrors it to R2 (`heartbeat_uri`).

All new modules under `src/ops/fleet/` must remain strictly portable (zero `torch`, `mlx`, `bitsandbytes`, `fla`, or `triton` imports) and registered in `tests/test_import_guard.py::PORTABLE_MODULES`.

## Goals / Non-Goals

**Goals:**
- Provide a clean separation of concerns across four focused portable modules (`state.py`, `scheduler.py`, `advisor.py`, `runner.py`) plus a thin CLI entrypoint (`scripts/fleet_runner.py`).
- Guarantee crash-idempotent recovery after `SIGKILL` via atomic R2 persistence of `fleet_state.json` and live-provider reconciliation before provisioning.
- Make every scheduling, quarantine, budget, and staleness decision deterministic and injectably testable (clock, R2 store, providers, host executor, advisor client).
- Isolate the optional `google-genai` advisor behind strict trigger filtering, secret redaction, schema-constrained action allowlists, Python-side `global_tokens_per_step` invariant checks, call caps, cooldowns, and `HALT_AND_ALERT` fail-safe defaults.

**Non-Goals:**
- Changing existing `ComputeProvider`, `R2FencingLease`, or `PreflightVerdict` contracts.
- Multi-node distributed training across multiple concurrent hosts (one active single-host lease at a time).
- Requiring `google-genai` as a mandatory base dependency in `pyproject.toml`.

## Architecture & State Machine

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> PROVISIONING : start / reconcile (no active host)
    IDLE --> TRAINING : reconcile (live healthy active_host)
    IDLE --> COMPLETED : target step/tokens already reached
    IDLE --> BUDGET_EXHAUSTED : cumulative_usd >= max_budget_usd

    PROVISIONING --> PREFLIGHT : instance RUNNING & SSH ready
    PROVISIONING --> BUDGET_EXHAUSTED : budget exceeded
    PROVISIONING --> HALTED : no eligible offers / advisor HALT_AND_ALERT

    PREFLIGHT --> SYNCING_DATA : verdict.passed == True
    PREFLIGHT --> PROVISIONING : preflight failed (terminate + 72h quarantine + bill spend)
    PREFLIGHT --> BUDGET_EXHAUSTED : failed preflight spend >= max_budget_usd

    SYNCING_DATA --> TRAINING : shards verified & train launched
    SYNCING_DATA --> PROVISIONING : host lost / sync error (retryable)
    SYNCING_DATA --> HALTED : unrecoverable / advisor HALT_AND_ALERT

    TRAINING --> DRAINING : target reached OR budget cap OR graceful stop
    TRAINING --> PROVISIONING : preemption / stale heartbeat (>20m) / crash recovery
    TRAINING --> HALTED : advisor HALT_AND_ALERT or unrecoverable failure

    DRAINING --> COMPLETED : final commit verified & host terminated
    DRAINING --> BUDGET_EXHAUSTED : budget cap reached & host terminated
    DRAINING --> HALTED : halt requested & host terminated

    COMPLETED --> [*]
    BUDGET_EXHAUSTED --> [*]
    HALTED --> [*]
```

### Module Layout & Data Flow

```mermaid
flowchart LR
    CLI["scripts/fleet_runner.py"] --> Runner["src/ops/fleet/runner.py<br/>FleetRunner"]
    Runner --> State["src/ops/fleet/state.py<br/>FleetStateStore (fleet_state.json)"]
    Runner --> Sched["src/ops/fleet/scheduler.py<br/>FleetScheduler ($/B tok + 72h quarantine)"]
    Runner --> Adv["src/ops/fleet/advisor.py<br/>EscalationAdvisor (lazy google-genai)"]
    Runner --> Lease["src/ops/fleet/lease.py<br/>R2FencingLease"]
    Runner --> Preflight["src/ops/fleet/preflight.py<br/>PreflightVerdict"]
    Sched --> Cloud["src/ops/cloud/<br/>RunPod / Shadeform / Vast"]
    State --> R2["src/data/r2_sync.py<br/>upload_json_atomic / read_json_if_exists"]
```

## Decisions

### 1. Module Split under `src/ops/fleet/`
- **Decision:** Split implementation into four cohesive portable modules plus one CLI wrapper:
  - `src/ops/fleet/state.py`: `FleetPhase` enum (`IDLE`, `PROVISIONING`, `PREFLIGHT`, `SYNCING_DATA`, `TRAINING`, `DRAINING`, `COMPLETED`, `BUDGET_EXHAUSTED`, `HALTED`), `ActiveHostRecord`, `HostHistoryEntry`, `QuarantineEntry`, `AdvisorAuditEntry`, `FleetState`, and `FleetStateStore` (backed by `read_json_if_exists` / `upload_json_atomic` for `<state_uri>/fleet_state.json` with strict RFC 8259 JSON validation).
  - `src/ops/fleet/scheduler.py`: `SchedulerConfig`, `OfferRanking`, `DEFAULT_SKU_TOK_PER_SEC`, `extract_machine_id(offer_or_instance)`, `estimate_cost_per_billion_tokens(hourly_rate_usd, tok_per_sec)`, `update_sku_prior(priors, sku, measured_tok_per_sec, alpha=0.3)`, and `FleetScheduler` (multi-provider offer aggregation, filtering by GPU count / NVMe / max hourly rate / stock / active 72h quarantine, deterministic ranking).
  - `src/ops/fleet/advisor.py`: `DEFAULT_ADVISOR_MODEL = "gemini-2.5-flash"`, `AdvisorAction` enum (`QUARANTINE_HOST_AND_RETRY`, `ADJUST_LAUNCH_FLAGS`, `ROLLBACK_CHECKPOINT`, `HALT_AND_ALERT`), `AdvisorTrigger` enum (`UNCLASSIFIED_ERROR`, `REPEATED_CRASH_LOOP`, `LOSS_NAN_DIVERGENCE`), `WHITELISTED_LAUNCH_FLAGS`, `scrub_secrets(text_or_obj)`, `validate_launch_flag_adjustment(current_flags, proposed_flags, global_tokens_per_step)`, `AdvisorConfig`, `AdvisorDecision`, and `EscalationAdvisor`.
  - `src/ops/fleet/runner.py`: `FleetRunnerConfig`, `HostExecutor` protocol (abstracting SSH preflight, shard sync, training launch, and graceful drain so unit/simulation tests run hermetically without SSH or real clouds), and `FleetRunner` orchestrating reconciliation, state transitions, lease verification, heartbeat staleness checks, budget accounting, and bounded advisor escalation.
  - `scripts/fleet_runner.py`: CLI entrypoint supporting `--state-uri`, `--ckpt-uri`, `--heartbeat-uri`, `--providers`, `--gpu-filter`, `--gpu-count`, `--min-nvme-gb`, `--max-hourly-usd`, `--max-budget-usd`, `--heartbeat-timeout-min` (default `20.0`), `--quarantine-hours` (default `72.0`), `--target-steps`, `--target-tokens`, `--advisor-model`, `--max-advisor-calls`, `--advisor-cooldown-sec`, `--once` / `--dry-run`, and `--json`.
- **Rationale:** Separating state schema, ranking/quarantine math, advisor safety boundary, and orchestration loop keeps each unit small, directly testable, and easy to audit.
- **Alternative Considered:** Putting all logic in `scripts/fleet_runner.py` — rejected because `scripts/` modules are harder to guard with `tests/test_import_guard.py` and compose across tests.

### 2. Crash-Idempotent Reconciliation (`fleet_state.json` + Live Provider State)
- **Decision:** Persist `fleet_state.json` atomically to R2 before and after every state transition (`IDLE -> PROVISIONING -> PREFLIGHT -> SYNCING_DATA -> TRAINING -> DRAINING -> terminal`). On `PROVISIONING`, assign a deterministic instance name prefix (`gorgon-fleet-<run_id>-<attempt>`) and reconcile on startup by:
  1. Reading `fleet_state.json` (or initializing `IDLE` if absent).
  2. If `active_host` is present, calling `provider.get_instance(active_host.instance_id)` (and falling back to `provider.find_active_by_name(active_host.name)`).
  3. If the live instance is `RUNNING` (or `PENDING` during provisioning), adopting it without launching a second instance; if it is inactive (`TERMINATED`, `EXITED`, `FAILED`, `STOPPED`, or `None`), settling its accrued spend into `cumulative_usd`, appending to `host_history`, clearing `active_host`, and proceeding to budget check + `PROVISIONING`.
  4. Also checking `provider.list_instances()` for any orphaned active instance matching the run's `name_prefix` when `active_host` is `None` (handles the narrow window where `SIGKILL` occurred after `create_instance` returned on the provider side but before `fleet_state.json` was persisted).
- **Rationale:** Eliminates duplicate billable GPU launches across every `SIGKILL` timing window.
- **Alternative Considered:** Relying solely on `fleet_state.json` without `list_instances()` orphan check — rejected because a crash between `create_instance()` and `upload_json_atomic()` would otherwise leak a running pod.

### 3. Deterministic `$/B tok` Ranking & 72h Quarantine Key
- **Decision:**
  - Normalize SKU key via `canonical_gpu_family(offer.gpu_type)` plus interconnect tier (`sxm`/`pcie` when present) and `gpu_count`, e.g. `h100-sxm:8x` or `a100:4x`.
  - Compute `estimated_usd_per_b_tokens = (hourly_rate_usd / 3600.0) * (1e9 / estimated_tok_per_sec)`.
  - Tie-break deterministically by `(estimated_usd_per_b_tokens, hourly_rate_usd, provider, gpu_id, offer_id_or_machine_id)`.
  - Extract `machine_id` deterministically from `offer.raw` / `instance.raw` (`machine_id`, `machineId`, `host_id`, `hostId`, `offer_id`, falling back to `gpu_id` or `instance_id`), and quarantine `(provider, machine_id)` for `quarantine_hours` (default `72.0` hours = `259200.0` seconds).
  - Update per-SKU `tok/s` priors using an exponential moving average (`alpha = 0.3`, clamped to finite positive values) whenever a host reports measured `tokens_per_second > 0`.
- **Rationale:** Pure deterministic math ensures reproducible scheduling decisions and adapts to real-world hardware throughput differences without LLM involvement.

### 4. Budget Accounting & Heartbeat Staleness
- **Decision:**
  - Track `cumulative_usd` monotonically in `fleet_state.json`. Every host records `hourly_rate_usd`, `started_at`, and `billed_usd`. On every poll tick and on host termination/pre-flight failure, compute incremental elapsed cost (`max(0.0, now - started_at) / 3600.0 * hourly_rate_usd`, taking `max(prev_billed_usd, elapsed_usd)` so clocks never double-count or decrease spend) and add only the delta to `cumulative_usd`.
  - Enforce `cumulative_usd >= max_budget_usd` at every transition gate, including immediately after a failed pre-flight run.
  - During `TRAINING`, read `heartbeat_uri` via `read_json_if_exists`. Extract timestamp (`timestamp` or `updated_at`, falling back to `active_host.training_started_at` during initial grace period). If `now - last_hb_ts > heartbeat_timeout_seconds` (default `1200.0`s = 20 min), terminate the host, record `HEARTBEAT_STALE` in `host_history`, and transition to `PROVISIONING`.
- **Rationale:** Guarantees failed pre-flight hosts cannot silently burn past `max_budget_usd` and detects silent spot preemptions/GPU hangs without waiting indefinitely.

### 5. Bounded `google-genai` Escalation Advisor
- **Decision:**
  - **Lazy official SDK import:** Import `from google import genai` and `from google.genai import types` only inside `_call_gemini(...)`. Never import deprecated `google.generativeai`. Add optional extra `advisor = ["google-genai>=1.0", "pydantic>=2.0"]` in `pyproject.toml` (or validate via `pydantic` when available with stdlib JSON Schema fallback so tests run even without `google-genai`).
  - **Centralized model config:** `DEFAULT_ADVISOR_MODEL = "gemini-2.5-flash"`, overridable via `GORGON_ADVISOR_MODEL` env var or `--advisor-model` / `AdvisorConfig.model`.
  - **Strict trigger gate:** Only `UNCLASSIFIED_ERROR`, `REPEATED_CRASH_LOOP` (crash count `>= crash_loop_threshold`, default `3`), and `LOSS_NAN_DIVERGENCE` may invoke the advisor. Deterministic events (`PREFLIGHT_*`, `BUDGET_EXHAUSTED`, single preemption, single stale heartbeat) are explicitly rejected by `should_escalate(...)`.
  - **Secret redaction (`scrub_secrets`):** Recursively redact env var names matching `(R2_|AWS_|HF_TOKEN|.*_API_KEY|.*_SECRET|.*_TOKEN|.*_PASSWORD)`, regex-scrub `Authorization: Bearer <token>`, `x-api-key: <val>`, inline `KEY=VALUE` assignments for sensitive keys, and URL userinfo (`scheme://user:pass@host` → `scheme://[REDACTED]@host`).
  - **Closed action allowlist & invariant check:**
    - `QUARANTINE_HOST_AND_RETRY`
    - `ADJUST_LAUNCH_FLAGS` — allowed keys strictly limited to `WHITELISTED_LAUNCH_FLAGS = frozenset({"micro_batch_size", "grad_accum_steps", "activation_checkpointing", "nccl_timeout_sec", "dataloader_num_workers"})`. Python validation verifies `new_micro_batch_size * new_grad_accum_steps * seq_len * dp_size == global_tokens_per_step` (and positive integer bounds). Any unknown flag or invariant mismatch forces `HALT_AND_ALERT`.
    - `ROLLBACK_CHECKPOINT` — optional validated `target_commit_id` (must match `commit-\d+-\d+` or `None` for previous verified commit).
    - `HALT_AND_ALERT`
  - **Budgeting & fail-safe:** Enforce `max_advisor_calls` (default `3`) and `cooldown_seconds` (default `900.0`). Any timeout, missing `GEMINI_API_KEY` / `GOOGLE_API_KEY`, SDK exception, malformed JSON, unknown action, or failed invariant check deterministically returns `HALT_AND_ALERT` and appends an entry to `advisor_audit_log`.
- **Rationale:** Keeps AI escalation strictly bounded, auditable, secret-safe, and incapable of altering training math or running arbitrary commands.

## Risks / Trade-offs

- **[Risk] Clock skew between control plane and remote host heartbeats** → Mitigation: Use monotonic deltas for local elapsed billing where possible and allow a startup grace window (`active_host.training_started_at`) before triggering the 20-minute heartbeat staleness timeout.
- **[Risk] `fleet_state.json` lost update if two runner processes start simultaneously** → Mitigation: Single-writer `R2FencingLease` protects checkpoint publication, and `FleetRunner` checks live provider instances by run prefix before creating any instance. Document single-controller operation in `docs/infrastructure.md`.
- **[Risk] Provider API transient errors during reconciliation** → Mitigation: Retry transient read errors with bounded backoff and fail closed (do not launch a duplicate host when provider state is unknown).
- **[Risk] `google-genai` not installed in minimal/CI environments** → Mitigation: Lazy import inside `_call_gemini`, injectable `client_fn` for hermetic testing, and automatic fail-safe to `HALT_AND_ALERT` when the SDK or API key is unavailable.

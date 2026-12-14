# Proposal: Durable R2 Checkpoint Synchronization and Preemption Recovery

## Issue & Motivation

Addresses **GitHub Issue #431**: `[MVP Train] Durable R2 checkpoint synchronization and preemption recovery`.

During multi-day 50B–70B token MVP pretraining on cloud GPU spot/on-demand instances, instance preemptions, transient object-storage errors, or runaway compute spend can destroy hours of progress or exceed budgets. Gorgon already has foundational building blocks (`CheckpointStore` Slot-A/Slot-B double buffering, `upload_dir` two-phase `LATEST`-last ordering, `BackgroundCheckpointSync`, `PreemptionGuard`, and `cloud_pod.py watch`), but critical operational and verification gaps remain before MVP pretraining can rely on automated R2 sync and spot recovery:

1. **No transient retry/backoff or temp-file filtering in background R2 sync:** A single transient R2 HTTP 503 / network drop permanently latches an error in `BackgroundCheckpointSync` and aborts the next checkpoint; `upload_dir` also uploads leftover `.tmp-*` swap files if a local write was interrupted.
2. **No streamable remote checkpoint fetch or verification for downstream evaluation suites:** Issue #431 requires checkpoints to be *streamable and verifiable by downstream evaluation suites*, yet there is no helper or CLI to inspect `LATEST` on R2, fetch only the live slot's portable `weights.safetensors` + `.config.json` (skipping multi-GB DCP optimizer shards and the inactive slot), and verify config + tensor finiteness + weight-key conformance.
3. **Disconnected lifecycle heartbeats & incomplete budget/runtime wiring:**
   - `PreemptionGuard` only writes `heartbeat.json` to ephemeral local disk and silently skips `max_budget_usd` enforcement if `hourly_rate_usd == 0`.
   - `cloud_pod.py watch` cannot ingest remote R2 heartbeats to refresh `idle_timeout` liveness.
   - `src/train/mvp_pretrain.py::build_torchrun_command` omits `--max-runtime-seconds` even when `max_runtime_hours` is configured, and defaults `r2_ckpt_uri=None` / `ckpt_every=500` instead of Issue #431's `s3://gorgon-training/ckpt/mvp/` every `1,000` steps.
4. **No full-stack bit-exact spot-preemption + R2 recovery E2E test:** Existing preemption tests use a 3-element dummy numpy vector and dummy text optimizer rather than a real backend model, real optimizer state, alternating Slot-A/Slot-B R2 sync, simulated spot teardown, bit-exact resume verification, and downstream eval consumption.

## Scope

In scope for this change (`#431`):
- **Durable background R2 checkpoint sync (`src/data/r2_sync.py`):**
  - Define `DEFAULT_R2_CKPT_URI = "s3://gorgon-training/ckpt/mvp/"`.
  - Filter out `.tmp-*` hidden swap files in `upload_dir` while preserving deterministic two-phase `LATEST`-last atomic ordering.
  - Add bounded exponential-backoff retry (`max_retries`, `retry_backoff_seconds`, injectable `sleep_fn`) and structured sync telemetry (`status()`) to `BackgroundCheckpointSync`.
  - Add remote JSON helpers (`upload_json_atomic`, `read_json_if_exists`) for mirroring lifecycle heartbeats to R2.
- **Streamable & verifiable remote checkpoints for downstream eval (`src/data/r2_sync.py`):**
  - Add `inspect_remote_checkpoint`, `fetch_latest_weights`, and `verify_remote_checkpoint` to resolve `LATEST` -> active slot (`slot-a` or `slot-b`), stream only portable weights + `.config.json` + `resume_meta.json`, and verify `MambaConfig` reconstruction, tensor finiteness, SHA-256 digests, and optional `check_weight_keys`.
  - Expose `verify-ckpt` and `fetch-weights` CLI subcommands on `python -m src.data.r2_sync`.
- **Lifecycle heartbeats & hard budget/runtime guards (`src/train/preemption.py`, `scripts/cloud_pod.py`):**
  - Enforce fail-fast validation when `max_budget_usd` is configured without positive `hourly_rate_usd`.
  - Mirror atomic `heartbeat.json` payloads (including `elapsed_hours`, `budget_remaining_usd`, and live `r2_sync` telemetry) to an optional remote `heartbeat_uri` without crashing training on transient heartbeat upload errors.
  - Extend `scripts/cloud_pod.py watch` with `--heartbeat-uri` so external pod watchers refresh `LifecycleTracker` liveness from R2 heartbeats.
- **Orchestration wiring (`scripts/train_dist.py`, `src/train/mvp_pretrain.py`, `scripts/mvp_pretrain.py`):**
  - Wire `--r2-heartbeat-uri`, `--r2-sync-retries`, `--r2-sync-backoff`, and `--max-runtime-hours` into `scripts/train_dist.py` with clean post-drain terminal heartbeat emission.
  - Default `MVPPretrainPlan` to `r2_ckpt_uri = DEFAULT_R2_CKPT_URI` and `ckpt_every = 1000`, forward `--max-runtime-seconds` when `max_runtime_hours` is set, and expose `--ckpt-every` / `--no-r2-ckpt-sync` in `scripts/mvp_pretrain.py plan`.
- **Hermetic E2E verification (`tests/`):**
  - Real-model + real-optimizer alternating Slot-A/Slot-B R2 sync, simulated spot teardown (`file://` / `memory://` fsspec URIs), bit-exact resume parity, budget/runtime guard teardown + recovery, mid-sync failure rollback safety, and downstream `src/eval/val_loss.py::evaluate` verification on streamed R2 weights.
- **Living documentation:** Update `docs/feature-matrix.md` and `docs/test-plan.md` in the same commit.

## Non-Goals

Explicitly out of scope:
- **Issue #432** (WSD decay phase execution, cosine decay annealing schedules, and final distributed weight consolidation / `consolidate_checkpoint` publication to `s3://gorgon-training/ckpt/mvp-baseline/`).
- Live network tests against Cloudflare R2 or RunPod production APIs (all tests must remain 100% hermetic using `memory://`, `file://`, and mocked RunPod transports).
- Changes to the model architecture, `src/model/interface.py` hardware seam, or the Rust harness (`harness/`).

## Architectural Invariants

- **Single hardware seam:** All modified/added modules under `src/data/` and `src/train/` remain strictly above `src/model/interface.py` (zero `mlx`, `torch`, or `bitsandbytes` imports), enforced by `tests/test_import_guard.py`.
- **Atomic publication safety:** `LATEST` is always uploaded last; a failed upload after retries must never overwrite or publish a broken `LATEST` pointer on R2.

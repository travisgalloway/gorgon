# Tasks: Durable R2 Checkpoint Synchronization and Preemption Recovery (#431)

## 1. Durable R2 Background Sync, Temp Filtering & Remote Eval Streaming (`src/data/r2_sync.py`)

- [x] 1.1 Define `DEFAULT_R2_CKPT_URI = "s3://gorgon-training/ckpt/mvp/"` and filter out hidden `.tmp-*` swap files in `upload_dir()` while preserving two-phase deterministic `LATEST`-last ordering.
- [x] 1.2 Add bounded exponential-backoff retry (`max_retries=3`, `retry_backoff_seconds=1.0`, injectable `sleep_fn` and `wall_clock`) and thread-safe `status()` telemetry (`completed_uploads`, `failed_uploads`, `retry_count`, `in_flight`, `has_pending`, `last_sync_timestamp`, `last_error`) to `BackgroundCheckpointSync`.
- [x] 1.3 Add `upload_json_atomic(payload, dst_uri)` and `read_json_if_exists(src_uri)` helpers for remote lifecycle heartbeat storage.
- [x] 1.4 Implement `inspect_remote_checkpoint(ckpt_uri)`, `fetch_latest_weights(ckpt_uri, local_dir)` (streaming only active-slot `weights.safetensors`, `.config.json`, and `resume_meta.json` while skipping inactive slots and DCP optimizer shards), `verify_remote_checkpoint(ckpt_uri, ...)`, and CLI subcommands `verify-ckpt` and `fetch-weights` on `python -m src.data.r2_sync`.
- [x] 1.5 Extend `tests/test_r2_sync.py` to verify `.tmp-*` filtering, retry/backoff recovery, exhausted failure propagation, `status()`, JSON heartbeat helpers, live-slot-only `fetch_latest_weights`, `verify_remote_checkpoint` (valid, missing sidecar, non-finite tensor, invalid `LATEST`, key mismatch), and CLI subcommands.
  - Verification: `.venv/bin/python -m pytest tests/test_r2_sync.py tests/test_import_guard.py -q`

## 2. Lifecycle Heartbeats, Budget Guard Validation & Cloud Pod Watcher Integration (`src/train/preemption.py`, `scripts/cloud_pod.py`)

- [x] 2.1 Harden `PreemptionGuard.__init__` in `src/train/preemption.py` to validate finite positive `max_budget_usd`/`max_runtime_seconds`, non-negative finite `hourly_rate_usd`, and raise `ValueError` when `max_budget_usd` is set without `hourly_rate_usd > 0`.
- [x] 2.2 Extend `PreemptionGuard` with optional `heartbeat_uri`, `heartbeat_upload_fn`, and `sync_status_fn`, enriching `heartbeat()` with `elapsed_hours`, `budget_remaining_usd`, and `r2_sync` telemetry while mirroring heartbeats remotely without crashing training on transient remote I/O errors.
- [x] 2.3 Extend `scripts/cloud_pod.py` (`watch_pod` and `watch` CLI subcommand) with `--heartbeat-uri` so each poll cycle ingests newer remote R2 heartbeat timestamps into `LifecycleTracker` before running `evaluate_limits()`.
- [x] 2.4 Extend `tests/test_cloud_pod.py` and `tests/test_preemption_and_consolidation.py` covering budget-without-rate rejection, remote heartbeat mirroring + non-fatal error handling, and `watch_pod(..., heartbeat_uri=...)` idle-timeout/budget/runtime enforcement.
  - Verification: `.venv/bin/python -m pytest tests/test_cloud_pod.py tests/test_preemption_and_consolidation.py -k "heartbeat or budget or watch" -q`

## 3. Distributed Training & MVP Plan Wiring (`scripts/train_dist.py`, `src/train/mvp_pretrain.py`, `scripts/mvp_pretrain.py`)

- [x] 3.1 Wire `--max-runtime-hours`, `--r2-heartbeat-uri`, `--no-r2-heartbeat`, `--r2-sync-retries`, and `--r2-sync-backoff` into `scripts/train_dist.py`, reject `--max-budget-usd` without positive `--hourly-rate-usd`, pass `heartbeat_uri` and `bg_sync.status` to `PreemptionGuard`, and emit a final post-drain terminal heartbeat after `bg_sync.close(drain=True)` succeeds.
- [x] 3.2 Update `src/train/mvp_pretrain.py` and `scripts/mvp_pretrain.py` so `MVPPretrainPlan` defaults `r2_ckpt_uri = DEFAULT_R2_CKPT_URI` and `ckpt_every = 1000`, `build_torchrun_command()` forwards `--max-runtime-seconds` when `max_runtime_hours` is set, and `scripts/mvp_pretrain.py plan` exposes `--ckpt-every` and `--no-r2-ckpt-sync`.
- [x] 3.3 Extend `tests/test_mvp_pretrain.py` and `tests/test_preemption_and_consolidation.py` to verify default `s3://gorgon-training/ckpt/mvp/` + `ckpt_every=1000`, `--max-runtime-seconds` forwarding, `--no-r2-ckpt-sync`, and full CLI flag parity with `scripts/train_dist.py::_parse_args`.
  - Verification: `.venv/bin/python -m pytest tests/test_mvp_pretrain.py tests/test_preemption_and_consolidation.py -k "cli or plan or orchestration" -q`

## 4. Real-Model Spot Preemption E2E Verification, Downstream Eval Streamability & Living Docs

- [x] 4.1 Add end-to-end hermetic CPU tests in `tests/test_preemption_and_consolidation.py` covering:
  - Alternating Slot-A and Slot-B checkpoints synced to `file://` / `memory://` R2 URI with a real backend model (`CUDAMambaModel` on CPU or `MLXMambaModel`) and real optimizer, simulated spot-instance teardown (`shutil.rmtree`), fresh-pod R2 restore, and bit-exact weight/loss/dataloader parity vs. an uninterrupted reference run.
  - Streaming the synced R2 checkpoint via `verify_remote_checkpoint` + `fetch_latest_weights` and executing downstream evaluation (`src/eval/val_loss.py::evaluate`) directly on the restored portable weights.
  - Budget-limit and runtime-limit triggered cooperative teardown + R2 sync + fresh-pod resume.
  - Mid-sync background upload failure after retries leaving the previously committed remote `LATEST` slot intact and recoverable.
- [x] 4.2 Update `docs/feature-matrix.md` and `docs/test-plan.md` in the same commit to reflect Issue #431's durable R2 checkpoint sync, remote eval streaming/verification, and preemption recovery coverage.
- [x] 4.3 Run full verification suite for all affected modules and portable seam guard:
  - Verification: `.venv/bin/python -m pytest tests/test_r2_sync.py tests/test_preemption_and_consolidation.py tests/test_mvp_pretrain.py tests/test_cloud_pod.py tests/test_checkpoint.py tests/test_import_guard.py -q -rs`

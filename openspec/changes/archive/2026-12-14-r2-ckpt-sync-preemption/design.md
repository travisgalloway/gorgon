# Design: Durable R2 Checkpoint Synchronization and Preemption Recovery (#431)

## Architecture Overview

All new and modified checkpoint sync, preemption, and orchestration logic lives **above the single hardware seam** (`src/model/interface.py`) with zero `mlx`, `torch`, or `bitsandbytes` imports, verified by `tests/test_import_guard.py`. Backend-specific distributed state (`torch.distributed.checkpoint`) remains isolated inside `scripts/train_dist.py` and `src/model/cuda_distributed.py`.

```mermaid
flowchart LR
    subgraph Pod["Training Pod (scripts/train_dist.py)"]
        Loop["src/train/loop.py\ntrain()"]
        Guard["src/train/preemption.py\nPreemptionGuard\n(SIGTERM/SIGINT, budget, runtime)"]
        Store["src/train/checkpoint.py\nCheckpointStore\n(slot-a / slot-b + LATEST)"]
        DCP["cuda_distributed.py\nDCP Optimizer Shards"]
        BgSync["src/data/r2_sync.py\nBackgroundCheckpointSync\n(coalesce + retry/backoff)"]
    end

    subgraph R2["Cloudflare R2 (s3://gorgon-training/ckpt/mvp/)"]
        R2Slots["slot-a/, slot-b/\nweights.safetensors\nweights.safetensors.config.json\nresume_meta.json"]
        R2DCP["DCP shards + dcp_meta.json"]
        R2Latest["LATEST (published last)"]
        R2HB["heartbeat.json"]
    end

    subgraph Consumers["External Consumers"]
        FreshPod["Replacement Spot Pod\ndownload_dir_if_exists()"]
        Watcher["scripts/cloud_pod.py watch\n--heartbeat-uri"]
        Eval["Downstream Eval Suites\nfetch_latest_weights()\nverify_remote_checkpoint()"]
    end

    Loop -->|"every ckpt_every (1000) or stop"| Store
    Loop -->|"on_checkpoint"| DCP
    Loop -->|"every log_every & stop"| Guard
    Store -->|"submit(resume_root)"| BgSync
    DCP -->|"co-located in resume_root"| BgSync
    BgSync -->|"1. payloads (skip .tmp-*)"| R2Slots
    BgSync -->|"1. DCP shards"| R2DCP
    BgSync -->|"2. pointer files, LATEST last"| R2Latest
    Guard -->|"local atomic + optional R2 mirror"| R2HB
    R2Slots -->|"full restore on empty disk"| FreshPod
    R2DCP -->|"full restore on empty disk"| FreshPod
    R2Latest -->|"resolve active slot"| FreshPod
    R2HB -->|"poll timestamp"| Watcher
    R2Latest -->|"resolve active slot"| Eval
    R2Slots -->|"stream live weights + config only"| Eval
```

## Preemption & Recovery Sequence

```mermaid
sequenceDiagram
    participant OS as OS / Budget Guard
    participant Loop as src/train/loop.py
    participant Store as CheckpointStore + DCP
    participant Sync as BackgroundCheckpointSync
    participant R2 as R2 (ckpt/mvp/)
    participant Pod2 as Replacement Spot Pod

    OS->>Loop: SIGTERM or budget/runtime ceiling reached
    Loop->>Loop: Finish current optimizer step (step = K)
    Loop->>Store: on_checkpoint(K, stream.state_dict())
    Store->>Sync: wait_idle() (ensure inactive slot not being read)
    Store->>Store: Write DCP + inactive slot (slot-a/b) + atomic LATEST flip
    Store->>Sync: submit(resume_root)
    Loop->>Loop: Exit cleanly (stopped_early=True, stop_reason=...)
    Loop->>Sync: close(drain=True, raise_on_error=True)
    Sync->>R2: Upload payloads (with retry/backoff), then LATEST last
    Sync-->>Loop: Drain complete
    Loop->>R2: Emit terminal heartbeat (status="preempted", r2_sync=status())
    Note over Loop: Pod 1 terminates (local disk wiped)
    Pod2->>R2: download_dir_if_exists(r2_ckpt_uri, resume_root)
    Pod2->>Store: load_resume_dcp() + CheckpointStore.load()
    Pod2->>Loop: Resume from step K with exact data_state & optimizer state
```

## Component Design

### 1. Durable Background R2 Sync & Remote Eval Streaming (`src/data/r2_sync.py`)

- **Default URI constant:**
  - `DEFAULT_R2_CKPT_URI = "s3://gorgon-training/ckpt/mvp/"`
- **Temp-file exclusion in `upload_dir(local_dir, dst_uri)`:**
  - Skip any file whose basename starts with `.tmp-` (the prefix used by `src/train/checkpoint.py` and `src/train/preemption.py` for atomic swaps). This guarantees an interrupted local write never uploads torn temp artifacts to R2 while preserving deterministic sorted payload ordering and `_POINTER_FILENAMES` (`manifest.json`, `consolidation_manifest.json`, `dcp_meta.json`, `COMMIT`, `LATEST`) last.
- **Retry with exponential backoff and sync telemetry in `BackgroundCheckpointSync`:**
  - Extend `__init__` with keyword-only parameters (backwards-compatible defaults):
    - `max_retries: int = 3` (validated `>= 0`)
    - `retry_backoff_seconds: float = 1.0` (validated `>= 0.0`)
    - `sleep_fn: Callable[[float], None] = time.sleep`
    - `wall_clock: Callable[[], float] = time.time`
  - Inside `_worker`:
    - Attempt `self._upload_fn(target, self.dst_uri)` up to `1 + self.max_retries` times.
    - On exception with retries remaining: increment `self.retry_count`, sleep `self.retry_backoff_seconds * (2 ** attempt)` via `self._sleep_fn`, and retry.
    - On success: increment `self.completed_uploads`, record `self.last_sync_timestamp = self._wall_clock()`, and clear transient state.
    - On exhausted retries: increment `self.failed_uploads`, latch `self._error = exc` (if not already set), and record `self.last_error = f"{type(exc).__name__}: {exc}"`.
  - Add `status() -> dict[str, Any]` returning a thread-safe snapshot:
    `{"dst_uri", "completed_uploads", "failed_uploads", "retry_count", "in_flight", "has_pending", "last_sync_timestamp", "last_error"}`.
- **Remote JSON heartbeat helpers:**
  - `upload_json_atomic(payload: dict, dst_uri: str) -> str`: serializes JSON to a local temp file and uploads to `dst_uri` via `_fs_for(dst_uri)` (`fs.makedirs(..., exist_ok=True)` + `fs.put_file(...)`).
  - `read_json_if_exists(src_uri: str) -> Optional[dict]`: returns parsed JSON dict if `src_uri` exists on the fsspec filesystem, or `None` if absent.
- **Streamable & verifiable remote checkpoints for downstream eval suites:**
  - `inspect_remote_checkpoint(ckpt_uri: str) -> dict[str, Any]`:
    - Reads `<root>/LATEST`, strips whitespace, validates `slot in ("slot-a", "slot-b")` (raises `FileNotFoundError` if `LATEST` missing; `ValueError` if invalid slot name).
    - Reads optional `<root>/<slot>/resume_meta.json` to extract `step` (if present).
    - Checks existence of `<root>/<slot>/weights.safetensors` and `<root>/<slot>/weights.safetensors.config.json`.
    - Returns `{"ckpt_uri", "slot", "step", "weights_remote", "config_remote", "meta_remote", "has_weights", "has_config", "has_meta"}`.
  - `fetch_latest_weights(ckpt_uri: str, local_dir: Path | str) -> dict[str, Any]`:
    - Calls `inspect_remote_checkpoint(ckpt_uri)`.
    - Raises `FileNotFoundError` if `weights.safetensors` is missing from the live slot.
    - Downloads **only** the active slot's `weights.safetensors`, `weights.safetensors.config.json` (if present), and `resume_meta.json` (if present) into `<local_dir>/<slot>/` and writes `<local_dir>/LATEST` atomically — never downloading the inactive slot or DCP optimizer shard files.
    - Returns `{"slot", "step", "weights_path", "config_path", "meta_path", "downloaded_files"}`.
  - `verify_remote_checkpoint(ckpt_uri: str, local_dir: Optional[Path | str] = None, *, expected_keys: Optional[dict[str, Any]] = None, require_config: bool = True) -> dict[str, Any]`:
    - Fetches the live slot's portable weights via `fetch_latest_weights` (into `local_dir` if provided, or a temporary directory that is cleaned up if `local_dir is None`).
    - When `require_config=True`, validates `load_config_sidecar(weights_path)` returns a valid `MambaConfig` (raises `FileNotFoundError` if sidecar missing).
    - Loads tensors via `load_weights_dict(weights_path)`, verifies non-empty dict and that every tensor is 100% finite (`np.all(np.isfinite(arr))`), raising `ValueError` naming the offending key otherwise.
    - If `expected_keys` is provided, runs `check_weight_keys(weights, expected_keys, where=f"remote:{ckpt_uri}")`.
    - Computes `weights_sha256` and (if present) `config_sha256`.
    - Returns `{"slot", "step", "n_tensors", "total_params", "weights_sha256", "config_sha256", "weights_path", "config_path"}`.
- **CLI subcommands on `python -m src.data.r2_sync`:**
  - `verify-ckpt <uri> [--cache-dir <dir>] [--json]`
  - `fetch-weights <uri> <local_dir> [--json]`

### 2. Cooperative Preemption, Heartbeats & Budget Guard (`src/train/preemption.py`)

- **Fail-fast budget configuration validation:**
  - Validate `max_budget_usd` and `max_runtime_seconds` are finite and `> 0` when set; `hourly_rate_usd` is finite and `>= 0`.
  - If `max_budget_usd is not None and hourly_rate_usd <= 0.0`, raise `ValueError("max_budget_usd requires hourly_rate_usd > 0")` so callers cannot accidentally bypass budget caps.
- **Remote heartbeat mirroring & R2 sync telemetry:**
  - Add optional keyword args to `PreemptionGuard.__init__`:
    - `heartbeat_uri: Optional[str] = None`
    - `heartbeat_upload_fn: Optional[Callable[[dict, str], Any]] = None` (defaults lazily to `src.data.r2_sync.upload_json_atomic`)
    - `sync_status_fn: Optional[Callable[[], dict]] = None`
  - Enrich `heartbeat(...)` payload with:
    - `elapsed_hours`: `round(elapsed / 3600.0, 6)`
    - `budget_remaining_usd`: `round(max(0.0, self.max_budget_usd - cost), 6)` when `max_budget_usd is not None`
    - `r2_sync`: `self._sync_status_fn()` when `sync_status_fn is not None`
  - After local `_atomic_write_json`, if `self.heartbeat_uri` is set, mirror the payload to `self.heartbeat_uri`. Catch exceptions during remote heartbeat upload, store `self.last_remote_heartbeat_error = str(exc)`, and never crash training due to a transient heartbeat upload hiccup.

### 3. Distributed Training & MVP Orchestration Wiring

- **`scripts/train_dist.py`:**
  - Add CLI flags:
    - `--max-runtime-hours` (`float`, default `None`; mutually validated with `--max-runtime-seconds` — if `--max-runtime-hours` is set and `--max-runtime-seconds` is None, converts to `hours * 3600.0`; if both are set, `ap.error(...)`).
    - `--r2-heartbeat-uri` (`str`, default `None`; defaults to `<r2_ckpt_uri.rstrip('/')>/heartbeat.json` when `--r2-ckpt-uri` is set unless `--no-r2-heartbeat` is passed).
    - `--no-r2-heartbeat` (`action="store_true"`).
    - `--r2-sync-retries` (`int`, default `3`, must be `>= 0`).
    - `--r2-sync-backoff` (`float`, default `1.0`, must be `>= 0.0`).
  - Fail fast in `_parse_args()` if `--max-budget-usd` is set without `--hourly-rate-usd > 0`.
  - Pass `max_retries=args.r2_sync_retries, retry_backoff_seconds=args.r2_sync_backoff` to `BackgroundCheckpointSync`.
  - Pass `heartbeat_uri=resolved_hb_uri` and `sync_status_fn=(bg_sync.status if bg_sync is not None else None)` to `PreemptionGuard`.
  - After `bg_sync.close(drain=True)` succeeds in `finally` (when `not had_error` and `is_primary()`), emit one final post-drain heartbeat (`status="preempted"` if `stopped_early` else `"completed"`) so remote watchers observe `in_flight == False` and `completed_uploads` finalized.
- **`src/train/mvp_pretrain.py` & `scripts/mvp_pretrain.py`:**
  - Import `DEFAULT_R2_CKPT_URI` from `src.data.r2_sync`.
  - Update `MVPPretrainPlan` defaults:
    - `r2_ckpt_uri: Optional[str] = DEFAULT_R2_CKPT_URI`
    - `ckpt_every: int = 1000`
  - Fix `build_torchrun_command(validated)`:
    - Emit `--max-runtime-seconds <int(round(p.max_runtime_hours * 3600))>` whenever `p.max_runtime_hours is not None`.
    - Continue emitting `--r2-ckpt-uri` when `p.r2_ckpt_uri` is truthy, and `--max-budget-usd` + `--hourly-rate-usd` when `p.max_budget_usd is not None`.
  - Update `scripts/mvp_pretrain.py plan`:
    - Add `--ckpt-every` (int, default `1000`).
    - Default `--r2-ckpt-uri` to `DEFAULT_R2_CKPT_URI` and add `--no-r2-ckpt-sync` (sets `r2_ckpt_uri=None`).

### 4. Cloud Pod Watcher Remote Heartbeat Ingestion (`scripts/cloud_pod.py`)

- Add `heartbeat_uri: str | None = None` parameter to `watch_pod(...)` and `--heartbeat-uri` CLI flag to `cloud_pod.py watch`.
- On each poll cycle in `watch_pod(...)`, when `heartbeat_uri` is set:
  - Call `read_json_if_exists(heartbeat_uri)` (wrapped in `try/except` so transient R2 read errors do not crash the watcher).
  - If a valid dict with numeric `timestamp` is returned and `float(hb["timestamp"]) > float(record.get("last_heartbeat") or 0.0)`, call `tracker.record_heartbeat(pod_id, timestamp=float(hb["timestamp"]))` and refresh `record = tracker.get_pod(pod_id) or record` before `evaluate_limits(...)`.

## Verification Plan

All tests are hermetic (CPU-only, `memory://` and `file://` fsspec URIs, mocked RunPod transports):
1. `tests/test_r2_sync.py`: `.tmp-*` filtering, `BackgroundCheckpointSync` retry/backoff + exhausted failure propagation + `status()`, `upload_json_atomic` / `read_json_if_exists`, `inspect_remote_checkpoint`, `fetch_latest_weights` (verifying inactive slot & DCP shards are NOT downloaded), `verify_remote_checkpoint` (valid, missing sidecar, NaN tensor, invalid LATEST, key mismatch), CLI `verify-ckpt` & `fetch-weights`.
2. `tests/test_preemption_and_consolidation.py`:
   - `PreemptionGuard` fail-fast on `max_budget_usd` without positive `hourly_rate_usd`, remote heartbeat mirroring + non-fatal transient failure handling, `r2_sync` status embedding.
   - Real backend model (`CUDAMambaModel` on CPU or `MLXMambaModel`) + real optimizer + alternating Slot-A/Slot-B R2 sync + simulated spot teardown (`shutil.rmtree`) + fresh-pod R2 restore -> bit-exact weights, optimizer state, dataloader `data_state`, and loss trajectory matching uninterrupted reference run, PLUS streaming the R2 checkpoint via `verify_remote_checkpoint` / `fetch_latest_weights` and running `src/eval/val_loss.py::evaluate` on the restored model.
   - Budget-limit & runtime-limit cooperative teardown + R2 sync + fresh-pod resume.
   - Mid-sync R2 failure after retries leaves previous `LATEST` slot intact and recoverable.
   - `scripts/train_dist.py::_parse_args` coverage for new flags (`--max-runtime-hours`, `--r2-heartbeat-uri`, `--r2-sync-retries`, `--r2-sync-backoff`, budget-without-rate rejection).
3. `tests/test_mvp_pretrain.py`: Default `r2_ckpt_uri == "s3://gorgon-training/ckpt/mvp/"`, `ckpt_every == 1000`, `--max-runtime-seconds` forwarding, `--no-r2-ckpt-sync` opt-out, CLI parity against `scripts/train_dist.py::_parse_args`.
4. `tests/test_cloud_pod.py`: `watch_pod(..., heartbeat_uri=...)` preventing false idle timeout when remote heartbeat is fresh, and enforcing limits when stale/missing or over budget.
5. `tests/test_import_guard.py`: Portable seam guard passes with zero backend leaks.

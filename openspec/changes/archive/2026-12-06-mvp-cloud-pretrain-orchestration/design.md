# Design

## Context

See `proposal.md` for motivation and scope (`#430`, `#431`, `#432`). All portable training/data modules live above the single hardware seam (`src/model/interface.py`) and must never import `mlx` or `torch` (enforced by `tests/test_import_guard.py::PORTABLE_MODULES`). Only `scripts/train_dist.py` and the 8 backend modules in `src/model/` may touch PyTorch / `torch.distributed`.

```mermaid
flowchart LR
    R2Data["R2 Shards<br/>s3://.../data/shards/"] -->|primary rank download + SHA-256 verify| Loader["PackedLoader<br/>(dp_rank / dp_size)"]
    Loader --> Loop["src/train/loop.py<br/>WSD (sqrt/cosine) + Bias Freeze + Guard"]
    Loop -->|"on_checkpoint(step, data_state)"| Store["DCP + CheckpointStore<br/>(Slot-A / Slot-B + LATEST)"]
    Store -->|async two-phase upload| BgSync["BackgroundCheckpointSync<br/>src/data/r2_sync.py"]
    BgSync --> R2Ckpt["R2 Checkpoints<br/>s3://.../ckpt/mvp/"]
    R2Ckpt -.->|"fresh pod startup bootstrap"| Store
    Guard["PreemptionGuard<br/>SIGTERM + Heartbeat + Budget"] -.->|stop_requested| Loop
    Store --> Consolidate["src/train/consolidate.py<br/>scripts/consolidate_checkpoint.py"]
    Consolidate -->|"check_weight_keys + backend smoke"| Baseline["Canonical weights.safetensors<br/>+ .config.json + manifest"]
```

## Goals / Non-Goals

**Goals:**
- Make `scripts/train_dist.py` feature-complete for 50B–70B multi-GPU FSDP2 + EP runs (`#430`): DP-sharded `PackedLoader`, sharded/R2 data bootstrap, corpus manifest SHA-256 verification, WSD schedule (with `cosine` decay shape and router-bias freeze during decay), `--init`, `--curriculum`, `--decay-replay-ratio`/`--replay-data-dir`, Engram LR scaling, and `data_state` persistence/restoration.
- Make R2 checkpoint synchronization non-blocking and preemption-safe (`#431`): `BackgroundCheckpointSync`, startup remote restore, `PreemptionGuard` (`SIGTERM`/`SIGINT` + heartbeat + budget limit) integrated into `src/train/loop.py` and `scripts/train_dist.py`.
- Provide canonical post-run weight consolidation and verification (`#432`): `src/train/consolidate.py` + `scripts/consolidate_checkpoint.py` with SHA-256 manifest, strict `check_weight_keys`, multi-backend load/forward smoke checks, and optional R2 publication.

**Non-Goals:**
- Streaming individual byte ranges directly over HTTP inside the inner training step (R2 shards are downloaded/cached locally per shard directory on rank 0 before memmapping, keeping hot-loop I/O zero-overhead and deterministic).
- Launching real billable RunPod instances or running multi-day GPU pretraining from this local host.

## Decisions

### 1. DP Rank Sharding in `PackedLoader` (`src/data/loader.py`)
- Add optional `dp_rank: int = 0` and `dp_size: int = 1` parameters to `PackedLoader.__init__`.
- Validate `dp_size >= 1` and `0 <= dp_rank < dp_size`.
- In `epoch()`, after shuffling the full `order = np.arange(self.n_chunks)` with the shared `seed`, slice `order = order[self.dp_rank::self.dp_size]` before applying `skip_batches`. Update `__len__()` to compute the rank's exact chunk count `(self.n_chunks - self.dp_rank + self.dp_size - 1) // self.dp_size`.
- **Rationale**: Every DP rank uses the same shuffle permutation and deterministically takes its disjoint strided slice, so `skip_batches` and `MicroBatchStream.state_dict()` resume remain bit-exact per rank without extra communication. When `dp_size == 1`, behavior is byte-identical.

### 2. Corpus Manifest SHA-256 Verification (`src/data/shard.py`, `src/data/r2_sync.py`)
- In `src/data/shard.py::pack_sequences`, record `sha256` and `size_bytes` for each emitted `.bin` shard (and `bounds_sha256` for `.bounds`) in `manifest.json`.
- Add `verify_shard_manifest(shard_dir)` in `src/data/r2_sync.py` (portable, stdlib `hashlib`) that validates `manifest.json` exists, every shard `.bin` (and `.bounds` if recorded) exists, matches `size_bytes` when present, and matches `sha256` when present. Expose `python -m src.data.r2_sync verify <local_dir>`.
- **Rationale**: Keeps verification portable, zero-dependency, and backward-compatible with legacy manifests that omit `sha256` (still verifies file existence and non-zero size, and strictly checks digests whenever present).

### 3. WSD Cosine Decay & Router-Bias Freeze (`src/train/schedule.py`, `src/train/moe_balance.py`, `src/train/loop.py`)
- Add `decay_shape: str = "sqrt"` (`"sqrt"` or `"cosine"`) to `WSDSchedule` and `TrainConfig`. For `"cosine"`, `factor = 0.5 * (1.0 + math.cos(math.pi * progress))`. Default `"sqrt"` preserves 100% backward compatibility.
- Add `frozen: bool = False` attribute/property to `MoEBalancer` (`src/train/moe_balance.py`). When `frozen=True`, `update()` and `flush_and_update()` record/clear counters without modifying `self.bias`.
- Add `freeze_router_bias_at_decay: bool = False` to `TrainConfig` and optional `balancer=None` parameter to `src/train/loop.py::train()`. When `schedule.phase_at(step) == "decay"` and `cfg.freeze_router_bias_at_decay` is True, set `balancer.frozen = True` (and `False` otherwise).
- **Rationale**: Keeps router-bias freeze policy inside portable `loop.py` and `MoEBalancer`, testable without any GPU or backend.

### 4. Asynchronous Background R2 Sync (`src/data/r2_sync.py`)
- Add `BackgroundCheckpointSync(dst_uri, upload_fn=upload_dir)` using a single daemon `threading.Thread` + `threading.Condition`.
- `submit(local_dir)` copies/stages or records the latest `(local_dir, dst_uri)` request; if an upload is already running, newer submissions coalesce (overwrite the pending slot) so slow network never causes unbounded memory/queue growth.
- Uses `upload_dir` (two-phase `LATEST`-last ordering, plus adding `consolidation_manifest.json` to `_POINTER_FILENAMES`).
- Any exception raised in the worker is captured in `self._error` and re-raised on `check_error()`, next `submit()`, or `close(drain=True)`.
- Add `download_dir_if_exists(src_uri, local_dir) -> list[str]` helper for startup bootstrap: returns `[]` cleanly when the remote prefix does not exist or has no `LATEST`/`dcp_meta.json`, otherwise downloads the tree.

### 5. Cooperative Preemption & Lifecycle Budget Guard (`src/train/preemption.py`, `src/train/loop.py`)
- New portable module `src/train/preemption.py` (registered in `PORTABLE_MODULES`):
  - `PreemptionGuard(heartbeat_path=None, max_budget_usd=None, hourly_rate_usd=0.0, max_runtime_seconds=None, install_signals=True)`
  - Installs `SIGTERM`/`SIGINT` handlers (restorable via context manager) that set a thread-safe `stop_requested` flag and record `stop_reason` (`"signal:SIGTERM"`, `"budget_limit"`, `"runtime_limit"`).
  - `should_stop() -> bool` checks signal flag, elapsed wall time, and estimated cost `(elapsed_hours * hourly_rate_usd) >= max_budget_usd`.
  - `heartbeat(step, tokens_seen, extra=None)` atomically writes a JSON heartbeat file (`step`, `tokens_seen`, `elapsed_seconds`, `estimated_cost_usd`, `timestamp`, `status`).
- In `src/train/loop.py::train()`, accept optional `stop_guard=None`. After each optimizer step (and after `step += 1`), call `stop_guard.heartbeat(...)` on log/ckpt cadence and check `stop_guard.should_stop()`. If triggered: invoke `on_checkpoint(step, stream.state_dict())` (if not just saved on this step), break cleanly, and include `"stopped_early": True, "stop_reason": stop_guard.stop_reason` in the returned dict.
- In `scripts/train_dist.py`:
  - Rank 0 checks `stop_guard.should_stop()` and broadcasts the stop decision across all ranks via `dist.broadcast_object_list` (or tensor all-reduce) so all ranks stop on the exact same step and participate in the collective emergency checkpoint without deadlocking!
  - Persist `data_state` in `dcp_meta.json` (`extra={"data_state": data_state}`) AND `CheckpointStore.save(..., data_state=data_state)`, and restore `start_data_state = meta.get("data_state")` on resume.

### 6. Weight Consolidation & Cross-Backend Verification (`src/train/consolidate.py`, `scripts/consolidate_checkpoint.py`)
- New portable module `src/train/consolidate.py` (registered in `PORTABLE_MODULES`):
  - `resolve_source_weights(source)` resolves a `CheckpointStore` root (via `LATEST`), a direct `.safetensors` file, or an `s3://`/`memory://` remote URI (downloaded to a temp dir via `download_dir`).
  - `consolidate_checkpoint(source, out_dir, *, config_path=None, verify_backends=(), publish_uri=None)`:
    1. Loads weights dict (`load_weights_dict`) and config (`load_config_sidecar` or explicit `config_path`).
    2. Verifies strict weight-key conformance against the expected tensor shapes of the target `MambaConfig` (using `check_weight_keys`, skipping `moe_route_bias.*` non-parameter keys as `check_weight_keys` already specifies).
    3. Writes canonical `<out_dir>/weights.safetensors` + `<out_dir>/weights.safetensors.config.json` via `save_weights`.
    4. Optionally verifies loading + finite forward-pass logits on requested backends (`"cuda"` / `"mlx"` / `"auto"`, via lazy `src.model.backend.get_backend` inside the verification helper so `consolidate.py` stays strictly above the hardware seam!).
    5. Computes SHA-256 digests and writes `<out_dir>/consolidation_manifest.json`.
    6. If `publish_uri` is set, uploads `<out_dir>` via `upload_dir` (atomic ordering: `weights.safetensors` and `.config.json` before `consolidation_manifest.json`).
- CLI wrapper `scripts/consolidate_checkpoint.py` exposes `--source`, `--out`, `--config`, `--verify-backends`, `--publish-uri`.

## Risks / Trade-offs

- **[Risk] Collective deadlock if only rank 0 receives `SIGTERM` during distributed training** → Mitigation: In `scripts/train_dist.py`, wrap `PreemptionGuard.should_stop()` with a world-wide `dist.all_reduce(MAX)` on a 1-element int tensor at the end of every step so every rank agrees on stopping at the exact same step before entering the collective emergency checkpoint.
- **[Risk] Background R2 upload reading a slot while the next checkpoint overwrites that same slot** → Mitigation: `CheckpointStore` is double-buffered (`slot-a` / `slot-b`), and `BackgroundCheckpointSync` joins any in-flight upload before `CheckpointStore.save` overwrites the inactive slot (or copies the committed slot metadata), guaranteeing zero read/write races on disk.
- **[Risk] Portable seam violation in new modules** → Mitigation: Register `src.train.preemption` and `src.train.consolidate` in `tests/test_import_guard.py::PORTABLE_MODULES` and run `pytest tests/test_import_guard.py`.

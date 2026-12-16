# Design

## Context

See `proposal.md` for motivation and scope (`#534`, grounded in `docs/design/25-training-and-serving-frameworks-audit.md`).

Today:
- `src/train/logging.py` provides only `JsonlLogger`, writing line-delimited JSON to `<out>/metrics.jsonl` and echoing selected keys to stdout. `pyproject.toml` lists `logging = ["wandb>=0.16"]`, which is never imported or wired.
- `scripts/train_dist.py` already automates Slot-A/Slot-B DCP + portable checkpointing, `PreemptionGuard` (`SIGTERM`/`SIGINT`/budget/runtime), and `BackgroundCheckpointSync` (`src/data/r2_sync.py`) to Cloudflare R2 (`--r2-ckpt-uri`).
- `src/data/r2_shard_stream.py` (`R2ShardStreamLoader`) already streams `uint16` packed shards from R2/fsspec with bounded LRU caching and `dp_rank`/`dp_size` partitioning, and plugs into `MicroBatchStream` (`src/train/stream.py`). However, `R2ShardStreamLoader` does not yet expose an explicit elastic `(shard_idx, sample_offset, rng_state)` cursor state.
- `scripts/cloud_pod.py` provides a thin RunPod GraphQL/REST launcher for manual on-demand pods, but there is no declarative SkyPilot Managed Jobs YAML recipe for automated spot-GPU preemption recovery.

Hard constraints:
- Single hardware seam: `src/train/logging.py`, `src/data/r2_shard_stream.py`, and `src/train/stream.py` are all registered in `tests/test_import_guard.py::PORTABLE_MODULES` and MUST NEVER import `mlx`, `torch`, or `bitsandbytes`.
- Optional dependencies (`trackio`, `pyarrow`, `skypilot`) MUST remain lazy/optional so portable CI and unit tests run hermetically with stdlib + `numpy` + `pyyaml`.

## Goals / Non-Goals

**Goals:**
- Provide a local-first `TrackioLogger` in `src/train/logging.py` that logs to an embedded WAL-mode SQLite database (and lazily forwards to Hugging Face `trackio` when installed), strictly gated to `rank == 0`.
- Guarantee preemption-safe metrics durability before R2 checkpoint sync via SQLite online backup (`sqlite3.Connection.backup()`) into an atomic temporary file + `os.replace`, plus atomic Parquet export when `pyarrow` is installed.
- Ship an optional, schema-validated SkyPilot Managed Jobs YAML recipe (`deploy/skypilot/gorgon-spot-pretrain.yaml`) and runbook section in `docs/infrastructure.md` for stateless spot failover into Cloudflare R2.
- Expose and persist explicit elastic `(shard_idx, sample_offset, rng_state)` cursor state on `R2ShardStreamLoader` (and wire it cleanly through `MicroBatchStream`) without introducing `torch` into `src/data/`.

**Non-Goals:**
- Replacing `JsonlLogger` (it remains the default logger and always runs alongside `TrackioLogger` via `CompositeLogger` so `scripts/mvp_pretrain.py monitor` / `verify-completion` continue reading `metrics.jsonl` unchanged).
- Replacing `scripts/cloud_pod.py` (stays intact for manual on-demand RunPod runs).
- Running live `sky launch` or cloud GPU pods in CI.

## Architecture & Data Flow

```mermaid
flowchart LR
    subgraph Pod["Spot GPU Pod (SkyPilot Managed Job or RunPod)"]
        direction TB
        L["R2ShardStreamLoader<br/>(uint16 shards, elastic cursor:<br/>shard_idx, sample_offset, rng_state)"]
        Loop["src/train/loop.py<br/>MicroBatchStream + PreemptionGuard"]
        Log["Rank-0 CompositeLogger<br/>JsonlLogger + TrackioLogger<br/>(SQLite WAL + lazy trackio)"]
        Snap["Preemption-Safe Snapshot<br/>sqlite3.Connection.backup()<br/>+ optional Parquet export"]
        Ckpt["CheckpointStore + DCP<br/>(resume/ + metrics_snapshot/)"]
        Sync["BackgroundCheckpointSync<br/>(two-phase LATEST-last)"]

        L --> Loop
        Loop --> Log
        Loop -->|"on_checkpoint / SIGTERM"| Snap
        Snap -->|"atomic .db + .parquet"| Ckpt
        Ckpt --> Sync
    end

    R2[("Cloudflare R2<br/>s3://gorgon-training/<br/>data/shards/ & ckpt/mvp/")]
    Sky["SkyPilot Managed Jobs Controller<br/>deploy/skypilot/gorgon-spot-pretrain.yaml<br/>(FAILOVER on spot preemption)"]

    R2 -->|"bounded LRU stream"| L
    Sync -->|"async upload_dir"| R2
    R2 -->|"startup auto-restore"| Ckpt
    Sky -.->|"relaunch on preemption"| Pod
```

## Decisions

### 1. Local SQLite WAL Ledger + Lazy `trackio` Adapter (`src/train/logging.py`)
- **Decision:** Implement `TrackioLogger` backed by Python stdlib `sqlite3` (WAL mode, `synchronous=NORMAL`, `metrics` table storing `(id, run_id, step, timestamp, event, metrics_json)` plus scalar columns for fast querying) and an optional lazy `import trackio as wandb` adapter controlled by `enable_trackio: bool = True`. Provide `CompositeLogger` and `create_logger(backend="jsonl"|"trackio", ...)` so `JsonlLogger` always stays active for `mvp_pretrain.py monitor`.
- **Rationale:** `trackio` itself is a local-first SQLite/Gradio tracker whose Python API mirrors `wandb.init` / `wandb.log` / `wandb.finish`, but it is not installed in portable CI environments and may hold an open SQLite WAL connection during training. Maintaining a clean stdlib `sqlite3` ledger inside `TrackioLogger` guarantees:
  1. Hermetic, zero-mock unit testing of real SQLite WAL writes and `sqlite3.Connection.backup()` even when `trackio` is absent.
  2. Deterministic schema for Parquet export (`snapshot_metrics`) regardless of upstream `trackio` internal table changes.
  3. Zero SaaS lock-in and zero risk of `trackio` pulling `torch` at module import time (strictly lazy import inside `__init__`).
- **Alternatives considered:**
  - *Wrapping `trackio` directly without a local SQLite fallback*: Rejected because portable CI would have to mock everything and could not test real SQLite WAL online backup behavior.
  - *Replacing `JsonlLogger` entirely*: Rejected because `scripts/mvp_pretrain.py monitor` and `verify-completion` consume `metrics.jsonl`.

### 2. Preemption-Safe Rank-0 Snapshot Freezing (`snapshot_metrics`)
- **Decision:** Add `TrackioLogger.snapshot_metrics(dst_dir: Path | str, *, export_parquet: bool = True) -> dict`:
  1. No-op (returns `{"rank": self.rank, "skipped": True}`) if `self.rank != 0`.
  2. Opens a temporary destination SQLite file in `dst_dir` (`.tmp-metrics-*.sqlite`), executes `self._conn.backup(dst_conn)` (SQLite's online backup API), closes `dst_conn` cleanly (flushing pages so no `-wal`/`-shm` sidecars are needed), fsyncs, and atomically `os.replace`s to `<dst_dir>/metrics_snapshot.sqlite`.
  3. If `export_parquet=True`, attempts lazy `import pyarrow as pa; import pyarrow.parquet as pq`; if available, reads rows from the frozen snapshot DB and writes `<dst_dir>/metrics_snapshot.parquet` via atomic temp file + `os.replace`. If `pyarrow` is unavailable, records `"parquet_exported": False, "parquet_reason": "pyarrow_unavailable"` without raising.
  4. Writes an atomic `metrics_snapshot_meta.json` recording row count, latest step, and exported artifact filenames.
- **Integration with R2 sync:** In `scripts/train_dist.py`'s `on_checkpoint`, rank 0 invokes `tracker.snapshot_metrics(Path(resume_root) / "metrics_snapshot")` *before* `bg_sync.submit(resume_root)`. Because `upload_dir` already ignores `.tmp-*` files and uploads payload files before `LATEST`, the frozen SQLite + Parquet snapshot is mirrored atomically alongside the checkpoint slot without ever copying a live WAL file.
- **CLI flags (`scripts/train_dist.py`, `scripts/train.py`):**
  - `--tracker {jsonl,trackio}` (default `jsonl` to preserve backward compatibility)
  - `--trackio-project <str>` (default `"gorgon"`)
  - `--trackio-run-name <str>` (default `None`, derived from `--out` directory name)
  - `--trackio-db <Path>` (default `<out>/trackio_metrics.sqlite`)

### 3. `pyproject.toml` `logging` Extra
- **Decision:** Update `logging` extra in `pyproject.toml` to:
  ```toml
  logging = ["trackio>=0.2", "wandb>=0.16"]
  ```
  (keeping `wandb` for backward compatibility while making `trackio` the primary local-first tracker). Neither package is imported at module level in `src/train/logging.py`.

### 4. SkyPilot Managed Jobs Spot Failover Recipe (`deploy/skypilot/gorgon-spot-pretrain.yaml`)
- **Decision:** Create `deploy/skypilot/gorgon-spot-pretrain.yaml` following SkyPilot Managed Jobs YAML syntax:
  - `name: gorgon-spot-pretrain`
  - `resources`: `accelerators: A100-80GB:4` (with comment showing `H100:4` / `H100:8` overrides), `use_spot: true`, `cloud: runpod` (commented option for multi-cloud failover across RunPod/Lambda/GCP/AWS), `job_recovery: FAILOVER` (nested under `resources.job_recovery` per SkyPilot Managed Jobs spec, with `max_restarts_on_errors: 3`).
  - `num_nodes: 1`
  - `workdir: .`
  - `envs`: non-secret configuration defaults (`GORGON_CONFIG`, `GORGON_DATA_URI`, `GORGON_R2_CKPT_URI`, `GORGON_TOTAL_TOKENS`, `GORGON_EP_SIZE`, `GORGON_CKPT_EVERY`, `GORGON_TRACKER: trackio`, `AWS_DEFAULT_REGION: auto`, `TORCH_NCCL_ASYNC_ERROR_HANDLING: "1"`) and empty secret placeholders (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_ENDPOINT_URL_S3`, `HF_TOKEN`) passed via `--env` / secret injection at launch time — never hardcoded.
  - `setup`: installs `pip install -e ".[data,cuda-fast,logging]"` and pinned `s3fs`.
  - `run`: launches `torchrun --standalone --nproc_per_node=$SKYPILOT_NUM_GPUS_PER_NODE scripts/train_dist.py` with `--stream-r2-shards`, `--verify-manifest`, `--r2-ckpt-uri "$GORGON_R2_CKPT_URI"`, `--tracker "$GORGON_TRACKER"`, `--ckpt-every "$GORGON_CKPT_EVERY"`.
- **Schema validation:** Add a lightweight portable validator (tested in `tests/test_logging.py` or `tests/test_skypilot_recipe.py`) that parses `deploy/skypilot/gorgon-spot-pretrain.yaml` with `pyyaml`, validates required Managed Jobs keys, verifies `use_spot is True`, verifies `torchrun` + `--stream-r2-shards` + `--r2-ckpt-uri` + `--tracker`, and asserts zero secret patterns are hardcoded. If `sky` CLI is installed locally, optionally verify `sky jobs launch --dryrun` (or document exact dryrun command in `docs/infrastructure.md`).

### 5. Portable Elastic Shard Cursor (`src/data/r2_shard_stream.py` + `src/train/stream.py`)
- **Decision:** Add explicit elastic cursor tracking to `R2ShardStreamLoader`:
  - Track live iteration state on the loader: `_cursor_shard_idx: int`, `_cursor_sample_offset: int` (chunk/sample offset yielded so far in the current epoch's rank schedule), `_cursor_epoch_seed: Optional[int]`, and live `self.rng.bit_generator.state`.
  - Expose:
    - `cursor_state() -> dict`: returns JSON-serializable `{"version": 1, "shard_idx": int, "sample_offset": int, "rng_state": _jsonable(rng_state), "dp_rank": int, "dp_size": int, "n_shards": int, "n_chunks": int}`.
    - `seek_cursor(cursor: dict) -> Iterator[tuple[np.ndarray, np.ndarray]]` (and optional `cursor: Optional[dict] = None` parameter on `epoch(...)`): validates `version`, `0 <= shard_idx < len(self._shards)`, `sample_offset >= 0`, `n_shards` / `n_chunks` compatibility, restores `self.rng.bit_generator.state` (or verifies epoch seed + schedule), and fast-forwards directly to `sample_offset` without reading skipped shards from R2.
  - In `src/train/stream.py` (`MicroBatchStream`):
    - In `state_dict()`: if the active loader exposes `cursor_state()`, record `"shard_cursor": loader.cursor_state()`.
    - In `load_state_dict()`: if `"shard_cursor"` is present and the loader exposes `validate_cursor(cursor)`, validate that the saved shard cursor is compatible with the current corpus/loader (raising `ValueError` on mismatch rather than silently resampling).
- **Rationale:** Preserves 100% backward compatibility with existing `MicroBatchStream` `STATE_VERSION = 1` checkpoints (which may lack `shard_cursor`), adds first-class `(shard_idx, sample_offset, rng_state)` observability and standalone elastic resume on `R2ShardStreamLoader`, and keeps `src/data/` strictly `torch`-free and `mlx`-free.

## Risks / Trade-offs

- **[Risk] `trackio` upstream API drift or heavy transitive deps (`gradio`/`huggingface_hub`)** → Mitigation: Lazy-import `trackio` inside `TrackioLogger.__init__` only when `enable_trackio=True` and catch `ImportError` cleanly when falling back to the local SQLite ledger (or raise a clear actionable error when `require_trackio=True`). Never import `trackio` at module top level so `tests/test_import_guard.py` stays clean.
- **[Risk] Copying live SQLite WAL files during R2 upload causes corruption on preemption** → Mitigation: Never place the live WAL DB inside `resume_root`; keep the live DB at `<out>/trackio_metrics.sqlite` and export only the online-backed-up `metrics_snapshot.sqlite` (via `sqlite3.Connection.backup()` + atomic temp-file swap) into `<resume_root>/metrics_snapshot/`.
- **[Risk] SkyPilot YAML schema changes across SkyPilot minor versions** → Mitigation: Stick to core stable Managed Jobs fields (`name`, `resources.accelerators`, `resources.use_spot`, `resources.job_recovery`, `num_nodes`, `workdir`, `envs`, `setup`, `run`), validate via unit tests, and document `sky jobs launch --dryrun` in `docs/infrastructure.md`.
- **[Risk] `MicroBatchStream` backward compatibility with existing `test_stream.py` tests** → Mitigation: Keep `STATE_VERSION = 1` and make `shard_cursor` an additive optional field in `state_dict()` / `load_state_dict()` when the underlying loader implements `cursor_state()`.

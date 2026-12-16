# Proposal

## Why

Gorgon's experiment tracking currently only supports raw local JSONL files (`src/train/logging.py`) and an unwired `wandb` optional extra (`pyproject.toml`), leaving operators with either no structured queryable metric store or SaaS lock-in during multi-day cloud runs. Simultaneously, spot-GPU pretraining relies on manual RunPod pod relaunching via `scripts/cloud_pod.py`, lacking a declarative multi-cloud spot failover recipe and explicit elastic `(shard_idx, sample_offset, rng_state)` cursor persistence on the portable `uint16` shard loader across abrupt preemptions.

This change implements **GitHub Issue #534** (`[Ops & Tracking] Add Trackio local SQLite tracker and optional SkyPilot spot failover recipe`), adopting the leaf libraries recommended in `docs/design/25-training-and-serving-frameworks-audit.md` while strictly preserving Gorgon's single hardware seam (`src/model/interface.py`) and existing RunPod on-demand tooling.

## What Changes

- **Local-first Trackio & SQLite/Parquet experiment tracking (`src/train/logging.py`, `pyproject.toml`)**:
  - Add `TrackioLogger` (and a `create_logger` / `CompositeLogger` wiring helper) in `src/train/logging.py` supporting local-first Hugging Face `trackio` (`import trackio as wandb` lazily imported when installed) paired with an embedded stdlib `sqlite3` WAL-mode metrics ledger so local tracking works hermetically even without optional dependencies.
  - Enforce rank-0-only logging and implement preemption-safe snapshot freezing (`snapshot_metrics(...)`): performs an online SQLite backup (`sqlite3.Connection.backup()`) to an atomic temporary file before rename (preventing WAL/SHM corruption on abrupt pod preemption) and exports a frozen Parquet snapshot (via `pyarrow` when installed, with a clean stdlib fallback/diagnostic contract) into a checkpoint-sync-ready directory prior to Cloudflare R2 upload.
  - Add `trackio` to the `logging` optional extra in `pyproject.toml` (keeping `wandb` optional and never pulling `torch`/`mlx` above the seam).
  - Wire optional `--tracker {jsonl,trackio}` (plus `--trackio-project`, `--trackio-run-name`, `--trackio-db`) CLI flags in `scripts/train_dist.py` and `scripts/train.py`, invoking rank-0 snapshot export inside `on_checkpoint` before `BackgroundCheckpointSync.submit(...)`.
- **Optional SkyPilot Managed Jobs spot-failover recipe (`deploy/skypilot/gorgon-spot-pretrain.yaml`, `docs/infrastructure.md`)**:
  - Add a declarative SkyPilot Managed Jobs YAML recipe (`deploy/skypilot/gorgon-spot-pretrain.yaml`) targeting RunPod / multi-cloud spot GPUs (`use_spot: true`, `recovery_strategy: FAILOVER`) that runs statelessly against Cloudflare R2 (`--stream-r2-shards`, `--r2-ckpt-uri`, `--tracker trackio`) with zero hardcoded secrets (all R2/HF credentials injected via environment variables).
  - Document the SkyPilot Managed Jobs workflow, dry-run validation (`sky jobs launch --dryrun` / `sky launch --dryrun`), and its coexistence with the existing thin RunPod GraphQL launcher (`scripts/cloud_pod.py`) in `docs/infrastructure.md`.
- **Elastic shard-cursor resume semantics (`src/data/r2_shard_stream.py`, `src/data/loader.py`, `src/train/stream.py`)**:
  - Add explicit, portable elastic cursor state (`shard_idx`, `sample_offset`, `rng_state`) serialization and restoration (`cursor_state()` / `seek_cursor(...)` and integration with `MicroBatchStream.state_dict()` / `load_state_dict()`) on `R2ShardStreamLoader` (and compatible `PackedLoader` sharded reads) so spot pod restarts restore exact shard + sample + RNG position without duplicating or skipping tokens and without importing `torch` in `src/data/`.

### Explicit Scope & Non-Goals

- **In Scope**:
  - Issue `#534`: `Trackio` local SQLite/Parquet logger + preemption-safe snapshot export in `src/train/logging.py`, `logging` extra in `pyproject.toml`, CLI wiring in `scripts/train_dist.py` / `scripts/train.py`, SkyPilot Managed Jobs YAML recipe + schema validation tests, `docs/infrastructure.md` runbook section, and portable elastic `(shard_idx, sample_offset, rng_state)` cursor persistence in `src/data/r2_shard_stream.py` / `src/train/stream.py`.
- **Non-Goals**:
  - Replacing or removing `scripts/cloud_pod.py` (manual on-demand RunPod GraphQL/REST launcher remains supported and unchanged in contract).
  - Requiring `trackio`, `pyarrow`, or `skypilot` as mandatory core dependencies (all remain optional; unit tests run hermetically without them installed).
  - Adding live cloud execution or `sky launch` invocations to CI (validation is schema-based plus optional `sky --dryrun` when the CLI is present).
  - Replacing `src/data/` with `torch.utils.data.DataLoader`, MosaicML `Streaming`, or `LitData` (`src/data/` stays 100% `torch`-free and `mlx`-free).

## Capabilities

### New Capabilities
- `cloud-ops/trackio-local-tracking`: Local-first experiment tracking via optional Hugging Face `trackio` and embedded SQLite WAL ledger with rank-0 preemption-safe online SQLite backup (`sqlite3.Connection.backup()`) and Parquet snapshot export before R2 checkpoint sync.
- `cloud-ops/skypilot-spot-failover`: Optional declarative SkyPilot Managed Jobs spot-GPU failover recipe and schema validation for stateless Cloudflare R2 pretraining alongside the existing RunPod launcher.

### Modified Capabilities
- `training/distributed-pretraining`: Add elastic `(shard_idx, sample_offset, rng_state)` shard-cursor persistence and exact restoration semantics on the portable `uint16` shard loader across spot pod restarts without introducing hardware backend imports into `src/data/`.

## Impact

- **Affected GitHub Issues**: `#534` (references `#430`, `#431`, `docs/design/25-training-and-serving-frameworks-audit.md`).
- **Affected Code**:
  - `src/train/logging.py` (remains in `tests/test_import_guard.py::PORTABLE_MODULES`, zero `torch`/`mlx`/`bitsandbytes` imports)
  - `src/data/r2_shard_stream.py`, `src/train/stream.py` (portable seam preserved)
  - `scripts/train_dist.py`, `scripts/train.py` (opt-in `--tracker` CLI wiring)
  - `pyproject.toml` (`logging` optional extra)
  - `deploy/skypilot/gorgon-spot-pretrain.yaml` (new SkyPilot Managed Jobs recipe)
- **Affected Docs & Tests**:
  - `docs/infrastructure.md`, `docs/feature-matrix.md`, `docs/test-plan.md`
  - `tests/test_logging.py` (new unit tests for `TrackioLogger`, rank-0 gating, online SQLite backup, Parquet export, and SkyPilot YAML schema validation)
  - `tests/test_r2_shard_stream.py`, `tests/test_stream.py`, `tests/test_import_guard.py`

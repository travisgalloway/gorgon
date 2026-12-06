# Proposal

## Why

Gorgon's Stage 1–2 local architecture, optimizer, and corpus pipelines are complete, but the multi-GPU distributed training entry point (`scripts/train_dist.py`), durable R2 checkpoint synchronization (`src/data/r2_sync.py`), and post-run weight consolidation tooling still have critical gaps blocking the real 50B–70B token CUDA POC/MVP pretraining runs (`#430`, `#431`, `#432`). Specifically, `scripts/train_dist.py` lacks DP-rank data sharding, sharded/R2 corpus loading, WSD schedule + cosine decay + router-bias freeze, `--init` upcycled weight loading, length curricula, and `data_state` persistence; there is no non-blocking background R2 checkpoint sync or preemption (`SIGTERM`) recovery loop with heartbeat/budget guard; and there is no canonical distributed weight consolidation and conformance verifier to publish the final baseline `weights.safetensors`.

## What Changes

- **Distributed Pretraining Orchestration (`#430`)**:
  - Add DP-rank sharding (`rank`, `world_size`) to `PackedLoader` (`src/data/loader.py`) so each data-parallel rank consumes disjoint batches without duplication.
  - Upgrade `scripts/train_dist.py` to support sharded corpus directories (`manifest.json` / `part-*.bin`), R2 shard bootstrap (`--data-uri`), `--lr-schedule {cosine,wsd}`, `--decay-frac`, `--decay-shape {sqrt,cosine}`, `--decay-replay-ratio`/`--replay-data-dir`, `--curriculum`, `--init` portable weights, `--freeze-router-bias-at-decay`, Engram param-group LR scaling, and `data_state` persistence/restoration in DCP/CheckpointStore.
  - Add corpus shard manifest SHA-256 checksum generation and pre-launch verification (`src/data/r2_sync.py` / `src/data/shard.py`) so 50B–70B packed R2 corpora are verified before launching paid GPUs.
- **Durable R2 Background Sync & Preemption Recovery (`#431`)**:
  - Add a portable `BackgroundCheckpointSync` worker (`src/data/r2_sync.py`) that asynchronously uploads Slot-A/Slot-B and DCP resume bundles to R2 every checkpoint cadence while preserving two-phase atomic `LATEST`-last ordering, coalescing pending uploads, surfacing fatal sync errors, and draining cleanly on exit.
  - Add a portable preemption & lifecycle guard module (`src/train/preemption.py`, registered in `PORTABLE_MODULES`) providing `SIGTERM`/`SIGINT` emergency checkpoint signaling, startup restore from `--r2-ckpt-uri` when local resume is absent, and periodic heartbeat + budget-limit enforcement integrated into `src/train/loop.py` and `scripts/train_dist.py`.
  - Add end-to-end simulated preemption teardown and R2 bit-exact recovery tests.
- **WSD Cosine Decay & Weight Consolidation (`#432`)**:
  - Extend `WSDSchedule` (`src/train/schedule.py`) with `decay_shape: "sqrt" | "cosine"` (default `"sqrt"` for backward compatibility) so MVP runs can execute a 20% cosine decay phase.
  - Add portable checkpoint consolidation and verification (`src/train/consolidate.py`, registered in `PORTABLE_MODULES`) plus CLI (`scripts/consolidate_checkpoint.py`) to extract/consolidate canonical `weights.safetensors` + `.config.json` + `consolidation_manifest.json` (with SHA-256 digests), verify strict `check_weight_keys` conformance against `MambaConfig`, verify clean loading on available backends (PyTorch CPU/CUDA and MLX), and optionally publish to R2.

## Scope & Non-Goals

- **In Scope**: All portable and CUDA-distributed software, CLI entry points, preemption/sync infrastructure, WSD cosine decay, weight consolidation/verification, OpenSpec specs, and hermetic local/CPU/gloo tests required to execute `#430`, `#431`, and `#432` cleanly on real cloud GPUs.
- **Non-Goals**: Provisioning live billable RunPod GPU pods, executing the multi-day 50B–70B token R2 corpus upload or CUDA pretraining run itself from this local macOS host, or modifying live inference / Rust harness (`harness/`) code.
- **Affected GitHub Issues**: `#430`, `#431`, `#432`.

## Capabilities

### New Capabilities
- `training/distributed-pretraining`: Multi-GPU FSDP2 + EP pretraining orchestration with DP-sharded data loading, sharded/R2 corpus verification and bootstrap, WSD schedule (including cosine decay and router-bias freeze), length curricula, portable `--init`, and exact `data_state` resume.
- `training/weight-consolidation`: Consolidating distributed or slot checkpoints into canonical standalone `weights.safetensors` + `.config.json` with SHA-256 manifest, strict architecture weight-key conformance checks, cross-backend load verification, and optional R2 publication.

### Modified Capabilities
- `cloud-ops/r2-checkpoint-sync`: Add requirements for asynchronous background checkpoint synchronization, startup restore from remote storage on fresh pods, preemption signal emergency checkpointing, and lifecycle heartbeat/budget guards.

## Impact

- **Portable modules (above hardware seam, zero `mlx`/`torch` imports)**: `src/data/loader.py`, `src/data/r2_sync.py`, `src/data/shard.py`, `src/train/schedule.py`, `src/train/moe_balance.py`, `src/train/loop.py`, `src/train/preemption.py` (new), `src/train/consolidate.py` (new). New modules registered in `tests/test_import_guard.py::PORTABLE_MODULES`.
- **CUDA-distributed & CLI scripts**: `scripts/train_dist.py`, `scripts/consolidate_checkpoint.py` (new).
- **Tests**: `tests/test_import_guard.py`, `tests/test_r2_sync.py`, `tests/test_checkpoint.py`, `tests/test_cuda_distributed.py`, `tests/test_preemption_and_consolidation.py` (new).
- **Docs**: `docs/feature-matrix.md`, `docs/test-plan.md` updated to record new capabilities while preserving `‡` hardware-verification markers until real cloud GPU runs complete.

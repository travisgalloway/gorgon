# Tasks

## 1. DP-Sharded Data Loading & Corpus Manifest Verification (#430)

- [x] 1.1 Add `dp_rank` and `dp_size` chunk sharding to `PackedLoader` (`src/data/loader.py`) with validation and add disjointness/union/resume tests in `tests/test_r2_sync.py` or `tests/test_checkpoint.py` — verify with `.venv/bin/python -m pytest tests/test_checkpoint.py -q`.
- [x] 1.2 Record per-shard SHA-256 checksums and byte sizes in `src/data/shard.py::pack_sequences`, add `verify_shard_manifest` and `python -m src.data.r2_sync verify <dir>` in `src/data/r2_sync.py`, and add unit tests covering valid, missing, and corrupted shards in `tests/test_r2_sync.py` — verify with `.venv/bin/python -m pytest tests/test_r2_sync.py -q`.

## 2. WSD Cosine Decay & MoE Router-Bias Freeze (#430, #432)

- [x] 2.1 Add `decay_shape: str = "sqrt"` (`"sqrt"` | `"cosine"`) to `WSDSchedule` (`src/train/schedule.py`) and `TrainConfig` (`src/train/loop.py`), add `frozen: bool` support to `MoEBalancer` (`src/train/moe_balance.py`), wire `freeze_router_bias_at_decay` in `src/train/loop.py::train()`, and add schedule + router-bias-freeze unit tests — verify with `.venv/bin/python -m pytest tests/test_preemption_and_consolidation.py -k "wsd or router_bias" -q`.

## 3. Background R2 Checkpoint Sync & Preemption Recovery (#431)

- [x] 3.1 Implement `BackgroundCheckpointSync` (coalescing async uploader, two-phase atomic `LATEST`-last ordering, error propagation, clean drain) and `download_dir_if_exists` in `src/data/r2_sync.py`, add `consolidation_manifest.json` to `_POINTER_FILENAMES`, and test in `tests/test_r2_sync.py` — verify with `.venv/bin/python -m pytest tests/test_r2_sync.py -q`.
- [x] 3.2 Create portable `src/train/preemption.py` (`PreemptionGuard` for `SIGTERM`/`SIGINT`, heartbeat JSON writer, wall-time and USD budget guards), register it in `tests/test_import_guard.py::PORTABLE_MODULES`, wire `stop_guard` into `src/train/loop.py::train()`, and test simulated preemption + R2 bit-exact restore in `tests/test_preemption_and_consolidation.py` — verify with `.venv/bin/python -m pytest tests/test_preemption_and_consolidation.py tests/test_import_guard.py -q`.

## 4. Distributed Pretraining Entry Point Parity (`scripts/train_dist.py`) (#430, #431)

- [x] 4.1 Upgrade `scripts/train_dist.py` to wire DP-sharded `PackedLoader`, sharded corpus / `--data-uri` bootstrap + manifest verification, `--lr-schedule` / `--decay-frac` / `--decay-shape` / `--decay-replay-ratio` / `--replay-data-dir`, `--curriculum`, `--init` portable weights, `--freeze-router-bias-at-decay`, Engram param-group LR scaling, `data_state` persistence/restoration, `--r2-ckpt-uri` startup bootstrap + `BackgroundCheckpointSync`, and world-synchronized `PreemptionGuard` — verify with `.venv/bin/python -m pytest tests/test_cuda_distributed.py -q`.

## 5. Canonical Weight Consolidation & Cross-Backend Verification (#432)

- [x] 5.1 Create portable `src/train/consolidate.py` and CLI `scripts/consolidate_checkpoint.py` to resolve `CheckpointStore` / file / R2 checkpoints, verify strict `check_weight_keys` conformance against `MambaConfig`, write canonical `weights.safetensors` + `.config.json` + `consolidation_manifest.json` (SHA-256 digests), verify loading and finite forward logits on available backends (PyTorch CPU/CUDA and MLX), and optionally publish to R2; register `src.train.consolidate` in `tests/test_import_guard.py::PORTABLE_MODULES` and test in `tests/test_preemption_and_consolidation.py` — verify with `.venv/bin/python -m pytest tests/test_preemption_and_consolidation.py tests/test_import_guard.py -q`.

## 6. Integration Verification & Living Documentation

- [x] 6.1 Update `docs/feature-matrix.md` and `docs/test-plan.md` to reflect the new distributed orchestration, preemption sync, and weight consolidation capabilities (keeping `‡` hardware-verification markers intact) and run full affected test suites + `openspec validate mvp-cloud-pretrain-orchestration --strict` — verify with `.venv/bin/python -m pytest tests/test_import_guard.py tests/test_r2_sync.py tests/test_checkpoint.py tests/test_cuda_distributed.py tests/test_preemption_and_consolidation.py -q`.

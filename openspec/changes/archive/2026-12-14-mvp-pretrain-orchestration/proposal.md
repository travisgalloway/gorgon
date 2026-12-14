# Proposal

## Why

GitHub issue **#430** (`[MVP Train] Cloud GPU multi-GPU pretraining orchestration (50B-70B tokens)`) requires orchestrating and executing Gorgon's production MVP pretraining run across a 50B–70B token corpus on dedicated multi-GPU cloud hardware. While the core FSDP2 + Expert Parallelism + hybrid Muon/AdamW training loop (`scripts/train_dist.py`) and single-GPU RunPod CLI (`scripts/cloud_pod.py`) already exist, four concrete gaps block a reliable 50B–70B cloud run:

1. `scripts/cloud_pod.py` hardcodes `gpuCount: 1` and lacks multi-GPU A100-SXM4 / H100 / A40 templates and aggregate cost tracking.
2. `scripts/train_dist.py --data-uri` eagerly downloads the entire remote shard tree upfront (~100–140 GB for 50B–70B tokens) instead of streaming packed shards on demand from Cloudflare R2 (`s3://gorgon-training/data/shards/`) through a bounded local cache.
3. `src/train/loop.py` and `scripts/train_dist.py` compute `tokens_per_sec` and `tokens` per DP rank rather than cluster-wide (under-reporting global throughput by `dp_size`) and do not emit live `train_bpb` or echo throughput/BPB/LFB violation metrics during training.
4. There is no MVP 50B–70B pretraining orchestrator or telemetry monitor to validate launch topologies (`world_size`, `ep_size`, `dp_size`, Muon+AdamW config, 50B–70B budget) and verify #430's acceptance criteria (sustained `>250k tok/s`, steady decreasing BPB curve, gradient norm health, and Loss-Free Balancing stability).

## What Changes

- **Multi-GPU cloud provisioning (`scripts/cloud_pod.py`)**:
  - Add `gpu_count: int = 1` support across GraphQL, REST, and SDK paths in `RunPodClient.create_pod()` (removing the hardcoded `"gpuCount": 1`), plus `--gpu-count` and `--network-volume-id` CLI flags on `launch`.
  - Add formalized multi-GPU templates (`4x-a100-sxm4`, `8x-a100-sxm4`, `4x-h100-sxm`, `8x-h100-sxm`, `4x-a40`) with per-template `gpu_count` and aggregate hourly cost tracking in `LifecycleTracker`.
  - Forward standard NCCL multi-GPU stability environment variables (`TORCH_NCCL_ASYNC_ERROR_HANDLING=1`) alongside R2 credentials when `gpu_count > 1`.
- **Direct R2 shard streaming loader (`src/data/r2_shard_stream.py`, `scripts/train_dist.py`)**:
  - Add a portable, above-the-seam `R2ShardStreamLoader` (zero `torch`/`mlx` imports) that reads `manifest.json` from any fsspec/R2 URI (default `s3://gorgon-training/data/shards/`), partitions chunks deterministically across `dp_rank`/`dp_size`, prefetches upcoming shards into a bounded local LRU cache (`max_cache_shards` / `max_cache_bytes`), optionally verifies per-shard SHA-256 digests on download, evicts completed shards, and exposes the `PackedLoader` interface (`seq_len`, `batch_size`, `n_tokens`, `n_bytes`, `__len__`, `epoch`, `close`).
  - Wire `--stream-r2-shards`, `--r2-cache-dir`, and `--r2-cache-max-shards` into `scripts/train_dist.py` while keeping `--data-uri` eager bootstrap backward-compatible.
- **Cluster-wide throughput & live BPB/LFB telemetry (`src/train/loop.py`, `src/train/logging.py`, `scripts/train_dist.py`)**:
  - Add `dp_size: int = 1` to `TrainConfig` so `tokens_per_step`, `tokens_per_sec`, and `tokens` report accurate global cluster throughput and progress in multi-GPU runs while remaining unchanged for `dp_size == 1`.
  - Compute and log `train_bpb` from training cross-entropy loss and `bytes_per_token = n_bytes / n_tokens` whenever the loader exposes byte counts.
  - Extend `JsonlLogger` stdout echo keys to surface `tokens_per_sec`, `train_bpb`, `val_bpb`, and `moe_max_vio` alongside `loss`, `grad_norm`, and first-layer LFB metrics.
- **MVP 50B–70B orchestration & health monitor (`src/train/mvp_pretrain.py`, `scripts/mvp_pretrain.py`)**:
  - Add a portable `MVPPretrainPlan` validator & command generator (`plan` subcommand) covering the 50B–70B token budget, FSDP2 + EP topology (`ep_size` divisibility vs `world_size` and `n_experts`), hybrid Muon+AdamW + bf16 verification, `s3://gorgon-training/data/shards/` streaming flags, optional `#431`/`#432` extension hooks, and throughput/cost projections.
  - Add an automated telemetry & acceptance monitor (`monitor` subcommand) that evaluates `metrics.jsonl` against #430's acceptance criteria (`>250k tok/s` sustained throughput, steady decreasing BPB curve, finite/bounded `grad_norm`, and bounded LFB `moe_max_vio` / `moe_first_layer_max_vio` / `moe_util_var`).

### Scope & Non-Goals

- **Affected GitHub Issue**: `#430` (`[MVP Train] Cloud GPU multi-GPU pretraining orchestration (50B-70B tokens)`).
- **In Scope**: Multi-GPU RunPod provisioning, direct R2 shard streaming with bounded cache, accurate cluster-wide throughput + live `train_bpb` telemetry, MVP 50B–70B launch plan validation & command generation, and live/post-hoc acceptance & stability monitoring — all hermetically testable on local CPU without live cloud spend.
- **Non-Goals (explicitly out of scope)**:
  - `#431` background Slot-A/B R2 checkpoint sync and spot preemption recovery (already implemented; only referenced as optional `--r2-ckpt-uri` / `--max-budget-usd` CLI hooks).
  - `#432` WSD decay-phase execution, checkpoint soup, and weight consolidation (already implemented; only referenced as optional `--lr-schedule` / `--decay-frac` / `--decay-shape` CLI hooks).
  - Live paid cloud GPU execution inside CI (all verification is hermetic on local CPU with mocked transports and local/memory fsspec stores).

## Capabilities

### New Capabilities

<!-- No brand-new top-level capability needed; all requirements extend existing cloud-ops and training capabilities cleanly. -->

### Modified Capabilities

- `cloud-ops/runpod-provisioning`: Add multi-GPU pod provisioning (`gpu_count`, multi-GPU A100-SXM4/H100-SXM/A40 templates, aggregate cost tracking, optional network volume ID, and multi-GPU NCCL env forwarding).
- `training/distributed-pretraining`: Add bounded-cache direct R2 shard streaming (`--stream-r2-shards`), cluster-wide `dp_size`-scaled throughput and live `train_bpb` telemetry, and MVP 50B–70B launch orchestration & acceptance/stability monitoring.

## Impact

- **Portable modules added (must be registered in `tests/test_import_guard.py::PORTABLE_MODULES`)**:
  - `src/data/r2_shard_stream.py`
  - `src/train/mvp_pretrain.py`
- **Modified modules & scripts**:
  - `scripts/cloud_pod.py`
  - `scripts/train_dist.py`
  - `src/train/loop.py`
  - `src/train/logging.py`
  - `scripts/mvp_pretrain.py` (new thin CLI)
- **Tests & docs**:
  - Extend `tests/test_cloud_pod.py`, `tests/test_r2_sync.py` (or add `tests/test_r2_shard_stream.py`), `tests/test_import_guard.py`, and add `tests/test_mvp_pretrain.py`.
  - Update `docs/infrastructure.md`, `docs/feature-matrix.md`, and `docs/test-plan.md`.

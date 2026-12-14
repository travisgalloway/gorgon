# Design

## Context

See `proposal.md` for motivation and GitHub issue `#430` scope. The repository already ships the distributed CUDA training entry point (`scripts/train_dist.py`), FSDP2 + Expert Parallelism (`src/model/cuda_distributed.py`, `src/train/parallel.py`), hybrid Muon+AdamW (`src/model/cuda_muon.py`), ID/sign/quantile/PID Loss-Free Balancing (`src/train/moe_balance.py`), production MoE config (`config/code-large-v2.yaml`), R2 sync (`src/data/r2_sync.py`), and single-GPU RunPod provisioning (`scripts/cloud_pod.py`).

Two standing architectural constraints govern this design:
1. **Single hardware seam (`src/model/interface.py`)**: All new portable orchestration and streaming modules (`src/data/r2_shard_stream.py`, `src/train/mvp_pretrain.py`) MUST NOT import `torch`, `mlx`, or `bitsandbytes`, and MUST be registered in `tests/test_import_guard.py::PORTABLE_MODULES`.
2. **Hermetic local CPU testability**: Every provisioning, streaming, telemetry, and monitoring code path must be verified on local CPU without live RunPod/R2 credentials or GPU spend (using injected mock transports, `file://` / `memory://` fsspec URIs, and synthetic `metrics.jsonl` fixtures).

## Architecture Overview

```mermaid
flowchart LR
    CLI["scripts/mvp_pretrain.py\n(plan | monitor)"] --> Plan["src/train/mvp_pretrain.py\nMVPPretrainPlan + MetricsMonitor"]
    Plan -->|"cloud_pod.py launch\n--template 4x-a100-sxm4 --gpu-count 4"| Pod["scripts/cloud_pod.py\nRunPodClient + LifecycleTracker"]
    Plan -->|"torchrun --nproc_per_node=N\nscripts/train_dist.py --stream-r2-shards"| Dist["scripts/train_dist.py\nFSDP2 + EP + Muon/AdamW"]
    R2["Cloudflare R2\ns3://gorgon-training/data/shards/"] -->|"manifest.json + LRU shard prefetch\n(fsspec / s3fs)"| Stream["src/data/r2_shard_stream.py\nR2ShardStreamLoader"]
    Stream -->|"dp_rank / dp_size disjoint chunks\n+ n_bytes / n_tokens"| Loop["src/train/loop.py\nTrainConfig(dp_size=...)"]
    Loop -->|"global tokens_per_sec, train_bpb,\ngrad_norm, moe_*_vio"| Log["src/train/logging.py\nJsonlLogger -> metrics.jsonl"]
    Log -->|"live / post-hoc eval"| Plan
```

## Goals / Non-Goals

**Goals:**
- Enable multi-GPU RunPod provisioning (`--gpu-count`, multi-GPU templates `4x-a100-sxm4`, `8x-a100-sxm4`, `4x-h100-sxm`, `8x-h100-sxm`, `4x-a40`, optional `--network-volume-id`, NCCL stability env).
- Stream 50B–70B token shards directly from R2 (`s3://gorgon-training/data/shards/`) with deterministic DP-rank partitioning, per-shard SHA-256 verification, background prefetching, and bounded local LRU cache eviction.
- Fix cluster-wide `tokens_per_sec` / `tokens` accounting in `src/train/loop.py` (`dp_size`), emit live `train_bpb`, and surface throughput + BPB + LFB metrics in `JsonlLogger` stdout.
- Provide `src/train/mvp_pretrain.py` and `scripts/mvp_pretrain.py` for 50B–70B launch plan validation, command generation, and acceptance/stability monitoring (`>250k tok/s`, decreasing BPB, bounded `grad_norm` and LFB violations).

**Non-Goals:**
- Re-implementing `#431` background checkpoint sync or preemption recovery (only forwarded as optional `--r2-ckpt-uri` / `--max-budget-usd` CLI arguments).
- Implementing `#432` WSD decay / checkpoint soup / weight consolidation (only forwarded as optional `--lr-schedule` / `--decay-frac` / `--decay-shape` CLI arguments).
- Modifying CUDA kernels or FSDP2/EP collectives inside `src/model/cuda_*.py`.

## Decisions

### 1. Multi-GPU Provisioning in `scripts/cloud_pod.py`
- **Decision**: Extend `RunPodClient.create_pod()` with `gpu_count: int = 1` and `network_volume_id: str | None = None`, passing `gpuCount` (and `networkVolumeId` when set) via structured GraphQL variables, REST JSON body (`gpuCount`, `networkVolumeId`), and SDK kwargs. Add multi-GPU templates (`4x-a100-sxm4`, `8x-a100-sxm4`, `4x-h100-sxm`, `8x-h100-sxm`, `4x-a40`) to `POD_TEMPLATES` with explicit `gpu_count` and aggregate `approx_hourly_cost`. Add `--gpu-count` and `--network-volume-id` CLI flags to `launch`.
- **Rationale**: Keeps a single provisioning CLI (`scripts/cloud_pod.py`) and preserves idempotent-by-name launch and parameterized GraphQL invariants already specified in `openspec/specs/cloud-ops/runpod-provisioning/spec.md`.
- **Alternative considered**: Creating a separate multi-GPU provisioning script — rejected to avoid duplicating RunPod GraphQL/REST transport, lifecycle tracking, and budget guards.

### 2. Bounded-Cache Direct R2 Shard Streaming (`src/data/r2_shard_stream.py`)
- **Decision**: Implement `R2ShardStreamLoader` above the hardware seam using `src.data.r2_sync._fs_for(uri)` (`fsspec`/`s3fs` lazy import) and `src.data.r2_sync.sha256_file`.
  - Reads `<data_uri>/manifest.json` once at initialization to learn `dtype`, `shards` (`name`, `n_tokens`, optional `size_bytes`, optional `sha256`), and total `n_bytes` (`n_bytes` / `total_raw_bytes` / `total_volume_bytes`).
  - Computes global chunk count `n_chunks = total_tokens // (seq_len + 1)` and `rank_chunks = n_chunks // dp_size`, matching `PackedLoader` chunk semantics identically.
  - Iterates shard-by-shard in a deterministic seeded shard order (with deterministic within-shard chunk shuffling and `dp_rank::dp_size` striding) OR global chunk indexing grouped by shard locality so each shard is downloaded once per epoch, prefetched 1 shard ahead via a lightweight `threading.Thread` / `concurrent.futures.ThreadPoolExecutor(max_workers=1)`, verified against `sha256` if `verify_checksums=True`, memory-mapped via `np.memmap`, and evicted from the LRU cache directory once `len(cached_shards) > max_cache_shards` (closing its `mmap` before `unlink`).
  - Exposes `seq_len`, `batch_size`, `n_tokens`, `n_bytes`, `__len__()`, `epoch(reseed=None, skip_batches=0)`, and `close()`, so it plugs directly into `MicroBatchStream` and `src/train/loop.py` without changing the loop's data contract.
  - Wired into `scripts/train_dist.py` behind `--stream-r2-shards`, `--r2-cache-dir` (default `<out>/shard_cache/rank_<dp_rank>`), `--r2-cache-max-shards` (default `2`), and `--verify-manifest` (enables per-shard SHA-256 verification on fetch).
- **Rationale**: Eliminates the 100–140 GB upfront download stall and container-disk blowup while remaining 100% compatible with `file://` and `memory://` fsspec URIs for hermetic unit tests.
- **Alternative considered**: Replacing `PackedLoader` or downloading all shards upfront on rank 0 — rejected because upfront download does not stream from R2 and fails on smaller container disks, while keeping `PackedLoader` untouched preserves zero regression risk for existing local/eager paths.

### 3. Global Cluster Throughput (`dp_size`) and Live `train_bpb` in `src/train/loop.py` & `src/train/logging.py`
- **Decision**:
  - Add `dp_size: int = 1` to `TrainConfig` (`src/train/loop.py`). Multiply `tokens_per_step`, `tokens_seen`, and `total_tokens` by `cfg.dp_size` (using `max(1, int(cfg.dp_size))`). `scripts/train_dist.py` passes `dp_size=pcfg.dp_size`. Single-GPU callers (`dp_size=1`) stay byte-identical.
  - In `src/train/loop.py`, if `train_loader` exposes positive `n_bytes` and `n_tokens` and `metrics` contains finite `"loss"`, compute `bytes_per_token = n_bytes / n_tokens` and emit `payload["train_bpb"] = float(metrics["loss"]) / (math.log(2.0) * bytes_per_token)`.
  - In `src/train/logging.py`, add `"tokens_per_sec"`, `"train_bpb"`, `"val_bpb"`, and `"moe_max_vio"` to `JsonlLogger`'s echoed key tuple.
- **Rationale**: Fixes a real telemetry bug where FSDP2 runs under-reported throughput by `dp_size` and directly enables real-time monitoring of #430's two acceptance criteria (`>250k tok/s` and steady decreasing BPB).

### 4. MVP 50B–70B Orchestration & Health Monitor (`src/train/mvp_pretrain.py` + `scripts/mvp_pretrain.py`)
- **Decision**:
  - `MVPPretrainPlan` dataclass + `validate_plan()` + `build_cloud_pod_command()` + `build_torchrun_command()` + `project_run_metrics()`:
    - Enforces `50_000_000_000 <= total_tokens <= 70_000_000_000` (unless `allow_non_mvp_budget=True` for smoke tests).
    - Validates `config` via `load_config()`, verifying `cfg.optimizer == "muon"`, `cfg.precision == "bf16"` (for production plans), and `ParallelConfig(world_size, ep_size, n_experts)`.
    - Defaults `data_uri="s3://gorgon-training/data/shards/"` and emits `--stream-r2-shards` + `--verify-manifest`.
    - Cleanly forwards optional `#431` (`r2_ckpt_uri`, `max_budget_usd`, `hourly_rate_usd`) and `#432` (`lr_schedule`, `decay_frac`, `decay_shape`, `freeze_router_bias_at_decay`) flags without re-implementing those systems.
  - `MonitorThresholds` + `evaluate_metrics_log(records, thresholds)` + `evaluate_metrics_file(path, thresholds)`:
    - **Throughput check**: sustained mean global `tokens_per_sec` (excluding optional warmup steps) >= `min_tokens_per_sec` (default `250_000.0`).
    - **BPB curve check**: extracts finite `val_bpb` (if >= 2 points) and/or `train_bpb` (falling back to `loss` if BPB absent), requires all values finite, and requires late-window mean BPB strictly less than early-window mean BPB with no runaway terminal divergence.
    - **Gradient norm check**: requires all `grad_norm` values finite and <= `max_grad_norm` (default `20.0`, configurable).
    - **LFB stability check**: when MoE violation keys (`moe_max_vio`, `moe_first_layer_max_vio`, `moe_util_var`) are present, verifies tail-window stability within configured ceilings (`max_moe_max_vio`, `max_moe_first_layer_max_vio`, `max_moe_util_var`) and finite values.
  - Thin CLI `scripts/mvp_pretrain.py` with `plan` and `monitor` subcommands (`--json`, `--strict`).

## Risks / Trade-offs

- **[Risk] Cross-shard chunk boundaries in `R2ShardStreamLoader`** → Mitigation: Partition chunks strictly per shard (`shard_tokens // (seq_len + 1)`) so every chunk lives wholly inside one cached shard, avoiding simultaneous multi-shard mmaps and keeping cache eviction O(1) and safe even when `max_cache_shards == 1`. Document the <= 1-chunk-per-shard boundary tail (negligible on multi-hundred-MB shards).
- **[Risk] Concurrent rank cache contention if multiple DP ranks share one cache directory** → Mitigation: Default `--r2-cache-dir` in `scripts/train_dist.py` to per-rank subdirectories (`<out>/shard_cache/rank_<rank>`) and write downloads to a unique temporary file before atomic `os.replace()`.
- **[Risk] Existing tests asserting exact `TrainConfig` / `loop.py` payload keys** → Mitigation: Default `TrainConfig.dp_size = 1` (preserving existing single-rank numbers identically) and only emit `train_bpb` when `train_loader` exposes positive `n_bytes` and `n_tokens`.
- **[Risk] Seam violation in new modules** → Mitigation: Register `src.data.r2_shard_stream` and `src.train.mvp_pretrain` in `tests/test_import_guard.py::PORTABLE_MODULES` and verify via `pytest tests/test_import_guard.py`.

# Design

## Context

See `proposal.md` for motivation. `gorgon-train` enforces `#![forbid(unsafe_code)]` workspace-wide. Burn `0.21.0` + CubeCL `0.10.0` (`burn/distributed`) already expose safe `DistributedBackend::all_reduce` (which hits `burn-cubecl`'s zero-copy in-place branch when `handle.can_mut() && is_contiguous()` and dispatches `cudarc::nccl` on `comm_stream`) and `CollectiveTensor::resolve` (which calls `DistributedBackend::sync_collective` using an async GPU `Fence`).

## Goals / Non-Goals

**Goals:**
- Define `CollectiveBackend<B>` and `CommReduceOp` in `harness/crates/gorgon-train/src/dist.rs`, implemented by `LocalHostBackend` (all backends) and `CubeNcclBackend` (`#[cfg(feature = "cuda")]`).
- Implement `BucketPlan::from_model` + `all_reduce_grads_bucketed` (with optional per-stage timing breakdown for `bench.rs`).
- Unify `optim.rs::train_step_active_accum_with_mtp` to accept optional `comm` + `bucket_plan`, replacing the duplicated training loop in `dist.rs::ddp_train_step`.
- Extend `harness/crates/gorgon-train/src/bench.rs` and `src/main.rs` with 2×GPU DDP benchmarking, `DdpBenchReport` JSON serialization, and `--verify-parity`.

**Non-Goals:**
- ZeRO-1/2 sharding, MoE Expert Parallelism, or multi-node IB NCCL.

## Architecture

```mermaid
flowchart TB
    subgraph Step["Unified Training Step (optim.rs)"]
        FWD["Forward + Autodiff Backward"]
        PACK["BucketPlan On-Device Pack (bf16/fp32)"]
        ALLR["CollectiveBackend::all_reduce_buckets_inplace"]
        CLIP["On-Device Global Grad Norm Clip"]
        OPT["AdamW + Muon (2D + 3D) Step"]
        CTRL["Single Deferred Host Sync\n[loss_sum, layer_0..L-1 loads]"]
    end

    subgraph Comm["CollectiveBackend<B> (dist.rs, #![forbid(unsafe_code)])"]
        NCCL["CubeNcclBackend (CUDA)\n• DistributedBackend::all_reduce (comm_stream)\n• CollectiveTensor::resolve -> sync_collective\n• LocalProcessGroup for host scalars/barrier"]
        LOCAL["LocalHostBackend (CPU / Metal / host)\n• LocalProcessGroup f32_slots + barrier"]
    end

    FWD --> PACK --> ALLR --> CLIP --> OPT --> CTRL
    ALLR --> NCCL
    ALLR --> LOCAL
    CTRL --> LOCAL
```

## Decisions

### 1. Safe Pipelined Bucket All-Reduce (`CollectiveBackend::all_reduce_buckets_inplace`)
- **Decision:** Provide both `all_reduce_bucket_inplace(&self, bucket: Tensor<B, 1>, op: CommReduceOp) -> Result<Tensor<B, 1>>` (single bucket) and `all_reduce_buckets_inplace(&self, buckets: Vec<Tensor<B, 1>>, op: CommReduceOp) -> Result<Vec<Tensor<B, 1>>>` (default loops over single-bucket; `CubeNcclBackend` submits all `B::all_reduce(...)` calls onto `comm_stream` first into `Vec<CollectiveTensor<B>>` and then calls `.resolve()` on each).
- **Rationale:** Submitting all buckets before calling `.resolve()` pipelines packing/submission with `comm_stream` NCCL transfers while staying 100% safe (`CollectiveTensor::resolve` is safe, unlike `unsafe assume_resolved`).
- **Alternative considered:** Calling `unsafe { assume_resolved() }` — rejected because `#![forbid(unsafe_code)]` is a hard workspace invariant.

### 2. Static `BucketPlan` Grouped by `DType`
- **Decision:** `BucketPlan::from_model<B>(model: &ActiveModel<B>, bucket_mb: usize)` traverses `ActiveModel` once, records `(ParamId, shape, ndim, dtype, numel)` in deterministic parameter order, groups by `DType`, and splits into contiguous slabs capped at `max(1, bucket_mb) * 1024 * 1024` bytes (with a single parameter larger than `bucket_mb` occupying its own bucket).
- **Packing/unpacking on-device:**
  - Pack: flatten each parameter gradient to 1D (`reshape([numel])`) or allocate `Tensor::<B, 1>::zeros([numel], (device, dtype))` when missing, then `Tensor::cat(slices, 0)` into one owned contiguous 1D bucket tensor (`handle.can_mut() && is_contiguous()`!).
  - Unpack: `bucket.slice([offset..offset + numel]).reshape(shape)` back into `GradientsParams`.
- **Rationale:** `Tensor::cat` produces a freshly allocated, unshared, contiguous 1D tensor on-device — guaranteed to hit `burn-cubecl`'s zero-copy in-place NCCL path (`can_mut() && is_contiguous()`) with zero `present_flags` collective!

### 3. Unified `train_step_active_accum_with_mtp` + Stage Timings
- **Decision:** Add a `StepTiming` struct (`fwd_bwd_ms`, `pack_ms`, `comm_ms`, `unpack_ms`, `opt_ms`) returned optionally (only populated with `B::sync(device)` when `sync_stages: bool` is true in `bench`, never in `train`). Keep existing `train_step_active_accum` and `ddp_train_step` public wrappers forwarding to the unified implementation so zero existing callers break.

### 4. `gorgon-train bench` Multi-GPU & Parity Harness (`bench.rs`, `main.rs`)
- **Decision:** Add `CommBackendChoice { Auto, Nccl, Host }` CLI enum and `DdpBenchConfig` / `DdpBenchReport` (`Serialize`, `Deserialize`).
  - When `world_size == 1`: runs single-rank with `BucketPlan` disabled (`comm_ms = 0.0`, `algbw_gbps = 0.0`, `busbw_gbps = 0.0`), still emitting full `DdpBenchReport` and optional `--json-out`.
  - When `world_size > 1`: spawns `world_size` worker threads (`CudaDevice::new(cuda_device + r)` on CUDA, default device on CPU/Metal), uses `PackedLoader::open_dp(..., rank, world_size)` so each rank processes its shard slice, runs `warmup_steps` + `bench_steps` bracketed by `comm.barrier()`, computes `p50_step_ms`, `p95_step_ms`, `mean_step_ms`, stage breakdown, `global_tokens_per_sec`, `per_gpu_tokens_per_sec`, `algbw_gbps`, and `busbw_gbps`.
  - When `--verify-parity` is set: runs a 1-rank reference with `grad_accum = grad_accum * world_size` over the exact same ordered microbatches and verifies `max |loss_ddp - loss_ref| < 1e-3` (fp32) or `< 5e-2` (bf16).

## Risks / Trade-offs

- **[Risk] `burn/distributed` feature interaction with `cpu`/`metal` builds on macOS** → Mitigation: Gate `burn/distributed` and `dep:burn-backend` strictly under `cuda` feature in `Cargo.toml`, keeping `cpu` and `metal` builds completely untouched and verified on macOS.
- **[Risk] `DdpBenchReport` `algbw_gbps` / `busbw_gbps` division by zero when `comm_ms == 0`** → Mitigation: Return `0.0` when `world_size <= 1 || comm_ms <= 0.0 || grad_bytes == 0`.

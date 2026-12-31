# Proposal

## Why

`gorgon-train`'s current multi-rank DDP path (`dist.rs::ddp_train_step`) duplicates `optim.rs`'s training step, copies every gradient tensor D2H to host `Vec<f32>` for CPU-side averaging (with an extra `present_flags` collective and per-layer host barriers), and has no multi-GPU benchmark harness (`gorgon-train bench` only runs single-device). Wrapping Burn 0.21 / CubeCL 0.10's built-in `cudarc::nccl` `DistributedBackend` behind a zero-`unsafe` `CollectiveBackend` trait with static bucketed gradient packing eliminates host-roundtrip bottlenecks on multi-GPU CUDA while preserving `#![forbid(unsafe_code)]` and full CPU/Metal portability.

## What Changes

- Introduce the `CollectiveBackend<B>` trait and `CommReduceOp` (`Sum`, `Mean`) in `harness/crates/gorgon-train/src/dist.rs`, with:
  - `LocalHostBackend` (CPU / Metal / fallback host-memory implementation backed by `LocalProcessGroup` / `RankHandle`), and
  - `CubeNcclBackend` (`#[cfg(feature = "cuda")]`, backed by `burn/distributed` `DistributedBackend::all_reduce` + `sync_collective` on `comm_stream`, zero `unsafe` code).
- Add static `BucketPlan::from_model` (grouping parameters by `DType` into contiguous `--bucket-mb` slabs, default `64` MB) and stream-pipelined `all_reduce_grads_bucketed` (substituting zeros for unrouted MoE expert gradients on-device, eliminating `present_flags` and per-step `ParamShapeCollector`).
- Unify single-device and multi-rank training into `optim.rs::train_step_active_accum_with_mtp` (accepting `comm: Option<&dyn CollectiveBackend<B::InnerBackend>>` and `bucket_plan: Option<&BucketPlan>`), packing `[loss_sum, layer_0..L-1 loads]` into one deferred host scalar sync after optimizer enqueue, and routing `dist.rs::ddp_train_step` through the unified path.
- Extend `gorgon-train bench` (`bench.rs` & `main.rs`) with `--world-size`, `--grad-accum`, `--comm-backend <auto|nccl|host>`, `--bucket-mb`, `--verify-parity`, and `--json-out <path>`, emitting synchronized per-stage timings (`fwd_bwd_ms`, `pack_ms`, `comm_ms`, `unpack_ms`, `opt_ms`, `comm_overhead_pct`), `algbw_gbps`, `busbw_gbps`, and `DdpBenchReport` JSON.

### Explicit Scope & Non-Goals

- **In scope:** `harness/crates/gorgon-train/Cargo.toml`, `src/dist.rs`, `src/optim.rs`, `src/bench.rs`, `src/main.rs`, unit/parity tests (CPU, Metal, CUDA), and operator workflow docs (`docs/usage.md`).
- **Non-goals:** ZeRO-1/2 optimizer sharding (Stage B), MoE Expert Parallelism `EP` (Stage C), Context Parallelism / multi-node IB NCCL (Stage D), and Python `src/train/`.
- **Tracking:** Implements Parts A & B (Phase 2) of `multi-gpu-and-fused-moe-design.md` on `feat/rust-training-harness`.

## Capabilities

### New Capabilities

- `training/rust-safe-nccl-ddp-and-bench`: Zero-`unsafe` `CollectiveBackend` abstraction (`CubeNcclBackend` on CUDA + `LocalHostBackend` on CPU/Metal), static `BucketPlan` gradient all-reduce in the unified `optim.rs` training step, and `gorgon-train bench` multi-GPU DDP benchmarking with `DdpBenchReport` JSON and `--verify-parity`.

### Modified Capabilities

<!-- None -->

## Impact

- Affected crate: `harness/crates/gorgon-train` (`Cargo.toml`, `src/dist.rs`, `src/optim.rs`, `src/bench.rs`, `src/main.rs`).
- Strict `#![forbid(unsafe_code)]` preserved workspace-wide across `cpu`, `metal`, and `cuda` features.
- Cross-platform: builds and passes tests on macOS (CPU + Metal), Linux (CPU + CUDA), and Windows (CPU + CUDA).

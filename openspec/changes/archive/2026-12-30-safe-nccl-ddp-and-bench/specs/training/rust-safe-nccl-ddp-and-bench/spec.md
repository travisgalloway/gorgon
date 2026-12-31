# rust-safe-nccl-ddp-and-bench Specification

## Purpose

Define the observable behavioral contracts for zero-`unsafe` multi-GPU collective transport (`CollectiveBackend`), static bucketed gradient synchronization (`BucketPlan`), unified DDP training steps, and the `gorgon-train bench` multi-GPU benchmark harness.

## ADDED Requirements

### Requirement: Zero-Unsafe Collective Transport Abstraction
`gorgon-train` SHALL provide a `CollectiveBackend<B>` trait with `LocalHostBackend` (CPU/Metal/fallback) and `CubeNcclBackend` (CUDA via Burn `DistributedBackend`) under workspace `#![forbid(unsafe_code)]`.

#### Scenario: Bucketed gradient all-reduce matches single-rank gradient accumulation
- **WHEN** 2 ranks execute 10 DDP steps using `BucketPlan` + `LocalHostBackend` (on CPU/Metal) or `CubeNcclBackend` (on 2+ CUDA GPUs) with microbatch size `B`
- **THEN** per-step loss and final model weights match 1-rank `grad_accum = 2` within fp32 tolerance (`1e-4`) and remain finite in CUDA `bf16`

#### Scenario: Unrouted MoE expert gradients synchronize without present-flag collectives
- **WHEN** a parameter has `None` gradient on one rank and a non-zero gradient on another rank
- **THEN** `all_reduce_grads_bucketed` packs zeros for the missing slice on-device and produces the exact averaged gradient across all ranks

#### Scenario: Abortable barrier prevents deadlock on rank failure
- **WHEN** one rank aborts or panics during a collective operation
- **THEN** peer ranks waiting in `LocalHostBackend` wake with an error instead of deadlocking

### Requirement: Unified Single-Device and Multi-Rank Training Step
`optim.rs::train_step_active_accum_with_mtp` SHALL serve both single-device (`comm = None`) and multi-rank DDP (`comm = Some(...)`) training with a single deferred host control-plane scalar reduction (`[loss_sum, layer_loads...]`) after optimizer updates are enqueued.

#### Scenario: Single-device training step preserves behavior when comm is None
- **WHEN** `train_step_active_accum_with_mtp` is called with `comm = None`
- **THEN** it executes with zero collective overhead and produces identical results to prior single-device training

#### Scenario: Multi-rank DDP step averages loss and sums MoE loads in one host reduction
- **WHEN** `train_step_active_accum_with_mtp` runs with `world_size > 1` and MoE balancers active
- **THEN** all ranks observe identical mean loss and identical summed per-layer expert loads via a single `all_reduce_host_f32` call

### Requirement: Multi-GPU DDP Benchmark CLI and Report Schema
`gorgon-train bench` SHALL support `--world-size`, `--grad-accum`, `--comm-backend <auto|nccl|host>`, `--bucket-mb`, `--verify-parity`, and `--json-out <path>`, emitting a synchronized `DdpBenchReport` JSON.

#### Scenario: Benchmark emits DdpBenchReport JSON with stage breakdown and bandwidth metrics
- **WHEN** `gorgon-train bench --world-size 2 --grad-accum 1 --comm-backend host --bucket-mb 64 --json-out <path>` runs on CPU
- **THEN** it writes valid JSON matching `DdpBenchReport` with positive `mean_step_ms`, `global_tokens_per_sec`, `grad_bytes`, and per-stage breakdown timings (`fwd_bwd_ms`, `pack_ms`, `comm_ms`, `unpack_ms`, `opt_ms`)

#### Scenario: Benchmark parity verification passes against 1-rank accumulated reference
- **WHEN** `gorgon-train bench --world-size 2 --grad-accum 1 --verify-parity` runs
- **THEN** it executes a 1-rank `grad_accum = 2` reference over the same batches and reports `parity_passed == Some(true)` with `parity_max_loss_diff < 1e-3`

#### Scenario: Invalid comm-backend selection on non-CUDA fails clearly
- **WHEN** `--comm-backend nccl` is requested on `--backend cpu` or `--backend metal`
- **THEN** `gorgon-train bench` returns a descriptive `TrainError::Invalid` error before starting training

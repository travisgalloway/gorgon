# Proposal

## Why

`gorgon-train`'s `MoEBlock::forward_delta_device` currently stores experts as `Vec<SwiGluExpert<B>>`, performs a D2H copy of `topk_idx` every layer to bucket tokens on the CPU, and dispatches per-expert 2D matmuls in a loop (`2,688` small GEMMs per microbatch on `gorgon-0.1.0`). Migrating to 3D-packed expert weights (`w_gate_up`, `w_down`) with deterministic, atomic-free CubeCL 0.10 GPU index building and fused permute/unpermute kernels collapses those into `56` batched 3D GEMMs with zero D2H syncs and zero retraining.

## What Changes

- Replace `MoEBlock::experts: Vec<SwiGluExpert<B>>` with 3D-packed `w_gate_up: Param<Tensor<B, 3>>` (`[E, D, 2 * d_ff]`) and `w_down: Param<Tensor<B, 3>>` (`[E, d_ff, D]`), preserving Muon 3D parameter routing in `muon.rs`.
- Maintain lossless backward-compatible safetensors I/O: `load_safetensors` accepts both packed 3D keys (`{prefix}.experts.w_gate_up`, `{prefix}.experts.w_down`) and legacy per-expert keys (`{prefix}.experts.{e}.{gate,up,down}.weight`); `write_safetensors` continues emitting legacy per-expert keys so `gorgon-serve` and existing checkpoints require zero changes.
- Compact router weights to `[N, K]` via `topk_with_indices` + `gather` instead of dense `[B, L, E]` masks.
- Add a 3-pass deterministic, atomic-free GPU index builder (`moe_tile_hist`, `moe_tile_scan`, `moe_build_maps`) producing `gather_idx`, `gather_k`, `scatter_idx`, and `loads` on-device without host synchronization.
- Add 5 single-output CubeCL 0.10 permute/unpermute kernels (`moe_permute_fwd`, `moe_permute_bwd_dx`, `moe_unpermute_combine_fwd`, `moe_unpermute_combine_bwd_dy`, `moe_unpermute_combine_bwd_dw`) registered across `CubeBackend` (CUDA + Metal), `Fusion<B>`, `Autodiff<B, C>`, and `NdArray<f32>` CPU fallback.

### Explicit Scope & Non-Goals

- **In scope:** `harness/crates/gorgon-train/src/kernels.rs`, `harness/crates/gorgon-train/src/hybrid.rs`, and their unit/parity/determinism/safetensors tests on CPU, Metal, and CUDA.
- **Non-goals:** Multi-GPU collective transport (`dist.rs`), 2×GPU DDP benchmark (`bench.rs`), ZeRO-1/2 sharding, MoE Expert Parallelism (`EP`), and changes to `gorgon-serve` inference weights or Python `src/model/`.
- **Tracking:** Implements Part C (Phase 1) of `multi-gpu-and-fused-moe-design.md` on `feat/rust-training-harness`.

## Capabilities

### New Capabilities

- `training/rust-fused-moe-kernels`: 3D-packed `MoEBlock` expert weights with lossless legacy safetensors compatibility, deterministic atomic-free GPU token routing index construction, and fused single-output CubeCL permute/unpermute forward and backward kernels across CPU, Metal, and CUDA.

### Modified Capabilities

<!-- None -->

## Impact

- Affected crate: `harness/crates/gorgon-train` (`src/kernels.rs`, `src/hybrid.rs`; no `unsafe` code, workspace `#![forbid(unsafe_code)]` preserved).
- Cross-platform: Builds and passes tests on Linux, macOS (CPU + Metal), and Windows (CPU/CUDA).
- Compatibility: Checkpoint format remains backward-compatible with `gorgon-serve` (`experts.{e}.{gate,up,down}.weight`) and existing `gorgon-train` checkpoints.

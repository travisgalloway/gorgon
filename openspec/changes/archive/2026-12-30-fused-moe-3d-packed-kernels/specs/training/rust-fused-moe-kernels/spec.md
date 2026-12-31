# rust-fused-moe-kernels Specification

## Purpose

Define the observable numerical, determinism, safety, and checkpoint compatibility contracts for 3D-packed `MoEBlock` weights and fused GPU/CPU permute/unpermute kernels in `gorgon-train`.

## ADDED Requirements

### Requirement: 3D-Packed MoE Weights with Backward-Compatible Safetensors I/O
`MoEBlock` SHALL store routed expert weights in 3D-packed form (`[E, D, 2 * d_ff]` gate+up and `[E, d_ff, D]` down) while remaining lossless and checkpoint-compatible with legacy per-expert safetensors layouts.

#### Scenario: Load legacy per-expert safetensors into 3D-packed MoEBlock
- **WHEN** `load_safetensors` reads a checkpoint containing `{prefix}.experts.{e}.{gate,up,down}.weight` for `e in 0..E` without packed 3D keys
- **THEN** `MoEBlock` packs those tensors losslessly into `w_gate_up` and `w_down` with identical numerical output to dense reference execution

#### Scenario: Load packed 3D safetensors directly
- **WHEN** `load_safetensors` reads a checkpoint containing `{prefix}.experts.w_gate_up` and `{prefix}.experts.w_down`
- **THEN** `MoEBlock` loads them directly without per-expert repack

#### Scenario: Export legacy per-expert safetensors for inference compatibility
- **WHEN** `write_safetensors` exports a `MoEBlock` checkpoint
- **THEN** it writes `{prefix}.experts.{e}.{gate,up,down}.weight` for every expert `e in 0..E` so `gorgon-serve` can load the checkpoint unchanged

#### Scenario: Muon optimizer routes 3D packed expert weights
- **WHEN** `MoEBlock` reports parameter specs for optimizer partitioning
- **THEN** `w_gate_up` and `w_down` are reported with `ndim = 3` and names ending in `.experts.w_gate_up` and `.experts.w_down` so `is_muon_param` routes them to Muon

### Requirement: Numerical Parity for Fused Permute, Batched 3D GEMM, and Unpermute Combine
The fused 3D MoE forward and backward path SHALL match the dense all-expert reference (`forward_delta_dense`) in fp32 within `rtol = 1e-4, atol = 1e-4` for outputs, expert loads, and gradients (`dx`, `d_router`, `d_experts`), and SHALL remain finite in CUDA `bf16` via `f32` accumulation.

#### Scenario: Forward and backward parity on CPU and Metal
- **WHEN** `MoEBlock::forward_delta_device` and `backward()` execute on CPU (`NdArray<f32>`) and Metal (`Wgpu<f32, i32>`) for identical inputs and weights
- **THEN** routed output, expert load counts, and gradients for input, router, and expert weights match `forward_delta_dense` within `1e-4` relative and absolute tolerance

#### Scenario: CUDA bf16 finiteness and gradient flow
- **WHEN** `MoEBlock::forward_delta_device` and `backward()` execute on CUDA in `bf16`
- **THEN** all outputs and gradients are finite (no NaN or Inf) and non-zero for active experts

### Requirement: Deterministic Atomic-Free Index Construction and Execution
Token-to-expert routing index construction and permute/unpermute kernels MUST be atomic-free and bit-exact deterministic across repeated runs on the same device without host D2H synchronization during index construction.

#### Scenario: Bit-exact reproducibility across identical runs
- **WHEN** two identical `MoEBlock::forward_delta_device` + backward runs execute with the same weights, inputs, and router bias
- **THEN** outputs and gradients have `0.0` maximum absolute difference

#### Scenario: Zero unsafe code across workspace
- **WHEN** `gorgon-train` is compiled with `#![forbid(unsafe_code)]` across `cpu`, `metal`, and `cuda` features
- **THEN** compilation and `cargo clippy --workspace --all-targets -- -D warnings` succeed with zero `unsafe` blocks

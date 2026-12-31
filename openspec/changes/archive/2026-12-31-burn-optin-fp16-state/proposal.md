# Proposal: Opt-In FP16 `ssm_state` and KV Cache for `BurnGorgonEngine` (`burn-optin-fp16-state`)

## Why

On Apple M1 Pro Metal (`200 GB/s`), Mamba-2 `ssm_state` read+write traffic consumes `75.5 MB/tok` in `f32` across 24 recurrent layers, and long-context GQA KV caches scale linearly in `f32`. Storing GPU-resident `ssm_state` and GQA KV caches in `half::f16` when `--dtype f16` is selected halves recurrent and KV DRAM bandwidth (`75.5 -> 37.75 MB/tok`, ~`+2–3 tok/s` `M=1`) while keeping all recurrence math, softmax, and `--dtype f32` parity mode in `f32` (`<= 1e-4` rel fp32).

## What Changes

- **`f16` CubeTensor helpers (`gorgon-serve`, `gorgon-kernels`)**:
  - Add `zeros_f16`, `upload_f32_as_f16`, and `read_f16_as_f32` via `CubeBackend<R, half::f16, i32, u32>` in `burn_engine/quant.rs`, plus `launch_vec_slice_copy_f16` / `launch_vec_copy_to_offset_f16` / `launch_zero_f16` in `gorgon-kernels/src/common.rs`.
- **`f16`-state Mamba-2 and GQA kernels (`gorgon-kernels`)**:
  - Add `mamba2_dt_ssm_step_gated_f16_vec4_kernel` (`Vector<half::f16, Const<4>>` state load/store with `f32` recurrence math) and `mamba2_ssm_step_gated_f16_kernel` in `mamba2_step.rs`.
  - Add `gqa_qk_norm_rope_cache_f16_kernel` and `gqa_decode_attn_gated_f16_kernel` (`half::f16` KV cache load/store with `f32` QK-norm/RoPE/online-softmax math) in `attention_step.rs`.
- **Precision plumbing (`gorgon-serve`)**:
  - Add `f16_state: bool` to `GpuMambaState<R>`, `GpuMambaReplay<R>`, `GpuAttentionState<R>`, and `GpuGorgonModel<R>` (`mamba2.rs`, `attention.rs`, `model.rs`).
  - Add `BurnGorgonEngine::load_from_files_with_precision` / `load_from_store_with_precision` accepting `WeightPrecision` (`--dtype`), keeping `load_from_files` / `load_from_store` defaulting to `F32` for parity tests while `main.rs` defaults Metal/CUDA serving to `F16` (overrideable via `--dtype f32`) and `--parity-fixture` to `F32`.
- **Verification**:
  - Add Metal kernel unit tests for `f16`-state Mamba-2 and GQA kernels in `gorgon-kernels`.
  - Add a Metal `f16`-state parity & greedy token-equivalence test in `burn_engine/mod.rs` (including `snapshot`/`restore` and `verify_block` ReplaySSM rollback).
  - Verify `tests/test_gorgon_serve_parity.py` passes (`4/4` at `<= 1e-4` rel fp32).

### Scope & Non-Goals

- **Affected GitHub issue**: Post-`d9d3532` `BurnGorgonEngine` Track 3 (no separate issue number).
- **In scope**: `f16` GPU `ssm_state` and KV cache storage + kernels, `--dtype` precision plumbing in `BurnGorgonEngine` and `main.rs`, unit/parity tests.
- **Non-goals**: `f16` conv1d state (only 36 KB/layer, stays `f32`), `bf16` GPU state kernels, CUDA cloud benchmarking (Track 4), or H100 distillation (Track 5).

## Capabilities

### New Capabilities
<!-- None -->

### Modified Capabilities
- `serving/burn-cubecl-engine`: Support opt-in `f16` GPU `ssm_state` and GQA KV cache storage controlled by `--dtype f16|f32` while preserving strict `f32` recurrence/attention math and `<= 1e-4` rel `fp32` parity under `--dtype f32`.

## Impact

- `harness/crates/gorgon-kernels/src/common.rs`
- `harness/crates/gorgon-kernels/src/mamba2_step.rs`
- `harness/crates/gorgon-kernels/src/attention_step.rs`
- `harness/crates/gorgon-serve/src/engine/burn_engine/quant.rs`
- `harness/crates/gorgon-serve/src/engine/burn_engine/mamba2.rs`
- `harness/crates/gorgon-serve/src/engine/burn_engine/attention.rs`
- `harness/crates/gorgon-serve/src/engine/burn_engine/model.rs`
- `harness/crates/gorgon-serve/src/engine/burn_engine/mod.rs`
- `harness/crates/gorgon-serve/src/main.rs`
- Cross-platform: 100% safe Rust (`unsafe_code = "forbid"`), compiling cleanly on macOS, Linux, and Windows.

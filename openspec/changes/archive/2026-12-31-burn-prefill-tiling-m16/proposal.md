# Proposal: Wider `M <= 16` Prefill Tiling for `BurnGorgonEngine` (`burn-prefill-tiling-m16`)

## Why

`BurnGorgonEngine` currently caps batched GPU prefill chunks at `MAX_BATCH_M = 4`, requiring 9 full weight-matrix passes over a 36-token prompt (`TTFT = 455–465 ms` on Apple M1 Pro Metal, pulling end-to-end Turn 1 / Turn 2 throughput down to `60.6 / 69.6 tok/s`). Widening non-replay prefill chunks to `M <= 16` (`MAX_PREFILL_M = 16`) reads quantized W4/W8/dense and deduplicated MoE weights once per 16 tokens — cutting prefill weight DRAM traffic by up to 4× while preserving `M <= 4` for `verify_block` / `ReplaySSM` and strict `<= 1e-4` rel fp32 parity.

## What Changes

- **Tiled `M <= 16` W4/W8/Dense GEMM kernels (`gorgon-kernels`)**:
  - Add `w4_affine_g64_gemm_tile16_kernel`, `w8_affine_g64_gemm_tile16_kernel`, and `dense_f32_gemm_tile16_kernel` (and launchers `launch_*_tile16`, dispatched automatically by `launch_*_gemm_m` for `batch_m in 5..=16`, keeping `2..=4` on the existing unrolled kernels with zero decode/verify regression).
- **Tiled `M <= 16` deduplicated MoE kernels (`gorgon-kernels`)**:
  - Add `moe_router_unique_tile16_kernel`, `indexed_w4_moe_gate_up_silu_tile16_kernel`, and `indexed_w4_moe_down_combine_tile16_kernel` (dispatched by `launch_indexed_w4_moe_batch_m` for `batch_m in 5..=16`), deduplicating active experts across all `M <= 16` tokens and skipping inactive tokens per expert.
- **`MAX_PREFILL_M = 16` scratch & prefill loop (`gorgon-serve`)**:
  - Add `MAX_PREFILL_M: usize = 16` in `burn_engine/model.rs`, size `GpuScratch<R>` buffers to `MAX_PREFILL_M` (keeping `MAX_BATCH_M = 4` for `verify_block` / `ReplaySSM` rollback), and run `run_sequence` prefill (`!capture_replay && !capture_routing && can_batch_m()`) in `M <= 16` chunks across `in_proj`, `x_proj`, `out_proj`, `qkv/g/o_proj`, deduplicated MoE, and `lm_head`, keeping sequential per-token recurrence for `conv1d` + `ssm_step` + `gqa_decode`.
- **Verification**: Add Metal kernel parity tests for `M=16` W4/W8/Dense GEMM and MoE in `gorgon-kernels`, and extend `metal_burn_vs_candle_parity_dense_and_w4_and_attn_res` in `burn_engine/mod.rs` with a 20-token prefill (`M=16 + M=4`) parity check (`<= 1e-4` rel fp32).

### Scope & Non-Goals

- **Affected GitHub issue**: Post-`d9d3532` `BurnGorgonEngine` Track 2 (no separate issue number; supports `0.1.0` Metal/CUDA serving throughput).
- **In scope**: `gorgon-kernels` `M <= 16` GEMM and MoE kernels, `gorgon-serve` `MAX_PREFILL_M = 16` scratch & prefill chunking, unit/parity tests on CPU + Metal.
- **Non-goals**: Opt-in FP16 SSM/KV state (separate change `burn-optin-fp16-state`), parallel chunk-scan SSM prefill, or changing `verify_block` `MAX_BATCH_M = 4`.

## Capabilities

### New Capabilities
<!-- None -->

### Modified Capabilities
- `serving/burn-cubecl-engine`: Support `M <= 16` tiled GPU prefill chunking across W4/W8/Dense projections and deduplicated MoE experts matching `fp32` Candle/CPU reference within `1e-4` relative tolerance.

## Impact

- `harness/crates/gorgon-kernels/src/w4_gemv.rs`
- `harness/crates/gorgon-kernels/src/moe_gemv.rs`
- `harness/crates/gorgon-serve/src/engine/burn_engine/model.rs`
- `harness/crates/gorgon-serve/src/engine/burn_engine/mod.rs`
- Cross-platform: 100% safe Rust (`unsafe_code = "forbid"`), compiling cleanly on macOS, Linux, and Windows.

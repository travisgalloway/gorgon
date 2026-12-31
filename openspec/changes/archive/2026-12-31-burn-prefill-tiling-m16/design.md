# Design: Wider `M <= 16` Prefill Tiling (`burn-prefill-tiling-m16`)

## Context

See `proposal.md` for motivation and scope.
`BurnGorgonEngine` already routes `run_sequence` through `step_batch_m` when `!capture_routing && tokens.len() >= 2 && self.can_batch_m()`, and all per-layer GPU helpers (`GpuMambaBlock::step_batch_m_gpu`, `GpuAttentionBlock::step_batch_m_gpu`, `GpuMoEBlock::step_batch_m_gpu`, `GpuLinear::gemm_m_epilogue`, `launch_block_attn_res_read_batch`, `launch_rms_norm`) already accept `batch_m` dynamically. Only the `gorgon-kernels` launchers (`assert!((2..=4).contains(&batch_m))`) and `GpuScratch<R>` sizing (`MAX_BATCH_M = 4`) cap `batch_m` at 4.

## Goals / Non-Goals

**Goals:**
- Widen non-replay GPU prefill chunks from `M <= 4` to `M <= 16` (`MAX_PREFILL_M = 16`) with 1× DRAM weight read per 16 tokens across W4, W8, Dense, and deduplicated MoE projections.
- Preserve existing unrolled `batch_m in 2..=4` kernels untouched so `verify_block` latency has zero regression.
- Keep `verify_block` / `ReplaySSM` at `MAX_BATCH_M = 4` so replay buffers stay compact.

**Non-Goals:**
- Changing `M = 1` decode kernels or `verify_block` `MAX_BATCH_M = 4`.
- Changing CPU or Candle paths.

## Architecture & Data Flow

```mermaid
flowchart LR
    Prefill["run_sequence (capture_replay=false)"] -->|"chunks of M <= 16"| BatchM["step_batch_m_impl"]
    Verify["verify_block / verify_block_greedy"] -->|"chunks of M <= 4"| BatchM
    BatchM -->|"M in 2..=4"| K4["Existing unrolled gemm_m / moe_batch_m"]
    BatchM -->|"M in 5..=16"| K16["New tile16 gemm / moe_tile16\n(1x weight read, Array<f32>[16] acc)"]
    BatchM -->|"sequential per token"| Rec["conv1d + ssm_step + gqa_decode"]
```

## Decisions

### 1. Weight-Once Register-Accumulated `tile16` GEMM Kernels (`harness/crates/gorgon-kernels/src/w4_gemv.rs`)
- **Decision:** Add `w4_affine_g64_gemm_tile16_kernel`, `w8_affine_g64_gemm_tile16_kernel`, and `dense_f32_gemm_tile16_kernel` using `CubeDim::new_2d(32, 4)` (4 rows/workgroup) and a thread-private `Array::<f32>::new(16usize)` accumulator array.
  - Each `u32` weight word (`q0..q7` for W4, `q0..q3` for W8, or `f32` for Dense) and `(s, b)` pair is loaded and unpacked **once**, then multiplied across `t in 0..batch_m` into `acc[t]`.
  - After the K-loop, `t in 0..batch_m` reduces each `acc[t]` via `plane_sum(acc[t])` and applies `epilogue_mode` (`0..=4`) identically to `gemm_m_kernel`.
  - Dispatch `batch_m in 5..=16` to `tile16` inside `launch_w4_affine_g64_gemm_m`, `launch_w8_affine_g64_gemm_m`, and `launch_dense_f32_gemm_m` (updating their assert to `(2..=16).contains(&batch_m)`).
- **Rationale:** 16 `f32` accumulators per thread fits comfortably within M1 Pro Metal (128 regs/thread) and CUDA (255 regs/thread) occupancy budgets while achieving a true 1× weight read per 16 tokens (unlike `CUBE_POS_Y` splitting, which would re-read weights 4×).
- **Alternative considered:** `CUBE_POS_Y` 4-token sub-tiling. Rejected because it reads weight words 4× from DRAM/L2 instead of 1×.

### 2. Sparse Active-Token Deduplicated `tile16` MoE Kernels (`harness/crates/gorgon-kernels/src/moe_gemv.rs`)
- **Decision:** Add `moe_router_unique_tile16_kernel` (`SharedMemory::<f32>::new(512usize)` for `[16, 32]`, writing `unique_weights_out[u * 16 + t]`), `indexed_w4_moe_gate_up_silu_tile16_kernel`, and `indexed_w4_moe_down_combine_tile16_kernel` dispatched by `launch_indexed_w4_moe_batch_m` when `batch_m in 5..=16`.
  - In `gate_up_silu_tile16` and `down_combine_tile16`, pre-scan `unique_weights[u * 16 + t] != 0.0` into a compact `Array<u32>` of active token indices `act_t[0..n_act]` (and `act_rw[0..n_act]` for `down_combine`), then iterate only `k in 0..n_act` inside the weight loop.
  - Accumulate `down_combine_tile16` directly into `tot[t]` (`Array::<f32>::new(16usize)`) with `plane_sum(tot[t])` at the end — only 16 accumulators per thread and exact linear equivalence to per-expert `plane_sum`!
- **Rationale:** For 32-expert MoE with `top_k = 4`, each active routed expert serves only ~2 tokens on average out of 16; compacting active tokens skips ~87% of inner-loop work while reading each expert's W4 weights strictly once.

### 3. `MAX_PREFILL_M = 16` Scratch Sizing (`harness/crates/gorgon-serve/src/engine/burn_engine/model.rs`)
- **Decision:** Keep `MAX_BATCH_M: usize = 4` for `verify_block` / `verify_block_greedy` (`argmax_buf` stays size 4) and add `MAX_PREFILL_M: usize = 16`.
  - Size `GpuScratch<R>` activation/intermediate buffers to `MAX_PREFILL_M` (~7 MB total extra GPU scratch on Gorgon `0.1.0`).
  - In `run_sequence`: `let max_m = if capture_replay { MAX_BATCH_M } else { MAX_PREFILL_M };`.
  - Update `step_batch_m_impl` `debug_assert!((2..=MAX_PREFILL_M).contains(&batch_m))` and warmup if needed.

## Risks / Trade-offs

- **[Risk] CubeCL `Array<f32>` indexing in Metal/CUDA codegen**: Dynamic indexing into thread-local `Array<f32>` can spill to thread-local memory on some compilers if not unrolled, though 16 floats is tiny. → **Mitigation:** Verify parity and throughput directly on Metal in Task 1.1 / 2.1 and keep `batch_m in 2..=4` on the explicit-register unrolled kernels.
- **[Risk] Extra `GpuScratch` VRAM (~7 MB)**: Sizing `logits_buf` (`16 * 49152 * 4 = 3.14 MB`) and `moe_hidden_buf` (`33 * 16 * 1024 * 4 = 2.16 MB`) to `MAX_PREFILL_M = 16`. → **Mitigation:** ~7 MB is <0.25% of the 3.2 GiB model footprint; negligible on 16+ GB M1 Pro / CUDA GPUs.

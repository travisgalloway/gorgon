# Tasks: Wider `M <= 16` Prefill Tiling (`burn-prefill-tiling-m16`)

## 1. Tiled `M <= 16` GEMM & MoE Kernels (`gorgon-kernels`)

- [x] 1.1 Add `w4_affine_g64_gemm_tile16_kernel`, `w8_affine_g64_gemm_tile16_kernel`, and `dense_f32_gemm_tile16_kernel` in `harness/crates/gorgon-kernels/src/w4_gemv.rs`, dispatch `batch_m in 5..=16` from `launch_*_gemm_m` (preserving `2..=4` unrolled kernels), and add Metal `M=16` parity tests (epilogue modes 0..=4); verify via `(cd harness && cargo test -p gorgon-kernels --features metal tile16)`.
- [x] 1.2 Add `moe_router_unique_tile16_kernel`, `indexed_w4_moe_gate_up_silu_tile16_kernel`, and `indexed_w4_moe_down_combine_tile16_kernel` in `harness/crates/gorgon-kernels/src/moe_gemv.rs`, dispatch `batch_m in 5..=16` from `launch_indexed_w4_moe_batch_m`, and add a Metal `M=16` MoE parity test (with shared experts + route bias + epilogue); verify via `(cd harness && cargo test -p gorgon-kernels --features metal moe_tile16)`.

## 2. `MAX_PREFILL_M = 16` Scratch & Prefill Loop (`gorgon-serve`)

- [x] 2.1 Add `MAX_PREFILL_M = 16` in `harness/crates/gorgon-serve/src/engine/burn_engine/model.rs`, size `GpuScratch<R>` buffers to `MAX_PREFILL_M` (keeping `MAX_BATCH_M = 4` for `verify_block` / `ReplaySSM`), and chunk non-replay `run_sequence` prefill by `MAX_PREFILL_M`. Extend `metal_burn_vs_candle_parity_dense_and_w4_and_attn_res` in `harness/crates/gorgon-serve/src/engine/burn_engine/mod.rs` with a 20-token prefill parity check (`<= 1e-4` rel fp32); verify via `(cd harness && cargo fmt --check && cargo clippy --workspace --all-targets -- -D warnings && cargo clippy -p gorgon-serve --features burn-metal --all-targets -- -D warnings && cargo test -p gorgon-serve --features burn-metal burn_engine)`.

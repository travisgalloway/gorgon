# Proposal

## Why

Live Stage 6 profiling of `gorgon-serve` on `0.1.0` (`5.11B` total / `1.14B` active, `3.137 GiB` W4A16+KV8+INT8 Engram) measured `0.221 tok/s` on Apple M1 Pro Metal and `0.122 tok/s` on NVIDIA H100 NVL CUDA (`#437`, `#578`, `#645`). Profiling identified three concrete bottlenecks in `harness/crates/gorgon-serve/src/engine/`:
1. `MoEBlock::dispatch_on_device` evaluates all 32 routed experts on every decode step even when only `top_k = 4` experts are active (`8×` wasted compute and memory bandwidth).
2. `LinearLayer::AffineQuant::forward` dequantizes packed `u32` weights on a single CPU thread into `Vec<f32>` and copies them to the GPU on every single token.
3. `LinearLayer::Dense::forward` transposes and copies `weight.t().contiguous()` in `f32` on every forward call instead of using pre-transposed `f16`/`bf16` weights on Metal/CUDA.

## What Changes

- **Sparse active-expert MoE dispatch (`harness/crates/gorgon-serve/src/engine/moe.rs`):** Dispatch only unique active expert IDs present in `topk_ids` (`<= top_k` experts for batch-1 decode) instead of looping over all `n_experts`, preserving exact numerical parity (`<= 1e-4` rel in `fp32`) and R3 `top_k` routing capture.
- **Weight precision & quantized linear acceleration (`harness/crates/gorgon-serve/src/engine/quant.rs`, `model.rs`, `main.rs`):**
  - Add `WeightPrecision` (`f32`, `f16`, `bf16`) and CLI `--dtype <f32|f16|bf16>` + `--materialize-quant` / `--no-materialize-quant` flags on `gorgon-serve`.
  - Pre-store contiguous transposed weights (`weight_t`) in `LinearLayer::Dense` to eliminate per-token GPU transpose copies, executing matmuls in `weight_dtype` (`F16` on Metal, `BF16` on CUDA, `F32` on CPU/parity) while keeping SSM state, norms, and softmax in `F32`.
  - Parallelize `dequantize_mlx_affine` across rows with `rayon` for compact low-RAM `AffineQuant` execution and fast on-load materialization.
- **Cross-platform safety & parity:** Preserve `unsafe_code = "forbid"`, default `f32` `--parity-fixture` (`<= 1e-4` rel Python↔Rust parity), and zero-warning builds on Linux, macOS, and Windows.

## Scope & Non-Goals

- **Issues addressed:** `#578` (phase 1 pure-Rust Candle Metal/CUDA decode acceleration), `#645` (items #3 BF16 weights and #5 sparse `top_k=4` MoE dispatch in `gorgon-serve`).
- **Non-goals:** Custom hand-written `.metal`/`.cu` PTX shader kernels requiring `unsafe` FFI (remains tracked in `#578` for the `>= 250 tok/s` `0.4.0` stretch goal); Python RLVR trainer amortization/weight-sync changes (handled in the follow-on change `rlvr-rollout-sync-speedups`).

## Capabilities

### New Capabilities
- None.

### Modified Capabilities
- `serving/candle-v2-engine`: Add sparse active-expert MoE dispatch, configurable `f32`/`f16`/`bf16` weight precision with pre-transposed matmuls, and parallel/materialized W4A16 quantized linear execution.

## Impact

- Affected crates: `harness/crates/gorgon-serve` (`Cargo.toml`, `src/main.rs`, `src/engine/quant.rs`, `src/engine/moe.rs`, `src/engine/model.rs`, `src/http/rlvr.rs`).
- Benchmarks & docs: `docs/benchmarks.md`, `results/candle_throughput.json`.

# Proposal

## Why

Local Apple Silicon Metal serving of Gorgon `0.1.0` (`5.11B` total / `1.14B` active params, `3.137 GiB` `weights.q4.safetensors`) via eager Candle `0.8` is physically capped well below `100+ tok/s`: `F16`-materialized weights hit a hard `87.7 tok/s` memory-bandwidth ceiling on an M1 Pro (`200 GB/s`), and eager per-op dispatch generates ~`3,500–5,000` Metal kernel launches per token (`~3.14 tok/s` measured today). Meanwhile, Gorgon's `.worktrees/rust-training-harness` already ships Burn `0.21` + CubeCL `0.10` with 28+ safe-Rust `#[cube(launch)]` GPU kernels under `unsafe_code = "forbid"`, and a live Apple M1 Pro microbenchmark of a 4-row-reusing `plane_sum` W4A16 `g64` GEMV kernel already reached **`140.4 GB/s` (70.2% of hardware bandwidth)** and **`7.27 ms/tok` (`137.6 tok/s` GEMV-only)** with `max_rel = 1.4e-7` fp32 parity. Building a first-class Burn + CubeCL inference engine (`BurnGorgonEngine`) behind `gorgon-serve`'s existing `Engine` trait unlocks `100+ tok/s` on-device W4A16 serving on both Metal and CUDA from a single zero-`unsafe` Rust kernel codebase, while unifying the training and serving stacks.

## What Changes

- **Extract shared `gorgon-kernels` crate (`harness/crates/gorgon-kernels/`)**: Move portable, zero-`unsafe` CubeCL `0.10` `#[cube(launch)]` kernels (`rms_norm`, `causal_conv1d_silu`, `ssd_*`, 3D-packed MoE helpers) out of `gorgon-train` into a shared crate usable by both `gorgon-serve` and `gorgon-train` across Metal (`wgpu`), CUDA (`cuda`), and CPU (`ndarray`) targets.
- **Add 3 decode-specialized `#[cube(launch)]` GPU kernels in `gorgon-kernels`**:
  1. `w4_affine_g64_gemv_kernel`: 4-row-reusing, `plane_sum`-reduced W4A16 `group_size=64` GEMV reading packed `u32` weights + packed `f16` `(scale, bias)` directly from `weights.q4.safetensors` with zero `f16`/`f32` weight materialization.
  2. `indexed_w4_moe_gemv_kernel`: GPU-indexed batched top-k MoE GEMV (`5` active experts per layer: `4` routed + `1` shared) reading `topk_ids` directly on GPU with **zero host synchronization** and **2 launches per MoE layer** (`gate_up` + `down`) instead of 15+ sequential dispatches.
  3. `mamba2_step_fused_kernel`: single-launch fused Mamba-2 `M=1` recurrent decode step (`conv1d_step + SiLU + softplus(dt) + exp(-exp(A_log)*dt) + SSM state update + output gate`) eliminating ~700+ tiny eager ops per token.
- **Decouple `gorgon-serve`'s `Engine` trait from `candle_core::Tensor`**: Introduce backend-agnostic `EngineState` / `StateSnapshot` / `ReplayBuffer` / `EngineLogits` types in `harness/crates/gorgon-serve/src/engine/mod.rs` so `SchedulerHandle`, `PrefixStateCache`, `SpeculativeDecoder`, `ThinkLoopGuard`, `JsonLogitMask`, and all HTTP/SSE/RLVR adapters work transparently with both `BurnGorgonEngine` and `CandleGorgonEngine`.
- **Implement `BurnGorgonEngine` behind `--engine burn|candle` (`harness/crates/gorgon-serve/src/engine/burn_engine/`)**: Full Gorgon `0.1.0` forward, `prefill`, `prefill_with_state`, `step`, `verify_block` + `commit_verify_block` (`ReplaySSM`), `draft_mtp`, `snapshot`/`restore`, and grouped RLVR `rollout_group` execution on Burn `0.21` + CubeCL `0.10` (`burn/wgpu` Metal, `burn/cuda` CUDA, `burn/ndarray` CPU) with `<= 1e-4` rel `fp32` parity against `CandleGorgonEngine` and Python `src/model/`.
- **Keep `CandleGorgonEngine` intact as `--engine candle` reference/fallback** while making `--engine burn` selectable via CLI (and default once Metal/CUDA parity and `>= 100 tok/s` M1 Pro decode gates pass).

### Explicit Scope & Non-Goals

- **In Scope:**
  - `harness/crates/gorgon-kernels` crate (Metal, CUDA, CPU builds under `unsafe_code = "forbid"`).
  - Backend-agnostic `Engine` seam in `gorgon-serve` + `BurnGorgonEngine` covering Mamba-2, optional GDN-2, Gated GQA (with RoPE + KV cache), SwiGLU/Latent MoE, INT8 SplitMix64 Engram, optional Block AttnRes, tied/untied LM head, and `Soft-MTP` + `SuffixDecoding` + `ReplaySSM`.
  - Direct on-GPU loading of `weights.q4.safetensors` (W4A16 `g64` affine + INT8 Engram) and `fp32`/`bf16`/`fp16` checkpoints.
  - Cross-platform Linux/macOS/Windows CPU CI compliance (`cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`) and live Apple Silicon Metal throughput verification (`>= 100 tok/s` target on Gorgon `0.1.0` `weights.q4.safetensors`).
- **Non-Goals:**
  - Removing `CandleGorgonEngine` or breaking any existing OpenAI/Anthropic/Google/RLVR HTTP/SSE contracts.
  - Merging or modifying `gorgon-train`'s training loop in this change (only sharing/extracting the reusable kernel crate cleanly).
  - Adding `unsafe` FFI bindings, hand-written `.metal`/`.cu` files, or GGUF weight re-packing (native `weights.q4.safetensors` is the sole quantized format).
  - Touching Python training/RLVR code (`src/model/`, `src/train/`, `scripts/`).

### Affected GitHub Issues
- Advances `#578` (High-throughput local serving & quantized MoE decode) and `#437` (Apple Silicon Metal `>= 80–120 tok/s` & Linux CUDA profiling target).

## Capabilities

### New Capabilities
- `serving/burn-cubecl-engine`: Pure-Rust, zero-unsafe Burn `0.21` + CubeCL `0.10` inference engine (`BurnGorgonEngine`) and shared `gorgon-kernels` crate executing Gorgon `0.1.0` with custom fused W4A16 `g64` GEMV, GPU-indexed batched MoE, and fused Mamba-2 decode kernels across Metal (`wgpu`), CUDA (`cuda`), and CPU (`ndarray`), selectable via `--engine burn|candle`.

### Modified Capabilities
<!-- None: existing `serving/candle-v2-engine`, `serving/prefix-cache-and-speculative-decode`, `serving/multi-protocol-http-sse-shim`, and `serving/rlvr-rollout-offload` requirements remain unchanged and continue to pass. -->

## Impact

- **Rust Workspace (`harness/`):**
  - Adds workspace member `harness/crates/gorgon-kernels`.
  - Adds `burn` (`0.21`), `burn-cubecl` (`0.21`), `burn-fusion` (`0.21`), `cubecl` (`0.10`) workspace dependencies (behind feature flags `burn-cpu`, `burn-metal`, `burn-cuda` in `gorgon-serve`, keeping default CPU builds fast and zero-`unsafe`).
  - Refactors `harness/crates/gorgon-serve/src/engine/mod.rs`, `scheduler.rs`, `speculative.rs`, `http/rlvr.rs`, and `main.rs` to route through backend-agnostic `Engine` types and `--engine burn|candle`.
- **Verification & Benchmarks:**
  - Updates `docs/benchmarks.md`, `results/candle_throughput.json` (or `results/burn_throughput.json`), and `docs/feature-matrix.md` with live Apple Silicon Metal `BurnGorgonEngine` measurements and parity evidence.

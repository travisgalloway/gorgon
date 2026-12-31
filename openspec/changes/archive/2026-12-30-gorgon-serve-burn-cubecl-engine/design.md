# Design

## Context

See `proposal.md` for motivation and empirical M1 Pro benchmark evidence (`140.4 GB/s`, `7.27 ms/tok` -> `137.6 tok/s` GEMV-only in safe Rust via CubeCL `0.10` + `burn/wgpu` Metal).

Current state in the repository:
- `harness/crates/gorgon-serve/src/engine/mod.rs` defines the `Engine` trait, but its method signatures currently expose `candle_core::Tensor` directly (`EngineState`, `ReplayBuffer`, `VerifyBlockOutput`, `prefill`/`step` return values). Outside `engine/`, only `scheduler.rs`, `speculative.rs`, `http/rlvr.rs`, and `main.rs` touch `candle_core` (solely to extract `Vec<f32>` logits or construct `CandleGorgonEngine`).
- `.worktrees/rust-training-harness/harness/crates/gorgon-train/src/kernels.rs` already implements 28+ portable, zero-`unsafe` CubeCL `0.10` `#[cube(launch)]` kernels (`rms_norm_fwd_kernel`, `causal_conv1d_silu_fwd_kernel`, `ssd_*`, 3D-packed MoE kernels) targeting Metal (`burn/wgpu`), CUDA (`burn/cuda`), and CPU (`burn/ndarray`).
- Workspace lints enforce `unsafe_code = "forbid"` across every crate in `harness/` and require clean CPU builds on Linux, macOS, and Windows.

## Goals / Non-Goals

**Goals:**
- Decouple `gorgon-serve`'s `Engine` trait from `candle_core::Tensor` so `BurnGorgonEngine` and `CandleGorgonEngine` share 100% of HTTP/SSE adapters, `SchedulerHandle`, `PrefixStateCache`, `SpeculativeDecoder`, `ThinkLoopGuard`, `JsonLogitMask`, and `rlvr.rs`.
- Extract reusable CubeCL kernels into `harness/crates/gorgon-kernels` and add 3 decode-specialized kernels (`w4_affine_g64_gemv`, `indexed_w4_moe_gemv`, `mamba2_step_fused`) under `unsafe_code = "forbid"`.
- Deliver `>= 100 tok/s` `M=1` W4A16 decode on Apple M1 Pro (`200 GB/s`) from `runs/releases/0.1.0/weights.q4.safetensors` while keeping `<= 1e-4` rel `fp32` parity with Python `src/model/` and `CandleGorgonEngine`.

**Non-Goals:**
- Writing raw `.metal`, `.cu`, or `unsafe` FFI bindings.
- Re-packing `weights.q4.safetensors` into GGUF or any second quantized checkpoint format.
- Modifying `gorgon-train`'s training loop or optimizer code beyond consuming `gorgon-kernels` (which can be wired on the `feat/rust-training-harness` branch separately).

## Architecture

```mermaid
flowchart TB
    CLI["gorgon-serve CLI (--engine burn|candle --device cpu|metal|cuda)"]
    HTTP["HTTP/SSE Shims (OpenAI, Anthropic, Google, RLVR)"]
    SCHED["SchedulerHandle + PrefixStateCache + SpeculativeDecoder"]
    TRAIT["Backend-Agnostic Engine Trait (EngineState, EngineLogits, ReplayBuffer)"]

    CANDLE["CandleGorgonEngine (existing reference/fallback)"]
    BURN["BurnGorgonEngine (Burn 0.21 + burn-fusion)"]
    KERNELS["gorgon-kernels (CubeCL 0.10 #[cube(launch)], unsafe_code=forbid)"]

    W4["w4_affine_g64_gemv (4-row reuse, packed f16 s/b, plane_sum)"]
    MOE["indexed_w4_moe_gemv (GPU topk_ids, 2 launches/layer, 0 host sync)"]
    M2["mamba2_step_fused (conv1d + SiLU + dt + SSM + gate in 1 launch)"]
    SHARED["Shared Kernels (rms_norm, causal_conv1d_silu, ssd_*)"]

    METAL["Apple Silicon Metal (burn/wgpu)"]
    CUDA["NVIDIA CUDA (burn/cuda)"]
    CPU["Portable CPU (burn/ndarray)"]

    CLI --> SCHED
    HTTP --> SCHED
    SCHED --> TRAIT
    TRAIT --> CANDLE
    TRAIT --> BURN
    BURN --> KERNELS
    KERNELS --> W4
    KERNELS --> MOE
    KERNELS --> M2
    KERNELS --> SHARED
    KERNELS --> METAL
    KERNELS --> CUDA
    KERNELS --> CPU
```

## Decisions

### Decision 1: Backend-Agnostic `Engine` Trait via `EngineLogits` & Enum-Wrapped State
- **Choice:** Replace `candle_core::Tensor` on the `Engine` trait boundary (`harness/crates/gorgon-serve/src/engine/mod.rs`) with:
  - `EngineLogits`: thin `struct EngineLogits { pub data: Vec<f32>, pub seq_len: usize, pub vocab_size: usize }` with `.last_row() -> &[f32]` and `.row(i) -> &[f32]`.
  - `EngineState`: enum wrapping `Candle(CandleEngineState)` and `Burn(BurnEngineState)` (gated by `#[cfg(feature = "burn")]`), with `StateSnapshot` and `ReplayBuffer` similarly enum-wrapped.
- **Rationale:** `scheduler.rs` and `speculative.rs` already immediately copy output logits to host `Vec<f32>` for greedy/top-p/JSON-mask sampling; returning `EngineLogits` eliminates `candle_core` from `scheduler.rs`, `speculative.rs`, `prefix_cache.rs`, and `http/rlvr.rs` without adding generic type parameters across the HTTP router (`Box<dyn Engine>` stays object-safe).
- **Alternatives Considered:** Making `Engine` generic over a `Tensor` associated type (`Engine<T>`) — rejected because it breaks `Box<dyn Engine>` in `SchedulerHandle` and forces monomorphization through Axum state.

### Decision 2: Packed `f16` `(scale, bias)` in a Single `u32` Buffer for `w4_affine_g64_gemv`
- **Choice:** On load from `weights.q4.safetensors`, pack each group's `(scale_f16, bias_f16)` pair into one `u32` (`lo16 = scale.to_bits()`, `hi16 = bias.to_bits()`) and unpack in registers inside the CubeCL kernel (or via `f16` bit-unpack helper in pure WGSL/CUDA).
- **Rationale:** Empirical M1 Pro benchmarks showed 4-row-reusing `plane_sum` `w4_affine_g64_gemv` hits `140.4 GB/s` (`7.27 ms/tok`) even with `f32` scales/biases (`8 B/group`). Packing `f16` `(scale, bias)` into `4 B/group` matches `weights.q4.safetensors` natively, avoids Burn `TensorData<f16>` backend conversion quirks across `wgpu`/`cuda`, halves scale/bias bandwidth (~11% total traffic reduction → `~6.5 ms/tok` GEMV-only), and guarantees bit-exact unpacking on both Metal and CUDA.
- **Alternatives Considered:** Separate `Tensor<f16>` scale and bias buffers — rejected because `burn-cubecl`'s `CubeBackend<WgpuRuntime, f16, ...>` showed `TensorData` layout mismatch during microbenchmarking, whereas packed `u32` works identically on every CubeCL runtime.

### Decision 3: Raw `CubeBackend` Dispatch for Custom Kernels + `Fusion<CubeBackend>` for Graph Ops
- **Choice:** Execute custom `#[cube(launch)]` decode kernels (`w4_affine_g64_gemv`, `indexed_w4_moe_gemv`, `mamba2_step_fused`) on `CubeTensor<R>` (unwrapped from Burn's `Fusion` client via `burn_fusion` or held directly on `CubeBackend<R, f32, i32, u32>`), while using Burn's `Fusion` backend (or direct `CubeBackend` ops) for GQA attention, RoPE, Soft-MTP, and prefill matmuls.
- **Rationale:** Custom `#[cube(launch)]` kernels eliminate 95%+ of decode launches (`~170` total launches/token vs `~3,500–5,000` in Candle), while `CubeBackend` keeps GPU buffers resident on a single `ComputeClient<R>` with zero copies between custom kernels and Burn tensor ops.
- **Alternatives Considered:** Pure `burn-fusion` without custom kernels — rejected because `burn-fusion` cannot express W4A16 bit-unpacking, GPU-indexed top-k MoE, or fused Mamba-2 state updates.

### Decision 4: Cargo Feature Gating & Cross-Platform CI Hygiene
- **Choice:** Add `harness/crates/gorgon-kernels` with features:
  - `default = ["cpu"]` (`burn/ndarray`)
  - `metal = ["burn/wgpu", "burn/fusion", "dep:burn-cubecl", "dep:cubecl"]`
  - `cuda = ["burn/cuda", "burn/fusion", "dep:burn-cubecl", "dep:cubecl"]`
  In `harness/crates/gorgon-serve/Cargo.toml`:
  - `burn-cpu = ["dep:burn", "dep:gorgon-kernels", "gorgon-kernels/cpu"]`
  - `burn-metal = ["burn-cpu", "burn/wgpu", "gorgon-kernels/metal", "dep:burn-cubecl", "dep:cubecl"]`
  - `burn-cuda = ["burn-cpu", "burn/cuda", "gorgon-kernels/cuda", "dep:burn-cubecl", "dep:cubecl"]`
  Default features include `burn-cpu` (lightweight `ndarray` CPU backend) so `cargo test --workspace` on Linux, macOS, and Windows always exercises `BurnGorgonEngine` parity tests without requiring GPU toolkits.
- **CLI flags (`harness/crates/gorgon-serve/src/main.rs`):**
  - `--engine <candle|burn>` (default: `candle` until parity + throughput gates pass, then flip to `burn` or `auto`).
  - `--device <cpu|metal|cuda>` (routes to `WgpuDevice::DefaultDevice`, `CudaDevice::default()`, or `NdArrayDevice::Cpu` when `--engine burn`).
  - `--parity-fixture <path>` works identically with `--engine burn` and `--engine candle`.

### Decision 5: Exact File Map
- `harness/Cargo.toml` — add `gorgon-kernels` workspace member + Burn `0.21.0` / CubeCL `0.10.0` workspace deps.
- `harness/crates/gorgon-kernels/Cargo.toml`
- `harness/crates/gorgon-kernels/src/lib.rs` — public kernel traits and backend dispatch.
- `harness/crates/gorgon-kernels/src/w4_gemv.rs` — `w4_affine_g64_gemv_kernel` (4-row reuse, packed `f16` s/b, `plane_sum`) + CPU fallback.
- `harness/crates/gorgon-kernels/src/moe_gemv.rs` — `indexed_w4_moe_gemv_kernel` (GPU `topk_ids` batched `gate_up` + `down`, zero host sync) + CPU fallback.
- `harness/crates/gorgon-kernels/src/mamba2_step.rs` — `mamba2_step_fused_kernel` (single-launch Mamba-2 `M=1` step) + CPU fallback.
- `harness/crates/gorgon-kernels/src/common.rs` — `rms_norm_fwd_kernel` and `causal_conv1d_silu_fwd_kernel` extracted from `.worktrees/rust-training-harness/harness/crates/gorgon-train/src/kernels.rs`.
- `harness/crates/gorgon-serve/src/engine/mod.rs` — backend-agnostic `Engine`, `EngineLogits`, `EngineState`, `StateSnapshot`, `ReplayBuffer`, `VerifyBlockOutput`.
- `harness/crates/gorgon-serve/src/engine/burn_engine/` — `mod.rs`, `quant.rs` (packed W4A16 + INT8 Engram loader), `mamba2.rs`, `gdn2.rs`, `attention.rs`, `moe.rs`, `engram.rs`, `model.rs` (`BurnGorgonEngine`).
- `harness/crates/gorgon-serve/src/scheduler.rs`, `speculative.rs`, `http/rlvr.rs`, `main.rs` — wire `EngineLogits` and `--engine burn|candle`.

## Risks / Trade-offs

- **[Risk] First-run WGSL → Metal MSL JIT shader compilation latency (~1–3s on cold start)** → **Mitigation:** Warm up the 3 fixed-shape decode kernels (`w4_affine_g64_gemv`, `indexed_w4_moe_gemv`, `mamba2_step_fused`) once during `BurnGorgonEngine::load_from_files` before binding/serving traffic so TTFT of request #1 pays zero JIT cost.
- **[Risk] `f16` bit-unpacking edge cases (subnormals/NaN/Inf) in packed `u32` `(scale, bias)`** → **Mitigation:** Unit-test packed `u32` `f16` unpack against `half::f16::from_bits().to_f32()` across positive, negative, zero, and subnormal values on both CPU and Metal/CUDA; require `max_rel < 1e-4`.
- **[Risk] `gorgon-serve` compile time & binary size growth from Burn + CubeCL** → **Mitigation:** Gate `wgpu`/`cuda`/`cubecl` strictly behind `--features burn-metal` / `--features burn-cuda`; default CPU workspace CI only compiles lightweight `burn/ndarray`.
- **[Risk] `M > 1` prefill / `verify_block` throughput with W4A16 weights** → **Mitigation:** For `M = 1..8` (decode + speculative verification), run the batched W4A16 GEMV kernel (`M` rows in parallel); for long prompt prefill (`M > 8`), dequantize tile-by-tile or per-layer on GPU into a reusable scratch `f16`/`f32` GEMM buffer and run CubeCL's tiled matmul so prefill remains compute-bound without blowing VRAM.
- **[Risk] Uncommitted `#578`/`#645` Candle edits currently in the working tree** → **Mitigation:** Keep `#645` Python RLVR improvements (`src/train/rollout_client.py`, `scripts/rlvr.py`, `tests/test_rollout_client.py`) and either retain or cleanly supersede the temporary Candle `materialize-quant` edits when applying this change.

## Migration Plan

1. **Slice 1–2:** Land `gorgon-kernels` + backend-agnostic `Engine` trait with zero behavior change to existing `CandleGorgonEngine` tests.
2. **Slice 3–5:** Implement `BurnGorgonEngine` behind `--engine burn`, verify `<= 1e-4` rel `fp32` parity against Python and Candle on CPU + Metal.
3. **Slice 6:** Benchmark live on Apple M1 Pro (`runs/releases/0.1.0/weights.q4.safetensors`), verify `>= 100 tok/s` target and full `gorgon` CLI E2E smoke test, record results in `docs/benchmarks.md` and `results/burn_throughput.json`.
4. **Rollback:** `--engine candle` remains fully functional behind the same `Engine` trait at all times.

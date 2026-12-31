# Design: Cut Over `gorgon-serve` to Burn/CubeCL by Default and Drop Candle Engine

## Architecture Overview

Removing `CandleGorgonEngine` collapses `gorgon-serve` into a single Burn + CubeCL execution stack shared across CPU (`burn/ndarray`), Apple Silicon Metal (`burn/metal` / `wgpu`), and NVIDIA CUDA (`burn/cuda`), while keeping all HTTP/SSE protocol routers, `SchedulerHandle`, `PrefixStateCache`, `SpeculativeDecoder`, and RLVR rollout endpoints unchanged at the wire level.

```mermaid
flowchart LR
  Clients["Local Clients<br/>gorgon CLI · OpenAI · Anthropic · Google GenAI · RLVR"] --> HTTP["axum HTTP / SSE Router<br/>http/{openai,anthropic,genai,rlvr}.rs"]
  HTTP --> Sched["SchedulerHandle + PrefixStateCache<br/>scheduler.rs · prefix_cache.rs"]
  HTTP --> Rlvr["RlvrState (Arc&lt;BurnGorgonEngine&gt;)<br/>http/rlvr.rs"]
  Sched --> Trait["Engine Trait<br/>engine/mod.rs"]
  Trait --> Burn["BurnGorgonEngine<br/>engine/burn_engine/"]
  Rlvr --> Burn
  Burn --> Kernels["gorgon-kernels (zero-unsafe)<br/>CPU · Metal (wgpu) · CUDA"]
  Burn --> Spec["SuffixDecoding + GPU Soft-MTP + ReplaySSM<br/>speculative.rs"]
```

## Module & Dependency Layout

### 1. Cargo Workspace & Feature Mapping

- **`harness/Cargo.toml`**: Remove `candle-core` and `candle-nn` from `[workspace.dependencies]`.
- **`harness/crates/gorgon-serve/Cargo.toml`**:
  - Remove `candle-core.workspace = true` and `candle-nn.workspace = true`.
  - Make `burn.workspace = true` non-optional.
  - Feature table:
    ```toml
    [features]
    default = ["burn-cpu"]
    metal = ["burn-metal"]
    cuda = ["burn-cuda"]
    burn-cpu = ["gorgon-kernels/cpu"]
    burn-metal = ["burn-cpu", "burn/metal", "gorgon-kernels/metal", "dep:burn-cubecl", "dep:cubecl"]
    burn-cuda = ["burn-cpu", "burn/cuda", "gorgon-kernels/cuda", "dep:burn-cubecl", "dep:cubecl"]
    ```
  - Update `description` to `"Pure-Rust Burn + CubeCL local inference server for Gorgon 0.1.0 with prefix caching, ReplaySSM speculative decoding, RLVR grouped rollout offload, and multi-protocol HTTP/SSE shims"`.
- **`harness/crates/gorgon-agent/Cargo.toml`** and **`harness/crates/gorgon-train/Cargo.toml`**: Remove `candle-core` from `[dev-dependencies]`.
- **`harness/Cargo.lock`**: Regenerated via `cargo check --workspace` so `candle-core`, `candle-nn`, and transitive Candle-only crates disappear from the lockfile.

### 2. Shared Non-Candle Helper Relocation & Candle File Deletion

Before deleting the 8 Candle engine modules under `harness/crates/gorgon-serve/src/engine/`, relocate all pure-Rust helpers imported by `burn_engine/` and `parity.rs`:

| Symbol(s) | Old location | New location | Re-export |
|---|---|---|---|
| `ENGRAM_HASH_SEED`, `engram_hash_multipliers`, `compute_engram_indices` (+ unit tests) | `engine/engram.rs` | `engine/burn_engine/engram.rs` | `engine::burn_engine::engram` |
| `WeightPrecision` (with `default_for_device(BurnDevice)`), `view_to_f32_vec`, `view_to_u32_vec`, `view_to_i8_vec`, `dequantize_mlx_affine`, `pack_uint32_codes`, `mlx_affine_quantize`, `EngramTable` (+ unit tests) | `engine/quant.rs` | `engine/burn_engine/quant.rs` | `engine::WeightPrecision`, `engine::burn_engine::quant::*` |

Delete the 8 Candle modules:
- `harness/crates/gorgon-serve/src/engine/attention.rs`
- `harness/crates/gorgon-serve/src/engine/engram.rs`
- `harness/crates/gorgon-serve/src/engine/gdn2.rs`
- `harness/crates/gorgon-serve/src/engine/mamba2.rs`
- `harness/crates/gorgon-serve/src/engine/model.rs`
- `harness/crates/gorgon-serve/src/engine/moe.rs`
- `harness/crates/gorgon-serve/src/engine/ops.rs`
- `harness/crates/gorgon-serve/src/engine/quant.rs`

### 3. Engine Trait, State, Error & RLVR Simplification

- **`harness/crates/gorgon-serve/src/error.rs`**: Remove `ServeError::Candle(#[from] candle_core::Error)`.
- **`harness/crates/gorgon-serve/src/engine/mod.rs`**:
  - Remove module declarations for the 8 deleted Candle files.
  - Remove `CandleGorgonEngine`, `CandleEngineState`, `CandleReplayBuffer`, `LayerState`, `LayerReplay`, `BatchedEngineState`, and `EngineLogits::from_candle_2d` / `from_candle_3d`.
  - Retain `EngineState::Burn(BurnEngineState)` and `ReplayBuffer::Burn(BurnReplayBuffer)` (eliminating the `Candle` variants) and add `EngineState::empty()` and `ReplayBuffer::empty(pre_position, tokens)` constructors for lightweight mock `Engine` implementations in unit/integration tests. This minimizes churn in the 4,971-line `burn_engine/model.rs` while eradicating all Candle types.
  - Re-export `BurnDevice`, `BurnEngineState`, `BurnGorgonEngine`, `BurnReplayBuffer`, and `WeightPrecision`.
- **`harness/crates/gorgon-serve/src/lib.rs`**: Remove `BatchedEngineState`, `CandleEngineState`, `CandleGorgonEngine`, `CandleReplayBuffer` re-exports and update crate doc comments.
- **`harness/crates/gorgon-serve/src/http/rlvr.rs`**:
  - Remove `RlvrEngine` enum; store `Option<Arc<BurnGorgonEngine>>` directly in `ActivePolicy`.
  - Replace `device: candle_core::Device` + `burn_device: Option<BurnDevice>` on `RlvrState` with `device: BurnDevice`.
  - Remove `materialize_quant` field; simplify `with_load_options(mut self, precision: WeightPrecision) -> Self` (or `with_precision`).
  - Unify `RlvrState::new(engine: Option<Arc<BurnGorgonEngine>>, cache_entries, device: BurnDevice, weights_path, config_path)`.
- **`harness/crates/gorgon-serve/src/http/genai.rs`**: Update model description string to `"Gorgon 0.1.0 local Burn inference server"`.

### 4. CLI Cutover & Compatibility (`harness/crates/gorgon-serve/src/main.rs`)

- **`--engine` flag**: Retain `--engine <ENGINE>` with `EngineArg { Burn }` and `default_value_t = EngineArg::Burn` (`ignore_case = true`). Existing scripts passing `--engine burn` continue working transparently; omitting `--engine` selects `BurnGorgonEngine`; passing `--engine candle` is rejected cleanly by `clap`.
- **Removed flags**: Remove Candle-only `--materialize-quant` and `--no-materialize-quant` (Burn always keeps W4A16/W8A16 weights packed on-device without materializing full weight matrices).
- **Default precision**: `WeightPrecision::default_for_device(burn_dev)` returns `F16` on `Metal`/`Cuda` and `F32` on `Cpu` (preserving current Burn GPU behavior; `--parity-fixture` defaults to `F32`).
- **Feature error messages (`BurnDevice::validate_compiled`)**: Recommend `--features metal` (or `--features burn-metal`) for Metal and `--features cuda` (or `--features burn-cuda`) for CUDA.
- **Parity fixture (`engine/parity.rs::run_parity_fixture`)**: Instantiate `BurnGorgonEngine::load_from_files_with_precision(&weights_path, None, BurnDevice::Cpu, WeightPrecision::F32)` and delegate to `run_parity_fixture_with_engine`.

### 5. Test Harness & Cross-Crate Migration

- **`BurnGorgonEngine::new_random_for_test(config: ModelConfig, seed: u64) -> Result<Self>`**: Promote the deterministic `build_fixture_safetensors` helper from `burn_engine/mod.rs` into a public constructor on `BurnGorgonEngine` (CPU `F32`), replacing `CandleGorgonEngine::new_random_for_test` across:
  - `harness/crates/gorgon-serve/src/engine/parity.rs`
  - `harness/crates/gorgon-serve/src/prefix_cache.rs`
  - `harness/crates/gorgon-serve/src/scheduler.rs`
  - `harness/crates/gorgon-serve/src/speculative.rs`
  - `harness/crates/gorgon-serve/src/http/rlvr.rs`
  - `harness/crates/gorgon-serve/tests/http_protocols.rs`
- **Mock `Engine` tests**: Update `scheduler.rs`, `speculative.rs`, `tests/http_protocols.rs`, and `harness/crates/gorgon-agent/tests/e2e_dual_backend.rs` to use `EngineState::empty()`, `state.as_burn()` / `state.as_burn_mut()`, and `ReplayBuffer::empty(...)`.
- **`burn_engine/mod.rs` tests**: Replace Candle-vs-Burn comparisons with Burn self-consistency and cross-device/cross-precision invariants (`prefill == step`, `snapshot/restore + suffix prefill`, `verify_block + commit_verify_block`, `MoE-Spec budget`, `rollout_group` B=G vs G=1, `dense vs W4A16`, and on `#[cfg(feature = "burn-metal")]` Metal-vs-CPU parity + GPU Soft-MTP + opt-in F16 state).
- **`gorgon-train` tests (`src/hybrid.rs`, `src/posttrain.rs`, `src/smoke.rs`)**: Replace `CandleGorgonEngine::load_from_files(..., CandleDevice::Cpu)` with `BurnGorgonEngine::load_from_files(&weights_path, None, BurnDevice::Cpu)`.
- **Python parity tests (`tests/test_gorgon_serve_parity.py`, `tests/test_e2e_synthetic_010_seam.py`)**:
  - Default `_export_and_verify` in `tests/test_gorgon_serve_parity.py` to Burn (both default invocation without `--engine` and explicit `--engine burn`), covering unquantized `fp32` and W4A16 `group_size=64` (`f16_scales=True`) + INT8 Engram. Remove Candle-specific test functions.
  - Keep `tests/test_e2e_synthetic_010_seam.py` invoking `gorgon-serve --parity-fixture` (now Burn by default) and update its docstrings/comments from Rust/Candle to Rust/Burn.
- **Docs**: Update `docs/design/03-local-serving.md`, `docs/usage.md`, `docs/feature-matrix.md`, `docs/test-plan.md`, and `openspec/config.yaml`.

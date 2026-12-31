# Tasks: Cut Over `gorgon-serve` to Burn/CubeCL by Default and Drop Candle Engine

## 1. Relocate Shared Helpers & Delete Candle Engine Modules

- [x] 1.1 Relocate `ENGRAM_HASH_SEED`, `engram_hash_multipliers`, `compute_engram_indices`, and their SplitMix64 unit tests from `harness/crates/gorgon-serve/src/engine/engram.rs` into `harness/crates/gorgon-serve/src/engine/burn_engine/engram.rs`, and update imports in `harness/crates/gorgon-serve/src/engine/burn_engine/model.rs`.
- [x] 1.2 Relocate `WeightPrecision` (with `default_for_device(BurnDevice)`), `view_to_f32_vec`, `view_to_u32_vec`, `view_to_i8_vec`, `dequantize_mlx_affine`, `pack_uint32_codes`, `mlx_affine_quantize`, `EngramTable`, and their unit tests from `harness/crates/gorgon-serve/src/engine/quant.rs` into `harness/crates/gorgon-serve/src/engine/burn_engine/quant.rs`; update `BurnDevice::validate_compiled` error messages to cite `--features metal` / `--features cuda` and update imports across `burn_engine/` and `parity.rs`.
- [x] 1.3 Delete the 8 Candle engine modules (`harness/crates/gorgon-serve/src/engine/{attention,engram,gdn2,mamba2,model,moe,ops,quant}.rs`).
- [x] 1.4 Remove `ServeError::Candle` from `harness/crates/gorgon-serve/src/error.rs`; remove Candle variants/types (`CandleGorgonEngine`, `CandleEngineState`, `CandleReplayBuffer`, `LayerState`, `LayerReplay`, `BatchedEngineState`, `from_candle_2d`, `from_candle_3d`) from `harness/crates/gorgon-serve/src/engine/mod.rs` and `harness/crates/gorgon-serve/src/lib.rs`, adding `EngineState::empty()` and `ReplayBuffer::empty(pre_position, tokens)`.

## 2. Remove Candle from Workspace Manifests, CLI, RLVR & Parity Runner

- [x] 2.1 Remove `candle-core` and `candle-nn` from `harness/Cargo.toml`, `harness/crates/gorgon-serve/Cargo.toml`, `harness/crates/gorgon-agent/Cargo.toml`, and `harness/crates/gorgon-train/Cargo.toml`; make `burn` non-optional in `gorgon-serve`, map `default = ["burn-cpu"]`, `metal = ["burn-metal"]`, `cuda = ["burn-cuda"]`, and update crate description.
- [x] 2.2 Simplify `harness/crates/gorgon-serve/src/http/rlvr.rs` to hold `Option<Arc<BurnGorgonEngine>>` and `BurnDevice` directly (removing `RlvrEngine`, `candle_core::Device`, and `materialize_quant`) and update the model description string in `harness/crates/gorgon-serve/src/http/genai.rs`.
- [x] 2.3 Cut over `harness/crates/gorgon-serve/src/main.rs` to `BurnGorgonEngine` as the sole/default engine (keep `--engine burn` accepted case-insensitively, reject `--engine candle`, remove `resolve_device` and `--materialize-quant` / `--no-materialize-quant`, update CLI `about` and unit tests) and update `harness/crates/gorgon-serve/src/engine/parity.rs::run_parity_fixture` to use `BurnGorgonEngine` in `WeightPrecision::F32`.

## 3. Migrate Rust Unit & Integration Tests Across `gorgon-serve`, `gorgon-agent`, and `gorgon-train`

- [x] 3.1 Expose `BurnGorgonEngine::new_random_for_test(config: ModelConfig, seed: u64) -> Result<Self>` from `harness/crates/gorgon-serve/src/engine/burn_engine/` (reusing the deterministic safetensors fixture builder) and migrate `harness/crates/gorgon-serve/src/engine/burn_engine/mod.rs` tests to Burn self-consistency, CPU-vs-Metal, W4A16, GPU Soft-MTP, and opt-in F16 state checks without Candle.
- [x] 3.2 Migrate unit and integration tests in `harness/crates/gorgon-serve/src/{engine/parity.rs,prefix_cache.rs,scheduler.rs,speculative.rs,http/rlvr.rs}`, `harness/crates/gorgon-serve/tests/http_protocols.rs`, and `harness/crates/gorgon-agent/tests/e2e_dual_backend.rs` to `BurnGorgonEngine::new_random_for_test`, `EngineState::empty()`, and `ReplayBuffer::empty()`.
- [x] 3.3 Migrate `gorgon-train` checkpoint round-trip parity tests in `harness/crates/gorgon-train/src/{hybrid.rs,posttrain.rs,smoke.rs}` from `CandleGorgonEngine` to `BurnGorgonEngine::load_from_files(&weights_path, None, BurnDevice::Cpu)`.
- [x] 3.4 Run Rust workspace verification and confirm zero `candle-core` / `candle-nn` entries remain in `harness/Cargo.lock`:
  - `(cd harness && cargo fmt --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace)`
  - Verify `metal` feature compilation on macOS if available: `(cd harness && cargo check -p gorgon-serve --features metal --tests)`

## 4. Update Python Parity Tests & Living Documentation

- [x] 4.1 Update `tests/test_gorgon_serve_parity.py` to test Burn by default (omitting `--engine` and verifying `--engine burn` compatibility for both fp32 and W4A16 `g64` + INT8 Engram), update `tests/test_e2e_synthetic_010_seam.py` comments/assertions, and update `tests/test_workflow_triggers.py` comment; run `.venv/bin/python -m pytest tests/test_gorgon_serve_parity.py tests/test_e2e_synthetic_010_seam.py tests/test_workflow_triggers.py`.
- [x] 4.2 Update `docs/design/03-local-serving.md`, `docs/usage.md`, `docs/feature-matrix.md` (`HARNESS-5`, `HARNESS-9`, `CONF-10`), `docs/test-plan.md` (`CONF-10`), and `openspec/config.yaml` to reflect `BurnGorgonEngine` as the sole serving engine and document Candle as retired.

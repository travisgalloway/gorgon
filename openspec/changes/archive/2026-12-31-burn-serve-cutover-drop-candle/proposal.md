# Proposal: Cut Over `gorgon-serve` to Burn/CubeCL by Default and Drop Candle Engine

- **Change slug:** `burn-serve-cutover-drop-candle`
- **Affected GitHub issues:** `#669` (follow-on to `#658`, `#656`, `#552`)

## Why

`BurnGorgonEngine` (Burn `0.21` + CubeCL `0.10` + zero-`unsafe` `gorgon-kernels`) now covers the full Gorgon `0.1.0` architecture across CPU (`burn/ndarray`), Apple Silicon Metal (`burn/metal` / `wgpu`), and NVIDIA CUDA (`burn/cuda`), including on-device W4A16/W8A16 `g64` GEMV, GPU-indexed batched active-expert MoE, fused Mamba-2 `M=1` decode, `M=16` prefill tiling, GPU-resident Soft-MTP drafting, opt-in FP16 recurrent/KV state, `ReplaySSM` rollback, prefix caching, and grouped RLVR rollouts. It is verified to `<= 1e-4` relative `fp32` parity against Python and delivers `78.13 tok/s` on Apple M1 Pro Metal (`0.1.0` 3.14 GiB W4A16 bundle).

Retaining `CandleGorgonEngine` (`candle-core` / `candle-nn`) alongside Burn duplicates ~6,000 lines of inference code, slows workspace builds and dependency resolution, forces dual-enum state/replay plumbing (`EngineState::Candle|Burn`, `ReplayBuffer::Candle|Burn`, `RlvrEngine::Candle|Burn`), and splits Cargo features (`metal` vs `burn-metal`, `cuda` vs `burn-cuda`). Cutting over `gorgon-serve` to Burn as the sole serving engine and removing `candle-core` / `candle-nn` from the Rust workspace eliminates that duplication and simplifies cross-platform builds across Linux, Windows, and macOS.

## Scope

1. **Workspace & crate dependencies (`harness/Cargo.toml`, `harness/crates/gorgon-serve/Cargo.toml`, `harness/crates/gorgon-agent/Cargo.toml`, `harness/crates/gorgon-train/Cargo.toml`):**
   - Remove `candle-core` and `candle-nn` from `[workspace.dependencies]` and all crate `dependencies` / `dev-dependencies`.
   - Map `gorgon-serve` Cargo features cleanly so standard GPU flags select Burn: `default = ["burn-cpu"]`, `metal = ["burn-metal"]`, `cuda = ["burn-cuda"]`, while preserving `burn-cpu`, `burn-metal`, and `burn-cuda` aliases. Make `burn` a required dependency of `gorgon-serve`.
   - Update `gorgon-serve` crate description and CLI `about` text to reflect Burn + CubeCL.
2. **Relocate shared non-Candle helpers & delete Candle engine (`harness/crates/gorgon-serve/src/`):**
   - Relocate `ENGRAM_HASH_SEED`, `engram_hash_multipliers`, and `compute_engram_indices` (with unit tests) into `engine/burn_engine/engram.rs`.
   - Relocate `WeightPrecision`, `view_to_f32_vec`, `view_to_u32_vec`, `view_to_i8_vec`, `dequantize_mlx_affine`, `pack_uint32_codes`, `mlx_affine_quantize`, and `EngramTable` (with unit tests) into `engine/burn_engine/quant.rs`.
   - Delete the 8 Candle engine source files (`engine/{attention,engram,gdn2,mamba2,model,moe,ops,quant}.rs`).
   - Remove `ServeError::Candle` from `error.rs`, remove `CandleGorgonEngine`, `CandleEngineState`, `CandleReplayBuffer`, `LayerState`, `LayerReplay`, `BatchedEngineState`, and Candle logit helpers from `engine/mod.rs` and `lib.rs`, and remove `RlvrEngine::Candle` / `candle_core::Device` / `materialize_quant` from `http/rlvr.rs` and `main.rs`.
   - Default `gorgon-serve` CLI to `BurnGorgonEngine`. Keep `--engine burn` accepted (case-insensitive, default `burn`) for script/caller compatibility and reject `--engine candle` cleanly. Remove Candle-only `--materialize-quant` / `--no-materialize-quant` flags.
   - Update `engine/parity.rs::run_parity_fixture` to run `BurnGorgonEngine` on CPU in `WeightPrecision::F32`.
3. **Tests, CI & documentation:**
   - Expose `BurnGorgonEngine::new_random_for_test(config, seed)` so unit and integration tests across `gorgon-serve` (`burn_engine/mod.rs`, `parity.rs`, `prefix_cache.rs`, `scheduler.rs`, `speculative.rs`, `http/rlvr.rs`, `tests/http_protocols.rs`) and `gorgon-agent` (`tests/e2e_dual_backend.rs`) run on `BurnGorgonEngine` and `EngineState::empty()` / `ReplayBuffer::empty()`.
   - Update `gorgon-train` dev-dependency round-trip tests (`src/hybrid.rs`, `src/posttrain.rs`, `src/smoke.rs`) to load exported checkpoints into `BurnGorgonEngine` instead of `CandleGorgonEngine`.
   - Update `tests/test_gorgon_serve_parity.py`, `tests/test_e2e_synthetic_010_seam.py`, `tests/test_workflow_triggers.py`, `docs/design/03-local-serving.md`, `docs/feature-matrix.md`, `docs/test-plan.md`, `docs/usage.md`, and `openspec/config.yaml` to remove Candle serving references and verify Burn parity by default.

## Non-Goals

- Changing HTTP/SSE wire contracts (`/v1/chat/completions`, `/v1/messages`, `/v1beta/models/*`, `/v1/rlvr/rollout_group`, `/v1/admin/*`) — API hardening is tracked separately in `#659`, `#660`, `#661`.
- Changing `BurnGorgonEngine` numerical kernels, quantization formats, or GPU performance paths (tracked in `#657` for CUDA verification).
- Removing historical benchmark records or training run logs under `docs/training-runs/`, `docs/history.md`, or `docs/benchmarks.md` that document past Candle measurements.
- Modifying Python training/parity reference code (`src/model/`, `src/serve/server.py`).

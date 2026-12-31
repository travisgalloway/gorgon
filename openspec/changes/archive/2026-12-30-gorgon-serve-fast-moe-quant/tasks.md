# Tasks

## 1. Sparse Active-Expert MoE Dispatch

- [x] 1.1 Update `MoEBlock::dispatch_on_device` in `harness/crates/gorgon-serve/src/engine/moe.rs` to evaluate only unique active routed experts (`<= top_k` for `n_tokens == 1`, unique routed IDs for `n_tokens > 1`), preserving exact masked accumulation and R3 routing capture; add unit tests verifying bit-exact/fp32 equivalence (`<= 1e-5`) against dense all-expert aggregation (`cargo test -p gorgon-serve moe`).

## 2. Weight Precision, Pre-Transposed Matmuls & Parallel/Materialized W4A16

- [x] 2.1 Add `rayon.workspace = true` to `harness/crates/gorgon-serve/Cargo.toml`, parallelize `dequantize_mlx_affine` across output rows with `par_chunks_mut`, add `WeightPrecision` (`F32`, `F16`, `BF16`) and pre-transposed contiguous `weight_t` to `LinearLayer::Dense`, and support optional on-load materialization of `AffineQuant` weights in `WeightStore` (`harness/crates/gorgon-serve/src/engine/quant.rs`); verify with unit tests (`cargo test -p gorgon-serve quant`).
- [x] 2.2 Thread `WeightPrecision` and `materialize_quant` through `CandleGorgonEngine::load_from_files_with_options` (`harness/crates/gorgon-serve/src/engine/model.rs`), `RlvrState` (`harness/crates/gorgon-serve/src/http/rlvr.rs`), and CLI `--dtype <f32|f16|bf16>` + `--materialize-quant` / `--no-materialize-quant` in `harness/crates/gorgon-serve/src/main.rs` (keeping `--parity-fixture` pinned to `f32`); verify with `cargo test -p gorgon-serve` and Python↔Rust parity test (`pytest tests/test_gorgon_serve_parity.py -q`).

## 3. Cross-Platform Gates & Live Apple Silicon Metal Benchmark

- [x] 3.1 Pass full Rust workspace gates (`cd harness && cargo fmt --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace`) and rebuild release Metal binary (`cargo build --release --features metal -p gorgon-serve`).
- [x] 3.2 Benchmark the updated `gorgon-serve --bundle runs/releases/0.1.0 --device metal --dtype f16` against the `0.1.0` `0.221 tok/s` baseline on Apple M1 Pro and update `docs/benchmarks.md` + `results/candle_throughput.json`.

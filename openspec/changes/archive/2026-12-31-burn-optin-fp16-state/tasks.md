# Tasks: Opt-In FP16 `ssm_state` and KV Cache (`burn-optin-fp16-state`)

## 1. `f16` CubeCL Kernels (`gorgon-kernels`)

- [x] 1.1 Add `vec_slice_copy_f16_kernel`, `vec_copy_to_offset_f16_kernel`, and `zero_f16_kernel` (+ launchers) in `harness/crates/gorgon-kernels/src/common.rs`; add `mamba2_dt_ssm_step_gated_f16_vec4_kernel` and `mamba2_ssm_step_gated_f16_kernel` (+ launchers) in `harness/crates/gorgon-kernels/src/mamba2_step.rs`; add `gqa_qk_norm_rope_cache_f16_kernel` and `gqa_decode_attn_gated_f16_kernel` (+ launchers) in `harness/crates/gorgon-kernels/src/attention_step.rs`; add Metal unit tests verifying `f16`-state Mamba-2 and GQA kernels against `f32` references; verify via `(cd harness && cargo test -p gorgon-kernels --features metal f16)`.

## 2. `f16` CubeTensor Helpers & Precision Plumbing (`gorgon-serve`)

- [x] 2.1 Add `zeros_f16`, `upload_f32_as_f16`, and `read_f16_as_f32` in `harness/crates/gorgon-serve/src/engine/burn_engine/quant.rs` and wire `f16_state: bool` through `GpuMambaState<R>`, `GpuMambaReplay<R>`, `GpuMambaBlock<R>` (`mamba2.rs`), `GpuAttentionState<R>`, `GpuAttentionBlock<R>` (`attention.rs`), `GpuGorgonModel<R>`, `BurnGorgonEngine::load_from_files_with_precision` (`model.rs`), and `main.rs` (`--dtype`). Verify build via `(cd harness && cargo clippy --workspace --all-targets -- -D warnings && cargo clippy -p gorgon-serve --features burn-metal --all-targets -- -D warnings)`.

## 3. Parity, Token-Equivalence & Python Verification Gate

- [x] 3.1 Add a Metal `f16`-state parity, ReplaySSM rollback, snapshot/restore, and greedy token-equivalence test in `harness/crates/gorgon-serve/src/engine/burn_engine/mod.rs`; verify full Rust gates `(cd harness && cargo fmt --check && cargo clippy --workspace --all-targets -- -D warnings && cargo clippy -p gorgon-serve --features burn-metal --all-targets -- -D warnings && cargo test -p gorgon-serve --features burn-metal burn_engine)` and Python parity gate `.venv/bin/python -m pytest tests/test_gorgon_serve_parity.py`.

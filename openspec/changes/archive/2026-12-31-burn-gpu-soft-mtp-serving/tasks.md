# Tasks: GPU-Resident Soft-MTP Serving and Batched Greedy Verification

## 1. Batched GPU Argmax & Zeroing Kernels (`gorgon-kernels`)

- [x] 1.1 Extend `argmax_f32_kernel` with `CUBE_POS_Y` batching (`launch_argmax_f32_batch`, `M` cubes → `M` `i32` winners preserving NaN/empty/tie-break guards) and add `launch_zero_f32` in `harness/crates/gorgon-kernels/src/common.rs`; add unit tests covering multi-row argmax, ties, and NaN rows; verify via `(cd harness && cargo test -p gorgon-kernels --features metal argmax)`.

## 2. GPU-Resident `GpuMtpBlock<R>` & GPU `last_trunk_hidden` (`gorgon-serve`)

- [x] 2.1 Replace CPU `BurnMtpBlock` and `lm_head_cpu` in `GpuGorgonModel<R>` (`harness/crates/gorgon-serve/src/engine/burn_engine/model.rs`) with GPU-resident `GpuMtpBlock<R>` (`norm_h_w`, `norm_e_w`, `proj: GpuLinear<R>`, `layer: GpuMambaBlock<R>`, `norm_f_w`), pre-allocated MTP scratch buffers in `GpuScratch<R>`, and GPU-resident `BurnLastTrunkHidden` + `BurnTrunkHiddensReplay` with deep-copy isolation in `snapshot`/`commit_verify_block`. Verify build via `(cd harness && cargo test -p gorgon-serve --features burn-metal --no-run)`.
- [x] 2.2 Capture GPU `trunk_hiddens` inside `step_batch_m`, restore `last_trunk_hidden` on GPU in `commit_verify_block` via `launch_vec_slice_copy`, and remove the `if !self.mtp_blocks.is_empty() { return false; }` guard from `can_batch_m()`. Verify via `(cd harness && cargo test -p gorgon-serve --features burn-metal burn_engine)`.

## 3. Batched Greedy Verification (`Engine::verify_block_greedy` & `SpeculativeDecoder`)

- [x] 3.1 Add `VerifyBlockGreedyOutput` and default `Engine::verify_block_greedy` in `harness/crates/gorgon-serve/src/engine/mod.rs`, implement GPU fast path (`launch_argmax_f32_batch`, `4 * M` byte readback) on `BurnGorgonEngine` (and `Box<dyn Engine>`) in `burn_engine/model.rs`, and wire `SpeculativeDecoder::decode_round_greedy` (`speculative.rs`) into `scheduler.rs` when `temperature <= 1e-5` and no masks/thinking constraints are active. Verify via `(cd harness && cargo test -p gorgon-serve --features burn-metal speculative)`.

## 4. Synthetic `mtp_depth=2` Metal Parity & Microbenchmark Gate

- [x] 4.1 Add a synthetic `mtp_depth=2` Metal parity test in `harness/crates/gorgon-serve/src/engine/burn_engine/mod.rs` verifying GPU `draft_mtp` + `verify_block_greedy` + partial rollback matches `CandleGorgonEngine` and `--spec-max-k 0` token-for-token, plus a microbenchmark confirming GPU `draft_mtp <= 1.2 ms/draft`; verify full workspace clippy/fmt/tests via `(cd harness && cargo fmt --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test -p gorgon-serve --features burn-metal burn_engine)`.

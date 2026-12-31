# Proposal: GPU-Resident Soft-MTP Serving and Batched Greedy Verification (`burn-gpu-soft-mtp-serving`)

## Why

`BurnGorgonEngine` currently executes Soft-MTP draft heads (`mtp_blocks`) on the CPU via `BurnMtpBlock` + `lm_head_cpu` (`~25–40 ms/draft`) and disables batched `M in 2..=4` GPU verification (`can_batch_m() -> false`) whenever `mtp_blocks` is non-empty. In addition, greedy speculative verification reads back full `(M, vocab_size)` `f32` logits (`~590 KB` for `M=3`) instead of running on-device argmax. Moving Soft-MTP drafting, trunk hidden state tracking, and batched greedy argmax onto the GPU eliminates CPU drafting overhead and unlocks batched `M in 2..=4` verification with `mtp_blocks` ahead of Stage 6 Soft-MTP distillation (`#656`).

## What Changes

- **Batched GPU `argmax` kernel (`gorgon-kernels`)**: Extend `argmax_f32_kernel` with `CUBE_POS_Y` batching (`launch_argmax_f32_batch`, `M` cubes → `M` `i32` winners, preserving NaN/empty/tie-break guards) so `M`-token blocks can be argmaxed on-device with `4 * M` byte readback.
- **GPU-resident `GpuMtpBlock<R>` & GPU `last_trunk_hidden` (`gorgon-serve`)**:
  - Replace CPU `BurnMtpBlock` and `lm_head_cpu` inside `GpuGorgonModel<R>` with GPU-resident `GpuMtpBlock<R>` (`norm_h_w`, `norm_e_w`, `proj: GpuLinear<R>`, `layer: GpuMambaBlock<R>`, `norm_f_w`) and pre-allocated GPU scratch buffers (including zero-reset scratch `GpuMambaState<R>` matching `CandleGorgonEngine::draft_mtp`, `CpuGorgonModel::draft_mtp`, and Python `eval_mtp_code_bench.py` 1:1).
  - Keep `last_trunk_hidden` on GPU (`BurnLastTrunkHidden` enum supporting Host/Metal/Cuda) during `step_one`, `step_greedy_one`, and `step_batch_m`, reusing GPU `self.lm_head` + `launch_argmax_f32` (`4 B/draft` readback) and removing `lm_head_cpu` from `GpuGorgonModel<R>`.
- **Unlock `can_batch_m()` & add `Engine::verify_block_greedy` (`gorgon-serve`)**:
  - Capture GPU `trunk_hiddens_gpu` (`[M, d_model]`) during `step_batch_m`, restore `last_trunk_hidden` on GPU via `launch_vec_slice_copy` in `commit_verify_block`, and remove the `if !self.mtp_blocks.is_empty() { return false; }` guard from `can_batch_m()`.
  - Add `Engine::verify_block_greedy` (defaulting to `verify_block` + host argmax on engines without a GPU fast path, overridden on `BurnGorgonEngine` to run `launch_argmax_f32_batch` with `4 * M` byte readback) and wire `SpeculativeDecoder::decode_round_greedy` / `scheduler.rs` to use it when `temperature <= 1e-5` and no masks/think constraints are active.
- **Verification**: Add a synthetic `mtp_depth=2` Metal parity test in `burn_engine/mod.rs` verifying GPU `draft_mtp` + `verify_block_greedy` matches `CandleGorgonEngine` and `--spec-max-k 0` token-for-token, plus a microbenchmark confirming `draft_mtp` runs on GPU in `<= 1.2 ms/draft`.

### Scope & Non-Goals

- **Affected GitHub issue**: `#656` (Part A — Rust GPU-resident Soft-MTP serving).
- **In scope**: `gorgon-kernels` batched `argmax_f32`, `gorgon-serve` `GpuMtpBlock<R>`, GPU `last_trunk_hidden` + rollback, `can_batch_m()` unlock, `Engine::verify_block_greedy`, `SpeculativeDecoder` greedy fast path, and Metal/CPU tests.
- **Non-goals**: Stage 6 H100 Soft-MTP distillation (`#656` Part B / `scripts/train_mtp_draft.py`), `M=16` prefill tiling (separate change `burn-prefill-tiling-m16`), opt-in FP16 SSM/KV state (separate change `burn-optin-fp16-state`), or changing the HTTP/SSE wire protocol.

## Capabilities

### New Capabilities
<!-- None — extends existing serving capabilities. -->

### Modified Capabilities
- `serving/burn-cubecl-engine`: Require GPU-resident Soft-MTP drafting (`GpuMtpBlock<R>`) reusing GPU `lm_head` + `argmax_f32`, batched `M in 2..=4` GPU verification with `mtp_blocks` enabled, and batched GPU `verify_block_greedy` (`4 * M` byte readback).
- `serving/prefix-cache-and-speculative-decode`: Add greedy speculative verification fast path (`verify_block_greedy`) returning exact token-for-token equivalence with full-logit greedy `verify_block`.

## Impact

- `harness/crates/gorgon-kernels/src/common.rs` (and `lib.rs` re-exports)
- `harness/crates/gorgon-serve/src/engine/mod.rs` (`VerifyBlockGreedyOutput`, `Engine::verify_block_greedy`)
- `harness/crates/gorgon-serve/src/engine/burn_engine/model.rs` (`GpuMtpBlock<R>`, GPU `last_trunk_hidden`, `step_batch_m`, `commit_verify_block`, `verify_block_greedy`, `draft_mtp`)
- `harness/crates/gorgon-serve/src/engine/burn_engine/mod.rs` (synthetic `mtp_depth=2` Metal parity + microbenchmark)
- `harness/crates/gorgon-serve/src/speculative.rs` (`decode_round_greedy`)
- `harness/crates/gorgon-serve/src/scheduler.rs` (route greedy unconstrained speculative decode to `decode_round_greedy`)
- Cross-platform: All changes remain 100% safe Rust (`unsafe_code = "forbid"`), compiling cleanly on macOS, Linux, and Windows (CPU + optional Metal/CUDA features).

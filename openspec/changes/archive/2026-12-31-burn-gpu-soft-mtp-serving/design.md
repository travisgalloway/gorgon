# Design: GPU-Resident Soft-MTP Serving and Batched Greedy Verification

## Context

See `proposal.md` for motivation and scope (`#656` Part A).
Currently in `harness/crates/gorgon-serve/src/engine/burn_engine/model.rs`:
- `GpuGorgonModel<R>` stores `mtp_blocks: Vec<BurnMtpBlock>` (CPU) and retains `lm_head_cpu: Option<CpuLinear>` solely for CPU `draft_mtp`.
- `step_one_with_cap` copies `norm_buf` back to host (`read_f32`) whenever `!self.mtp_blocks.is_empty()`.
- `can_batch_m()` returns `false` whenever `!self.mtp_blocks.is_empty()`, forcing `verify_block` onto sequential `M=1` steps.
- `SpeculativeDecoder::decode_round` always calls `engine.verify_block(...)`, transferring `M * vocab_size * 4` bytes (`~590 KB` for `M=3`, `V=49152`) even for unconstrained greedy decoding.

All Rust code in `harness/` enforces `unsafe_code = "forbid"` and builds across macOS (CPU + `burn-metal`), Linux (CPU + `burn-cuda`), and Windows (CPU).

## Goals / Non-Goals

**Goals:**
- Run Soft-MTP drafting (`GpuMtpBlock<R>`) entirely on GPU with zero allocations per draft and `4 B/draft` host readback via `launch_argmax_f32`.
- Keep `last_trunk_hidden` resident on GPU across `step_one`, `step_greedy_one`, `step_batch_m`, and `commit_verify_block` rollback, removing `lm_head_cpu` from `GpuGorgonModel<R>`.
- Unlock `can_batch_m()` when `mtp_blocks` is non-empty.
- Add `launch_argmax_f32_batch` (`CUBE_POS_Y` batching) and `Engine::verify_block_greedy` (`4 * M` byte readback) wired into `SpeculativeDecoder::decode_round_greedy` and `scheduler.rs`.

**Non-Goals:**
- Changing the HTTP/SSE API or `Engine::draft_mtp(&self, state: &EngineState, ...)` signature.
- Training or quantizing new Soft-MTP weights (`#656` Part B).

## Architecture & Data Flow

```mermaid
flowchart LR
    subgraph Decode["BurnGorgonEngine (Metal / CUDA)"]
        Step["step_one / step_batch_m"] -->|"last_trunk_hidden (GPU [d_model])"| State["BurnEngineState"]
        Step -->|"trunk_hiddens_gpu ([M, d_model])"| Replay["BurnReplayBuffer"]
        State -->|"GPU h0 + tok emb"| MTP["GpuMtpBlock[0..K]\nrms_norm -> concat -> proj -> GpuMambaBlock -> norm_f"]
        MTP -->|"GPU lm_head + argmax_f32 (4B)"| Drafts["drafts[0..K]"]
        Drafts -->|"M = K + 1 tokens"| VBG["verify_block_greedy\nstep_batch_m -> launch_argmax_f32_batch (4*M B)"]
        VBG -->|"accepted < M"| Commit["commit_verify_block\nlaunch_vec_slice_copy -> last_trunk_hidden_gpu"]
    end
```

## Decisions

### 1. Per-Draft Mamba State Parity (`MTPBlock.layer`)
- **Decision:** Use zero-initialized per-draft scratch `GpuMambaState<R>` inside `GpuScratch<R>` (resetting `conv_state` and `ssm_state` to zero on GPU via a tiny `launch_zero_f32` kernel before each depth step).
- **Rationale:** Python `src/serve/spec_decode.py` (`step_mtp(..., state=None)`), `CandleGorgonEngine::draft_mtp` (`mtp.layer.init_state`), and `CpuGorgonModel::draft_mtp` (`mtp.layer.init_state()`) all use stateless zero-init per draft call. Matching this 1:1 guarantees exact token-for-token parity across Python, Candle, CPU Burn, and Metal/CUDA Burn, keeps `Engine::draft_mtp(&self, state: &EngineState, ...)` immutable, and avoids bloating `StateSnapshot` / prefix cache.
- **Alternative considered:** Persisting per-depth `GpuMambaState<R>` in `BurnEngineState` with ReplaySSM rollback. Rejected for now because `CandleGorgonEngine` and `eval_mtp_code_bench.py` both run zero-init; persisting state would break Burn-vs-Candle parity unless Python and Candle were changed simultaneously.

### 2. GPU-Resident `last_trunk_hidden` and Rollback Representation
- **Decision:** Introduce `BurnLastTrunkHidden` enum (`Host(Vec<f32>)`, `#[cfg(feature = "burn-metal")] Metal(CubeTensor<WgpuRuntime>)`, `#[cfg(feature = "burn-cuda")] Cuda(CubeTensor<CudaRuntime>)`) and `BurnTrunkHiddensReplay` (`Host(Vec<Vec<f32>>)`, `Metal(CubeTensor<WgpuRuntime>)`, `Cuda(CubeTensor<CudaRuntime>)`) wrapped via `MambaStateCodec<R>` methods.
  - `step_one_with_cap` and `step_greedy_one` copy `scratch.mamba.norm_buf[0..d_model]` into `state.last_trunk_hidden` on GPU (`launch_vec_slice_copy`) when `!self.mtp_blocks.is_empty()` — zero host sync!
  - `step_batch_m` captures `trunk_hiddens_gpu` (`[M, d_model]`) by copying `scratch.mamba.norm_buf[0..M*d_model]` when `capture_replay && !self.mtp_blocks.is_empty()`, and updates `state.last_trunk_hidden` to row `M - 1` via `launch_vec_slice_copy`.
  - `commit_verify_block` restores `state.last_trunk_hidden` from `replay.pre_last_trunk_hidden` (`accepted == 0`) or row `accepted - 1` of `replay.trunk_hiddens` via `launch_vec_slice_copy`.
  - `snapshot()` clones `BurnEngineState` (deep-copying `CubeTensor` on GPU or converting to `Host` cleanly — matching existing `GpuMambaState::clone_gpu` / `snapshot` behavior).
- **Rationale:** Zero host-device synchronization during normal decode and verify rounds; preserves full `snapshot`/`restore` safety across Metal, CUDA, and CPU.

### 3. Batched GPU `argmax_f32_kernel` (`harness/crates/gorgon-kernels/src/common.rs`)
- **Decision:** Extend `argmax_f32_kernel` to read `let row = CUBE_POS_Y as usize; let base = row * n;` and write `out_idx[row] = g_idx;`. Keep `launch_argmax_f32` calling with `CubeCount::Static(1, 1, 1)` and add `launch_argmax_f32_batch(..., batch_m, vocab_size)` calling with `CubeCount::Static(1, batch_m as u32, 1)`.
- **Rationale:** Reuses the proven 256-thread `plane_max`/`plane_min` reduction with identical NaN and tie-break-to-smallest-index semantics, adding zero overhead to `M=1`.

### 4. `Engine::verify_block_greedy` & `SpeculativeDecoder::decode_round_greedy`
- **Decision:**
  - In `harness/crates/gorgon-serve/src/engine/mod.rs`: add `VerifyBlockGreedyOutput { argmax_tokens: Vec<u32>, replay: ReplayBuffer, max_active_experts: usize }` and default `Engine::verify_block_greedy(&mut self, tokens, state, moe_budget) -> Result<VerifyBlockGreedyOutput>` (delegating to `verify_block` + host `total_cmp` argmax).
  - Implement `verify_block_greedy` on `BurnGorgonEngine` (and `Box<dyn Engine>`) calling `run_sequence_greedy` on GPU, which runs `step_batch_m_greedy` -> `launch_argmax_f32_batch` into `scratch.argmax_buf` (sized `MAX_BATCH_M`) and reads back `M` `i32`s (`4 * M` bytes).
  - In `harness/crates/gorgon-serve/src/speculative.rs`: add `SpeculativeDecoder::decode_round_greedy` which uses `engine.step_greedy` when no drafts are proposed and `engine.verify_block_greedy` when drafts are proposed.
  - In `harness/crates/gorgon-serve/src/scheduler.rs`: when `use_spec` is true and `sess.sampling.temperature <= 1e-5` (and `json_mask.is_none() && !think_disabled && thinking_budget.is_none()`, which `use_spec` already enforces), call `spec.decode_round_greedy(...)` instead of `spec.decode_round(...)`.

### 5. `GpuMtpBlock<R>` Execution Path
- **Decision:** Load `norm_h_w: CubeTensor<R>`, `norm_e_w: CubeTensor<R>`, `proj: GpuLinear<R>`, `layer: GpuMambaBlock<R>`, `norm_f_w: CubeTensor<R>`.
- Pre-allocate in `GpuScratch<R>` (only when `!mtp_blocks.is_empty()`, or tiny 1-element dummy when empty so models with `mtp_depth == 0` pay zero memory):
  - `mtp_he_buf` (`2 * d_model`), `mtp_h_buf` (`d_model`), `mtp_h_next_buf` (`d_model`), `mtp_emb_buf` (`d_model`), `mtp_mamba_state: GpuMambaState<R>`.
- Per draft depth `k in 0..depth`:
  1. Upload `embedding.lookup_row(cur_tok)` into `mtp_emb_buf` (or copy via `upload_f32` — `d_model * 4 B = 6 KB`).
  2. `launch_rms_norm(h_buf, norm_h_w, he_buf[0..d_model])` and `launch_rms_norm(emb_buf, norm_e_w, mtp_h_next_buf)` then `launch_vec_copy_to_offset(mtp_h_next_buf, he_buf, d_model, d_model)`.
  3. `proj.gemv_into(he_buf, mtp_h_next_buf)`.
  4. Zero `mtp_mamba_state.conv_state` and `mtp_mamba_state.ssm_state` via `launch_zero_f32`, then `layer.step_gpu(mtp_h_next_buf, &mut mtp_mamba_state, None, 1, &scratch.mamba)`.
  5. `launch_rms_norm(&scratch.mamba.out_buf, norm_f_w, mtp_h_buf)`.
  6. `lm_head.gemv_into(mtp_h_buf, &scratch.logits_buf)` + `launch_argmax_f32(&scratch.logits_buf, &scratch.argmax_buf, vocab_size)` + `read_i32(&scratch.argmax_buf, 1)`.

## Risks / Trade-offs

- **[Risk] `BurnEngineState::clone()` shallow-cloning GPU `CubeTensor` handles for `last_trunk_hidden`**: If `snapshot()` or `pre_last_trunk_hidden` shares the same underlying `CubeTensor` handle that `step_one` mutates in-place, rollback or prefix-cache restore would see overwritten data. → **Mitigation:** Allocate a fresh GPU buffer on copy (`clone_f32_gpu` via `zeros_f32` + `launch_vec_slice_copy`) when capturing `pre_last_trunk_hidden`, `trunk_hiddens_gpu`, or `snapshot()`.
- **[Risk] `GpuScratch` memory overhead when `mtp_depth == 0`**: Allocating `mtp_mamba_state` unconditionally wastes ~`d_inner * d_state * 4` bytes (~1.5 MB). → **Mitigation:** Allocate full MTP scratch only when `config.mtp_depth > 0`; use 1-element dummy tensors otherwise.
- **[Risk] `M > MAX_BATCH_M` in `verify_block_greedy`**: `scratch.argmax_buf` must hold at least `MAX_BATCH_M` elements, and `run_sequence_greedy` loops in chunks of `MAX_BATCH_M` (just like `run_sequence`), extending `all_tokens: Vec<u32>`. → **Mitigation:** Size `scratch.argmax_buf` to `MAX_BATCH_M` and chunk identically to `run_sequence`.

## ADDED Requirements

### Requirement: GPU-Resident Soft-MTP Sequential Drafting
When a loaded checkpoint includes Soft-MTP draft heads (`mtp_blocks`), `BurnGorgonEngine` on Metal or CUDA SHALL execute `draft_mtp` entirely on GPU using GPU-resident `mtp_blocks`, the shared GPU `lm_head`, and on-device `argmax_f32` (`4 B/draft` host readback), keeping `last_trunk_hidden` resident on GPU without retaining a CPU copy of `lm_head`.

#### Scenario: GPU Soft-MTP draft matches Candle and CPU references
- **WHEN** `BurnGorgonEngine` on Metal or CUDA loads a model with `mtp_depth = 2`, runs prefill or step, and invokes `draft_mtp(state, last_token, 2)`
- **THEN** the drafted token IDs match `CandleGorgonEngine::draft_mtp` and `CpuGorgonModel::draft_mtp` token-for-token using zero-initialized per-draft Mamba scratch state

#### Scenario: GPU Soft-MTP drafting avoids host logit readback
- **WHEN** `BurnGorgonEngine` drafts `K` tokens with `GpuMtpBlock` on Metal or CUDA
- **THEN** each draft depth computes its winning token via GPU `argmax_f32` reading back a single `i32` (`4 B`) rather than copying full `(vocab_size,)` `f32` logits to the host

### Requirement: Batched GPU Verification With Soft-MTP Enabled
`BurnGorgonEngine` on Metal or CUDA SHALL keep batched `M in 2..=4` GPU verification (`can_batch_m() == true`) enabled when `mtp_blocks` is non-empty, capturing per-token GPU trunk hidden states during `step_batch_m` and restoring `last_trunk_hidden` on GPU during `commit_verify_block` rollback.

#### Scenario: Partial acceptance restores GPU trunk hidden state for subsequent drafts
- **WHEN** `verify_block` evaluates a multi-token draft block with `mtp_blocks` enabled on Metal or CUDA and `commit_verify_block` accepts `accepted < M` tokens
- **THEN** `state.last_trunk_hidden` is restored on GPU to the trunk hidden state at `accepted - 1` (or the pre-block state when `accepted == 0`), and a subsequent `draft_mtp` produces the exact same tokens as sequential single-token decode of the accepted prefix

### Requirement: Batched On-Device Greedy Verification
`BurnGorgonEngine` on Metal or CUDA SHALL implement `verify_block_greedy` by running batched GPU `argmax_f32` across all `M` verified rows in a single kernel launch and reading back `M` `i32` token IDs (`4 * M` bytes) instead of full `(M, vocab_size)` `f32` logits.

#### Scenario: Batched GPU argmax handles ties and NaN rows safely
- **WHEN** `verify_block_greedy` runs on an `M`-token block on Metal or CUDA
- **THEN** each of the `M` returned winning token IDs matches host `total_cmp` argmax over the corresponding `verify_block` logit row, with ties broken to the smallest index and NaN entries ignored

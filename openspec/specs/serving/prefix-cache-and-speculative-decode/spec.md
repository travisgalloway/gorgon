## Purpose

Turn-boundary LRU StateSnapshot prefix cache, ReplaySSM input-buffer rollback, cascaded SuffixDecoding and Soft-MTP speculative decoding with MoE-Spec expert-union budgeting and dynamic K backoff, and Tier 1 non-blocking token-quantum multi-session interleaving.

## Requirements

### Requirement: Turn-Boundary LRU Prefix State Cache and Suffix Prefill
The server SHALL maintain a bounded LRU prefix/radix state cache keyed by token-ID prefixes at conversation turn boundaries, storing complete `StateSnapshot` values (recurrent Mamba-2/GDN-2 states and conv windows, Gated GQA KV caches with RoPE position offset, and Engram token histories and conv states), and SHALL advance from the longest matching snapshot using parallel chunk `prefill_with_state` over only the uncached suffix tokens.

#### Scenario: Multi-turn prefix cache hit matches fresh full-prompt prefill
- **WHEN** turn 1 prefills and caches a prompt prefix and turn 2 arrives sharing that prefix with an appended user or tool-response suffix
- **THEN** the server restores the cached `StateSnapshot`, runs `prefill_with_state` strictly over the uncached suffix tokens, and produces `fp32` logits matching a fresh full-prompt prefill within `1e-4` relative tolerance

#### Scenario: LRU eviction respects configured capacity
- **WHEN** distinct turn-boundary snapshots exceed the configured cache entry or memory budget
- **THEN** the least-recently-used snapshot is evicted without corrupting any active or remaining cached sessions

### Requirement: ReplaySSM Batched Speculative Verification and Rollback
The engine SHALL support batched speculative verification (`verify_block` with `M = K + 1` tokens in a single forward pass) paired with ReplaySSM input-buffer rollback so that rejecting any draft token at offset `m < K` restores recurrent Mamba-2/GDN-2 states, GQA KV cache length, and Engram history/conv state strictly to the `m + 1` accepted tokens without storing `K` full SSM snapshots.

#### Scenario: Partial draft acceptance matches exact sequential decode
- **WHEN** `verify_block` verifies `K` draft tokens and accepts `m` of them (`0 <= m < K`) plus the bonus token from position `m`
- **THEN** the post-rollback recurrent, KV, and Engram states produce subsequent `fp32` step logits matching an unspeculated sequential decode of the exact same accepted token sequence within `1e-4` relative tolerance

### Requirement: Cascaded Drafter with MoE-Spec Budgeting and Dynamic K Backoff
The speculative decoder SHALL cascade a zero-weight `SuffixDecoding` n-gram/suffix-tree drafter over the active prompt and turn history ahead of an optional `Soft-MTP` sequential draft head fallback, enforce a configurable `MoE-Spec` unique routed-expert union budget (`B = 8..10` for `K >= 3`, always preserving the shared expert), and dynamically back off draft length `K` (`3 -> 2 -> 1`) when rolling acceptance drops below breakeven.

#### Scenario: SuffixDecoding drafts verbatim edits from prompt history
- **WHEN** the model generates tokens matching a repeated code span or tool schema present in the active prompt or turn history
- **THEN** `SuffixDecoding` proposes a multi-token draft block without invoking neural draft weights and advances generation through `verify_block`

#### Scenario: Dynamic K backoff on low acceptance
- **WHEN** rolling speculative acceptance falls below the configured breakeven threshold over a window of verification rounds
- **THEN** the scheduler reduces draft length `K` step-by-step down to `1` and restores higher `K` only when acceptance recovers

### Requirement: Tier 1 Token-Quantum Multi-Session Interleaving
The execution scheduler SHALL interleave active concurrent HTTP/SSE generation sessions on the inference worker in fixed token quanta (`4–8` tokens or one `verify_block` round per quantum), preserving per-session state isolation and preventing head-of-line blocking.

#### Scenario: Concurrent streaming sessions make interleaved progress without cross-contamination
- **WHEN** two or more streaming clients submit distinct prompts simultaneously
- **THEN** all active clients receive interleaved incremental SSE deltas before any single long generation completes, and each client's output matches its isolated single-session output with zero state leakage

### Requirement: Long-Context Soft-MTP Cutoff
The speculative decoder SHALL accept a configurable `--mtp-max-ctx` threshold (default `32768`) and SHALL bypass `Soft-MTP` drafting (`draft_mtp`) whenever the active prompt-plus-generated context length exceeds `mtp_max_ctx`, while keeping zero-weight `SuffixDecoding` active.

#### Scenario: Context above `mtp_max_ctx` skips `draft_mtp` while keeping `SuffixDecoding`
- **WHEN** `history.len() > mtp_max_ctx` and `SpeculativeDecoder::propose` is called
- **THEN** `SuffixDecoding` still proposes matching suffix continuations if present, and when no suffix match exists, `draft_mtp` is NOT called and an empty draft vector is returned

#### Scenario: Context at or below `mtp_max_ctx` retains `Soft-MTP` fallback
- **WHEN** `history.len() <= mtp_max_ctx` and `SuffixDecoding` finds no match
- **THEN** `SpeculativeDecoder::propose` falls back to `engine.draft_mtp`

### Requirement: Greedy Speculative Verification Fast Path
The `Engine` trait SHALL provide `verify_block_greedy(tokens, state, moe_budget)` returning the `M` greedy argmax token IDs alongside the `ReplayBuffer` and `max_active_experts` (with a default fallback to `verify_block` + host argmax), and the speculative decoder SHALL use this fast path when decoding greedily (`temperature <= 1e-5`) without active logit masks or thinking-budget constraints.

#### Scenario: Greedy speculative decode matches unspeculated greedy decode token-for-token
- **WHEN** `SpeculativeDecoder` runs greedy decoding with Soft-MTP or SuffixDecoding drafts via `verify_block_greedy` and `commit_verify_block`
- **THEN** the emitted token sequence is 100% identical to unspeculated greedy decoding (`--spec-max-k 0`) on the same prompt and model weights

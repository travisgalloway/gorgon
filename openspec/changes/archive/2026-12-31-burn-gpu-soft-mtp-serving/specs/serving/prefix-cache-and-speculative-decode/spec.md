## ADDED Requirements

### Requirement: Greedy Speculative Verification Fast Path
The `Engine` trait SHALL provide `verify_block_greedy(tokens, state, moe_budget)` returning the `M` greedy argmax token IDs alongside the `ReplayBuffer` and `max_active_experts` (with a default fallback to `verify_block` + host argmax), and the speculative decoder SHALL use this fast path when decoding greedily (`temperature <= 1e-5`) without active logit masks or thinking-budget constraints.

#### Scenario: Greedy speculative decode matches unspeculated greedy decode token-for-token
- **WHEN** `SpeculativeDecoder` runs greedy decoding with Soft-MTP or SuffixDecoding drafts via `verify_block_greedy` and `commit_verify_block`
- **THEN** the emitted token sequence is 100% identical to unspeculated greedy decoding (`--spec-max-k 0`) on the same prompt and model weights

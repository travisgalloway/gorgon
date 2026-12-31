## MODIFIED Requirements

### Requirement: Cascaded Drafter with MoE-Spec Budgeting and Dynamic K Backoff
The speculative decoder SHALL support a configurable zero-weight n-gram Prompt Lookup proposer (`SuffixDecoding` / `PromptLookupProposer`) over the active prompt and turn history ahead of an optional `Soft-MTP` sequential draft head fallback, enforce a configurable `MoE-Spec` unique routed-expert union budget (`B = 8..10` for `K >= 3`, always preserving the shared expert), and dynamically back off draft length `K` down to `min_k` when rolling acceptance drops below breakeven.

#### Scenario: SuffixDecoding drafts verbatim edits from prompt history
- **WHEN** the model generates tokens whose recent suffix of length in `[prompt_lookup_min, prompt_lookup_max]` matches a repeated code span or tool schema in the active prompt or turn history
- **THEN** `SuffixDecoding` (`PromptLookupProposer`) proposes up to `current_k` continuation tokens without invoking neural draft weights and advances generation through `verify_block` or `verify_block_greedy`

#### Scenario: Dynamic K backoff on low acceptance
- **WHEN** rolling speculative acceptance falls below the configured breakeven threshold over a window of verification rounds
- **THEN** the scheduler reduces draft length `K` step-by-step down to `min_k` and restores higher `K` up to `max_k` only when acceptance recovers

## ADDED Requirements

### Requirement: Configurable Speculative Mode and Prompt Lookup Bounds
The server SHALL expose CLI and configuration controls for speculative decoding mode (`--spec-mode off|pld|pld-then-mtp|mtp-only`, default `pld-then-mtp`), n-gram match bounds (`--prompt-lookup-min`, default `2`; `--prompt-lookup-max`, default `8`), and draft span length (`--spec-max-k` / `--num-speculative-tokens`, supporting `0..=16`), rejecting invalid bounds at startup.

#### Scenario: Standalone PLD mode never invokes neural draft heads
- **WHEN** the server runs with `--spec-mode pld` and no n-gram suffix match exists in history
- **THEN** the speculative decoder returns an empty draft vector, does NOT invoke `draft_mtp` regardless of context length, and allocates no second draft model

#### Scenario: Hybrid cascade preserves `--mtp-max-ctx` cutoff
- **WHEN** the server runs with `--spec-mode pld-then-mtp` (or alias `mtp-fallback`) and no n-gram suffix match exists
- **THEN** the speculative decoder falls back to `draft_mtp` if and only if `mtp_max_ctx > 0` and `history.len() <= mtp_max_ctx`

#### Scenario: Invalid prompt lookup bounds are rejected at startup
- **WHEN** the server is started with `--prompt-lookup-min 0` or `--prompt-lookup-min > --prompt-lookup-max`
- **THEN** startup fails immediately with a clear validation error before loading model weights

#### Scenario: Standalone PLD greedy decode matches unspeculated decode bit-for-bit
- **WHEN** `gorgon-serve` decodes multi-turn code-edit prompts greedily under `--spec-mode pld` with `max_k` in `4..=16` through `verify_block_greedy` and `ReplayBuffer` rollback across Mamba-2, GDN-2, Gated GQA, and Engram layers
- **THEN** the emitted token sequence is 100% identical to `--spec-mode off` on the same prompt and model weights

### Requirement: Speculative Decoding Acceptance and Speedup Telemetry
The scheduler SHALL track per-session speculative decoding counters (`rounds`, `total_emitted`, `suffix_drafted`, `suffix_accepted`, `mtp_drafted`, `mtp_accepted`), compute per-source acceptance rates and mean tokens per round (`tau`), and emit a structured speculative summary telemetry event upon session completion whenever at least one speculative round ran, without altering HTTP/SSE response payloads.

#### Scenario: Session completion emits speculative summary telemetry
- **WHEN** a generation session finishes after executing one or more speculative decode rounds
- **THEN** the scheduler emits a `ServeTelemetryEvent::SpeculativeSummary` containing exact per-source draft/accept counts and `tau`, while HTTP/SSE client payloads remain wire-compatible

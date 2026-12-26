# Delta Specification: serving/prefix-cache-and-speculative-decode

## ADDED Requirements

### Requirement: Long-Context Soft-MTP Cutoff
The speculative decoder SHALL accept a configurable `--mtp-max-ctx` threshold (default `32768`) and SHALL bypass `Soft-MTP` drafting (`draft_mtp`) whenever the active prompt-plus-generated context length exceeds `mtp_max_ctx`, while keeping zero-weight `SuffixDecoding` active.

#### Scenario: Context above `mtp_max_ctx` skips `draft_mtp` while keeping `SuffixDecoding`
- **WHEN** `history.len() > mtp_max_ctx` and `SpeculativeDecoder::propose` is called
- **THEN** `SuffixDecoding` still proposes matching suffix continuations if present, and when no suffix match exists, `draft_mtp` is NOT called and an empty draft vector is returned

#### Scenario: Context at or below `mtp_max_ctx` retains `Soft-MTP` fallback
- **WHEN** `history.len() <= mtp_max_ctx` and `SuffixDecoding` finds no match
- **THEN** `SpeculativeDecoder::propose` falls back to `engine.draft_mtp`

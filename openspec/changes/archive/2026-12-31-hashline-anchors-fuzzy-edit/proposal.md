# Proposal

## Why

Coding agents editing workspace files via exact-match `old_text`/`new_text` frequently fail on stale line numbers, indentation drift, or trailing-whitespace mismatches, burning ReAct turns on `EditNotFound` retries and full-file re-reads. Adding Hashline content-addressed line anchors (`{line_number}:{hash}| {text}`) to `read_file`, atomic bottom-up anchored batch edits to `edit_file`, and a pruned 4-tier unique `old_text`/`new_text` fallback eliminates blind re-reads and fragile exact-byte matching with zero new crate dependencies.

## What Changes

- **Anchored `read_file` output (`harness/crates/gorgon-tools/src/read.rs`)**:
  - Normalize each line before hashing (strip leading UTF-8 BOM on line 1, normalize `CRLF -> LF`, trim trailing horizontal whitespace) and compute a deterministic 4-hex-character SHA-256 prefix using the existing `sha2` crate (zero new dependencies).
  - Assign first-class hashes to blank lines so vertical whitespace remains explicitly addressable.
  - Add `hash: String` to `ReadLine` and format `ReadResult::content` with `{line_number}:{hash}| {text}` (synced with `src/data/tool_sources.py`).
- **Hashline batch edit mode (`harness/crates/gorgon-tools/src/edit.rs`, `error.rs`, `lib.rs`, `gorgon-agent/src/runtime.rs`)**:
  - Extend `EditRequest` to support anchored batch edits (`edits: Option<Vec<LineEdit>>` covering `replace_range`, `insert_after`, and `delete_range`, keyed by `(line_number, hash)`) mutually exclusive with legacy `old_text`/`new_text` mode.
  - Validate all anchors against current file lines before mutating, reject out-of-bounds anchors and overlapping ranges, apply non-overlapping edits bottom-up in a single atomic `NamedTempFile` write, and preserve LF/CRLF line endings and Unix file permissions.
  - Return a fresh compact anchored window around the modified/target region plus updated `total_lines` on *both* successful edits (`EditResult`) and hash-mismatch errors (`ToolError::EditHashMismatch`) so subsequent turns never operate on shifted line numbers.
- **Pruned 4-tier unique `old_text`/`new_text` fallback (`harness/crates/gorgon-tools/src/edit.rs`, `error.rs`, `gorgon-agent/src/runtime.rs`)**:
  - Retain `old_text`/`new_text` for external models and simple edits, cascading strictly unique (`count == 1`) tiers (or all matches when `replace_all: true` on exact/CRLF tiers):
    1. Exact byte match (existing)
    2. Line-ending normalized match (existing)
    3. `LineTrimmed` match (matches trimmed lines uniquely while preserving target indentation)
    4. `IndentationFlexible` match (strips common leading indent delta across matched lines and re-indents `new_text`)
  - On `EditNotFound`, include the closest anchored window from the file in the structured error payload instead of a bare error string.
- **SFT / RLVR contract alignment & living docs (`src/data/tool_sources.py`, `docs/design/04-agent-harness.md`, `docs/feature-matrix.md`, `docs/test-plan.md`)**:
  - Update `native_tool_descriptors()` in `gorgon-tools` and `CODING_AGENT_TOOLS` / `coding_agent_tool_records()` in `src/data/tool_sources.py` so post-training trajectories learn Hashline natively.
  - Preserve the zero-LSP boundary (`registry_excludes_all_live_lsp_primitives`) and update `gorgon-agent` callers/tests so the entire Rust workspace stays green across Linux, macOS, and Windows.

### Scope, Non-Goals, and Affected Issues

- **Affected GitHub issue**: `#596` (`[0.2.0 / Harness] Hashline content-addressed line anchors and fuzzy fallback for gorgon-tools read/edit`).
- **In scope**: `gorgon-tools` (`read`, `edit`, `error`, `lib`), `gorgon-agent` (`runtime.rs` tool dispatch + error envelopes), `src/data/tool_sources.py` (+ `tests/test_tool_sft.py`), and living docs (`docs/design/04-agent-harness.md`, `docs/feature-matrix.md`, `docs/test-plan.md`).
- **Non-goals**:
  - No live LSP integration (`tsserver`, `tsc`, `diagnostics`, etc.).
  - No new external Cargo or Python dependencies (reuses `sha2` already in `gorgon-tools`).
  - No multi-file atomic transactions or fuzzy matching when `replace_all: true` is used on ambiguous matches (tiers 3 and 4 strictly require `count == 1`).
  - No changes to the deprecated Python training harness (`src/train/`).

## Capabilities

### New Capabilities

<!-- None: extends the existing native-tools-and-sandbox capability. -->

### Modified Capabilities

- `harness/native-tools-and-sandbox`: Add Hashline content-addressed line anchors (`{line_number}:{hash}| {text}`) to `read`, atomic bottom-up anchored batch edits with fresh anchored windows on success and mismatch to `edit`, and a pruned 4-tier unique `old_text`/`new_text` fallback with closest anchored window on `EditNotFound`.

## Impact

- **Rust workspace (`harness/`)**: `harness/crates/gorgon-tools/src/{read.rs,edit.rs,error.rs,lib.rs}` and `harness/crates/gorgon-agent/src/runtime.rs` (plus unit/integration tests across Linux, macOS, and Windows; `unsafe_code = "forbid"` preserved; zero new crates).
- **Python SFT data (`src/data/`)**: `src/data/tool_sources.py` (portable above the hardware seam, stdlib only) and `tests/test_tool_sft.py`.
- **Documentation**: `docs/design/04-agent-harness.md`, `docs/feature-matrix.md`, `docs/test-plan.md`.

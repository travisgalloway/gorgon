# Design

## Context

See `proposal.md` for motivation and issue `#596` scope. Currently:
- `harness/crates/gorgon-tools/src/read.rs` returns `ReadLine { line_number, text }` and formats `ReadResult::content` as `"{line_number}: {text}"`.
- `harness/crates/gorgon-tools/src/edit.rs` supports only exact byte matching and CRLF/LF normalized matching on `EditRequest { path, old_text, new_text, replace_all }`, returning `EditResult { path, replacements, line_ending }` and bare `ToolError::EditNotFound { path }` on miss.
- `harness/crates/gorgon-agent/src/runtime.rs` (`exec_edit`) parses `old_text`/`new_text` directly from tool call JSON, enforces SHA-256 read-before-write via `FileReadRegistry`, and maps `ToolError::EditNotFound` / `ToolError::EditAmbiguous` to `FailureMode::EditMatchFailure`.
- `src/data/tool_sources.py` defines `CODING_AGENT_TOOLS` (`view_file`, `edit_file`) and `coding_agent_tool_records()` used for SFT/RLVR post-training trajectories.

Hard constraints:
- Zero new Cargo dependencies (`sha2` is already a direct dependency of `harness/crates/gorgon-tools/Cargo.toml`).
- `unsafe_code = "forbid"` across `harness/`.
- Zero live LSP tools (`registry_excludes_all_live_lsp_primitives` in `harness/crates/gorgon-tools/src/lib.rs`).
- Portable Python seam: `src/data/tool_sources.py` must remain stdlib-only above `src/model/interface.py`.
- Cross-platform parity across Linux, macOS, and Windows (LF/CRLF handling, atomic `NamedTempFile` persistence, `#[cfg(unix)]` permission preservation).

## Goals / Non-Goals

**Goals:**
- Provide deterministic, collision-resistant 4-hex-char line anchors (`{line_number}:{hash}| {text}`) on every `read_file` line (including blank lines) with BOM/CRLF/trailing-whitespace normalization.
- Support atomic bottom-up Hashline batch edits (`replace_range`, `insert_after`, `delete_range`) with up-front validation and overlap rejection.
- Always return a compact anchored context window + `total_lines` on edit success, hash mismatch, and `EditNotFound` so the agent recovers in one turn without full-file re-reads.
- Extend `old_text`/`new_text` with two strictly-unique (`count == 1`) indentation-aware fallback tiers (`LineTrimmed` and `IndentationFlexible`).
- Keep `gorgon-agent`, `gorgon-tools`, and `src/data/tool_sources.py` schema-aligned and backward-compatible for existing callers.

**Non-Goals:**
- Line-level diff patching (unified diff `@@` format) or multi-file atomic transactions.
- Fuzzy matching under `replace_all: true` (tiers 3–4 are strictly unique `count == 1` to prevent unintended edits).
- Live LSP diagnostics or AST-based symbol patching.

## Architecture & Data Flow

```mermaid
flowchart TD
  R["read_file(path, offset, limit)"] --> NORM["Normalize line:<br/>strip UTF-8 BOM (line 1)<br/>CRLF -> LF<br/>trim trailing space/tab"]
  NORM --> HASH["SHA-256 -> 4 lowercase hex chars<br/>(blank lines hashed explicitly)"]
  HASH --> OUT["ReadLine { line_number, hash, text }<br/>content: '{line}:{hash}| {text}'"]

  E["edit_file(EditRequest)"] --> MODE{"edits present?"}
  MODE -- "Yes (Hashline batch)" --> VAL["Validate all (line_number, hash) anchors<br/>& reject overlapping ranges"]
  VAL -- "Mismatch / OOB" --> ERR_MM["Err(ToolError::EditHashMismatch)<br/>+ fresh anchored window"]
  VAL -- "Valid" --> APPLY["Sort descending & apply bottom-up<br/>(replace_range / insert_after / delete_range)"]

  MODE -- "No (old_text / new_text)" --> T1["Tier 1: Exact byte match"]
  T1 -- "miss" --> T2["Tier 2: Line-ending normalized match"]
  T2 -- "miss" --> T3["Tier 3: LineTrimmed (unique count == 1)"]
  T3 -- "miss" --> T4["Tier 4: IndentationFlexible (unique count == 1)"]
  T4 -- "miss" --> ERR_NF["Err(ToolError::EditNotFound)<br/>+ closest anchored window"]
  T1 & T2 & T3 & T4 -- "matched" --> APPLY_TXT["Compute updated content<br/>preserving LF/CRLF"]

  APPLY & APPLY_TXT --> WRITE["Atomic NamedTempFile + sync_all<br/>+ preserve Unix perms + persist"]
  WRITE --> RES["Ok(EditResult)<br/>+ fresh anchored window + total_lines + match_tier"]
```

## Decisions

### 1. Line Normalization & 4-Hex-Char SHA-256 Anchor (`harness/crates/gorgon-tools/src/read.rs`)
- **Decision**: Expose `pub fn line_hash(line: &str, is_first_line: bool) -> String` (or a shared helper in `read.rs` re-used by `edit.rs`):
  - If `is_first_line`, strip a leading `'\u{FEFF}'` (UTF-8 BOM) before hashing (and strip it from the displayed `text` or normalize consistently so `read` and `edit` agree on line 1).
  - Strip trailing `\r` (already handled by `.lines()`, plus explicit `trim_end_matches([' ', '\t', '\r'])`).
  - Hash the normalized UTF-8 bytes with `sha2::Sha256::digest` and take the first 2 bytes formatted as 4 lowercase hex chars (`format!("{:02x}{:02x}", digest[0], digest[1])`).
  - Blank lines (normalized `""`) hash the empty byte slice (`e3b0`) rather than being skipped or assigned a sentinel, giving blank lines first-class anchors.
- **Rationale**: 4 hex chars (`65,536` values) keeps token overhead minimal (`1–2` BPE tokens per line) while reducing accidental same-line-number collision probability to `1.5e-5` (vs `1/256` for 2 hex chars). Reuses `sha2` already in `harness/crates/gorgon-tools/Cargo.toml`.
- **Alternatives considered**: 2 hex chars (`1/256` collision rate too high for stale edits on similar lines); `xxhash`/`blake3` (would add a new crate dependency).

### 2. Anchored Window Helper (`format_anchored_window`)
- **Decision**: Define a shared helper `pub fn format_anchored_window(lines: &[&str], center_start: usize, center_end: usize, radius: usize) -> AnchoredWindow` (default `radius = 5` lines before/after, clamped to `1..=total_lines`) returning:
  - `start_line: usize`, `end_line: usize`, `total_lines: usize`, `content: String` (formatted with `{line_number}:{hash}| {text}`).
- **Rationale**: Reusing one canonical formatter across `read_file`, `EditResult`, `ToolError::EditHashMismatch`, and `ToolError::EditNotFound` guarantees identical anchor formatting everywhere.

### 3. Hashline Batch Edit Schema & Validation (`harness/crates/gorgon-tools/src/edit.rs`, `error.rs`, `lib.rs`)
- **Decision**:
  - Define `LineAnchor { line_number: usize, hash: String }` and tagged enum `LineEdit` (`#[serde(tag = "op", rename_all = "snake_case")]`):
    - `ReplaceRange { start: LineAnchor, end: LineAnchor, new_lines: Vec<String> }` (also accept optional single-line convenience where `end` defaults to `start` if omitted or explicit `start`/`end` pair)
    - `InsertAfter { anchor: LineAnchor, new_lines: Vec<String> }` (note: `line_number == 0` with empty `hash` can optionally insert at BOF for empty files, or require valid anchor for non-empty files; reject invalid/OOB anchors cleanly)
    - `DeleteRange { start: LineAnchor, end: LineAnchor }`
  - Extend `EditRequest` while keeping backward compatibility for struct literals/JSON:
    - `path: String`
    - `#[serde(default)] pub old_text: Option<String>` (or keep `Option<String>` with helper constructors; update workspace callers)
    - `#[serde(default)] pub new_text: Option<String>`
    - `#[serde(default)] pub replace_all: bool`
    - `#[serde(default)] pub edits: Option<Vec<LineEdit>>`
    - Enforce mutual exclusivity: specifying both `edits` and `old_text`/`new_text` (or neither, or empty `edits`) returns `ToolError::InvalidArgument`.
  - Validation before mutation:
    - Verify `1 <= start.line_number <= end.line_number <= total_lines` (and `1 <= anchor.line_number <= total_lines` for `insert_after`).
    - Compare `anchor.hash` (case-insensitive trimmed lowercase hex) against `line_hash(lines[idx], idx == 0)`. On first mismatch, return `ToolError::EditHashMismatch { path, line_number, expected_hash, actual_hash, window }` with a fresh anchored window around `line_number`.
    - Sort normalized edit spans `(start_line, end_line, is_insert_after)` and reject any overlapping ranges (`replace_range`/`delete_range` intersecting another edit's `[start, end]`, or duplicate `insert_after` at the same line) with `ToolError::InvalidArgument`.
  - Application:
    - Apply validated non-overlapping edits strictly bottom-up (descending `start_line`, with `insert_after` at line `L` applied after any range ending `< L` and before any range starting `> L`; an `insert_after` on a line covered by `replace_range`/`delete_range` is rejected as overlapping).
    - Rejoin lines using the file's detected `LineEnding` (`Lf` or `CrLf`) while preserving whether the original file had a trailing newline.
    - Write atomically via `NamedTempFile::new_in(parent)` + `sync_all()` + `set_permissions()` + `persist()`.
- **Rationale**: Bottom-up application guarantees earlier edits never shift line indices of subsequent edits in the batch; atomic `NamedTempFile` guarantees no partial writes on error.

### 4. Pruned 4-Tier Unique `old_text`/`new_text` Fallback (`harness/crates/gorgon-tools/src/edit.rs`)
- **Decision**: Add `pub enum EditMatchTier { Hashline, Exact, LineEndingNormalized, LineTrimmed, IndentationFlexible }` serialized as `snake_case` on `EditResult`:
  1. **Tier 1 (`Exact`)**: Existing exact byte substring match (`replace_all` supported; `count > 1` without `replace_all` returns `EditAmbiguous`).
  2. **Tier 2 (`LineEndingNormalized`)**: Existing CRLF/LF normalized match (`replace_all` supported; `count > 1` without `replace_all` returns `EditAmbiguous`).
  3. **Tier 3 (`LineTrimmed`)**: Split file and `old_text` into lines; scan sliding windows of `old_lines.len()` where every `file_line.trim() == old_line.trim()`. Strictly require `matches.len() == 1` (if `> 1`, return `EditAmbiguous`; if `0`, fall through). Preserve the target's leading indentation on replaced lines by computing the matched first non-empty line's leading whitespace delta (or preserving target indent per line when `new_text` is unindented).
  4. **Tier 4 (`IndentationFlexible`)**: Strip the minimum common leading whitespace (`min_indent`) from non-empty lines of `old_text` and from each sliding window of `old_lines.len()` in the file. Match when dedented lines are equal. Strictly require `matches.len() == 1` (if `> 1`, return `EditAmbiguous`). Re-indent each non-empty line of `new_text` by replacing `new_text`'s common leading whitespace with the matched window's common leading whitespace (preserving relative nested indentation).
  - **Closest anchored window on `EditNotFound`**: When all 4 tiers miss, score sliding windows of length `old_lines.len().clamp(1, total_lines)` by trimmed-line overlap / token-Jaccard similarity (deterministic tie-break by lowest line number), and attach `window: Option<String>` (the closest anchored window) to `ToolError::EditNotFound { path, window }`.
- **Rationale**: Tiers 3–4 resolve the vast majority of real LLM edit failures (indentation drift and trailing whitespace) without risking silent mis-edits because `count == 1` is enforced strictly.

### 5. `EditResult`, `ToolError`, and `gorgon-agent` Integration (`harness/crates/gorgon-agent/src/runtime.rs`)
- **Decision**:
  - Extend `EditResult` with:
    - `total_lines: usize`
    - `match_tier: EditMatchTier`
    - `window: String` (compact anchored window around modified region)
    - `window_start_line: usize`, `window_end_line: usize`
  - Extend `ToolError`:
    - `EditNotFound { path: String, window: Option<String> }`
    - `EditHashMismatch { path: String, line_number: usize, expected_hash: String, actual_hash: String, window: String }`
  - Update `gorgon-agent/src/runtime.rs`:
    - `exec_edit` accepts either `edits` (deserialized to `Vec<LineEdit>`) or `old_text` + `new_text`, preserves `FileReadRegistry` read-before-write & SHA-256 staleness checks, and updates the registry SHA-256 after successful edit.
    - Map `ToolError::EditHashMismatch` to `error_code: "edit_hash_mismatch"`, `FailureMode::EditMatchFailure`, including `window`, `line_number`, `expected_hash`, and `actual_hash` in the JSON tool response.
    - Include `window` in `edit_zero_matches` JSON response when `ToolError::EditNotFound { window: Some(w), .. }` is returned.
    - Update `classify_tool_error` to map `ToolError::EditHashMismatch` to `Some(FailureMode::EditMatchFailure)`.

### 6. SFT / RLVR Schema Alignment (`src/data/tool_sources.py` & `harness/crates/gorgon-tools/src/lib.rs`)
- **Decision**:
  - Update `native_tool_descriptors()` in `harness/crates/gorgon-tools/src/lib.rs` for `read` (document `{line_number}:{hash}| {text}` anchored lines) and `edit` (document `edits` array with `replace_range`/`insert_after`/`delete_range` + `old_text`/`new_text` 4-tier fallback; only `required: ["path"]`).
  - Update `CODING_AGENT_TOOLS` in `src/data/tool_sources.py`:
    - `view_file` description notes `{line_number}:{hash}| {text}` anchored line output.
    - `edit_file` schema supports optional `edits` (Hashline batch ops) alongside `old_str`/`new_str` (keeping `required: ["path"]` so both Hashline and legacy SFT trajectories validate under `validate_call_against_tools`).
    - Update `coding_agent_tool_records()` example #3 (`view_file` response) to show `{line_number}:{hash}| {text}` anchored output, and keep existing test assertions in `tests/test_tool_sft.py` green (plus add Hashline schema assertions).
- **Rationale**: Ensures post-training SFT/RLVR trajectories match the exact runtime wire contract of `gorgon-tools` without breaking existing `coding_agent` or `validate_call_against_tools` tests.

## Risks / Trade-offs

- **Risk**: Existing tests in `gorgon-tools` or `gorgon-agent` assert exact `ReadResult::content` format (`"2: two\n3: three"`) or construct `EditRequest` struct literals with `old_text: String`.
  → **Mitigation**: Update all workspace callers (`gorgon-tools/src/{read.rs,edit.rs}`, `gorgon-agent/src/runtime.rs`, and any integration tests in `gorgon-agent/tests/`) in the same change and verify with `cargo test --workspace`.
- **Risk**: Trailing-newline preservation on `delete_range` or `insert_after` at EOF could accidentally drop or double a trailing newline on CRLF/LF files.
  → **Mitigation**: Record `had_trailing_newline = content.ends_with('\n')` before splitting lines, handle empty-file edge cases explicitly, and cover with unit tests for both LF and CRLF files with and without trailing newlines.
- **Risk**: `EditHashMismatch` or `EditNotFound` window could bloat context if a file has very long lines.
  → **Mitigation**: Clamp anchored windows to `±5` lines around the target/modified region (at most ~11 lines for single-site edits) so token overhead stays bounded.
- **Risk**: Accidental introduction of a forbidden fragment (like `"diagnostic"`) in updated tool descriptions could trip `registry_excludes_all_live_lsp_primitives`.
  → **Mitigation**: Keep descriptions focused on line anchors and edits, and explicitly verify `registry_excludes_all_live_lsp_primitives` in `cargo test -p gorgon-tools`.

## Migration Plan

1. Implement Hashline hashing and anchored `read_file` output in `gorgon-tools/src/read.rs`.
2. Implement `EditError` variants, Hashline batch edits, 4-tier unique fallback, and anchored windows in `gorgon-tools/src/{error.rs,edit.rs,lib.rs}`.
3. Update `gorgon-agent/src/runtime.rs` `exec_edit` and error classification to support both modes and surface anchored windows.
4. Sync `src/data/tool_sources.py` and `tests/test_tool_sft.py`.
5. Update `docs/design/04-agent-harness.md`, `docs/feature-matrix.md`, and `docs/test-plan.md`.
6. Verify with `(cd harness && cargo fmt --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace)` and `.venv/bin/python -m pytest tests/test_tool_sft.py tests/test_import_guard.py`.

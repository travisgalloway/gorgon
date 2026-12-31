# Spec Delta

## MODIFIED Requirements

### Requirement: Native Cross-Platform File Tools (`read`, `edit`, `glob`, `ripgrep`)
The native tools crate SHALL provide pure-Rust implementations of `read`, `edit`, `glob`, and `ripgrep` that operate identically across Linux, macOS, and Windows without invoking `/bin/bash`, `grep`, `sed`, or other host shell binaries.

#### Scenario: Read file with optional line window and truncation metadata
- **WHEN** a caller invokes `read` on a workspace file with optional 1-based `offset` and `limit` line bounds
- **THEN** the tool returns the requested lines with 1-based line numbers, deterministic content-addressed line hashes formatted as `{line_number}:{hash}| {text}`, total line count, and a `truncated` indicator while preserving UTF-8 validation and rejecting binary/non-UTF-8 files with a clear error

#### Scenario: Edit file with exact match uniqueness and atomic replacement
- **WHEN** a caller invokes `edit` with either anchored line edits (`edits`) or `old_text` and `new_text` on an existing file
- **THEN** the tool validates anchors or unique match rules before mutating (supporting exact, CRLF-normalized, and strictly unique indentation-aware fallback tiers, or `replace_all` on exact/CRLF matches), applies changes atomically while preserving existing line endings and Unix permissions, returns a fresh compact anchored window and updated `total_lines`, and leaves the file untouched on any validation or match error

#### Scenario: Glob matching with deterministic workspace-relative POSIX paths
- **WHEN** a caller invokes `glob` with a pattern such as `**/*.rs`
- **THEN** the tool returns matching workspace-relative paths normalized with forward slashes (`/`), sorted deterministically, respecting workspace containment and ignoring escaped symlinks

#### Scenario: Ripgrep content search with regex, file filter, and match cap
- **WHEN** a caller invokes `grep` with a regex pattern, optional glob filter, and `max_matches` cap
- **THEN** the tool searches UTF-8 workspace files natively, returns structured matches containing normalized relative path, 1-based line number, and line text, enforces `max_matches`, and rejects invalid regex syntax with a structured error

## ADDED Requirements

### Requirement: Hashline Content-Addressed Line Anchors
Every line returned by `read` SHALL carry a deterministic lowercase hexadecimal content hash computed from the normalized line (leading UTF-8 BOM stripped on line 1, `CRLF` normalized to `LF`, trailing horizontal whitespace trimmed), including first-class hashes for blank lines, and formatted in text output as `{line_number}:{hash}| {text}`.

#### Scenario: Line hashing normalizes BOM, CRLF, and trailing whitespace deterministically
- **WHEN** two files contain identical logical lines differing only by a leading UTF-8 BOM, `CRLF` vs `LF` endings, or trailing spaces/tabs
- **THEN** `read` produces identical `hash` values for corresponding lines across Linux, macOS, and Windows and formats each line as `{line_number}:{hash}| {text}`

#### Scenario: Blank lines receive first-class content anchors
- **WHEN** `read` returns a file containing empty or whitespace-only lines
- **THEN** every blank line receives a deterministic non-empty `hash` and is formatted as `{line_number}:{hash}| ` so vertical whitespace can be anchored explicitly

### Requirement: Hashline Atomic Batch Line Edits
The `edit` tool SHALL support anchored batch line edits (`replace_range`, `insert_after`, and `delete_range`) keyed by `(line_number, hash)`, validating all anchors and rejecting overlapping ranges before mutating, applying edits bottom-up in one atomic write, and returning a fresh compact anchored window and updated `total_lines` on both success and hash mismatch.

#### Scenario: Non-overlapping anchored batch edits apply atomically bottom-up
- **WHEN** a caller submits multiple non-overlapping `replace_range`, `insert_after`, and `delete_range` edits with valid `(line_number, hash)` anchors
- **THEN** the tool validates all anchors first, applies all edits bottom-up in a single atomic write preserving LF/CRLF endings and Unix permissions, and returns a fresh anchored window around the modified region with updated `total_lines`

#### Scenario: Hash mismatch or overlapping anchored ranges abort without mutation
- **WHEN** any anchor in a batch edit has a mismatched hash, an out-of-bounds line number, or overlaps another edit range in the same request
- **THEN** the tool leaves the file untouched on disk and returns a structured error containing a fresh compact anchored window around the mismatched target region so the caller can retry without re-reading the entire file

### Requirement: Pruned Four-Tier Unique Text Fallback
When `edit` is invoked in `old_text`/`new_text` mode, it SHALL cascade through four match tiers—exact byte match, line-ending normalized match, `LineTrimmed` match preserving target indentation, and `IndentationFlexible` match applying the common leading indent delta—requiring a unique match (`count == 1`) for fuzzy tiers and returning the closest anchored window on `EditNotFound`.

#### Scenario: LineTrimmed and IndentationFlexible tiers resolve unique indentation drift
- **WHEN** a caller invokes `edit` with `old_text` and `new_text` whose exact and CRLF-normalized matches fail but `LineTrimmed` or `IndentationFlexible` matches uniquely (`count == 1`)
- **THEN** the tool applies the replacement while preserving target line indentation (or re-indenting `new_text` by the matched block's common indent delta) and returns the applied match tier plus a fresh anchored window

#### Scenario: Ambiguous fuzzy match is rejected and EditNotFound returns closest anchored window
- **WHEN** `old_text` matches multiple locations in a fuzzy tier or fails all four tiers
- **THEN** the tool leaves the file unmodified, rejecting multi-matches as ambiguous and returning the closest anchored file window on `EditNotFound`

### Requirement: Post-Training Hashline Tool Schema Parity
The native tool descriptors exposed by `gorgon-tools` and the post-training coding-agent tool schemas in `src/data/tool_sources.py` SHALL stay synchronized on Hashline anchor formatting and anchored edit parameters while excluding all live LSP primitives.

#### Scenario: Native and SFT tool schemas advertise Hashline anchors without LSP primitives
- **WHEN** `native_tool_descriptors()` in `gorgon-tools` and `CODING_AGENT_TOOLS` in `src/data/tool_sources.py` are inspected
- **THEN** both document `{line_number}:{hash}| {text}` anchored reads and anchored batch edits alongside `old_text`/`new_text` fallback, and zero registered tool names or descriptions reference live LSP primitives

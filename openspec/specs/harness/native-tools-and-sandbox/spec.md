# native-tools-and-sandbox Specification

## Purpose

Defines the cross-platform Rust native file tools (`read`, `edit`, `glob`, `grep`), workspace-root path/symlink containment, direct Docker/Podman Engine API sandbox transport (Unix socket / Windows named pipe), optional WASI (`wasmtime`) runner, zero-live-LSP invariant, and 3-OS CI gate for `harness/crates/gorgon-tools`.

## Requirements

### Requirement: Workspace-Root Path Containment and Symlink Escape Protection
Every filesystem operation exposed by the native tools crate SHALL resolve paths relative to a configured workspace root and reject any path that escapes the workspace root via parent traversal (`..`), absolute paths outside the root, Windows drive-letter/UNC prefix escapes, or symbolic links pointing outside the workspace root.

#### Scenario: Normal relative path inside workspace is accepted
- **WHEN** a caller requests a file operation on a relative path such as `src/lib.rs` (or `src\lib.rs` on Windows) within an existing workspace root
- **THEN** the tool resolves the canonical path inside the workspace root and executes the operation

#### Scenario: Parent traversal and external absolute paths are rejected
- **WHEN** a caller requests a path containing `..` segments that exit the workspace root (e.g. `../secret.txt`) or an absolute path outside the workspace root
- **THEN** the tool rejects the request with a structured path-containment error without reading or modifying the target

#### Scenario: Symlink targeting outside workspace is rejected
- **WHEN** a symlink inside the workspace points to a file or directory outside the workspace root and a caller attempts to `read`, `edit`, `glob`, or `grep` through it
- **THEN** the tool resolves the canonical target, detects that it lies outside the canonical workspace root, and rejects access (or skips the escaped entry during directory traversal) without leaking outside contents

#### Scenario: Creating a new file validates nearest existing ancestor
- **WHEN** a caller edits or creates a file whose parent directory does not yet exist or whose parent is a symlink escaping the workspace root
- **THEN** the tool canonicalizes the nearest existing ancestor, rejects any ancestor outside the workspace root, and rejects `..` components in the non-existent tail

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

### Requirement: Cross-Platform Docker/Podman Engine API Transport
The container sandbox driver SHALL communicate directly with the Docker/Podman HTTP Engine API over a Unix domain socket on Linux/macOS (defaulting to `/var/run/docker.sock` or `DOCKER_HOST`) and a Windows named pipe (`\\.\pipe\docker_engine` or `DOCKER_HOST`) on Windows, without shelling out to `docker` or `podman` CLI executables.

#### Scenario: Endpoint resolution selects platform-native transport
- **WHEN** the container driver initializes with no explicit endpoint override
- **THEN** it resolves `DOCKER_HOST` when set (`unix://...`, `npipe://...`, `tcp://...`, `http://...`) or defaults to `unix:///var/run/docker.sock` on Unix and `npipe:////./pipe/docker_engine` on Windows

#### Scenario: Container lifecycle requests serialize valid Docker Engine API wire payloads
- **WHEN** the driver prepares container ping, create, start, wait, logs, and remove operations (including read-only workspace/harness bind mounts and network-disabled configuration)
- **THEN** it transmits valid HTTP/1.1 requests over the configured transport, demultiplexes Docker multiplexed stdout/stderr frames (`8`-byte stream header), and maps non-2xx responses to structured sandbox errors

#### Scenario: Missing or unreachable daemon fails cleanly without panicking
- **WHEN** the configured Unix socket or Windows named pipe does not exist or refuses connections
- **THEN** the driver returns a typed transport-unavailable error without invoking any external shell process

### Requirement: Optional WASI Sandbox Execution (`wasi` Feature)
The tools crate SHALL provide a WASI sandbox driver gated behind an optional Cargo feature `wasi` so default workspace builds compile without `wasmtime`, while enabling `--features wasi` compiles and executes sandboxed WASI modules with captured stdout/stderr and bounded execution fuel/timeout across Linux, macOS, and Windows.

#### Scenario: Default build excludes WASI runtime overhead
- **WHEN** the workspace is built or tested with default Cargo features
- **THEN** `gorgon-tools` compiles and passes all non-WASI tests without pulling in `wasmtime`, and attempting to construct a WASI runner reports feature-disabled cleanly if exposed

#### Scenario: WASI feature executes a sandboxed module and captures output
- **WHEN** `gorgon-tools` is built with `--features wasi` and executes a valid WASI module writing to stdout with optional preopened workspace directory and fuel limit
- **THEN** the runner returns the exit code and captured stdout/stderr bytes, and terminates modules that exceed the configured fuel budget with a timeout/fuel-exhausted error

### Requirement: Zero Live LSP Integration in the Rust Harness
The Rust workspace SHALL NOT register, expose, or bundle any live LSP tools (`tsserver`, `tsc`, `lsp_*`, `diagnostics`, `VocabTrie`, `CompletionMasker`), preserving the architectural boundary that LSP runs exclusively in Python/Linux RLVR training.

#### Scenario: Tool registry and schema definitions exclude live LSP tools
- **WHEN** the workspace tool descriptors are inspected
- **THEN** zero tool names match `lsp_*`, `tsserver`, `tsc`, or live diagnostic masking primitives

### Requirement: Three-OS Continuous Integration Gate
The repository CI workflow (`.github/workflows/ci.yml`) SHALL run a `rust-harness` matrix job across `ubuntu-latest`, `macos-latest`, and `windows-latest` with zero `if:` guards, verifying formatting, lint cleanliness, and tests on every pull request and push to `main`.

#### Scenario: 3-OS Rust harness job executes on PR and push without guards
- **WHEN** `.github/workflows/ci.yml` is validated by `tests/test_workflow_triggers.py`
- **THEN** `rust-harness` is present in `PR_PUSH_JOBS`, carries no `if:` guard, declares the exact 3-OS matrix `["ubuntu-latest", "macos-latest", "windows-latest"]`, and runs `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test --workspace`

### Requirement: Workspace-Contained Atomic File Creation (`write`)
The native tools crate SHALL provide a pure-Rust `write` tool that creates or overwrites a UTF-8 file inside the workspace root atomically, validating nearest existing ancestor containment, rejecting parent traversal (`..`) and escaped symlinks, optionally creating missing parent directories inside the workspace, and reporting bytes written and the updated SHA-256 digest.

#### Scenario: Creating a new file in a nested workspace directory succeeds atomically
- **WHEN** a caller invokes `write` with a workspace-relative path such as `src/new_module/helper.rs` and UTF-8 content
- **THEN** the tool validates ancestor containment inside the workspace root, creates intermediate workspace directories as needed, writes the file atomically, and returns normalized POSIX relative path, byte count, and SHA-256 digest

#### Scenario: Writing outside workspace root or through an escaped symlink is rejected
- **WHEN** a caller invokes `write` targeting `../escape.txt`, an external absolute path, or a path whose parent directory is a symlink pointing outside the workspace root
- **THEN** the tool rejects the request with a structured path-containment error without creating directories or writing any file

### Requirement: Bounded Cross-Platform Sandboxed Command Execution (`run_command`)
The native tools crate SHALL expose a pluggable, cross-platform sandboxed command execution contract supporting Docker/Podman container execution, optional WASI execution, and bounded workspace-contained command execution with strict wall-clock timeouts, captured stdout/stderr truncation bounds, and guaranteed child/container cleanup on timeout across Linux, macOS, and Windows.

#### Scenario: Command within timeout returns exit code and bounded output
- **WHEN** a caller executes a workspace command with a configured timeout and output byte limit and the command exits normally
- **THEN** the executor returns the process exit code, captured stdout/stderr (with explicit truncation metadata when exceeding byte caps), and elapsed wall time

#### Scenario: Stalled command exceeding timeout is terminated and cleaned up
- **WHEN** a sandboxed command runs past its configured wall-clock timeout
- **THEN** the executor terminates the child process or force-removes the container, releases associated worker resources, and returns a structured timeout error without hanging the caller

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

## ADDED Requirements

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

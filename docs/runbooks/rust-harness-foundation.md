# Rust Harness Foundation (`harness/`) — Developer & Integrator Workflows

[← Usage Guide](../usage.md) | [Rust Agent & CLI Runbook](rust-agent-cli.md) | [Rust Tokenizer & Packer Runbook](rust-tokenizer-packer.md) | [Stateful Model Server Runbook](stateful-model-server.md) | [Formal Verification Runbook](formal-verification.md) | [Design Spec](../design/20-cross-platform-harness.md) | [Feature Matrix](../feature-matrix.md) | [Test Plan](../test-plan.md)

This guide documents developer and integrator workflows for Gorgon's cross-platform Rust workspace (`harness/`), which runs identically on **Linux**, **macOS**, and **Windows** with `#![forbid(unsafe_code)]` enforced workspace-wide (`harness/Cargo.toml`).

The workspace provides two foundation crates (covered below) plus the standalone coding-agent runtime and CLI binary (see [Rust Coding Agent & `gorgon` CLI Runbook](rust-agent-cli.md)):

- **`gorgon-tools`** (`harness/crates/gorgon-tools/`): Pure-Rust workspace-contained file tools (`read`, `edit`, `glob`, `grep`), direct Docker/Podman Engine HTTP/1.1 API sandbox transport (Unix socket / Windows named pipe / `DOCKER_HOST`), and an optional Wasmtime WASI sandbox gated behind `--features wasi`.
- **`gorgon-client`** (`harness/crates/gorgon-client/`): Wire-compatible HTTP/SSE client for `src/serve/server.py`, incremental `<tool_call>` parser and schema/MCP validator, generic LRU `RewindTree<T>`, and a stateless OpenAI-compatible `/v1/chat/completions` fallback client.
- **`gorgon-agent`** & **`gorgon-cli`** (`harness/crates/gorgon-agent/`, `harness/crates/gorgon-cli/`): Multi-turn ReAct runtime, SHA-256 read-before-write safety gate, anti-spin circuit breaker, staged compaction, capability-adaptive planning, turn-boundary rewind-on-failure, headless benchmark runner, and `gorgon` CLI (`run`, `repl`, `benchmark`) — see [Rust Coding Agent & `gorgon` CLI Runbook](rust-agent-cli.md).
- **`gorgon-tok`** (`harness/crates/gorgon-tok/`): Cross-platform byte-level BPE tokenizer, pure-Rust Snappy/uncompressed Parquet reader, integer-only SplitMix64 FIM transformer, `uint16` shard / repo-DAG packer, and `gorgon-tokenize` CLI (`train`, `encode`, `decode`, `pack`, `stats`) — see [Rust BPE Tokenizer & Shard Packer Runbook](rust-tokenizer-packer.md).

> **Hard architectural boundary (Zero Live LSP):** `harness/` intentionally exposes **zero** live LSP tools (`tsserver`, `tsc`, `lsp_*`, `diagnostics`, `VocabTrie`, `CompletionMasker`). `gorgon_tools::native_tool_descriptors()` registers only `read`, `edit`, `glob`, and `grep`. LSP verification remains strictly in Python/Linux RLVR training (`src/lsp/`).

```mermaid
flowchart LR
    subgraph Harness["Rust Workspace (harness/)"]
        Client["gorgon-client\nStatefulModelClient · OpenAiCompatClient\nIncrementalToolCallParser · RewindTree<T>"]
        Tools["gorgon-tools\nWorkspaceRoot · read/edit/glob/grep\nDockerSandboxClient · WasiSandboxRunner"]
    end

    Server["Python Model Server\nsrc/serve/server.py\n(/v1/sessions · SSE · snapshot/rewind)"]
    OpenAI["OpenAI-Compatible Server\n(/v1/chat/completions)"]
    Engine["Docker / Podman Engine API\n(unix:// · npipe:// · DOCKER_HOST)"]
    Wasi["Wasmtime WASI Runtime\n(--features wasi, fuel-metered)"]

    Client -->|"HTTP/SSE (primary)"| Server
    Client -->|"HTTP/SSE (fallback)"| OpenAI
    Tools -->|"HTTP/1.1 over socket/pipe"| Engine
    Tools -.->|"optional feature"| Wasi
```

---

## Workflow 1: Building, Linting, and Testing `harness/` Locally (macOS / Linux / Windows)

### Goal / When to use
Validate formatting, clippy lint cleanliness, default tests, and optional WASI sandbox tests locally before pushing. These commands mirror the 3-OS `rust-harness` matrix job in `.github/workflows/ci.yml` (`ubuntu-latest`, `macos-latest`, `windows-latest`).

### Prerequisites
- Stable Rust toolchain (`rustup` with `rustfmt` and `clippy` components).
- No Docker daemon is required for unit/wire tests (container tests use local mock HTTP/1.1 listeners).

### Step-by-step workflow

Run from the `harness/` directory (same commands on macOS, Linux, and Windows PowerShell/cmd):

```bash
cd harness

# 1. Check formatting
cargo fmt --check

# 2. Lint all crates and test targets with warnings denied (unsafe_code = "forbid")
cargo clippy --workspace --all-targets -- -D warnings

# 3. Run default workspace tests (excludes wasmtime/Cranelift build overhead)
cargo test --workspace

# 4. Run optional Wasmtime WASI sandbox tests
cargo test -p gorgon-tools --features wasi
```

To iterate on a single crate or test filter:

```bash
cargo test -p gorgon-tools path::tests
cargo test -p gorgon-client tool_call::tests
```

### Expected outcome
- Default `cargo test --workspace` compiles **without** `wasmtime` / `wasmtime-wasi` and verifies that `WasiSandboxRunner::new()` returns `Err(ToolError::FeatureDisabled("wasi"))`.
- `cargo test -p gorgon-tools --features wasi` compiles `wasmtime` + `wasmtime-wasi`, executes a real WASI Preview 1 module capturing stdout/stderr and fuel usage, and verifies infinite-loop termination via `ToolError::SandboxTimeout`.
- For running bounded Kani model-checking proofs (`cargo kani -p gorgon-tools` / `gorgon-client`) and Quint/Apalache stateful-protocol verification, see the [Formal Verification Runbook](formal-verification.md).

---

## Workflow 2: Workspace-Contained Native File Tools (`gorgon-tools`)

### Goal / When to use
Read, atomically edit, glob, and regex-search files inside a user workspace across Linux, macOS, and Windows without invoking host shell binaries (`/bin/bash`, `grep`, `sed`).

### Key API symbols
- Containment: `WorkspaceRoot::{new, root, resolve_existing, resolve_for_write, to_relative_posix}`, `normalize_verbatim_prefix`
- Tools: `read_file` (`ReadRequest`, `ReadResult`, `ReadLine`), `edit_file` (`EditRequest`, `EditResult`, `LineEnding`), `glob_files` (`GlobRequest`, `GlobResult`), `grep_files` (`GrepRequest`, `GrepResult`, `GrepMatch`)
- Schema descriptors: `native_tool_descriptors() -> Vec<ToolDescriptor>`

### Step-by-step workflow

```rust
use gorgon_tools::{
    edit_file, glob_files, grep_files, read_file, EditRequest, GlobRequest, GrepRequest,
    ReadRequest, WorkspaceRoot,
};

// 1. Anchor all operations to a canonicalized workspace directory
let ws = WorkspaceRoot::new("/path/to/repo")?;

// 2. Discover files (deterministic sorted POSIX relative paths; skips escaping symlinks)
let rust_files = glob_files(&ws, &GlobRequest {
    pattern: "**/*.rs".to_string(),
    base_dir: Some("src".to_string()),
    max_results: Some(100),
})?;

// 3. Search UTF-8 files natively (skips binary/non-UTF-8 files and escaped symlinks)
let hits = grep_files(&ws, &GrepRequest {
    pattern: r"pub fn \w+".to_string(),
    glob: Some("**/*.rs".to_string()),
    base_dir: None,
    max_matches: Some(50),
    case_insensitive: false,
})?;

// 4. Read a 1-based line window with truncation metadata
let page = read_file(&ws, &ReadRequest {
    path: "src/lib.rs".to_string(),
    offset: Some(1),
    limit: Some(80),
})?;
// page.content -> "1: ...\n2: ...", page.truncated -> bool

// 5. Atomic exact-match edit preserving LF or CRLF line endings
let edited = edit_file(&ws, &EditRequest {
    path: "src/lib.rs".to_string(),
    old_text: "fn old_name()".to_string(),
    new_text: "fn new_name()".to_string(),
    replace_all: false, // requires unique match unless true
})?;
```

### Containment guarantees
- **Parent traversal & absolute escapes:** `../secret.txt`, external absolute paths, and Windows drive-letter/UNC prefixes (`C:\...`, `\\server\share\...`, `\\?\...`) return `ToolError::PathContainment`.
- **Symlinks & dangling symlinks:** `resolve_existing` and `resolve_for_write` canonicalize targets (and recursively follow dangling symlinks up to 40 hops) so any symlink escaping `ws.root()` returns `ToolError::PathContainment` and cyclic symlinks return `ToolError::InvalidPath`.
- **Atomic edits:** `edit_file` writes to a `NamedTempFile` in the target's parent directory, calls `sync_all()`, and atomically persists it; zero-match (`EditNotFound`) or multi-match (`EditAmbiguous`) errors leave the file untouched.

---

## Workflow 3: Sandboxed Execution (`DockerSandboxClient` & Optional `WasiSandboxRunner`)

### Goal / When to use
Execute untrusted build/test commands inside an isolated container directly over the Docker/Podman Engine HTTP/1.1 API (zero `docker`/`podman` CLI subprocesses), or run lightweight fuel-metered WASI Preview 1 modules in-process when built with `--features wasi`.

### Option A: Docker / Podman Engine API (`DockerSandboxClient`)

#### Transport resolution (`DockerEndpoint`)
`DockerEndpoint::from_env_or_default()` inspects `DOCKER_HOST` first, falling back to `DockerEndpoint::platform_default()`:

| Platform / Env | Resolved `DockerEndpoint` | Default / Example |
|---|---|---|
| Linux / macOS (default) | `DockerEndpoint::UnixSocket` | `/var/run/docker.sock` (`DEFAULT_UNIX_SOCKET`) |
| Windows (default) | `DockerEndpoint::NamedPipe` | `\\.\pipe\docker_engine` (`DEFAULT_WINDOWS_PIPE`) |
| `DOCKER_HOST=unix:///...` | `DockerEndpoint::UnixSocket` | e.g. rootless Podman `unix:///run/user/1000/podman/podman.sock` |
| `DOCKER_HOST=npipe://...` | `DockerEndpoint::NamedPipe` | e.g. `npipe:////./pipe/docker_engine` |
| `DOCKER_HOST=tcp://...` or `http://...` | `DockerEndpoint::Tcp` | e.g. `tcp://127.0.0.1:2375` |

#### Running an ephemeral sandboxed command

```rust
use std::path::PathBuf;
use gorgon_tools::{DockerSandboxClient, ExecSpec, MountMode, MountSpec};

let docker = DockerSandboxClient::from_env()?;
docker.ping().await?; // GET /_ping

let result = docker.run(&ExecSpec {
    image: "alpine:3.20".to_string(),
    cmd: vec!["sh".into(), "-c".into(), "ls -la /workspace".into()],
    working_dir: Some("/workspace".to_string()),
    env: vec!["CI=1".to_string()],
    mounts: vec![MountSpec {
        host_path: PathBuf::from("/abs/path/to/workspace"),
        container_path: "/workspace".to_string(),
        mode: MountMode::ReadOnly, // formats as host:container:ro
    }],
    network_disabled: true, // sets NetworkDisabled=true and HostConfig.NetworkMode="none"
    timeout: None, // optional Duration; container is force-removed on timeout
}).await?;
// result.exit_code, result.stdout, result.stderr (demultiplexed from 8-byte Docker stream frames)
```

`DockerSandboxClient::run` executes `create_container` → `start_container` → `wait_container` → `container_logs` (demultiplexed via `demux_docker_stream`) and always attempts `remove_container(id, true)` on cleanup so containers are not leaked on failure.

### Option B: Optional Wasmtime WASI Sandbox (`--features wasi`)

Enable the `wasi` feature on `gorgon-tools` (`gorgon-tools = { path = "...", features = ["wasi"] }` or `cargo test -p gorgon-tools --features wasi`):

```rust
use std::path::PathBuf;
use gorgon_tools::{WasiExecSpec, WasiSandboxRunner};

let runner = WasiSandboxRunner::new()?;
let res = runner.run(&WasiExecSpec {
    wasm_bytes,                         // compiled .wasm binary or .wat text bytes
    args: vec!["tool".to_string()],
    fuel_limit: 100_000,                // traps with ToolError::SandboxTimeout if exceeded
    preopen_dir: Some(PathBuf::from("/path/to/workspace")), // mounted read-only at /workspace
})?;
// res.exit_code, res.stdout, res.stderr (each capped at 1 MiB), res.fuel_consumed
```

---

## Workflow 4: Streaming & Turn-Boundary Rewind Against `src/serve/server.py` (`gorgon-client`)

### Goal / When to use
Connect a Rust agent loop to Gorgon's stateful Python model server (`python -m src.serve.server`) for persistent SSM + hybrid KV sessions, real-time SSE token streaming, and $O(1)$ server-side `snapshot` / `rewind`.

### Prerequisites
Start the stateful model server (see [Stateful Model Server Runbook](stateful-model-server.md) for all flags):

```bash
.venv/bin/python -m src.serve.server \
  --config config/toy.yaml --byte-fallback \
  --host 127.0.0.1 --port 8080 --max-concurrent 8 --rewind-depth 32
```

### Step-by-step workflow

```rust
use futures_util::StreamExt;
use gorgon_client::{
    CreateSessionRequest, RewindTarget, StatefulModelClient, StreamEvent, StreamRequest,
};

let client = StatefulModelClient::new("http://127.0.0.1:8080")?;

// 1. Discover server capabilities (vocab_size, max_ctx, supports_rewind, lsp_masking == false)
let info = client.model_info().await?;

// 2. Allocate a persistent session
let session = client.create_session(&CreateSessionRequest {
    session_id: Some("agent-1".to_string()),
    rewind_depth: Some(16),
}).await?;

// 3. Stream Turn 1 (mutually exclusive: StreamRequest::from_token_ids OR from_prompt)
let mut req = StreamRequest::from_prompt("hello");
req.max_new_tokens = Some(32);
req.temperature = Some(0.0);

let mut stream = client.stream_session(&session.session_id, &req).await?;
while let Some(event) = stream.next().await {
    match event? {
        StreamEvent::Token { token_id, text, index } => { /* stream delta */ }
        StreamEvent::Done { generated_tokens, finish_reason, prefill_used, .. } => { /* done */ }
        StreamEvent::Error { code, message } => { /* mid-stream server error */ }
    }
}

// 4. Snapshot at turn boundary, explore a branch, then rewind in O(1)
let snap1 = client.snapshot_session(&session.session_id).await?;
// ... run Turn 2 ...
let rewound = client
    .rewind_session(&session.session_id, RewindTarget::SnapshotId(snap1.snapshot_id))
    .await?;
// Or relative hop: RewindTarget::Turns(1)

// 5. Release session when finished
client.delete_session(&session.session_id).await?;
```

Compile-time / pre-flight safety:
- `StreamInput` is an enum (`TokenIds(Vec<u32>)` | `Prompt(String)`), making it impossible to send both or neither. `StreamRequest::validate()` checks non-empty inputs and sampling bounds (`temperature >= 0.0`, `top_k >= 1`, `top_p in (0.0, 1.0]`, `repetition_penalty >= 1.0`, `no_repeat_ngram_size >= 1`) before any network I/O.
- `RewindTarget` is an enum (`SnapshotId(u64)` | `Turns(usize)`), and `RewindTarget::validate()` rejects `Turns(0)` locally before sending HTTP.

---

## Workflow 5: Incremental `<tool_call>` Parsing, `RewindTree<T>`, and `OpenAiCompatClient` Fallback

### 5a. Parsing and validating streamed `<tool_call>` blocks

Feed each `StreamEvent::Token { text, .. }` delta into `IncrementalToolCallParser`. It holds back only partial `<tool_call>` tag prefixes across chunk boundaries, ignores `</tool_call>` inside JSON string literals, and emits prose (`ToolStreamEvent::TextDelta`) and parsed calls (`ToolStreamEvent::ToolCall`):

```rust
use gorgon_client::{
    is_mcp_tool_name, parse_mcp_tool_name, validate_call_against_tools,
    IncrementalToolCallParser, ToolSchema, ToolStreamEvent,
};

let mut parser = IncrementalToolCallParser::new();
for delta in token_deltas {
    for ev in parser.push(&delta)? {
        match ev {
            ToolStreamEvent::TextDelta(prose) => { /* display prose or <think>...</think> */ }
            ToolStreamEvent::ToolCall(call) => {
                // Validate against declared schemas (mirrors src/data/tool_sources.py)
                let validation = validate_call_against_tools(&call, &declared_tools);
                if validation.is_error {
                    // Feed serialized SchemaValidationResult back to the model for recovery
                    // error_code: "unknown_tool" | "invalid_arguments" | "missing_required_parameters"
                }
                if call.name.starts_with("mcp__") {
                    let (server, tool) = parse_mcp_tool_name(&call.name)?;
                    debug_assert!(is_mcp_tool_name(&call.name));
                }
            }
        }
    }
}
// Flush remaining prose or error on an unclosed <tool_call> block
for ev in parser.finish()? { /* ... */ }
```

For non-streaming responses, use `parse_tool_calls(text) -> Result<(String, Vec<ToolCall>), ClientError>`.

### 5b. Client-side LRU turn-boundary branching (`RewindTree<T>`)

`RewindTree<T>` mirrors `src/serve/rewind.py` semantics for tracking either server `snapshot_id` + turn metadata or local message-history prefixes:

```rust
use gorgon_client::RewindTree;

let mut tree = RewindTree::new(32)?; // max_depth >= 1
let n0 = tree.commit("turn-0");
let n1 = tree.commit("turn-1");
let _n2 = tree.commit("turn-2a");

// Rewind to n1 and fork a new branch (n1.children() == [n2, n3])
let payload = tree.rewind(n1)?;
let n3 = tree.commit("turn-2b");

// Or rewind k ancestor hops (validates k >= 1 and available depth without mutating current())
let (restored_id, restored_payload) = tree.rewind_turns(1)?;
```

When commits exceed `max_depth`, the least-recently-used non-current node is evicted and its children are reparented onto its parent so deeper branches remain reachable.

### 5c. Stateless OpenAI-compatible fallback (`OpenAiCompatClient`)

When connecting to a standard `/v1/chat/completions` server without Gorgon's stateful `/v1/sessions` seam, `OpenAiCompatClient` manages conversation history locally and backs `snapshot()` / `rewind_to(id)` / `rewind_turns(k)` with an internal `RewindTree<Vec<ChatMessage>>`:

```rust
use gorgon_client::OpenAiCompatClient;

let mut fallback = OpenAiCompatClient::new(
    "http://127.0.0.1:8000",
    "gorgon-code",
    std::env::var("OPENAI_API_KEY").ok(),
    32, // max_rewind_depth
)?;
fallback.push_message("system", "You are a concise coding assistant.");

let turn1 = fallback
    .send_user_message("Inspect src/lib.rs", Some(256), Some(0.0), |chunk| {
        if let Some(text) = &chunk.content_delta {
            print!("{text}");
        }
    })
    .await?;

let snap = fallback.snapshot();
let _branch_a = fallback.send_user_message("Try approach A", Some(256), Some(0.0), |_| {}).await?;

// Truncate local history back to Turn 1 before trying Branch B
fallback.rewind_to(snap)?;
let _branch_b = fallback.send_user_message("Try approach B", Some(256), Some(0.0), |_| {}).await?;
```

---

## Reference: Common Errors & Recovery

### `gorgon-tools` (`ToolError`)

| Error Variant | Common Trigger | Recovery |
|---|---|---|
| `ToolError::PathContainment` | `..` traversal escaping workspace, external absolute path, Windows drive/UNC prefix (`C:\...`, `\\server\...`), or symlink / dangling symlink pointing outside `WorkspaceRoot` | Pass a workspace-relative path inside `ws.root()`; replace escaping symlinks or operate only on files inside the workspace. |
| `ToolError::InvalidPath` | NUL byte in path, symlink loop (`ELOOP` / Windows error `1921` / >40 hops), workspace root not a directory, or target is not a regular file | Remove the cyclic symlink or target a valid regular file path. |
| `ToolError::InvalidUtf8` | `read_file` or `edit_file` called on a binary file (contains NUL byte or invalid UTF-8) | Skip binary assets or inspect them via an appropriate tool; `grep_files` skips binary files automatically. |
| `ToolError::EditNotFound` / `EditAmbiguous` | `old_text` matched 0 times, or matched >1 times with `replace_all: false` | File is untouched. Re-read the target lines for exact context, or set `replace_all: true` when replacing every occurrence is intentional. |
| `ToolError::InvalidPattern` | Empty or syntactically invalid regex / glob pattern | Fix the regex or glob syntax and retry. |
| `ToolError::SandboxUnavailable` | Docker/Podman Unix socket (`/var/run/docker.sock`) or Windows named pipe (`\\.\pipe\docker_engine`) missing or refused connection | Start Docker Desktop / Podman daemon, or set `DOCKER_HOST` (`unix://...`, `npipe://...`, `tcp://...`, `http://...`) to the active socket/pipe. |
| `ToolError::SandboxError` | Non-2xx Docker Engine API HTTP response (e.g. missing image `404`), truncated 8-byte log frame, or WASI trap/instantiation failure | Pull the requested container image, check container permissions/mounts, or inspect the WASI module's `_start` export. |
| `ToolError::SandboxTimeout` | Container execution exceeded `ExecSpec::timeout` (container is force-removed before returning) or WASI module exhausted `WasiExecSpec::fuel_limit` (`Trap::OutOfFuel`) | Fix infinite loops in the guest command/module or raise `timeout` / `fuel_limit` for legitimate compute-heavy runs. |
| `ToolError::FeatureDisabled("wasi")` | `WasiSandboxRunner::new()` called without `--features wasi` | Rebuild or test with `cargo test -p gorgon-tools --features wasi` (or enable the `wasi` feature in `Cargo.toml`). |

### `gorgon-client` (`ClientError`)

| Error Variant | Common Trigger | Recovery |
|---|---|---|
| `ClientError::InvalidRequest` | Empty `base_url`, invalid `session_id` (empty or contains `/`), empty `token_ids`/`prompt`, out-of-range sampling params, or `RewindTarget::Turns(0)` | Caught locally before network I/O. Fix the request parameters and retry. |
| `ClientError::ServerError { status: 400, code, .. }` | `invalid_request` (e.g. `prompt` sent to a server without `--tokenizer`/`--byte-fallback`), `rewind_disabled` (`rewind_depth=0`), or `invalid_rewind` | Check `code` and `message`; use `token_ids` if no tokenizer is configured, or create a session with `rewind_depth >= 1`. |
| `ClientError::ServerError { status: 404, code, .. }` | `session_not_found` (deleted or LRU-evicted session) or `snapshot_not_found` (evicted `snapshot_id`) | Recreate the session via `create_session`, or rewind to an ID present in `SnapshotResponse::retained_snapshots`. |
| `ClientError::ServerError { status: 409, code, .. }` | `session_already_exists` on `create_session` with a duplicate `session_id` | Reuse the active session, call `delete_session` first, or omit `session_id` to auto-generate a UUID. |
| `StreamEvent::Error` / `ClientError::StreamError` | Mid-stream SSE `event: error` frame from the model server (emitted as `StreamEvent::Error { code, message }` to stream callbacks; `ClientError::StreamError` is a convenience variant for callers converting stream error events into `ClientError`) | Inspect `code`/`message` and server `stderr` logs; rewind to the last valid snapshot before retrying. |
| `ClientError::ToolCallParse` | Malformed JSON inside `<tool_call>`, missing `"name"`/`"arguments"`, unclosed `<tool_call>` at EOF, or invalid `mcp__<server>__<tool>` format | Return a structured error message to the model (or rewind the turn) so it retries with valid `<tool_call>` JSON. |
| `ClientError::SnapshotNotFound` / `InvalidRewind` | Client-side `RewindTree` target was LRU-evicted, `max_depth < 1`, `turns == 0`, or `turns` exceeds retained ancestor depth | Inspect `tree.retained_ids()` and rewind to a retained ID or fewer hops; failed rewinds leave `tree.current()` unchanged. |

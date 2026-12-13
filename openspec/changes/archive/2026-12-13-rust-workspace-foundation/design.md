# Design

## Context

Phase 1 (`#465`, `HARNESS-1`) shipped the portable Python stateful model server seam (`src/serve/server.py`) exposing 5 core HTTP/SSE endpoints (`/v1/model/info`, `/v1/sessions`, `/v1/sessions/{id}/stream`, `/v1/sessions/{id}/snapshot`, `/v1/sessions/{id}/rewind`, plus `DELETE /v1/sessions/{id}`) with zero live LSP logit masking. See `proposal.md` for motivation and scope.

This change (`#466`, `HARNESS-2`) establishes the cross-platform Rust workspace (`harness/`) with two foundational library crates — `monica-tools` and `monica-client` — and adds a 3-OS CI matrix (`ubuntu-latest`, `macos-latest`, `windows-latest`) to `.github/workflows/ci.yml`.

Hard constraints from `AGENTS.md` and `docs/design/20-cross-platform-harness.md`:
- Must compile and pass `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test --workspace` on Linux, macOS, and Windows.
- Zero live LSP tools or logit masking in the Rust workspace (`src/lsp/` stays strictly in Python/Linux RLVR).
- `.github/workflows/ci.yml` jobs MUST NOT carry `if:` guards (`tests/test_workflow_triggers.py::test_no_ci_job_can_be_skipped_on_pull_request`).
- No modifications to Python's `ModelInterface` hardware seam (`src/model/`, `src/serve/`, `tests/test_import_guard.py`).

## Goals / Non-Goals

**Goals:**
- Provide a clean, idiomatic Rust 2021 workspace (`harness/Cargo.toml`) with `monica-tools` and `monica-client` library crates ready for Phase 3 (`monica-agent`, `#467`).
- Guarantee path-containment and symlink-escape safety across POSIX and Windows path models in `monica-tools`.
- Talk directly to Docker/Podman Engine HTTP APIs over Unix domain sockets (Linux/macOS) and Windows named pipes (Windows) without CLI subprocesses, plus optional `wasmtime` WASI execution behind `--features wasi`.
- Guarantee exact wire compatibility with `src/serve/server.py` (JSON schemas, SSE event types, structured error envelopes) alongside a stateless OpenAI `/v1/chat/completions` fallback in `monica-client`.
- Keep CI fast and deterministic: hermetic tests only (no live Docker daemon or external network required), and `rust-harness` timeout (`15` min) well below the 20-minute PR ceiling.

**Non-Goals:**
- Agent loop, context compaction, planning, or CLI binary (`monica-agent`, `#467`).
- Native Rust BPE tokenizer (`monica-tok`, `#468`).
- Retiring Python `src/agent/` or Swift `swift/Sources/MonicaLSP/`.

## Architecture

```mermaid
flowchart TB
    subgraph WS["harness/ (Rust Cargo Workspace)"]
        subgraph TOOLS["monica-tools"]
            PATH["path.rs (WorkspaceRoot containment + symlink guard)"]
            FS["fs.rs (native read / edit / glob / ripgrep)"]
            DOCKER["sandbox/docker.rs (Engine HTTP API: Unix socket / Windows named pipe)"]
            WASI["sandbox/wasi.rs (feature = 'wasi', wasmtime runner)"]
            FS --> PATH
            DOCKER --> PATH
        end

        subgraph CLIENT["monica-client"]
            SSE["sse.rs (incremental SSE frame decoder)"]
            STATEFUL["stateful.rs (Gorgon /v1/sessions HTTP+SSE client)"]
            OAI["openai.rs (stateless /v1/chat/completions fallback)"]
            TC["tool_call.rs (<tool_call> parser + MCP/schema validator)"]
            REWIND["rewind.rs (generic LRU RewindTree<T>)"]
            STATEFUL --> SSE
            STATEFUL --> REWIND
            OAI --> SSE
            OAI --> REWIND
        end
    end

    subgraph UPSTREAM["Model Servers & Container Engines"]
        PY["src/serve/server.py (Stateful HTTP/SSE Seam)"]
        OAISRV["OpenAI-Compat Server (/v1/chat/completions)"]
        ENG["Docker / Podman Engine (Unix sock / Windows npipe)"]
    end

    STATEFUL -- "HTTP/1.1 + SSE" --> PY
    OAI -- "HTTP/1.1 + SSE" --> OAISRV
    DOCKER -- "HTTP/1.1 over UDS / Named Pipe" --> ENG
```

## Workspace & File Layout

```
harness/
├── Cargo.toml                         # workspace resolver = "2", shared workspace deps & lints
├── Cargo.lock                         # committed lockfile for reproducible 3-OS CI
└── crates/
    ├── monica-tools/
    │   ├── Cargo.toml                 # optional feature `wasi = ["dep:wasmtime", "dep:wasmtime-wasi"]`
    │   └── src/
    │       ├── lib.rs                 # public API exports + zero-LSP tool registry descriptors
    │       ├── error.rs               # typed ToolError (thiserror)
    │       ├── path.rs                # WorkspaceRoot containment, canonicalization, symlink guard
    │       ├── read.rs                # native line-windowed UTF-8 file reader
    │       ├── edit.rs                # exact-match / replace_all atomic file editor
    │       ├── glob.rs                # cross-platform glob walker (normalized '/' output)
    │       ├── grep.rs                # native regex content search (regex + walkdir/ignore)
    │       └── sandbox/
    │           ├── mod.rs             # SandboxDriver trait, ExecSpec, ExecResult
    │           ├── docker.rs          # Docker/Podman HTTP/1.1 over UDS (Unix) & Named Pipe (Windows)
    │           └── wasi.rs            # #[cfg(feature = "wasi")] wasmtime + wasmtime-wasi runner
    └── monica-client/
        ├── Cargo.toml
        └── src/
            ├── lib.rs                 # public API exports
            ├── error.rs               # typed ClientError (HTTP, ServerErrorEnvelope, SSE, Parse, Rewind)
            ├── protocol.rs            # serde wire structs matching src/serve/server.py verbatim
            ├── sse.rs                 # streaming byte-chunk SSE parser (LF/CRLF, split chunks, comments)
            ├── rewind.rs              # LRU RewindTree<T> mirroring src/serve/rewind.py
            ├── tool_call.rs           # incremental <tool_call> parser + MCP/schema validator
            ├── stateful.rs            # StatefulModelClient (5 endpoints + DELETE)
            └── openai.rs              # OpenAiCompatClient (/v1/chat/completions + history rewind)
```

## Decisions

### 1. Crate Naming: `monica-tools` & `monica-client`
- **Decision:** Name the workspace crates `monica-tools` and `monica-client` under `harness/crates/`.
- **Rationale:** Matches issue `#466` verbatim and stays consistent with existing native package naming (`monica-tokenize`, `monica-parity`, `monica-bench`, `monica-lsp`). `docs/design/20-cross-platform-harness.md` used `gorgon-tools`/`gorgon-client` in prose; `proposal.md` documents this mapping explicitly.
- **Alternative considered:** Naming them `gorgon-tools`/`gorgon-client` — rejected because `#466` explicitly specifies `monica-tools` + `monica-client`.

### 2. Async Runtime & HTTP Transport (`tokio` + `hyper` / `reqwest`)
- **Decision:** Use `tokio` (multi-thread/rt, net, io-util, time, macros) with `hyper` v1 + `hyper-util` (or `reqwest` with `rustls-tls` for `monica-client` HTTP/HTTPS and `hyper` v1 + `tokio::net::UnixStream` / `tokio::net::windows::named_pipe::ClientOptions` for `monica-tools` Docker/Podman local transport).
- **Rationale:**
  - `reqwest` with `default-features = false, features = ["json", "stream", "rustls-tls"]` avoids OpenSSL/native-TLS build friction on Windows and Linux runners while providing ergonomic streaming HTTP for `monica-client`.
  - Using `hyper` v1 directly over `tokio::net::UnixStream` (`#[cfg(unix)]`) and `tokio::net::windows::named_pipe::ClientOptions` (`#[cfg(windows)]`) in `monica-tools` gives native, zero-OpenSSL, zero-CLI Docker/Podman Engine API transport on all 3 OSes, and can be unit-tested hermetically with an in-process mock Unix socket / named pipe listener or mock TCP listener!
- **Alternative considered:** Pulling in `bollard` — heavier transitive dependency tree and OpenSSL/feature quirks across Windows/macOS; a focused ~300-line Engine API client over `hyper` v1 covers ping, container create/start/wait/logs/remove and multiplexed stream demuxing cleanly with full control over read-only mounts and error mapping.

### 3. Optional `wasi` Cargo Feature (`wasmtime`)
- **Decision:** Gate `wasmtime` and `wasmtime-wasi` behind `wasi = ["dep:wasmtime", "dep:wasmtime-wasi"]` in `harness/crates/monica-tools/Cargo.toml` (not in `default` features).
- **Rationale:** `wasmtime` compiles Cranelift and adds significant cold-build time. Keeping it opt-in ensures `cargo test --workspace` stays fast on developer laptops and CI, while CI can verify `--features wasi` (either in `rust-harness` or as a dedicated step with `Swatinem/rust-cache@v2`).
- **Alternative considered:** Enabling `wasmtime` by default — rejected due to slow clean compile times and unnecessary binary bloat when Docker/Podman is used.

### 4. Workspace Containment Strategy (`WorkspaceRoot`)
- **Decision:** Canonicalize the workspace root once at construction (`std::fs::canonicalize`). For every requested path:
  1. Reject null bytes and Windows UNC/verbatim/drive-root escapes cleanly.
  2. For existing paths, `std::fs::canonicalize` the joined path and verify `canonical.starts_with(&self.canonical_root)`.
  3. For non-existent target files (e.g. creating a new file), walk up to the nearest existing ancestor, canonicalize it, verify `ancestor.starts_with(&self.canonical_root)`, and verify the remaining non-existent tail contains only `Component::Normal` segments (zero `ParentDir`/`RootDir`/`Prefix`).
  4. On Windows, normalize verbatim `\\?\` prefixes consistently so `starts_with` comparisons work identically across `canonicalize` outputs and user inputs.
- **Rationale:** Closes both lexical `..` traversal and symlink-chain escape vectors on POSIX and Windows.

### 5. Exact Wire Parity with `src/serve/server.py`
- **Decision:** Mirror the exact JSON field names and SSE event framing in `src/serve/server.py`:
  - `GET /v1/model/info` → `ModelInfo { vocab_size, max_ctx, supports_rewind, backend, per_session_state_bytes, max_concurrent, active_sessions, lsp_masking }`
  - `POST /v1/sessions` → `CreateSessionRequest { session_id?, rewind_depth? }` → HTTP `201` `CreateSessionResponse { session_id, supports_rewind, rewind_depth, evicted_session_ids }`
  - `DELETE /v1/sessions/{id}` → HTTP `200` `DeleteSessionResponse { session_id, deleted }`
  - `POST /v1/sessions/{id}/stream` → `StreamRequest` (using a Rust enum `StreamInput::TokenIds(Vec<u32>) | StreamInput::Prompt(String)` serialized with `#[serde(flatten)]` so providing both or neither is unrepresentable!) → SSE frames:
    - `event: token` → `data: {"token_id": u32, "text": String, "index": usize}`
    - `event: done` → `data: {"session_id": String, "generated_tokens": usize, "finish_reason": String, "prompt_tokens": usize, "prefill_used": bool}`
    - `event: error` → `data: {"error": {"code": String, "message": String}}`
  - `POST /v1/sessions/{id}/snapshot` → HTTP `200` `SnapshotResponse { session_id, snapshot_id, depth, retained_snapshots }`
  - `POST /v1/sessions/{id}/rewind` → `RewindTarget::SnapshotId(u64) | RewindTarget::Turns(usize)` (unrepresentable invalid combination!) → HTTP `200` `SnapshotResponse`
  - HTTP `4xx`/`5xx` error envelope → `{"error": {"code": String, "message": String}}`.

### 6. CI Integration & `tests/test_workflow_triggers.py` Contract
- **Decision:** Add `rust-harness` to `.github/workflows/ci.yml` as Job 4:
  - `runs-on: ${{ matrix.os }}` with `strategy.fail-fast: false` and `strategy.matrix.os: [ubuntu-latest, macos-latest, windows-latest]`.
  - `timeout-minutes: 15` (under the 20-minute `PR_PATH_CEILING_SECONDS`).
  - Zero `if:` guards (preserves `test_no_ci_job_can_be_skipped_on_pull_request`).
  - Steps: `actions/checkout@v4`, `dtolnay/rust-toolchain@stable` (`components: rustfmt, clippy`), `Swatinem/rust-cache@v2` (`workspaces: harness -> target`), `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, and `cargo test -p monica-tools --features wasi` (all with `working-directory: harness`).
- **Contract update:** Update `tests/test_workflow_triggers.py`:
  - Add `"rust-harness"` to `PR_PUSH_JOBS` (so `len(ALL_JOBS)` becomes `15`).
  - Update `test_ci_pr_jobs_are_ubuntu_only` to verify that all Python/model PR jobs run on `ubuntu-latest` while `rust-harness` declares the exact 3-OS matrix `["ubuntu-latest", "macos-latest", "windows-latest"]` with `runs-on: ${{ matrix.os }}`.
  - `tests/test_ci_macos_budget.py::test_every_macos_job_stays_under_the_pr_path_ceiling` continues to pass because `rust-harness` uses `${{ matrix.os }}` and `timeout-minutes: 15 <= 20`.

## Risks / Trade-offs

- **Windows path canonicalization (`\\?\` prefix & symlinks)** → Normalize `\\?\` prefixes in `path.rs` and gate symlink-creation tests on Windows gracefully if unprivileged runner lacks `SeCreateSymbolicLinkPrivilege` (while still testing junction/traversal/drive-prefix containment unconditionally on Windows and full symlinks on Linux/macOS).
- **Windows `wasmtime` cold-build duration on CI** → Use `Swatinem/rust-cache@v2` keyed on `harness/Cargo.lock` and keep `wasi` as an optional feature so default builds stay fast.
- **Line-ending differences (CRLF vs LF) on Windows** → Normalize glob/grep relative paths to `/` and preserve original file line endings in `edit.rs`; SSE parser explicitly handles both `\r\n` and `\n` delimiters.
- **No live Docker daemon on GitHub Actions macOS/Windows runners** → Verify Docker/Podman wire serialization, HTTP framing, multiplexed stream demuxing, and local Unix-socket / TCP loopback transport hermetically in `cargo test` without requiring a running daemon.

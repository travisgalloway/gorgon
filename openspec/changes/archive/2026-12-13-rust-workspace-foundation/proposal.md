# Proposal

## Why

Phase 1 (`#465`, `HARNESS-1`) shipped the stateful Python HTTP/SSE model server seam (`src/serve/server.py`) with $O(1)$ SSM snapshot/rewind, but Gorgon's coding-agent tools and client still live in Python (`src/runtime/sandbox.py`, `src/agent/`, `src/serve/`) with POSIX-centric shell/process assumptions. Establishing the cross-platform Rust workspace (`harness/`) with `monica-tools`, `monica-client`, and a 3-OS CI matrix (`macos-latest`, `ubuntu-latest`, `windows-latest`) provides the portable foundation needed before porting the full ReAct agent loop (`#467`) and retiring POSIX-only Swift/Python harness paths.

## What Changes

- Scaffold the `harness/` Cargo workspace (`harness/Cargo.toml`) with two library crates (`monica-tools` and `monica-client`, aligned with `#466` and the repo's `monica-*` package naming; `docs/design/20-cross-platform-harness.md` refers to these crates in prose as `gorgon-tools`/`gorgon-client`).
- Implement `monica-tools` (`harness/crates/monica-tools/`):
  - Native cross-platform Rust workspace file tools (`read`, `edit`, `glob`, `ripgrep`) eliminating `/bin/bash`, `grep`, and `sed` host dependencies.
  - Strict workspace-root path containment and symlink/canonicalization escape protection across POSIX and Windows path semantics (including UNC/drive-letter prefixes and `..` traversal).
  - Container sandbox API driver talking directly to the Docker/Podman Engine HTTP API over Unix domain sockets on Linux/macOS and named pipes (`\\.\pipe\docker_engine`) on Windows, without shelling out to CLI wrappers.
  - Optional WASI sandbox driver gated behind a Cargo `wasi` feature (`wasmtime`) so default builds remain fast while `--features wasi` compiles and tests cleanly on all 3 OSes.
  - Zero live LSP integration (`tsserver`, `tsc`, `lsp_*`, `diagnostics`) in the Rust harness, preserving the LSP-in-RLVR architectural boundary.
- Implement `monica-client` (`harness/crates/monica-client/`):
  - Streaming HTTP/SSE client wire-compatible with `src/serve/server.py` (`GET /v1/model/info`, `POST /v1/sessions`, `DELETE /v1/sessions/{id}`, `POST /v1/sessions/{id}/stream`, `POST /v1/sessions/{id}/snapshot`, `POST /v1/sessions/{id}/rewind`) including structured `{"error":{"code","message"}}` envelope parsing and SSE `token`/`done`/`error` frame decoding.
  - Incremental `<tool_call>{json}</tool_call>` parser and schema validator matching `src/data/tool_sources.py` (including MCP `mcp__<server>__<tool>` naming validation and structured schema-error recovery).
  - Client-side LRU turn-boundary `RewindTree` mirroring `src/serve/rewind.py` semantics (branching, LRU eviction with child reparenting, snapshot tracking).
  - Stateless OpenAI-compatible `/v1/chat/completions` (`stream: true`) fallback client with client-managed message history and history-truncation rewind semantics.
- Add a `rust-harness` 3-OS matrix job (`ubuntu-latest`, `macos-latest`, `windows-latest`) to `.github/workflows/ci.yml` (with zero `if:` guards) running `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test --workspace` (plus `--features wasi` verification), and update `tests/test_workflow_triggers.py` to record `rust-harness` in the workflow trigger contract.
- Update `docs/feature-matrix.md` (`HARNESS-2`) and `docs/test-plan.md` (`HARNESS-2`) to reflect shipped status and test coverage.

## Scope & Non-Goals

- **Affected GitHub Issues:** Implements `#466` (`HARNESS-2`, Phase 2 of `docs/design/20-cross-platform-harness.md`). Builds on `#465` (`HARNESS-1`). Unblocks `#467` (`HARNESS-3`, `monica-agent`) and `#468` (`HARNESS-4`, `monica-tok`).
- **In Scope:** `harness/Cargo.toml`, `harness/crates/monica-tools/`, `harness/crates/monica-client/`, unit and integration tests (offline/hermetic HTTP mock server, local temp workspace, mock Docker/Podman socket/pipe or wire tests, WASI module smoke test under `--features wasi`), `.github/workflows/ci.yml` `rust-harness` matrix job, `tests/test_workflow_triggers.py` contract update, and `docs/feature-matrix.md` / `docs/test-plan.md` updates.
- **Non-Goals:**
  - Porting the ReAct agent loop, compaction, planning, safety gates, or CLI binary (`monica-agent` / `gorgon-cli` — deferred to `#467` / Phase 3).
  - Porting BPE tokenization or FIM/SPM shard packing (`monica-tok` — deferred to `#468` / Phase 4).
  - Retiring `src/agent/`, `src/runtime/sandbox.py`, or `swift/Sources/MonicaLSP/` (deferred until `#467` passes benchmark parity).
  - Live LSP integration, logit masking, or `tsserver` supervision (permanently prohibited in the shipping harness).
  - Requiring a live Docker/Podman daemon on CI runners (engine transport is verified via hermetic wire/socket/pipe tests; live daemon tests are opt-in).

## Capabilities

### New Capabilities
- `harness/native-tools-and-sandbox`: Cross-platform Rust workspace file tools (`read`, `edit`, `glob`, `ripgrep`) with strict workspace-root containment, Docker/Podman Engine API transport (Unix socket / Windows named pipe), optional `wasi` (`wasmtime`) execution, zero live LSP coupling, and 3-OS CI verification.
- `harness/streaming-model-client`: Cross-platform Rust HTTP/SSE model client wire-compatible with Gorgon's stateful model server seam (`src/serve/server.py`), `<tool_call>` parser/validator, LRU turn-boundary rewind tree, and stateless OpenAI-compatible `/v1/chat/completions` fallback.

### Modified Capabilities
<!-- No existing OpenSpec capability requirements are modified; src/serve/server.py wire contract is consumed as-is. -->

## Impact

- **New workspace:** `harness/Cargo.toml`, `harness/Cargo.lock`, `harness/crates/monica-tools/`, `harness/crates/monica-client/`.
- **CI & contract tests:** `.github/workflows/ci.yml` gains `rust-harness` (3-OS matrix, no `if:` guard); `tests/test_workflow_triggers.py` updated to include `rust-harness` in `PR_PUSH_JOBS` / `ALL_JOBS` and allow its 3-OS matrix while keeping Python PR jobs `ubuntu-latest`-only.
- **Documentation:** `docs/feature-matrix.md` and `docs/test-plan.md` updated for `HARNESS-2`.
- **Zero impact on Python hardware seam:** No edits to `src/model/`, `src/serve/`, `src/lsp/`, or `tests/test_import_guard.py`.

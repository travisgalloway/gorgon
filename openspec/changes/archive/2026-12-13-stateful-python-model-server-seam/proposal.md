# Proposal

## Why

Gorgon's cross-platform Rust agent harness (`harness/`, `docs/design/20-cross-platform-harness.md`) decouples user-facing agent execution from GPU compute backends via a thin, stateful HTTP/SSE model server seam. Because coding agents repeatedly append short tool outputs and backtrack/retry edits, generic stateless completion APIs force expensive full-context re-prefill on every turn. Exposing Gorgon's existing portable `SessionStore` + `RewindTree` primitives (`src/serve/sessions.py`, `src/serve/rewind.py`) over a 5-endpoint HTTP/SSE server gives the upcoming Rust `gorgon-client` crate (Phase 4B, `#466`) a Day-1 backend supporting both `mlx_backend` (macOS) and `cuda_backend` (Linux/Windows) with $O(1)$ SSM state snapshot/rewind and zero per-token LSP logit masking.

## What Changes

- Add a portable stateful HTTP/SSE model server module at `src/serve/server.py` wrapping `ModelInterface` through `SessionStore`, `SessionHistory`/`RewindTree`, `src/serve/generate.py`, and `src/serve/sampling.py` using Python's standard library (`http.server.ThreadingHTTPServer`, `socketserver`) with zero new third-party dependencies.
- Expose the 5-endpoint stateful contract from `docs/design/20-cross-platform-harness.md` Section 4:
  - `GET /v1/model/info` — reports `vocab_size`, `max_ctx`, `supports_rewind`, plus backend/state-budget metadata (`per_session_state_bytes`, `max_concurrent`).
  - `POST /v1/sessions` — allocates a persistent SSM + hybrid KV state slot (with optional `session_id` and `rewind_depth`) and returns the assigned `session_id` and any LRU-evicted session IDs.
  - `POST /v1/sessions/{id}/stream` — consumes new delta `token_ids` (or text when a tokenizer is attached; parallel `prefill` on fresh sessions, `step` delta extension on live/rewound sessions), generates tokens at native speed with zero per-token LSP logit masking, and streams token/completion events over Server-Sent Events (`text/event-stream`).
  - `POST /v1/sessions/{id}/snapshot` — captures an $O(1)$ cloned SSM + KV snapshot at the current turn boundary via `SessionHistory.commit_turn()` and returns the `snapshot_id`.
  - `POST /v1/sessions/{id}/rewind` — restores a prior `snapshot_id` (or `turns` hop count) via `SessionHistory.rewind_to()` / `SessionHistory.rewind_turns()` for exact turn-boundary backtracking and branching.
- Support optional session cleanup (`DELETE /v1/sessions/{id}`) and clean server startup/shutdown lifecycle (ephemeral port binding `port=0` for hermetic tests, CLI entry point via `python -m src.serve.server` with lazy `get_backend()` loading).
- Enforce the single hardware seam and LSP-in-RLVR isolation by registering `src.serve.server` in `tests/test_import_guard.py::PORTABLE_MODULES` (automatically covered by both `test_portable_modules_do_not_import_backends` and `test_inference_and_agent_modules_do_not_import_lsp`).
- Add comprehensive unit, HTTP/SSE integration, and parity tests in `tests/test_serve_server.py` proving that streaming token output and exact turn-boundary snapshot/rewind match `src/serve/sessions.py` and `src/serve/rewind.py` directly (both on a portable `FakeModel` and on real backends when available).
- Update `docs/feature-matrix.md` (`HARNESS-1`) and `docs/test-plan.md` (`HARNESS-1`) to reflect shipped status and test coverage.

### Scope & Non-Goals

- **Affected GitHub Issues:** `#465` (`[Harness / Phase 4A] Stateful Python model server seam (HTTP/SSE + O(1) SSM snapshot/rewind)`), directly unblocking `#466` (`gorgon-tools` + `gorgon-client`).
- **In Scope:**
  - Portable `src/serve/server.py` implementing the 5 stateful HTTP/SSE endpoints over `ModelInterface` (`mlx_backend` and `cuda_backend` via lazy `get_backend()`).
  - Strict boundary validation, structured JSON error envelopes (`400`, `404`, `405`, `409`, `422`, `500`), per-session concurrency serialization (thread-safe locking), and clean SSE flushing/termination.
  - Zero per-token LSP logit masking (`src.lsp` never imported or invoked).
  - Parity tests against `src/serve/sessions.py` and `src/serve/rewind.py`.
  - Documentation updates for `HARNESS-1` in `docs/feature-matrix.md` and `docs/test-plan.md`.
- **Non-Goals:**
  - Rust `gorgon-client` / `gorgon-tools` / `gorgon-agent` crates (`#466`, `#467`, `#468`).
  - OpenAI `/v1/chat/completions` stateless fallback endpoint (handled client-side by `gorgon-client` when talking to external servers).
  - Continuous/dynamic cross-session batching or custom C++/Rust inference engines (future optimization if Python dispatch becomes a bottleneck above 150–200 tok/s).
  - Live LSP logit masking or `src/lsp/` integration (prohibited by `AGENTS.md`).
  - Windows named pipe transport (Day-1 server binds localhost TCP on all platforms — Linux, Windows, macOS — with optional Unix domain socket on POSIX).

## Capabilities

### New Capabilities
- `serving/stateful-model-server-seam`: Stateful HTTP/SSE model server seam wrapping `ModelInterface` with persistent SSM + hybrid KV sessions, streaming delta decode, and $O(1)$ turn-boundary snapshot/rewind.

### Modified Capabilities
<!-- No existing OpenSpec capability requirements are modified. -->

## Impact

- **New files:** `src/serve/server.py`, `tests/test_serve_server.py`.
- **Modified files:** `tests/test_import_guard.py` (register `src.serve.server`), `docs/feature-matrix.md` (`HARNESS-1`), `docs/test-plan.md` (`HARNESS-1`).
- **Dependencies:** Zero new runtime or dev dependencies (uses Python stdlib `http.server`, `json`, `threading`, `urllib.parse`, `uuid` + existing `numpy`).
- **Invariants preserved:** Single hardware seam (`src/serve/server.py` never imports `mlx`, `torch`, or `bitsandbytes` at module level; CLI backend selection delegates to `src.model.backend.get_backend`), zero `src.lsp` coupling, cross-platform localhost HTTP/SSE compatibility across macOS, Linux, and Windows.

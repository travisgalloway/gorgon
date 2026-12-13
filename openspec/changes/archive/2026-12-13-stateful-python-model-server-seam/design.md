# Design

## Context

See `proposal.md` for motivation and scope (`#465`, `docs/design/20-cross-platform-harness.md` Section 4).

The repository already provides portable, backend-agnostic serving primitives above the `ModelInterface` seam:
- `src/model/interface.py`: `ModelInterface` (`prefill`, `step`, `init_state`, `clone_state`, `config`).
- `src/model/backend.py`: lazy `get_backend("auto" | "mlx" | "cuda")` factory returning `Backend(model_cls, to_numpy, ...)`.
- `src/serve/sessions.py`: `SessionStore` (LRU-bounded session map with fresh-session-only `prefill` enforcement and clone-on-read/write state discipline), `SessionHistory` (joins `SessionStore` and `RewindTree`), and `per_session_state_bytes`.
- `src/serve/rewind.py`: `RewindTree` (LRU-capped turn-boundary snapshot tree with grandparent reparenting).
- `src/serve/generate.py` & `src/serve/sampling.py`: `generate()` and `sample()` (greedy, temperature, top-k, top-p, repetition penalty, no-repeat n-gram).

`pyproject.toml` deliberately keeps core runtime dependencies minimal (`numpy`, `pyyaml`, `safetensors`, etc.) with no third-party HTTP web framework installed. Additionally, `tests/test_import_guard.py` enforces in a fresh subprocess that every `src.serve.*` module imports neither hardware libraries (`mlx`, `torch`, `bitsandbytes`) nor `src.lsp.*`.

```mermaid
flowchart LR
    CLIENT["Client / Rust gorgon-client (HTTP/SSE)"]
    subgraph SERVER["src/serve/server.py (Portable — stdlib ThreadingHTTPServer)"]
        ROUTER["HTTP Request Handler & Boundary Validator"]
        SVC["StatefulModelService (Thread-Safe Coordinator)"]
        STORE["SessionStore (src/serve/sessions.py)"]
        HIST["SessionHistory + RewindTree (src/serve/rewind.py)"]
        GEN["generate() + sample() (src/serve/generate.py, sampling.py)"]
        ROUTER --> SVC
        SVC --> STORE
        SVC --> HIST
        SVC --> GEN
    end
    subgraph BACKEND["ModelInterface Seam (src/model/interface.py)"]
        MLX["mlx_backend (macOS)"]
        CUDA["cuda_backend (Linux / Windows)"]
    end

    CLIENT -- "GET /v1/model/info\nPOST /v1/sessions\nPOST /v1/sessions/{id}/stream (SSE)\nPOST /v1/sessions/{id}/snapshot\nPOST /v1/sessions/{id}/rewind" --> ROUTER
    STORE --> MLX
    STORE --> CUDA
```

## Goals / Non-Goals

**Goals:**
- Deliver a clean, ~300–450 line portable module `src/serve/server.py` implementing all 5 endpoints from `docs/design/20-cross-platform-harness.md` Section 4 plus `DELETE /v1/sessions/{id}`.
- Achieve exact token-for-token streaming and turn-boundary rewind parity with `src/serve/sessions.py` (`SessionStore` + `SessionHistory`) and `src/serve/rewind.py` (`RewindTree`).
- Support both programmatic embedding (`StatefulModelService`, `create_server(...)` with `port=0` for hermetic tests) and CLI invocation (`python -m src.serve.server --config ... --weights ... --backend auto --host 127.0.0.1 --port 8080`).
- Guarantee thread safety and clean SSE flushing/termination with zero new dependencies.

**Non-Goals:**
- Adding FastAPI, Starlette, uvicorn, or aiohttp to `pyproject.toml`.
- Implementing cross-session continuous batching or speculative-decoding draft orchestration in this first seam (future optimization behind the same HTTP contract).
- Exposing any LSP logit masking (`src.lsp` is strictly forbidden).

## Decisions

### 1. Python stdlib `http.server.ThreadingHTTPServer` (Zero New Dependencies)
- **Decision:** Implement the HTTP/SSE transport using `http.server.ThreadingHTTPServer` and `http.server.BaseHTTPRequestHandler` from Python's standard library (plus an optional POSIX `UnixStreamServer` subclass when `--unix-socket` is provided on non-Windows hosts).
- **Rationale:** `pyproject.toml` has no ASGI/WSGI framework installed. Stdlib `ThreadingHTTPServer` runs identically on macOS, Linux, and Windows, binds `("127.0.0.1", 0)` cleanly for fast hermetic tests, flushes SSE frames synchronously per token via `self.wfile.write(...)` + `self.wfile.flush()` without asyncio event-loop contention against synchronous `ModelInterface.step()` calls, and adds zero dependency/packaging risk.
- **Alternatives considered:**
  - *FastAPI + uvicorn:* Would require adding new dependencies to `pyproject.toml` and wrapping synchronous GPU `step()` calls in threadpool executors anyway.
  - *`asyncio` raw socket server:* More boilerplate for HTTP/1.1 parsing and error handling with no throughput benefit while `ModelInterface` is synchronous.

### 2. Separate `StatefulModelService` Core from HTTP Handler
- **Decision:** Split `src/serve/server.py` into two cohesive layers:
  1. `StatefulModelService`: pure Python domain service owning `SessionStore`, `dict[str, SessionHistory]`, per-session token-context tracking (`_session_contexts` + `_snapshot_contexts`), and a `threading.RLock` serializing model execution and state mutations.
  2. `StatefulModelHTTPServer` / `_RequestHandler`: thin HTTP routing, JSON parsing, boundary validation, structured error envelope mapping (`{"error": {"code": ..., "message": ...}}`), and SSE framing (`event: token\ndata: ...\n\n`, `event: done\ndata: ...\n\n`).
- **Rationale:** Separating service logic from HTTP framing keeps request validation and SSE streaming straightforward, allows direct unit testing of domain edge cases alongside live loopback HTTP/SSE integration tests, and cleanly decouples future transport bindings (Unix socket / named pipe).

### 3. Fresh-Session Parallel `prefill` vs Live/Rewound Delta `step`
- **Decision:** Inspect `store._positions.get(session_id) == 0` (exposed cleanly via a helper or tracked in `StatefulModelService` without breaking `SessionStore`'s invariant) to choose `prefill=True` on a session's very first stream call and `prefill=False` on all subsequent turns and after any rewind.
- **Rationale:** `ModelInterface.prefill` seeds attention RoPE from absolute position 0 (`src/model/interface.py:157-160`), so `SessionStore.prefill` raises `ValueError` on any session that has already consumed tokens or been restored via `set_state`. Tracking `_is_fresh: dict[str, bool]` in `StatefulModelService` (set `True` on `create`, set `False` after first `stream` or any `rewind`) mirrors `scripts/generate.py --interactive` without reaching into `SessionStore`'s private `_positions` dict.

### 4. Exact Turn-Boundary Context Parity for Repetition Controls
- **Decision:** Track each session's accumulated token IDs in `_session_tokens[session_id]` and mirror snapshots in `_snapshot_tokens[session_id][snapshot_id] = list(tokens)` when `snapshot()` is called (pruning evicted snapshot IDs to stay bounded by `rewind_depth`). On `rewind()`, restore `_session_tokens[session_id]` from the target snapshot's copy.
- **Rationale:** When a client uses `repetition_penalty > 1.0` or `no_repeat_ngram_size`, `sample()` inspects `previous_tokens`. Restoring `_session_tokens` alongside the SSM state ensures rewound branches do not see stale tokens from the abandoned branch.

### 5. Single Execution Lock for Backend Thread Safety
- **Decision:** Protect `SessionStore`, `SessionHistory`, and `ModelInterface.prefill`/`step`/`clone_state` calls with a `threading.RLock` in `StatefulModelService`.
- **Rationale:** Neither `MLXMambaModel` nor `CUDAMambaModel` guarantees thread-safe concurrent execution of GPU kernels on a shared model instance from multiple threads. Using a coarse `RLock` around model steps guarantees deterministic, race-free execution across concurrent HTTP clients while keeping request parsing/validation concurrent. Note that during `stream()`, we acquire the lock for the duration of the session's delta consume + token generation loop so another request cannot interleave into the same session mid-turn.

### 6. Explicit HTTP Contract & Error Envelope
- **Endpoints:**
  - `GET /v1/model/info` → `200 OK`
  - `POST /v1/sessions` → `201 Created`
  - `DELETE /v1/sessions/{id}` → `200 OK`
  - `POST /v1/sessions/{id}/stream` → `200 OK` (`Content-Type: text/event-stream; charset=utf-8`, `Cache-Control: no-cache`, `Connection: close`)
  - `POST /v1/sessions/{id}/snapshot` → `200 OK`
  - `POST /v1/sessions/{id}/rewind` → `200 OK`
- **Error Envelope:** All non-2xx responses return `Content-Type: application/json` with:
  ```json
  {"error": {"code": "<machine_code>", "message": "<human_readable_message>"}}
  ```
  Status mapping: `400` (`invalid_request`, `invalid_rewind`, `rewind_disabled`), `404` (`not_found`, `session_not_found`, `snapshot_not_found`), `405` (`method_not_allowed`), `409` (`session_already_exists`), `500` (`internal_error`).
- **CLI Entrypoint & Config Flags (`python -m src.serve.server`):**
  - `--config <path>` (required YAML path loaded via `src.model.blocks.load_config`)
  - `--weights <path>` (optional `.safetensors` path loaded via `model.load`)
  - `--backend {auto,mlx,cuda}` (default `auto`, resolved lazily via `src.model.backend.get_backend`)
  - `--host` (default `127.0.0.1`), `--port` (default `8080`)
  - `--unix-socket <path>` (optional POSIX Unix domain socket path; rejected with clear error on Windows)
  - `--max-concurrent <int>`, `--memory-budget-mb <int>`, `--rewind-depth <int>` (default `32`), `--max-ctx <int>` (defaults to `config.seq_len`)
  - `--tokenizer <path>` / `--byte-fallback` (optional tokenizer for `prompt` text encoding and token text decoding)

## Risks / Trade-offs

- **[Coarse execution lock serializes concurrent streams across sessions]** → Acceptable for Day-1 single-model Python serving (matches `SessionStore`'s single-threaded POC design and avoids MLX/CUDA multi-thread kernel races). If multi-session throughput becomes a bottleneck, batching or a native server binary can replace `src/serve/server.py` behind the identical HTTP/SSE contract.
- **[Client disconnect mid-SSE stream]** → Catch `BrokenPipeError` / `ConnectionResetError` during `wfile.write`/`flush` inside `on_token`, abort remaining token generation cleanly, and leave the session state consistent with all tokens actually stepped (never crashing the server thread).
- **[HTTP/1.1 connection reuse with unbounded SSE streams]** → Explicitly send `Connection: close` on SSE responses so HTTP/1.1 clients (`urllib`, `http.client`, Rust `reqwest`/`hyper`) cleanly detect EOF after `event: done` without requiring manual chunked-transfer encoding.
- **[Platform-specific Unix socket support]** → Guard `socketserver.UnixStreamServer` usage behind `hasattr(socket, "AF_UNIX")` so Windows imports and localhost TCP serving work identically.

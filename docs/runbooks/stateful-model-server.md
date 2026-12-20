# Stateful Python Model Server Seam — Operator & Integrator Workflows

[← Usage Guide](../usage.md) | [Design Spec](../design/20-cross-platform-harness.md) | [Feature Matrix](../feature-matrix.md) | [Test Plan](../test-plan.md)

This guide documents operational and integrator workflows for Gorgon's **Stateful Python Model Server Seam** (`src/serve/server.py`), which wraps `ModelInterface` (`mlx_backend` on Apple Silicon, `cuda_backend` on Linux/Windows) over a zero-dependency HTTP/SSE contract using Python's standard library.

The server exposes persistent SSM + hybrid KV sessions (`SessionStore`), streaming delta decode at native speed with **zero live LSP logit masking** (`lsp_masking: false`), and $O(1)$ turn-boundary `snapshot` / `rewind` (`SessionHistory` + `RewindTree`).

```mermaid
flowchart LR
    Client["Client / curl / Rust gorgon-client"]
    HTTP["HTTP/SSE Transport\n(TCP localhost or POSIX Unix socket)"]
    Service["StatefulModelService\n(RLock + validation)"]
    Worker["_ModelAffinityExecutor\n(single daemon thread: gorgon-model-worker)"]
    Store["SessionStore + SessionHistory / RewindTree"]
    Model["ModelInterface\n(mlx_backend / cuda_backend)"]

    Client -->|"JSON + SSE"| HTTP --> Service --> Worker --> Store --> Model
```

## Endpoint Summary

| Method & Path | Purpose | Success Status |
|---|---|---|
| `GET /v1/model/info` | Discover model dimensions, backend, state budget, and active sessions | `200 OK` (`application/json`) |
| `POST /v1/sessions` | Allocate a persistent recurrent-state session slot (and optional rewind tree) | `201 Created` (`application/json`) |
| `DELETE /v1/sessions/{id}` | Release a session and discard its rewind tree | `200 OK` (`application/json`) |
| `POST /v1/sessions/{id}/stream` | Consume delta tokens and stream generated tokens over SSE | `200 OK` (`text/event-stream`) |
| `POST /v1/sessions/{id}/snapshot` | Commit an $O(1)$ cloned turn-boundary snapshot to the session's `RewindTree` | `200 OK` (`application/json`) |
| `POST /v1/sessions/{id}/rewind` | Restore a prior snapshot by absolute `snapshot_id` or relative `turns` hops | `200 OK` (`application/json`) |

---

## Workflow 1: Starting the Stateful Model Server (TCP or POSIX Unix Socket)

### Goal / When to use
Start a local stateful model server for interactive testing, integration development, or serving a Rust harness client (`gorgon-client`) over localhost TCP (cross-platform) or a POSIX Unix domain socket (Linux/macOS IPC without port conflicts).

### Prerequisites
- Python environment with Gorgon installed and a hardware backend available:
  - Apple Silicon: `pip install -e ".[dev,data,mlx]"`
  - Linux / CUDA (or CPU-PyTorch conformance): `pip install -e ".[dev,data,cuda]"`
- A model YAML config (e.g., `config/toy.yaml` for offline smoke testing, or `config/poc.yaml` / your trained checkpoint config).
- Optional `.safetensors` weights (`--weights`). Without `--weights`, the model initializes randomly (useful for contract/protocol testing).
- Optional tokenizer (`--tokenizer {qwen3,qwen25,olmo}` or `--byte-fallback`) if clients will send text `prompt` fields or expect decoded `text` in SSE token frames.

### Step-by-step workflow

#### Option A: Start over localhost TCP (cross-platform)

For a quick offline smoke server using `config/toy.yaml` (`vocab_size: 256`, `seq_len: 128`) with byte fallback tokenization:

```bash
.venv/bin/python -m src.serve.server \
  --config config/toy.yaml \
  --byte-fallback \
  --host 127.0.0.1 \
  --port 8080 \
  --max-concurrent 8 \
  --rewind-depth 32
```

For a trained checkpoint with a real tokenizer and a memory-budgeted session cap:

```bash
.venv/bin/python -m src.serve.server \
  --config config/poc.yaml \
  --weights runs/poc/weights.safetensors \
  --backend auto \
  --tokenizer olmo \
  --host 127.0.0.1 \
  --port 8080 \
  --memory-budget-mb 256 \
  --rewind-depth 32
```

#### Option B: Start over a POSIX Unix domain socket (macOS / Linux)

```bash
.venv/bin/python -m src.serve.server \
  --config config/toy.yaml \
  --byte-fallback \
  --unix-socket /tmp/gorgon.sock \
  --max-concurrent 8 \
  --rewind-depth 32
```

If `/tmp/gorgon.sock` already exists from an earlier run, `create_server` unlinks the stale socket path before binding.

#### CLI Flags Reference

| Flag | Default | Description |
|---|---|---|
| `--config PATH` | *(required)* | Path to model YAML config (`src.model.blocks.load_config`) |
| `--weights PATH` | `None` | Optional `.safetensors` checkpoint (`model.load`) |
| `--backend {auto,mlx,cuda}` | `auto` | Hardware backend resolved lazily via `src.model.backend.get_backend` |
| `--host HOST` | `127.0.0.1` | TCP bind address (ignored when `--unix-socket` is set) |
| `--port PORT` | `8080` | TCP bind port (`0` selects an ephemeral OS port; `0`–`65535`) |
| `--unix-socket PATH` | `None` | POSIX Unix domain socket path instead of TCP (`AF_UNIX` hosts only) |
| `--max-concurrent N` | `None` | Explicit live session cap (`N >= 1`); overrides `--memory-budget-mb` |
| `--memory-budget-mb N` | `None` | Session state memory budget in MiB (`N >= 1`), accounting for fixed recurrent/Engram state plus dynamic per-token attention KV cache bytes |
| `--rewind-depth N` | `32` | Default per-session `RewindTree` LRU depth (`0` disables rewind) |
| `--max-ctx N` | `config.seq_len` | Maximum context length advertised in `/v1/model/info` (`N >= 1`) |
| `--tokenizer {qwen3,qwen25,olmo}` | `None` | Optional tokenizer for `prompt` encoding and SSE token `text` decoding |
| `--byte-fallback` | `False` | Use `ByteTokenizer` (256-vocab) for `prompt` encoding and `text` decoding |
| `--token-quantum N` | `6` | Tokens decoded per `_ModelAffinityExecutor` worker quantum when interleaving concurrent SSE streams (`N >= 1`) |
| `--seed N` | `0` | Backend RNG seed applied before model initialization |

### Expected outcome
- On startup, the server prints a readiness banner to `stderr`:
  ```text
  [server] listening on http://127.0.0.1:8080 (backend=mlx, vocab=256, rewind_depth=32)
  ```
  (or `unix:///tmp/gorgon.sock` when using `--unix-socket`; if `--weights` was passed, `[server] loaded weights: <path>` prints first).
- All model and state operations execute on a single dedicated daemon thread (`_ModelAffinityExecutor`, named `gorgon-model-worker`), preserving thread-local GPU/Metal stream affinity on MLX and CUDA across concurrent HTTP requests.
- Pressing `Ctrl-C` (`SIGINT`) prints `[server] shutting down`, closes the listener (unlinking the Unix socket file if used), and cleanly joins the model worker thread.

### Common errors & recovery
- **`pass at most one of --byte-fallback or --tokenizer`**: Remove one of the two flags; they are mutually exclusive.
- **`tokenizer vocab <T> exceeds model vocab <V>`**: Pick a `--tokenizer` matching the `--config` (e.g., `--byte-fallback` for `config/toy.yaml`, `--tokenizer olmo` for `config/poc.yaml`, `--tokenizer qwen25` for `config/poc-qwen.yaml`).
- **`--unix-socket is only supported on POSIX hosts with AF_UNIX`**: On Windows (or hosts without `socket.AF_UNIX`), omit `--unix-socket` and bind over `--host 127.0.0.1 --port <port>`.
- **`memory_budget_bytes=... cannot hold even one session`**: Increase `--memory-budget-mb` or specify `--max-concurrent 1` (or higher).

---

## Workflow 2: Discovering Model Capabilities and State Budget (`GET /v1/model/info`)

### Goal / When to use
Query a running server at client startup to verify liveness, discover `vocab_size` and `max_ctx`, check whether rewind is enabled (`supports_rewind`), inspect `per_session_state_bytes` for capacity planning, and confirm `lsp_masking` is `false`.

### Prerequisites
- Server running on `http://127.0.0.1:8080` (or `/tmp/gorgon.sock`).

### Step-by-step workflow

Over TCP:

```bash
curl -sS http://127.0.0.1:8080/v1/model/info
```

Over a POSIX Unix socket:

```bash
curl -sS --unix-socket /tmp/gorgon.sock http://localhost/v1/model/info
```

### Expected outcome
HTTP `200 OK` (`Content-Type: application/json; charset=utf-8`):

```json
{
  "vocab_size": 256,
  "max_ctx": 128,
  "supports_rewind": true,
  "backend": "mlx",
  "per_session_state_bytes": 19456,
  "kv_cache_bytes_per_token": 0,
  "active_memory_bytes": 0,
  "memory_budget_bytes": null,
  "token_quantum": 6,
  "max_concurrent": 8,
  "active_sessions": 0,
  "lsp_masking": false
}
```

Field notes:
- `supports_rewind`: `true` when the server's `default_rewind_depth >= 1`; `false` when started with `--rewind-depth 0`.
- `max_concurrent`: integer cap from `--max-concurrent` or `--memory-budget-mb`, or `null` if unbounded.
- `per_session_state_bytes`: conservative fp32 upper bound for one session's fixed recurrent + Engram state from `per_session_state_bytes(model.config)`.
- `kv_cache_bytes_per_token`: conservative fp32 attention KV cache bytes added per consumed token across hybrid attention layers (`0` for pure-SSM models).
- `active_memory_bytes`: live sum across all active sessions of fixed recurrent/Engram state plus dynamic attention KV cache bytes (`SessionStore.total_memory_bytes()`).
- `memory_budget_bytes`: configured byte budget from `--memory-budget-mb` (`null` when unset).
- `token_quantum`: configured Tier 1 decode quantum (`--token-quantum`, default `6`) for interleaving concurrent SSE streams.
- `lsp_masking`: always `false` (LSP verification lives strictly in Python RLVR training, never in live serving).

### Common errors & recovery
- **`405 method_not_allowed` (`Allow: GET`)**: Ensure the request uses `GET` rather than `POST`/`PUT`/`OPTIONS`.
- **`Connection refused`**: Confirm the server process is running and bound to the expected `--host`/`--port` or `--unix-socket`.

---

## Workflow 3: Managing Persistent Session Lifecycle (`POST /v1/sessions`, `DELETE /v1/sessions/{id}`)

### Goal / When to use
Allocate a dedicated persistent recurrent-state slot (`SessionStore`) and optional `RewindTree` (`SessionHistory`) for an agent conversation, handle bounded-memory LRU eviction, and release sessions when a conversation finishes.

### Prerequisites
- Server running (examples below assume `http://127.0.0.1:8080`; add `--unix-socket /tmp/gorgon.sock` and use `http://localhost` for Unix socket transport).

### Step-by-step workflow

#### 1. Create a session with an auto-generated ID

An empty body or `{}` allocates a UUID4 hex `session_id` using the server's default `--rewind-depth`:

```bash
curl -sS -X POST http://127.0.0.1:8080/v1/sessions \
  -H 'Content-Type: application/json' \
  -d '{}'
```

#### 2. Create a session with an explicit ID and per-session `rewind_depth`

```bash
curl -sS -X POST http://127.0.0.1:8080/v1/sessions \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"agent-1","rewind_depth":16}'
```

Pass `"rewind_depth": 0` to disable snapshotting for a single session even when the server default is `>= 1`.

#### 3. Release a session when done

```bash
curl -sS -X DELETE http://127.0.0.1:8080/v1/sessions/agent-1
```

### Expected outcome
- `POST /v1/sessions` returns HTTP `201 Created`:
  ```json
  {
    "session_id": "agent-1",
    "supports_rewind": true,
    "rewind_depth": 16,
    "evicted_session_ids": []
  }
  ```
  When creating a new session or growing hybrid attention KV caches exceeds `max_concurrent` or `memory_budget_bytes`, the least-recently-used **idle** (unpinned) session(s) are automatically evicted and listed in `evicted_session_ids` (e.g., `["s1"]`). Active streaming sessions are pinned (`SessionStore.pin`/`unpin`) so they are never evicted mid-stream. Subsequent requests targeting an evicted ID return `404 session_not_found`.
- `DELETE /v1/sessions/agent-1` returns HTTP `200 OK`:
  ```json
  {
    "session_id": "agent-1",
    "deleted": true
  }
  ```

### Common errors & recovery
- **`409 session_already_exists`**: The requested `session_id` is already active. Delete it first (`DELETE /v1/sessions/{id}`), choose a new ID, or omit `session_id` to auto-generate one.
- **`400 invalid_request` (`session_id must be a non-empty string without '/'`)**: Strip slashes and whitespace; URL-encode special path characters if needed.
- **`400 invalid_request` (`rewind_depth must be an integer >= 0`)**: Pass a non-negative integer (booleans are rejected).
- **`404 session_not_found`** on `DELETE`: The session was already deleted or LRU-evicted. Treat as already cleaned up if idempotency is desired.

---

## Workflow 4: Multi-Turn Streaming Delta Decode over SSE (`POST /v1/sessions/{id}/stream`)

### Goal / When to use
Feed new prompt or tool-output tokens into a persistent session and stream generated tokens in real time over Server-Sent Events (`text/event-stream`). Turn 1 uses parallel `prefill`; subsequent turns (and post-rewind turns) extend the live recurrent + KV state in one parallel scan via `prefill_with_state` without re-prefilling history (falling back to per-token `step` only on legacy models that do not implement `prefill_with_state`). Concurrent streams across distinct sessions share `_ModelAffinityExecutor` in bounded `--token-quantum` slices (default `6`) with active-session pinning so clients make interleaved progress without head-of-line blocking or mid-stream eviction.

### Prerequisites
- An active session (e.g., `agent-1` from Workflow 3).
- If sending `"prompt"` instead of `"token_ids"`, the server must have been started with `--tokenizer` or `--byte-fallback`.

### Step-by-step workflow

#### 1. Turn 1 on a fresh session (parallel `prefill`)

Use `curl -N` (`--no-buffer`) to observe SSE frames as they arrive:

```bash
curl -sS -N -X POST http://127.0.0.1:8080/v1/sessions/agent-1/stream \
  -H 'Content-Type: application/json' \
  -d '{
    "token_ids": [104, 101, 108, 108, 111],
    "max_new_tokens": 4,
    "temperature": 0.0,
    "eos_ids": [0]
  }'
```

When a tokenizer is configured (`--byte-fallback` or `--tokenizer`), you can pass `"prompt"` instead of `"token_ids"` (provide **exactly one**):

```bash
curl -sS -N -X POST http://127.0.0.1:8080/v1/sessions/agent-1/stream \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"hello","max_new_tokens":4,"temperature":0.0}'
```

#### 2. Turn 2 on the same live session (stateful `prefill_with_state`, no history re-prefill)

Send **only the new delta tokens** (e.g., the user's follow-up or tool output):

```bash
curl -sS -N -X POST http://127.0.0.1:8080/v1/sessions/agent-1/stream \
  -H 'Content-Type: application/json' \
  -d '{
    "token_ids": [32, 119, 111, 114, 108, 100],
    "max_new_tokens": 4,
    "temperature": 0.0
  }'
```

#### 3. Zero-token delta ingest (update state without generating)

Pass `"max_new_tokens": 0` to absorb file contents or tool results into the session's recurrent state without sampling any output tokens:

```bash
curl -sS -N -X POST http://127.0.0.1:8080/v1/sessions/agent-1/stream \
  -H 'Content-Type: application/json' \
  -d '{"token_ids":[10,11,12],"max_new_tokens":0}'
```

#### Stream Request Body Parameters

| Field | Type | Default | Constraints |
|---|---|---|---|
| `token_ids` | `list[int]` | *(xor `prompt`)* | Non-empty list; every ID in `[0, vocab_size)` |
| `prompt` | `str` | *(xor `token_ids`)* | Non-empty string; requires `--tokenizer` or `--byte-fallback` |
| `max_new_tokens` | `int` | `128` | `>= 0` (`0` performs delta ingest only) |
| `temperature` | `float` | `0.0` | Finite number `>= 0.0` (`0.0` = greedy) |
| `top_k` | `int \| null` | `null` | `>= 1` when set |
| `top_p` | `float \| null` | `null` | Finite number in `(0.0, 1.0]` when set |
| `repetition_penalty` | `float` | `1.0` | Finite number `>= 1.0` |
| `no_repeat_ngram_size` | `int \| null` | `null` | `>= 1` when set |
| `seed` | `int \| null` | `null` | Integer `>= 0` when set |
| `eos_ids` | `list[int] \| null` | `null` | List of integers in `[0, vocab_size)` |

> **HTTP transport note:** Both standard `Content-Length` and `Transfer-Encoding: chunked` request bodies are supported (capped at 16 MiB).

### Expected outcome
HTTP `200 OK` with headers `Content-Type: text/event-stream; charset=utf-8`, `Cache-Control: no-cache`, and `Connection: close`.

Turn 1 emits one `event: token` frame per generated token followed by one terminal `event: done` frame (`prefill_used: true`):

```text
event: token
data: {"token_id":115,"text":"s","index":0}

event: token
data: {"token_id":115,"text":"s","index":1}

event: token
data: {"token_id":115,"text":"s","index":2}

event: token
data: {"token_id":115,"text":"s","index":3}

event: done
data: {"session_id":"agent-1","generated_tokens":4,"finish_reason":"length","prompt_tokens":5,"prefill_used":true}
```

- When no tokenizer is configured, `"text"` is `""` (empty string) and clients decode `"token_id"` locally (e.g., via `gorgon-tok`).
- Turn 2+ and post-rewind turns also emit `"prefill_used": true` when `prefill_with_state` runs (`"prefill_used": false` only on legacy models falling back to per-token `step`).
- `max_new_tokens: 0` emits zero `event: token` frames and one `event: done` frame with `"generated_tokens": 0` and `"finish_reason": "length"`.
- If a generated token matches `eos_ids`, the EOS token is **not** emitted and `event: done` reports `"finish_reason": "eos"`.
- If the client closes the socket mid-stream, generation halts cleanly after the current token (`finish_reason: "client_disconnect"` internally) and leaves the session consistent.

### Common errors & recovery
All validation errors happen **before** SSE headers are committed, so clients receive a standard JSON error response (`application/json`) rather than a broken stream:

- **`404 session_not_found`**: Session does not exist or was LRU-evicted. Recreate via `POST /v1/sessions`.
- **`400 invalid_request`**:
  - Both or neither of `token_ids` and `prompt` provided -> pass exactly one.
  - `prompt text requires a configured tokenizer; pass token_ids instead` -> restart server with `--tokenizer` / `--byte-fallback`, or encode tokens client-side and pass `token_ids`.
  - Empty `token_ids`, out-of-range token ID (`< 0` or `>= vocab_size`), negative `max_new_tokens`, negative `temperature`, negative `seed`, `repetition_penalty < 1.0`, `top_k < 1`, `top_p` outside `(0.0, 1.0]`, or invalid `eos_ids` -> fix the offending field and retry.
- **Mid-stream failure (`event: error`)**: If an unexpected runtime error occurs after SSE headers are sent, the server emits `event: error` with `data: {"error":{"code":"...","message":"..."}}` and closes the connection.

---

## Workflow 5: O(1) Turn-Boundary Snapshot, Rewind, and Branching (`snapshot` & `rewind`)

### Goal / When to use
Checkpoint a session's fixed-size recurrent state at turn boundaries in $O(1)$ time, then backtrack on a failed tool call, rejected edit, or speculative branch without re-prefilling the conversation history. Rewinding also restores the session's repetition-control token context (`repetition_penalty` / `no_repeat_ngram_size`) to the exact snapshot boundary.

### Prerequisites
- An active session created with `rewind_depth >= 1` (default is `32`).

### Step-by-step workflow

#### 1. Stream Turn 1 and commit a turn-boundary snapshot

```bash
# Stream Turn 1
curl -sS -N -X POST http://127.0.0.1:8080/v1/sessions/agent-1/stream \
  -H 'Content-Type: application/json' \
  -d '{"token_ids":[1,2,3],"max_new_tokens":4,"temperature":0.0}'

# Commit snapshot #1
curl -sS -X POST http://127.0.0.1:8080/v1/sessions/agent-1/snapshot \
  -H 'Content-Type: application/json' \
  -d '{}'
```

#### 2. Explore Branch A (Turn 2) and optionally snapshot it

```bash
curl -sS -N -X POST http://127.0.0.1:8080/v1/sessions/agent-1/stream \
  -H 'Content-Type: application/json' \
  -d '{"token_ids":[4,5],"max_new_tokens":4,"temperature":0.0}'

# Commit snapshot #2 (now depth=2)
curl -sS -X POST http://127.0.0.1:8080/v1/sessions/agent-1/snapshot
```

#### 3. Rewind by absolute `snapshot_id` OR relative `turns`

By absolute `snapshot_id`:

```bash
curl -sS -X POST http://127.0.0.1:8080/v1/sessions/agent-1/rewind \
  -H 'Content-Type: application/json' \
  -d '{"snapshot_id":1}'
```

Or by relative `turns` hops from the current node (e.g., 1 hop back from `#2` to `#1`):

```bash
curl -sS -X POST http://127.0.0.1:8080/v1/sessions/agent-1/rewind \
  -H 'Content-Type: application/json' \
  -d '{"turns":1}'
```

#### 4. Stream Branch B from the restored snapshot

```bash
curl -sS -N -X POST http://127.0.0.1:8080/v1/sessions/agent-1/stream \
  -H 'Content-Type: application/json' \
  -d '{"token_ids":[6,7],"max_new_tokens":4,"temperature":0.0}'
```

Snapshots are immutable clones: rewinding to `snapshot_id: 1` a second time and streaming the same delta tokens with `temperature: 0.0` yields bit-identical output every time.

### Expected outcome
- `POST /v1/sessions/agent-1/snapshot` returns HTTP `200 OK`:
  ```json
  {
    "session_id": "agent-1",
    "snapshot_id": 1,
    "depth": 1,
    "retained_snapshots": [1]
  }
  ```
- `POST /v1/sessions/agent-1/rewind` returns HTTP `200 OK`:
  ```json
  {
    "session_id": "agent-1",
    "snapshot_id": 1,
    "depth": 1,
    "retained_snapshots": [1, 2]
  }
  ```
- The subsequent `POST /v1/sessions/agent-1/stream` reports `"prefill_used": false` because the restored session extends the live recurrent state via `step`.

### Common errors & recovery
- **`404 session_not_found`**: Checked *before* rewind payload validation; verify the session ID exists and was not evicted.
- **`404 snapshot_not_found`**: The requested `snapshot_id` does not exist or was evicted by the session's `rewind_depth` LRU cap. Inspect `retained_snapshots` from the last snapshot/rewind response and target a retained ID.
- **`400 rewind_disabled`**: The session was created with `rewind_depth=0`. Create a new session with `rewind_depth >= 1` (or restart the server with `--rewind-depth >= 1`).
- **`400 invalid_rewind`**:
  - Both or neither of `snapshot_id` and `turns` provided -> pass exactly one.
  - `snapshot_id < 0` or `turns < 1` -> pass valid integer bounds.
  - `turns` exceeds retained history depth -> check `depth` / `retained_snapshots` and request fewer hops.
  - **Safety guarantee:** Any rejected rewind leaves the live session state untouched.

---

## Reference: Structured JSON Error Envelopes & Recovery Matrix

Every HTTP error response — including malformed paths, unsupported HTTP methods (such as `PUT`, `PATCH`, `OPTIONS`), and transport errors — returns `Content-Type: application/json; charset=utf-8` with the uniform envelope (never HTML):

```json
{
  "error": {
    "code": "invalid_request",
    "message": "provide exactly one of `token_ids` or `prompt`"
  }
}
```

| HTTP Status | `error.code` | Common Triggers | Recovery |
|---|---|---|---|
| `400 Bad Request` | `invalid_request` | Malformed JSON, non-object JSON body, missing/empty body where required, duplicate `Content-Length`, unsupported `Transfer-Encoding`, body > 16 MiB, invalid `session_id` or `rewind_depth < 0`, invalid stream parameters (`token_ids`/`prompt` xor, out-of-range IDs, negative `max_new_tokens`/`temperature`/`seed`, `repetition_penalty < 1.0`, `top_k < 1`, `top_p` out of `(0, 1]`, `prompt` without tokenizer) | Fix the request payload or headers per the message and retry. |
| `400 Bad Request` | `rewind_disabled` | `snapshot` or `rewind` called on a session created with `rewind_depth=0` | Use a session created with `rewind_depth >= 1`. |
| `400 Bad Request` | `invalid_rewind` | Missing or both `snapshot_id` and `turns`, `snapshot_id < 0`, `turns < 1`, or `turns` deeper than retained history | Provide exactly one valid selector within retained history depth. |
| `404 Not Found` | `not_found` | Unknown route or path with interior empty segments (e.g., `/v1/sessions//stream`) | Verify the endpoint path against the Endpoint Summary table. |
| `404 Not Found` | `session_not_found` | Unknown, deleted, or LRU-evicted `session_id` on `DELETE`, `stream`, `snapshot`, or `rewind` | Allocate a new session via `POST /v1/sessions` (increase `--max-concurrent` if evictions are unexpected). |
| `404 Not Found` | `snapshot_not_found` | Unknown or LRU-evicted `snapshot_id` on `rewind` | Choose an ID from `retained_snapshots` or increase `rewind_depth`. |
| `405 Method Not Allowed` | `method_not_allowed` | Wrong HTTP verb on a known route (e.g., `POST /v1/model/info`, `GET /v1/sessions`, `OPTIONS /v1/sessions`); response includes `Allow` header | Retry using the HTTP method advertised in the `Allow` response header. |
| `409 Conflict` | `session_already_exists` | `POST /v1/sessions` with an already-active `session_id` | Reuse the active session, `DELETE` it first, or choose a distinct `session_id`. |
| `500 Internal Server Error` | `internal_error` | Unhandled backend/runtime exception during request or mid-SSE stream | Inspect server `stderr` logs; verify weights/config compatibility and backend health. |
| `4xx`/`5xx` | `http_error` | Low-level HTTP protocol error emitted by `BaseHTTPRequestHandler.send_error` (e.g., unsupported HTTP verb outside `GET`/`POST`/`DELETE`/`PUT`/`PATCH`/`OPTIONS`) | Send a valid HTTP/1.1 request using a supported method. |

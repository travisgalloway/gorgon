# stateful-model-server-seam Specification

## Purpose

Defines the stateful HTTP/SSE model server seam wrapping `ModelInterface` (`mlx_backend` on macOS, `cuda_backend` on Linux/Windows) with persistent SSM + hybrid KV sessions, streaming delta decode at native speed (zero per-token LSP logit masking), and $O(1)$ turn-boundary snapshot/rewind.

## ADDED Requirements

### Requirement: Model Capability and Budget Discovery (`GET /v1/model/info`)
The server SHALL expose `GET /v1/model/info` returning a JSON object with `vocab_size`, `max_ctx`, `supports_rewind`, `backend`, `per_session_state_bytes`, `max_concurrent`, `active_sessions`, and `lsp_masking` (`false`).

#### Scenario: Query model info on a rewind-enabled server
- **WHEN** a client sends `GET /v1/model/info` to a running server with `default_rewind_depth >= 1`
- **THEN** the server responds with HTTP `200` and JSON containing `vocab_size` equal to the model config's `vocab_size`, `max_ctx` as a positive integer, `supports_rewind: true`, `lsp_masking: false`, and integer `per_session_state_bytes` matching `per_session_state_bytes(model.config)`

#### Scenario: Query model info when rewind is disabled
- **WHEN** a client sends `GET /v1/model/info` to a server configured with `default_rewind_depth=0`
- **THEN** the server responds with HTTP `200` and `supports_rewind: false`

### Requirement: Persistent Session Lifecycle (`POST /v1/sessions`, `DELETE /v1/sessions/{id}`)
The server SHALL expose `POST /v1/sessions` to allocate a persistent recurrent state slot in `SessionStore` (and an attached `SessionHistory` when `rewind_depth >= 1`) and `DELETE /v1/sessions/{id}` to release a session.

#### Scenario: Create session with auto-generated ID
- **WHEN** a client sends `POST /v1/sessions` with an empty or `{}` JSON body
- **THEN** the server responds with HTTP `201`, a newly generated non-empty `session_id`, `supports_rewind`, `rewind_depth`, and `evicted_session_ids`

#### Scenario: Create session with explicit ID and LRU eviction
- **WHEN** a server has `max_concurrent=2` with active sessions `"s1"` and `"s2"`, and a client sends `POST /v1/sessions` with `{"session_id": "s3"}`
- **THEN** the server responds with HTTP `201`, `session_id: "s3"`, and `evicted_session_ids: ["s1"]`, and subsequent requests for `"s1"` return HTTP `404`

#### Scenario: Duplicate or invalid session creation is rejected
- **WHEN** a client sends `POST /v1/sessions` with an already-existing `session_id`
- **THEN** the server responds with HTTP `409` and a structured JSON error envelope
- **WHEN** a client sends `POST /v1/sessions` with `rewind_depth < 0` or an invalid `session_id` (empty or containing `/`)
- **THEN** the server responds with HTTP `400` and a structured JSON error envelope

#### Scenario: Delete an existing or missing session
- **WHEN** a client sends `DELETE /v1/sessions/{id}` for an active session
- **THEN** the server removes the session and its rewind history and responds with HTTP `200`
- **WHEN** a client sends `DELETE /v1/sessions/{id}` for an unknown session
- **THEN** the server responds with HTTP `404`

### Requirement: Streaming Delta Decode with Zero Live LSP Masking (`POST /v1/sessions/{id}/stream`)
The server SHALL expose `POST /v1/sessions/{id}/stream` to consume delta input tokens into the session's persistent recurrent state and stream generated tokens over Server-Sent Events (`text/event-stream`) with zero per-token LSP logit masking.

#### Scenario: Fresh session uses parallel prefill and streams token and done events
- **WHEN** a client sends `POST /v1/sessions/{id}/stream` on a newly created session with `{"token_ids": [1, 2, 3], "max_new_tokens": 4, "temperature": 0.0}`
- **THEN** the server responds with HTTP `200` and `Content-Type: text/event-stream`, consumes the prompt via parallel `prefill`, emits one `event: token` frame per generated token (`data: {"token_id": ..., "text": ..., "index": ...}`), and terminates with `event: done` reporting `generated_tokens`, `finish_reason`, `prompt_tokens: 3`, and `prefill_used: true`

#### Scenario: Subsequent turn extends live session via delta step without re-prefill
- **WHEN** a client sends a second `POST /v1/sessions/{id}/stream` on the same session with delta `token_ids`
- **THEN** the server extends the existing state using per-token `step` (`prefill_used: false`) and streams tokens identical to running `src/serve/generate.py` over `SessionStore` with `prefill=False`

#### Scenario: Zero-token delta ingest updates session state without sampling
- **WHEN** a client sends `POST /v1/sessions/{id}/stream` with `max_new_tokens: 0` and non-empty `token_ids`
- **THEN** the server consumes `token_ids` into the session state, emits zero `event: token` frames, and emits `event: done` with `generated_tokens: 0` and `finish_reason: "length"`

#### Scenario: EOS stop and validation failures
- **WHEN** a generated token matches a configured `eos_ids` entry
- **THEN** the server stops without emitting the EOS token and emits `event: done` with `finish_reason: "eos"`
- **WHEN** a client sends `POST /v1/sessions/{id}/stream` with an unknown session ID
- **THEN** the server responds with HTTP `404` JSON error before starting an SSE stream
- **WHEN** a client sends empty `token_ids`, negative `max_new_tokens`, out-of-range token IDs, negative `temperature`, `repetition_penalty < 1.0`, or both/neither `token_ids` and `prompt`
- **THEN** the server responds with HTTP `400` JSON error before starting an SSE stream

### Requirement: O(1) Turn-Boundary Snapshot and Rewind (`POST /v1/sessions/{id}/snapshot`, `POST /v1/sessions/{id}/rewind`)
The server SHALL expose `POST /v1/sessions/{id}/snapshot` to commit an independent cloned state snapshot to the session's `RewindTree` and `POST /v1/sessions/{id}/rewind` to restore a prior snapshot by `snapshot_id` or relative `turns` count, producing bit-identical continuations to `SessionHistory` and `RewindTree`.

#### Scenario: Snapshot and exact turn-boundary rewind match SessionStore and RewindTree
- **WHEN** a client streams Turn 1, calls `POST /v1/sessions/{id}/snapshot` (receiving `snapshot_id`), streams Turn 2, calls `POST /v1/sessions/{id}/rewind` with `{"snapshot_id": snapshot_id}`, and streams Turn 2b
- **THEN** the Turn 2b token sequence is identical to a direct `SessionStore` + `SessionHistory` run performing the same prefill, snapshot, rewind, and generation steps

#### Scenario: Repeated branching from the same snapshot preserves snapshot immutability
- **WHEN** a client rewinds to the same `snapshot_id` twice and streams identical delta tokens with greedy decoding (`temperature: 0.0`)
- **THEN** both branches emit identical token sequences, proving the retained snapshot was not mutated by the first branch

#### Scenario: Rewind by relative turn count and error handling
- **WHEN** a client commits two turn snapshots and calls `POST /v1/sessions/{id}/rewind` with `{"turns": 1}`
- **THEN** the server restores the parent snapshot and responds with HTTP `200` and the landed `snapshot_id`
- **WHEN** a client requests an unknown or LRU-evicted `snapshot_id`
- **THEN** the server responds with HTTP `404` and a structured JSON error envelope
- **WHEN** a client requests `turns < 1`, rewinds past retained history, omits both `snapshot_id` and `turns`, provides both, or targets a session with `rewind_depth == 0`
- **THEN** the server responds with HTTP `400` and a structured JSON error envelope

### Requirement: Portable Hardware Seam and LSP Isolation
The stateful model server module (`src/serve/server.py`) SHALL reside strictly above the `ModelInterface` hardware seam and MUST NEVER import `mlx`, `torch`, `bitsandbytes`, or `src.lsp` at module import time.

#### Scenario: Fresh-subprocess import guard passes with src.serve.server registered
- **WHEN** `tests/test_import_guard.py` imports every module in `PORTABLE_MODULES` (including `src.serve.server`) in a fresh Python interpreter
- **THEN** neither `mlx`, `torch`, `bitsandbytes`, nor any `src.lsp` submodule appears in `sys.modules`

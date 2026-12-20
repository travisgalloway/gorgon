# stateful-model-server-seam Specification

## Purpose

Defines the stateful HTTP/SSE model server seam wrapping `ModelInterface` (`mlx_backend` on macOS, `cuda_backend` on Linux/Windows) with persistent SSM + hybrid KV sessions, streaming delta decode at native speed (zero per-token LSP logit masking), and $O(1)$ turn-boundary snapshot/rewind.

## Requirements

### Requirement: Model Capability and Budget Discovery (`GET /v1/model/info`)
The server SHALL expose `GET /v1/model/info` returning a JSON object with `vocab_size`, `max_ctx`, `supports_rewind`, `backend`, `per_session_state_bytes`, `kv_cache_bytes_per_token`, `active_memory_bytes`, `memory_budget_bytes`, `token_quantum`, `max_concurrent`, `active_sessions`, and `lsp_masking` (`false`).

#### Scenario: Query model info on a rewind-enabled server
- **WHEN** a client sends `GET /v1/model/info` to a running server with `default_rewind_depth >= 1`
- **THEN** the server responds with HTTP `200` and JSON containing `vocab_size` equal to the model config's `vocab_size`, `max_ctx` as a positive integer, `supports_rewind: true`, `lsp_masking: false`, integer `per_session_state_bytes`, integer `kv_cache_bytes_per_token`, non-negative integer `active_memory_bytes`, integer `token_quantum`, and `memory_budget_bytes` (integer or `null`)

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
The server SHALL expose `POST /v1/sessions/{id}/stream` to consume delta input tokens into the session's persistent recurrent state via parallel prefill (`prefill` when fresh, `prefill_with_state` when continuing a live or rewound session) and stream generated tokens over Server-Sent Events (`text/event-stream`) in interleaved token quanta with zero per-token LSP logit masking.

#### Scenario: Fresh session uses parallel prefill and streams token and done events
- **WHEN** a client sends `POST /v1/sessions/{id}/stream` on a newly created session with `{"token_ids": [1, 2, 3], "max_new_tokens": 4, "temperature": 0.0}`
- **THEN** the server responds with HTTP `200` and `Content-Type: text/event-stream`, consumes the prompt via parallel `prefill`, emits one `event: token` frame per generated token (`data: {"token_id": ..., "text": ..., "index": ...}`), and terminates with `event: done` reporting `generated_tokens`, `finish_reason`, `prompt_tokens: 3`, and `prefill_used: true`

#### Scenario: Subsequent or rewound turn extends live session via stateful parallel prefill
- **WHEN** a client sends a second `POST /v1/sessions/{id}/stream` on an active or rewound session with delta `token_ids` on a model implementing `prefill_with_state`
- **THEN** the server extends the existing state using `prefill_with_state` (`prefill_used: true`) and streams tokens identical to token-by-token `step` continuation

#### Scenario: Subsequent turn extends live session via delta step without re-prefill
- **WHEN** a client sends a second `POST /v1/sessions/{id}/stream` on the same session with delta `token_ids` on a legacy model that does not implement `prefill_with_state`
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

### Requirement: Stateful Parallel Suffix Prefill (`ModelInterface.prefill_with_state`)
The hardware seam and both concrete backends (`cuda_backend` and `mlx_backend`) SHALL expose `prefill_with_state(token_batch, state, *, last_only=False) -> (logits, new_state)` to consume a multi-token suffix in one parallel scan starting from an arbitrary existing `State` without resetting recurrent or positional context.

#### Scenario: Suffix prefill matches fresh full-prompt prefill in fp32 across all layer types
- **WHEN** a model consumes a prefix token sequence into `state_prefix` (via `prefill` or `step`) and then calls `prefill_with_state(suffix_tokens, state_prefix)` on a configuration containing Mamba-2, GDN-2, GQA/MLA attention, Engram, Block AttnRes, or LatentMoE layers
- **THEN** the returned suffix logits and carry-out `new_state` match a fresh `prefill(prefix + suffix)` (and pure token-by-token `step` from `init_state`) element-wise in fp32 within `~1e-4` relative tolerance (`atol=1e-5`), on both `cuda_backend` and `mlx_backend`

#### Scenario: Last-only logits shortcut and non-aliasing state contract
- **WHEN** a caller invokes `prefill_with_state(suffix_tokens, state_prefix, last_only=True)`
- **THEN** the returned logits have shape `(batch, vocab_size)` matching the final position of `last_only=False`, and the input `state_prefix` is not mutated in place

#### Scenario: Short suffix smaller than conv width or Engram order
- **WHEN** a caller invokes `prefill_with_state` with `len(suffix_tokens) < d_conv - 1` or `len(suffix_tokens) < engram_max_order - 1` (including `L == 1`)
- **THEN** the updated conv windows and Engram token history retain the trailing elements of the prior state concatenated with the new suffix, matching token-by-token `step`

#### Scenario: Rewound snapshot resumes with parallel suffix prefill
- **WHEN** a session is restored to a prior snapshot via `set_state` or `POST /v1/sessions/{id}/rewind` and receives a multi-token suffix via `SessionStore.prefill`
- **THEN** `SessionStore.prefill` dispatches to `prefill_with_state` using the restored state (recovering attention RoPE offset from the cached KV length and GDN-2 offset from its state) and produces outputs identical to stepping the suffix token by token

### Requirement: Token-Quantum Interleaved Multi-Session Scheduling
The stateful model service SHALL execute concurrent streaming sessions on its single affinity worker thread in bounded token quanta (`token_quantum`, default `6`, configurable via service constructor and `--token-quantum`) rather than holding the worker lock across an entire stream.

#### Scenario: Concurrent streams make interleaved progress without head-of-line blocking
- **WHEN** two or more clients simultaneously stream multi-token responses over `POST /v1/sessions/{id}/stream` on distinct sessions with `max_new_tokens > token_quantum`
- **THEN** the worker yields between token quanta so both clients receive token frames in interleaved slices before either stream finishes, with zero state cross-contamination and identical token sequences to isolated single-client runs

#### Scenario: MLX Metal thread affinity and per-session ordering are preserved
- **WHEN** concurrent `/v1/sessions/{id}/stream`, `snapshot`, `rewind`, and `delete` requests arrive on a multi-threaded HTTP server
- **THEN** every `ModelInterface` operation executes exclusively on the dedicated affinity worker thread, and operations targeting the same session serialize cleanly at quantum boundaries

#### Scenario: Client disconnect halts generation at the current token without blocking peers
- **WHEN** one streaming client disconnects mid-generation while another client is actively streaming
- **THEN** the disconnected stream terminates cleanly with `finish_reason: "client_disconnect"` without corrupting its session state or delaying the peer stream

### Requirement: KV-Aware Session Memory Budgeting and Eviction
`SessionStore` SHALL account for both fixed per-session recurrent/Engram state bytes and dynamic per-token attention KV cache bytes when enforcing `memory_budget_bytes` and reporting live memory usage.

#### Scenario: Fixed state accounting includes Engram state alongside recurrent state
- **WHEN** `per_session_state_bytes(config)` is computed for a model with Engram layers enabled
- **THEN** the byte count includes the Engram token history and depthwise conv state in addition to the Mamba-2 or GDN-2 recurrent state

#### Scenario: Growing attention KV cache triggers LRU eviction under memory budget
- **WHEN** `SessionStore` is configured with `memory_budget_bytes` on a hybrid model with attention layers and multiple sessions grow their KV caches via `prefill` or `step` until total live memory exceeds `memory_budget_bytes`
- **THEN** `SessionStore` evicts the least-recently-used other session(s) to stay within `memory_budget_bytes` (never evicting the currently active session) and accurately updates reported live memory bytes

#### Scenario: Pure recurrent models without attention layers retain exact fixed-size budgeting
- **WHEN** `SessionStore` manages sessions for a model with `n_attention_layers == 0`
- **THEN** per-session KV cache bytes remain `0` regardless of token position and admission capacity matches `memory_budget_bytes // per_session_state_bytes(config)`

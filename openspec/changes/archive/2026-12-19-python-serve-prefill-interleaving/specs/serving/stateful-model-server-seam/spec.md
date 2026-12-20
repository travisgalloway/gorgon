# Delta for serving/stateful-model-server-seam

## ADDED Requirements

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

## MODIFIED Requirements

### Requirement: Model Capability and Budget Discovery (`GET /v1/model/info`)
The server SHALL expose `GET /v1/model/info` returning a JSON object with `vocab_size`, `max_ctx`, `supports_rewind`, `backend`, `per_session_state_bytes`, `kv_cache_bytes_per_token`, `active_memory_bytes`, `memory_budget_bytes`, `token_quantum`, `max_concurrent`, `active_sessions`, and `lsp_masking` (`false`).

#### Scenario: Query model info on a rewind-enabled server
- **WHEN** a client sends `GET /v1/model/info` to a running server with `default_rewind_depth >= 1`
- **THEN** the server responds with HTTP `200` and JSON containing `vocab_size` equal to the model config's `vocab_size`, `max_ctx` as a positive integer, `supports_rewind: true`, `lsp_masking: false`, integer `per_session_state_bytes`, integer `kv_cache_bytes_per_token`, non-negative integer `active_memory_bytes`, integer `token_quantum`, and `memory_budget_bytes` (integer or `null`)

#### Scenario: Query model info when rewind is disabled
- **WHEN** a client sends `GET /v1/model/info` to a server configured with `default_rewind_depth=0`
- **THEN** the server responds with HTTP `200` and `supports_rewind: false`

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

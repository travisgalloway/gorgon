# streaming-model-client Specification

## Purpose

Defines the cross-platform Rust streaming model client (`harness/crates/gorgon-client`) including wire compatibility with `src/serve/server.py`, bounded SSE decoding, incremental `<tool_call>` parsing and schema validation, generic LRU `RewindTree<T>`, and OpenAI-compatible fallback.

## Requirements

### Requirement: Stateful Model Server Wire Compatibility
The model client crate SHALL implement an HTTP/SSE client wire-compatible with `src/serve/server.py`, covering `GET /v1/model/info`, `POST /v1/sessions`, `DELETE /v1/sessions/{id}`, `POST /v1/sessions/{id}/stream`, `POST /v1/sessions/{id}/snapshot`, and `POST /v1/sessions/{id}/rewind`, including structured JSON error envelope decoding (`{"error": {"code": ..., "message": ...}}`).

#### Scenario: Model info and session lifecycle round-trip
- **WHEN** the client queries `GET /v1/model/info`, creates a session via `POST /v1/sessions` (with optional `session_id` and `rewind_depth`), and deletes it via `DELETE /v1/sessions/{id}`
- **THEN** it deserializes `vocab_size`, `max_ctx`, `supports_rewind`, `backend`, `per_session_state_bytes`, `max_concurrent`, `active_sessions`, `lsp_masking`, `session_id`, `rewind_depth`, and `evicted_session_ids` accurately

#### Scenario: Streaming SSE frames decode token, done, and error events
- **WHEN** the client sends `POST /v1/sessions/{id}/stream` with either `token_ids` or `prompt` and sampling parameters (`max_new_tokens`, `temperature`, `top_k`, `top_p`, `repetition_penalty`, `no_repeat_ngram_size`, `seed`, `eos_ids`)
- **THEN** it parses incremental `text/event-stream` chunks (including CRLF/LF line endings, multi-chunk split frames, and comment lines) into typed `Token { token_id, text, index }`, `Done { session_id, generated_tokens, finish_reason, prompt_tokens, prefill_used }`, and `Error { code, message }` events

#### Scenario: Snapshot and rewind requests match server schema
- **WHEN** the client calls `POST /v1/sessions/{id}/snapshot` and subsequently calls `POST /v1/sessions/{id}/rewind` with either `{"snapshot_id": n}` or `{"turns": k}`
- **THEN** it parses `{session_id, snapshot_id, depth, retained_snapshots}` and maps HTTP `400`/`404`/`409` responses into typed client errors carrying the server's `code` and `message`

#### Scenario: Client rejects invalid mutually-exclusive request inputs before network I/O
- **WHEN** a caller constructs a stream request with both or neither `token_ids` and `prompt`, or a rewind request with both or neither `snapshot_id` and `turns`
- **THEN** the client type system or validator rejects the invalid combination before sending an HTTP request

### Requirement: Incremental Tool-Call Parser and Schema Validator
The model client crate SHALL parse `<tool_call>{json}</tool_call>` blocks from both complete assistant responses and incremental token streams, validate calls against declared tool schemas (including MCP `mcp__<server>__<tool>` naming rules), and produce structured schema-error recovery envelopes matching `src/data/tool_sources.py`.

#### Scenario: Parse single and multiple tool calls from streamed chunks
- **WHEN** an assistant stream delivers `<tool_call>{"name":"read","arguments":{"path":"src/lib.rs"}}</tool_call>` split across arbitrary UTF-8 chunk boundaries alongside prose or `<think>...</think>` blocks
- **THEN** the incremental parser emits text deltas outside tool blocks and extracts each complete `ToolCall { name, arguments }` once its closing `</tool_call>` tag arrives

#### Scenario: Malformed JSON or unclosed tool-call block produces a structured parse error
- **WHEN** a `<tool_call>` block contains invalid JSON, lacks required `"name"`/`"arguments"` fields, or reaches end-of-stream without `</tool_call>`
- **THEN** the parser returns a typed parse error without panicking

#### Scenario: Schema validation and MCP tool naming enforcement
- **WHEN** a parsed tool call is validated against declared tool schemas
- **THEN** unknown tool names, non-object arguments, or missing required parameters yield a structured recovery envelope (`is_error: true`, `error_code`, `missing_parameters`, `expected_parameters`, `hint`), and MCP tool names are validated against `^mcp__[a-z0-9][a-z0-9_-]*__[a-z0-9][a-z0-9_-]*$` without double underscores inside segments

### Requirement: Client-Side LRU Turn-Boundary Rewind Tree
The model client crate SHALL provide a generic LRU-capped `RewindTree<T>` mirroring `src/serve/rewind.py` semantics so both stateful sessions (tracking server `snapshot_id` + turn metadata) and stateless OpenAI-compat sessions (tracking message history prefixes) support $O(1)$ turn-boundary branching and undo.

#### Scenario: Commit, branch, and rewind preserve tree topology
- **WHEN** a caller commits snapshots `n0 -> n1 -> n2`, rewinds to `n1`, and commits `n3`
- **THEN** `n1` has children `[n2, n3]`, `current()` returns `Some(n3)`, and rewinding to `n2` or `n1` restores the exact associated payload without mutating stored nodes

#### Scenario: LRU eviction reparents children and never evicts the current node
- **WHEN** commits exceed `max_depth`
- **THEN** the least-recently-used non-current node is evicted, its children are reparented onto the evicted node's parent, rewinding touches a node to refresh its recency, and rewinding to an evicted ID returns a typed `SnapshotNotFound` error

#### Scenario: Relative turn-hop rewind validates bounds
- **WHEN** a caller requests `rewind_turns(k)` with `k == 0` or `k` greater than the current node's ancestor depth
- **THEN** the tree returns a typed `InvalidRewind` error without mutating `current()`

### Requirement: Stateless OpenAI-Compatible Fallback Client
The model client crate SHALL provide a fallback client targeting OpenAI-compatible `/v1/chat/completions` (`stream: true`) endpoints (including `gorgon-serve`), managing conversation history locally, passing tool declarations, assembling streamed text, `reasoning_content`, indexed `delta.tool_calls`, and token `usage`, and implementing snapshot/rewind via history-length truncation.

#### Scenario: OpenAI-compatible SSE stream decodes delta content and tool calls
- **WHEN** the fallback client posts messages and optional tool declarations to `/v1/chat/completions` with `stream: true` and receives `choices[0].delta.reasoning_content`, `choices[0].delta.content`, and incremental `choices[0].delta.tool_calls` frames terminated by `data: [DONE]`
- **THEN** it yields incremental chunks, assembles each indexed tool call's name and JSON arguments into typed `ToolCall` records, records reported token usage when present, appends the completed assistant turn to local history, and reports the terminal `finish_reason`

#### Scenario: Snapshot and rewind truncate local message history on fallback client
- **WHEN** a caller snapshots after Turn 1, executes Turn 2, rewinds to the Turn 1 snapshot, and executes Turn 2b
- **THEN** the fallback client sends only the Turn 1 history plus Turn 2b input to `/v1/chat/completions`, excluding Turn 2 messages

### Requirement: Bounded Connect, Request, and Stream-Idle Timeouts
Both the stateful model client and the OpenAI-compatible fallback client SHALL enforce configurable connect, request, and per-chunk SSE stream-idle timeouts so hung connections or stalled token streams fail cleanly with a typed timeout error rather than blocking indefinitely.

#### Scenario: Stalled SSE stream triggers typed stream-idle timeout error
- **WHEN** an upstream stateful or OpenAI-compatible server opens an HTTP 200 `text/event-stream` response and stops sending bytes longer than the configured stream-idle timeout
- **THEN** the client aborts the stream read and returns a typed `StreamTimeout` error without panicking or hanging the calling task

#### Scenario: Unresponsive TCP endpoint triggers typed connect or request timeout
- **WHEN** a client targets an endpoint that fails to respond within the configured connect or request timeout
- **THEN** the client aborts the HTTP call and returns a typed timeout error distinguishable from HTTP 4xx/5xx server errors

## MODIFIED Requirements

### Requirement: Stateless OpenAI-Compatible Fallback Client
The model client crate SHALL provide a fallback client targeting OpenAI-compatible `/v1/chat/completions` (`stream: true`) endpoints (including `gorgon-serve`), managing conversation history locally, passing tool declarations, assembling streamed text, `reasoning_content`, indexed `delta.tool_calls`, and token `usage`, and implementing snapshot/rewind via history-length truncation.

#### Scenario: OpenAI-compatible SSE stream decodes delta content and tool calls
- **WHEN** the fallback client posts messages and optional tool declarations to `/v1/chat/completions` with `stream: true` and receives `choices[0].delta.reasoning_content`, `choices[0].delta.content`, and incremental `choices[0].delta.tool_calls` frames terminated by `data: [DONE]`
- **THEN** it yields incremental chunks, assembles each indexed tool call's name and JSON arguments into typed `ToolCall` records, records reported token usage when present, appends the completed assistant turn to local history, and reports the terminal `finish_reason`

#### Scenario: Snapshot and rewind truncate local message history on fallback client
- **WHEN** a caller snapshots after Turn 1, executes Turn 2, rewinds to the Turn 1 snapshot, and executes Turn 2b
- **THEN** the fallback client sends only the Turn 1 history plus Turn 2b input to `/v1/chat/completions`, excluding Turn 2 messages

## ADDED Requirements

### Requirement: Bounded Connect, Request, and Stream-Idle Timeouts
Both the stateful model client and the OpenAI-compatible fallback client SHALL enforce configurable connect, request, and per-chunk SSE stream-idle timeouts so hung connections or stalled token streams fail cleanly with a typed timeout error rather than blocking indefinitely.

#### Scenario: Stalled SSE stream triggers typed stream-idle timeout error
- **WHEN** an upstream stateful or OpenAI-compatible server opens an HTTP 200 `text/event-stream` response and stops sending bytes longer than the configured stream-idle timeout
- **THEN** the client aborts the stream read and returns a typed `StreamTimeout` error without panicking or hanging the calling task

#### Scenario: Unresponsive TCP endpoint triggers typed connect or request timeout
- **WHEN** a client targets an endpoint that fails to respond within the configured connect or request timeout
- **THEN** the client aborts the HTTP call and returns a typed timeout error distinguishable from HTTP 4xx/5xx server errors

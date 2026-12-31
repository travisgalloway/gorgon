## MODIFIED Requirements

### Requirement: Phase 1 Google GenAI Native Protocol
The server SHALL expose Google GenAI `v1beta` endpoints (`:generateContent`, `:streamGenerateContent`, `:countTokens`, `GET /v1beta/models`), aliasing any `{model}` slug, mapping `<think>`/`<tool_call>` to thought/`functionCall` parts, echoing opaque `thoughtSignature`, and emitting `finishReason` with `usageMetadata`. On `:streamGenerateContent`, only omitted `alt` or `alt=sse` SHALL be accepted; any other `alt` value SHALL return HTTP `400` (`INVALID_ARGUMENT`).

#### Scenario: Model-name aliasing and streaming SSE response
- **WHEN** a client sends `POST /v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse` with `systemInstruction`, `tools[].functionDeclarations`, and `contents[]`
- **THEN** the server responds with `200 OK` and `text/event-stream` containing incremental `GenerateContentResponse` JSON chunks for thought, text, and `functionCall` parts followed by a final chunk with `finishReason` and `usageMetadata`

#### Scenario: Exact token counting and thoughtSignature round-trip
- **WHEN** a client calls `POST /v1beta/models/gemini-2.5-pro:countTokens` or sends a multi-turn request carrying an opaque `thoughtSignature` on a prior model `functionCall` part
- **THEN** `:countTokens` returns the exact `totalTokens` computed by the loaded HF tokenizer, and multi-turn responses preserve/echo opaque `thoughtSignature` compatibility without rejecting the request

#### Scenario: Unsupported alt query parameter on streamGenerateContent is rejected
- **WHEN** a client sends `POST /v1beta/models/gorgon-0.1.0:streamGenerateContent?alt=json` (or any `alt` value other than `"sse"`)
- **THEN** the server responds with HTTP `400 Bad Request` and a Google GenAI error envelope with `"status": "INVALID_ARGUMENT"` rather than silently falling back to non-streaming generation

### Requirement: Phase 3 OpenAI Chat Completions and Health Endpoints
The server SHALL expose `POST /v1/chat/completions`, `GET /v1/models`, and `GET /healthz`, emitting OpenAI SSE deltas (`reasoning_content`, `content`, `tool_calls`, `finish_reason`) for OpenAI clients and `gorgon-client`. Default `model_id` values across the scheduler and HTTP adapters SHALL use `"gorgon-0.1.0"` rather than legacy `"gorgon-v2"`, and `GET /healthz` SHALL return the canonical base health schema (`status`, `model`).

#### Scenario: Streaming OpenAI chat completion with tool call
- **WHEN** a client sends `POST /v1/chat/completions` with `stream: true` and `tools`
- **THEN** the server streams `data: {...}\n\n` chunks carrying `delta.reasoning_content`, `delta.content`, and `delta.tool_calls`, terminating with `finish_reason` and `data: [DONE]\n\n`

#### Scenario: Malformed request returns structured HTTP error
- **WHEN** a client sends an invalid JSON payload or unsupported empty conversation to any protocol endpoint
- **THEN** the server returns a `400 Bad Request` response with a protocol-appropriate structured JSON error envelope without crashing or leaking internal panics

#### Scenario: Default model identifier uses SemVer gorgon-0.1.0
- **WHEN** `SchedulerConfig::default()` or an Anthropic request omitting `model` is constructed
- **THEN** the default `model_id` is `"gorgon-0.1.0"` and `GET /healthz` reports `"status": "ok"` and `"model": "<active model_id>"`

## ADDED Requirements

### Requirement: Sampling Parameter Boundary Validation
The scheduler and all HTTP protocol adapters (`OpenAI`, `Anthropic`, `Google GenAI`) SHALL validate sampling parameters before enqueueing generation: `temperature` MUST be finite and `>= 0.0`, `top_p` MUST be finite and in `(0.0, 1.0]`, and `max_tokens` MUST be within `1..=32768`. Invalid sampling values SHALL be rejected with HTTP `400 Bad Request` in the protocol's native structured JSON error envelope.

#### Scenario: Negative, NaN, or infinite temperature is rejected
- **WHEN** a client submits a generation request with `temperature < 0.0` (or non-finite `temperature` via `SchedulerHandle::submit`)
- **THEN** the server rejects the request with HTTP `400 Bad Request` (or `ServeError::BadRequest`) without enqueueing work on the inference worker

#### Scenario: Out-of-range top_p is rejected
- **WHEN** a client submits a generation request with `top_p <= 0.0` or `top_p > 1.0` (or non-finite `top_p`) to OpenAI, Anthropic, or Google GenAI endpoints
- **THEN** the server rejects the request with HTTP `400 Bad Request` in that protocol's native error envelope

#### Scenario: Zero or over-limit max_tokens is rejected
- **WHEN** a client submits a generation request with `max_tokens == 0` or `max_tokens > 32768`
- **THEN** the server rejects the request with HTTP `400 Bad Request` in that protocol's native error envelope

### Requirement: Scheduler Availability Error Mapping
When the inference worker channel is closed or unavailable (`SchedulerClosed`), all HTTP protocol endpoints (`OpenAI`, `Anthropic`, `Google GenAI`) SHALL return HTTP `503 Service Unavailable` in their protocol-native structured JSON error envelope instead of HTTP `400 Bad Request`.

#### Scenario: Closed scheduler returns 503 Service Unavailable across all protocols
- **WHEN** the inference scheduler worker has shut down and a client sends a valid request to `POST /v1/chat/completions`, `POST /v1/messages`, `POST /v1beta/models/{model}:generateContent`, or `POST /v1beta/models/{model}:streamGenerateContent`
- **THEN** the server responds with HTTP `503 Service Unavailable` carrying a protocol-native structured JSON error envelope (`"type": "server_error"` / `"code": "service_unavailable"` for OpenAI, `"type": "overloaded_error"` for Anthropic, `"status": "UNAVAILABLE"` for Google GenAI)

## Purpose

Phased multi-protocol axum HTTP/SSE serving shim exposing Google GenAI v1beta, Anthropic Messages, and OpenAI Chat Completions over a shared ChatML/<think>/<tool_call> pipeline with incremental JSON-schema logit masking.

## Requirements

### Requirement: Shared ChatML Formatter, Streaming Tag FSM, and JSON Logit Masking
All HTTP protocol adapters SHALL normalize requests into a shared internal representation, render prompts using the ChatML + `<think>` + `<tool_call>` contract matching `src/data/chat_template.py`, parse streamed output via an incremental tag FSM across arbitrary token boundaries, and apply JSON-constrained logit masking when structured JSON output is requested.

#### Scenario: Incremental tag FSM handles split tags across token chunks
- **WHEN** the model emits `<think>`, `</think>`, `<tool_call>`, and `</tool_call>` split across arbitrary single-byte or multi-token boundaries
- **THEN** the streaming FSM emits ordered reasoning, text, and validated tool-call events without leaking raw tag delimiters into text deltas

#### Scenario: JSON-constrained decoding for responseMimeType application/json
- **WHEN** a request specifies `generationConfig.responseMimeType = "application/json"` (with or without `responseSchema`)
- **THEN** the sampler masks disallowed next-token logits so that the emitted output parses as valid JSON conforming to the requested constraint

### Requirement: Phase 1 Google GenAI Native Protocol
The server SHALL expose Google GenAI `v1beta` endpoints (`:generateContent`, `:streamGenerateContent`, `:countTokens`, and `GET /v1beta/models`), aliasing any `{model}` slug to the loaded checkpoint, mapping `<think>` and `<tool_call>` to thought and `functionCall` parts, echoing opaque `thoughtSignature` fields, and emitting `finishReason` with `usageMetadata`.

#### Scenario: Model-name aliasing and streaming SSE response
- **WHEN** a client sends `POST /v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse` with `systemInstruction`, `tools[].functionDeclarations`, and `contents[]`
- **THEN** the server responds with `200 OK` and `text/event-stream` containing incremental `GenerateContentResponse` JSON chunks for thought, text, and `functionCall` parts followed by a final chunk with `finishReason` and `usageMetadata`

#### Scenario: Exact token counting and thoughtSignature round-trip
- **WHEN** a client calls `POST /v1beta/models/gemini-2.5-pro:countTokens` or sends a multi-turn request carrying an opaque `thoughtSignature` on a prior model `functionCall` part
- **THEN** `:countTokens` returns the exact `totalTokens` computed by the loaded HF tokenizer, and multi-turn responses preserve/echo opaque `thoughtSignature` compatibility without rejecting the request

### Requirement: Phase 2 Anthropic Messages Protocol
The server SHALL expose `POST /v1/messages` compatible with Claude Code (`ANTHROPIC_BASE_URL`), translating `system`, `tools`, `messages`, `tool_use`, and `tool_result` blocks to ChatML and emitting full Anthropic SSE lifecycle events (`message_start`, `content_block_start`, `content_block_delta`, `content_block_stop` for `thinking`, `text`, and `tool_use`, `message_delta` with `stop_reason: "tool_use" | "end_turn"`, and `message_stop`) as well as non-streaming JSON responses.

#### Scenario: Streaming Anthropic tool_use and thinking lifecycle
- **WHEN** a client posts a streaming `POST /v1/messages` request with tool declarations and the model emits `<think>...</think>` followed by `<tool_call>...</tool_call>`
- **THEN** the SSE stream emits properly ordered `message_start`, `thinking` block start/delta/stop, `tool_use` block start/input_json_delta/stop, `message_delta` with `stop_reason: "tool_use"`, and `message_stop`

### Requirement: Phase 3 OpenAI Chat Completions and Health Endpoints
The server SHALL expose `POST /v1/chat/completions` (streaming SSE and non-streaming JSON), `GET /v1/models`, and `GET /healthz`, emitting OpenAI SSE deltas (`delta.reasoning_content`, `delta.content`, `delta.tool_calls`, `finish_reason: "tool_calls" | "stop"`) for compatibility with OpenAI clients and `gorgon-client`.

#### Scenario: Streaming OpenAI chat completion with tool call
- **WHEN** a client sends `POST /v1/chat/completions` with `stream: true` and `tools`
- **THEN** the server streams `data: {...}\n\n` chunks carrying `delta.reasoning_content`, `delta.content`, and `delta.tool_calls`, terminating with `finish_reason` and `data: [DONE]\n\n`

#### Scenario: Malformed request returns structured HTTP error
- **WHEN** a client sends an invalid JSON payload or unsupported empty conversation to any protocol endpoint
- **THEN** the server returns a `400 Bad Request` response with a protocol-appropriate structured JSON error envelope without crashing or leaking internal panics

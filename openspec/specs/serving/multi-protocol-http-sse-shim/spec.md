## Purpose

Phased multi-protocol axum HTTP/SSE serving shim exposing Google GenAI v1beta, Anthropic Messages, and OpenAI Chat Completions over a shared ChatML/<think>/<tool_call> pipeline with incremental JSON-schema logit masking.

## Requirements

### Requirement: Shared ChatML Formatter, Streaming Tag FSM, and JSON Logit Masking
All HTTP protocol adapters SHALL normalize requests into a shared internal representation, render prompts using the ChatML + `<think>` + `<tool_call>` contract matching `src/data/chat_template.py`, parse streamed output via an incremental tag FSM across arbitrary token boundaries without leaking raw control tags or breaking on `</tool_call>` inside JSON string arguments, and apply JSON-constrained logit masking when structured JSON output is requested.

#### Scenario: Incremental tag FSM handles split tags across token chunks
- **WHEN** the model emits `<think>`, `</think>`, `<tool_call>`, and `</tool_call>` split across arbitrary single-byte or multi-token boundaries
- **THEN** the streaming FSM emits ordered reasoning, text, and validated tool-call events without leaking raw tag delimiters into text deltas

#### Scenario: Tool-call JSON strings containing literal closing tags do not prematurely terminate
- **WHEN** the model emits a `<tool_call>` whose JSON string argument contains a literal `</tool_call>` substring (such as editing a prompt template or parser file)
- **THEN** the streaming FSM scans outside JSON string literals, parses the complete tool call intact, and does not leak trailing JSON into assistant text deltas

#### Scenario: Stray closing control tags never leak into assistant text
- **WHEN** the model emits an unmatched `</think>` or `</tool_call>` delimiter in plain text mode
- **THEN** the streaming FSM strips the stray control delimiter and emits only clean assistant prose

#### Scenario: JSON-constrained decoding for responseMimeType application/json
- **WHEN** a request specifies `generationConfig.responseMimeType = "application/json"` (with or without `responseSchema`)
- **THEN** the sampler masks disallowed next-token logits so that the emitted output parses as valid JSON conforming to the requested constraint

### Requirement: Phase 1 Google GenAI Native Protocol
The server SHALL expose Google GenAI `v1beta` endpoints (`:generateContent`, `:streamGenerateContent`, `:countTokens`, `GET /v1beta/models`), aliasing any `{model}` slug, honoring `toolConfig.functionCallingConfig`, mapping `<think>`/`<tool_call>` to thought/`functionCall` parts, preserving call `id` and `thoughtSignature`, and rejecting unsupported `:streamGenerateContent` `alt` values with HTTP `400`.

#### Scenario: Model-name aliasing and streaming SSE response
- **WHEN** a client sends `POST /v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse` with `systemInstruction`, `tools[].functionDeclarations`, and `contents[]`
- **THEN** the server responds with `200 OK` and `text/event-stream` containing incremental `GenerateContentResponse` JSON chunks for thought, text, and `functionCall` parts followed by a final chunk with `finishReason` and `usageMetadata`

#### Scenario: Tool calling config NONE suppresses tool declarations
- **WHEN** a client sends `toolConfig.functionCallingConfig.mode = "NONE"` with declared `tools`
- **THEN** the server omits tool declarations from the rendered ChatML prompt and responds without rejecting the request

#### Scenario: Exact token counting and thoughtSignature round-trip
- **WHEN** a client calls `POST /v1beta/models/gemini-2.5-pro:countTokens` or sends a multi-turn request carrying an opaque `thoughtSignature` (and optional `id`) on a prior model `functionCall` part
- **THEN** `:countTokens` returns the exact `totalTokens` computed by the loaded HF tokenizer, and multi-turn responses preserve/echo opaque `thoughtSignature` compatibility without rejecting the request

#### Scenario: Unsupported alt query parameter on streamGenerateContent is rejected
- **WHEN** a client sends `POST /v1beta/models/gorgon-0.1.0:streamGenerateContent?alt=json` (or any `alt` value other than `"sse"`)
- **THEN** the server responds with HTTP `400 Bad Request` and a Google GenAI error envelope with `"status": "INVALID_ARGUMENT"` rather than silently falling back to non-streaming generation

### Requirement: Phase 2 Anthropic Messages Protocol
The server SHALL expose `POST /v1/messages` and `POST /v1/messages/count_tokens` compatible with Claude Code (`ANTHROPIC_BASE_URL`), translating `system`, `tools`, `tool_choice`, `thinking` (`enabled`, `disabled`, `adaptive`), `messages`, `tool_use`, and array/string `tool_result` blocks (resolving `tool_use_id` to tool names) to ChatML, and emitting full Anthropic SSE lifecycle events and non-streaming JSON responses.

#### Scenario: Streaming Anthropic tool_use and thinking lifecycle
- **WHEN** a client posts a streaming `POST /v1/messages` request with tool declarations and the model emits `<think>...</think>` followed by `<tool_call>...</tool_call>`
- **THEN** the SSE stream emits properly ordered `message_start`, `thinking` block start/delta/stop, `tool_use` block start (`input: {}`), one or more `input_json_delta` frames, `content_block_stop`, `message_delta` with `stop_reason: "tool_use"`, and `message_stop`

#### Scenario: Multi-turn Claude Code array tool_result and adaptive thinking
- **WHEN** a client sends `thinking: { "type": "adaptive" }`, `tool_choice: { "type": "auto" }`, and a follow-up user message containing a `tool_result` block with array `content: [{ "type": "text", "text": "..." }]` referencing a prior `tool_use.id`
- **THEN** the server accepts the request without error, extracts the plain text from the `tool_result` array, resolves the prior tool name in ChatML `<tool_response>`, and completes the turn

#### Scenario: Anthropic token counting endpoint
- **WHEN** a client sends `POST /v1/messages/count_tokens` with `system`, `tools`, and `messages`
- **THEN** the server responds with HTTP `200 OK` and `{"input_tokens": <exact token count>}` computed by the loaded tokenizer

### Requirement: Phase 3 OpenAI Chat Completions and Health Endpoints
The server SHALL expose `POST /v1/chat/completions`, `GET /v1/models`, and `GET /healthz`, accepting standard harness fields (`max_completion_tokens`, `tool_choice`, `parallel_tool_calls`, `stream_options.include_usage`, `developer`/`tool` roles, null optional fields), resolving `tool_call_id` to tool names, emitting multi-frame `delta.tool_calls` SSE streams, and defaulting `model_id` to `"gorgon-0.1.0"`.

#### Scenario: Streaming OpenAI chat completion with tool call
- **WHEN** a client sends `POST /v1/chat/completions` with `stream: true`, `tools`, and `stream_options: { "include_usage": true }` and the model emits a `<tool_call>`
- **THEN** the server streams `data: {...}\n\n` chunks carrying `delta.reasoning_content`, `delta.content`, an opening `delta.tool_calls` chunk with stable `id`, `index`, `type: "function"`, and `function: { "name": ..., "arguments": "" }`, followed by argument chunk(s) with matching `index`, a finish chunk with `finish_reason: "tool_calls"`, a trailing usage chunk with `"choices": []` and `"usage"`, and `data: [DONE]\n\n`

#### Scenario: Standard external-harness request fields and multi-turn tool resolution
- **WHEN** a client sends `max_completion_tokens`, `tool_choice: "none" | "auto" | "required" | { "type": "function", ... }`, `parallel_tool_calls: false`, `"tools": null`, `"tool_calls": null`, `developer` role messages, or `role: "tool"` messages referencing a prior `tool_call_id` without a `name` field
- **THEN** the server accepts the payload without deserialization error, applies `max_completion_tokens` with precedence over `max_tokens`, suppresses tool injection when `tool_choice` is `"none"`, and renders the resolved tool name in the ChatML `<tool_response>` turn

#### Scenario: Malformed request returns structured HTTP error
- **WHEN** a client sends an invalid JSON payload or unsupported empty conversation to any protocol endpoint
- **THEN** the server returns a `400 Bad Request` response with a protocol-appropriate structured JSON error envelope without crashing or leaking internal panics

#### Scenario: Default model identifier uses SemVer gorgon-0.1.0
- **WHEN** `SchedulerConfig::default()` or an Anthropic request omitting `model` is constructed
- **THEN** the default `model_id` is `"gorgon-0.1.0"` and `GET /healthz` reports `"status": "ok"` and `"model": "<active model_id>"`

### Requirement: Effort-Scaled Thinking Budgets and Deterministic Wrap-Up
The server SHALL accept `reasoning_effort` (`none`, `low`, `medium`, `high`, `xhigh`) and explicit thinking-budget parameters across Google GenAI (`v1beta`), Anthropic Messages (`/v1/messages`), and OpenAI Chat Completions (`/v1/chat/completions`) endpoints, mapping default budgets (`none=0`, `low=2048`, `medium=4096`, `high=12288`, `xhigh=unbounded`), returning HTTP 400 on invalid effort values, enforcing `thinking_budget == 0` by masking `<think>` entry, and deterministically injecting a `</think>` wrap-up transition when generation inside `<think>` exhausts a positive thinking budget so the model can emit a valid tool call or final answer.

#### Scenario: `reasoning_effort = "none"` suppresses `<think>` output across protocols
- **WHEN** a client sends `reasoning_effort: "none"` to `/v1/chat/completions`, `thinking: { "type": "disabled" }` or `reasoning_effort: "none"` to `/v1/messages`, or `generationConfig.thinkingConfig.thinkingBudget: 0` to `:generateContent`
- **THEN** the scheduler masks `<think>` entry during sampling and emits no thought deltas while returning the model's answer or tool call

#### Scenario: Positive thinking budget triggers deterministic `</think>` wrap-up
- **WHEN** a request specifies a positive `thinking_budget` (or `reasoning_effort` in `low | medium | high`) and generation remains inside `<think>` when the budget is exhausted
- **THEN** the scheduler deterministically injects `</think>` into the token stream and engine state, closes the thought block, and continues decoding up to `max_tokens` so the model can emit a final answer or tool call instead of truncating mid-thought

#### Scenario: Invalid `reasoning_effort` is rejected
- **WHEN** a client passes an unrecognized `reasoning_effort` string to any protocol endpoint
- **THEN** the server responds with HTTP `400 Bad Request` in that protocol's native error envelope

### Requirement: Streaming Thinking-Loop Circuit Breaker
The server SHALL run a lightweight streaming repetition detector over tokens generated inside `<think>` (detecting repeated n-grams, repeated lines, and oscillating reconsideration clauses) that deterministically closes `</think>` when a reasoning loop is detected, resumes normal answer/tool generation, and emits a structured telemetry event.

#### Scenario: Synthetic repeating `<think>` chain is broken cleanly
- **WHEN** the model emits a repeating n-gram, repeating line, or oscillating reconsideration loop inside `<think>`
- **THEN** the thinking-loop circuit breaker triggers, emits a structured telemetry event with the loop reason and thought token count, injects `</think>` to exit thinking mode, and lets the model produce a final answer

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

# Delta Specification: serving/multi-protocol-http-sse-shim

## ADDED Requirements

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

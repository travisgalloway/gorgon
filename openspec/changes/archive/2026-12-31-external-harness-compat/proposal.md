# Proposal: External Agent Harness Compatibility & Live Codebase-Edit Verification

- **GitHub Issue:** `#668` (`[0.2.0 / Serving] External agent harness compatibility & live codebase-edit verification (OpenCode, Claude Code, Antigravity/agy)`)
- **Depends On:** `#659` (`#660`, `#661`)
- **Feeds Into:** `#602`, `#592` (`0.3.0` post-training tool-schema and multi-turn recovery improvements)

## Why

Gorgon `0.1.0` now runs locally at `78.13 tok/s` on Apple Silicon Metal via the zero-Python Rust/Burn server (`gorgon-serve`), but external coding-agent harnesses (**OpenCode**, **Claude Code**, **Antigravity / agy**) hit real-world wire-protocol friction when driving multi-turn codebase edits: `max_completion_tokens`, `tool_choice`, `parallel_tool_calls`, `stream_options.include_usage`, `thinking.type: "adaptive"`, `/v1/messages/count_tokens`, explicit JSON `null` fields, array-encoded Anthropic `tool_result.content`, unresolved tool names on `role: "tool"` / `tool_result` turns, single-shot unchunked `delta.tool_calls`, and premature `</tool_call>` termination when editing files that contain literal tag strings. Closing these wire gaps and documenting copy-paste client configs makes `gorgon-serve --engine burn` plug-and-play across external coding harnesses on Linux, Windows, and macOS.

## What Changes

### Scope
1. **OpenAI Chat Completions wire hardening (`harness/crates/gorgon-serve/src/http/openai.rs`):**
   - Support `max_completion_tokens` (taking precedence over `max_tokens` when both are provided), `tool_choice` (`"none"`, `"auto"`, `"required"`, or `{"type":"function","function":{"name":...}}`), `parallel_tool_calls`, and `stream_options.include_usage`.
   - Tolerate explicit JSON `null` on optional collection/string fields (`tools`, `tool_calls`, `stop`, `arguments`) and accept object-typed or string-typed `function.arguments` on historical assistant `tool_calls`.
   - Resolve `tool_call_id -> function.name` from prior assistant `tool_calls` so multi-turn `role: "tool"` messages render the true tool name in ChatML `<tool_response>` payloads instead of `"tool"`.
   - Emit standard multi-frame streaming `delta.tool_calls` (opening frame with stable `id`, `index`, `type: "function"`, `function: { name, arguments: "" }`, followed by argument delta frame(s) carrying `index` and `function: { arguments }`, finishing with `finish_reason: "tool_calls"`), emit real Unix `created` timestamps, and emit a dedicated trailing `choices: []` usage chunk when `stream_options.include_usage` is `true`.
2. **Anthropic Messages wire hardening (`harness/crates/gorgon-serve/src/http/anthropic.rs`, `harness/crates/gorgon-serve/src/http/mod.rs`):**
   - Expose `POST /v1/messages/count_tokens` returning `{"input_tokens": N}` for Claude Code context budgeting.
   - Support `thinking.type: "adaptive"`, `tool_choice` (`auto`, `any`, `none`, `tool`, `disable_parallel_tool_use`), and null-tolerant `tools` / `stop_sequences`.
   - Extract text cleanly from array-structured `tool_result.content` blocks (`[{"type":"text","text":"..."}]`), preserve `is_error: true` context, and resolve `tool_use_id -> tool_name` from prior assistant `tool_use` blocks.
   - Emit chunked `input_json_delta` frames during streaming `tool_use` blocks for large file-edit payloads.
3. **Google GenAI `v1beta` wire hardening (`harness/crates/gorgon-serve/src/http/genai.rs`):**
   - Support `toolConfig.functionCallingConfig` (`mode`: `AUTO`, `ANY`, `NONE`, `allowedFunctionNames`), null-tolerant array fields, and optional `id` pass-through on `functionCall` / `functionResponse` parts.
4. **Streaming Tag FSM safety (`harness/crates/gorgon-serve/src/stream_fsm.rs`):**
   - Replace naive `buf.find("</tool_call>")` with JSON-string-aware close-tag scanning so code edits containing literal `</tool_call>` inside JSON string arguments do not corrupt the tool call or leak text.
   - Suppress stray/unmatched `<think>`, `</think>`, `<tool_call>`, `</tool_call>` control tags from leaking into `TextDelta`, and normalize zero-arg tool calls (omitted `arguments` → `{}`) or double-encoded JSON-string `arguments`.
5. **External harness configuration docs & living docs (`docs/usage.md`, `docs/feature-matrix.md`, `docs/test-plan.md`):**
   - Add copy-paste local setup snippets for OpenCode (`opencode.json`), Claude Code (`ANTHROPIC_BASE_URL`), and Antigravity / Gemini CLI / OpenAI-compatible clients against `gorgon-serve --engine burn`.
6. **Multi-turn integration tests & live E2E codebase-edit verification (`harness/crates/gorgon-serve/tests/http_protocols.rs`):**
   - Add deterministic multi-turn integration tests simulating OpenCode, Claude Code, and Antigravity read → edit → verify round-trips across streaming and non-streaming modes.
   - Run live E2E codebase-edit verification against `gorgon-serve --engine burn` on `0.1.0` weights (when `runs/releases/0.1.0/` is present locally or fetched from R2; currently absent from this checkout) and record protocol/model findings for `#602` / `#592`.

### Non-Goals
- No new feature work in the deprecated Python serving stack (`src/serve/`).
- No LSP integration inside the Rust harness (`src/lsp/` remains strictly Python/Linux RLVR only).
- No remote/public multi-tenant serving, authentication, or TLS termination (`gorgon-serve` is strictly for local machines and training pods).
- No model weight retraining, quantization changes, or Burn kernel modifications.

## Capabilities

### New Capabilities
<!-- None; all wire-protocol requirements extend the existing multi-protocol HTTP/SSE serving shim capability. -->

### Modified Capabilities
- `serving/multi-protocol-http-sse-shim`: Extend OpenAI, Anthropic, Google GenAI, and streaming tag FSM requirements to cover external coding-agent harness fields (`max_completion_tokens`, `tool_choice`, `parallel_tool_calls`, `stream_options.include_usage`, `thinking.type: "adaptive"`, `POST /v1/messages/count_tokens`, `toolConfig.functionCallingConfig`), null-tolerant payloads, multi-turn tool-name resolution, chunked streaming tool-call framing, and JSON-string-safe control-tag isolation.

## Impact

- **Affected Rust crates:** `harness/crates/gorgon-serve` (`src/http/mod.rs`, `src/http/openai.rs`, `src/http/anthropic.rs`, `src/http/genai.rs`, `src/stream_fsm.rs`, `src/chat_template.rs`, `tests/http_protocols.rs`). Must build and pass tests on Linux, Windows, and macOS with `unsafe_code = "forbid"`.
- **Backwards compatibility:** Fully backwards-compatible with `gorgon-client` (`OpenAiClient`), existing `gorgon-serve` tests, and all three protocol endpoints.
- **Documentation:** `docs/usage.md`, `docs/feature-matrix.md`, `docs/test-plan.md`.

# Design: External Agent Harness Compatibility (`external-harness-compat`)

## Context

See `proposal.md` for motivation and GitHub issue `#668` scope. `gorgon-serve` (`harness/crates/gorgon-serve`) exposes three HTTP/SSE adapters (`http/openai.rs`, `http/anthropic.rs`, `http/genai.rs`) sharing `chat_template.rs` (ChatML prompt rendering) and `stream_fsm.rs` (incremental `<think>` / `<tool_call>` parsing) on top of `SchedulerHandle` and `BurnGorgonEngine`.

Static audit of the current handlers surfaced concrete wire-level incompatibilities with real external coding harnesses (OpenCode, Claude Code, Antigravity/agy):
- `http/openai.rs`: missing `max_completion_tokens`, `tool_choice`, `parallel_tool_calls`, `stream_options.include_usage`; explicit `null` on `tools`/`tool_calls`/`arguments` fails `serde` deserialization; multi-turn `role: "tool"` messages drop tool names (`"tool"` fallback) because `tool_call_id` is not resolved against prior assistant `tool_calls`; streaming `delta.tool_calls` emits a single combined frame rather than standard header + chunked-arguments framing; `created` is hardcoded to `0`.
- `http/anthropic.rs` & `http/mod.rs`: missing `POST /v1/messages/count_tokens`; `thinking.type: "adaptive"` returns `400 Bad Request`; `tool_result.content` arrays (`[{"type":"text","text":"..."}]`) are raw JSON-stringified instead of extracting text (and `is_error` is ignored); `tool_use_id` is not resolved to the prior tool name; `tool_choice` is ignored; explicit `null` on `tools`/`stop_sequences` fails `serde`.
- `http/genai.rs`: `toolConfig.functionCallingConfig` (`mode`, `allowedFunctionNames`) is ignored; optional `id` on `functionCall`/`functionResponse` is dropped; explicit `null` arrays fail `serde`.
- `stream_fsm.rs`: `FsmMode::ToolCall` uses naive `self.buf.find("</tool_call>")`, which prematurely terminates if a code-edit tool argument contains literal `</tool_call>` inside a JSON string; unmatched `</think>` / `</tool_call>` delimiters in `FsmMode::Text` leak verbatim into `TextDelta`; omitted or stringified `arguments` in `<tool_call>` fail `parse_tool_calls`.

## Goals / Non-Goals

**Goals:**
- Achieve zero-error wire compatibility for OpenCode, Claude Code, and Antigravity/Gemini CLI across streaming and non-streaming multi-turn edit sessions on Linux, Windows, and macOS (`unsafe_code = "forbid"`).
- Keep full backwards compatibility with `gorgon-client` (`OpenAiClient`), existing `http_protocols.rs` tests, and `gorgon-serve` CLI flags (`--engine burn`, `--bundle`, `--device`, `--port`, `--spec-max-k`).
- Document copy-paste local harness configurations in `docs/usage.md` and define a repeatable live E2E codebase-edit verification procedure for `0.1.0` weights.

**Non-Goals:**
- Modifying `BurnGorgonEngine` kernels, tokenizer vocab, or model weights.
- Adding LSP or Python runtime dependencies to `harness/`.
- Implementing remote multi-tenant auth or non-local serving features.

## Architecture & Wire Flow

```mermaid
flowchart LR
    OC["OpenCode / OpenAI SDK<br/>POST /v1/chat/completions"] --> OA["http/openai.rs<br/>null-safe serde, max_completion_tokens,<br/>tool_choice, tool_call_id -> name"]
    CC["Claude Code<br/>POST /v1/messages<br/>POST /v1/messages/count_tokens"] --> AN["http/anthropic.rs<br/>adaptive thinking, tool_choice,<br/>array tool_result, tool_use_id -> name"]
    AG["Antigravity / Gemini CLI<br/>POST /v1beta/models/{m}:*"] --> GA["http/genai.rs<br/>toolConfig, functionCall id,<br/>thoughtSignature"]

    OA --> CT["chat_template.rs<br/>render_chatml + tool_choice policy"]
    AN --> CT
    GA --> CT

    CT --> SCH["scheduler.rs -> BurnGorgonEngine"]
    SCH --> FSM["stream_fsm.rs<br/>JSON-string-aware &lt;/tool_call&gt; scan,<br/>stray-tag stripping, arg normalization"]

    FSM --> OA_OUT["OpenAI SSE<br/>multi-frame delta.tool_calls +<br/>optional choices:[] usage chunk"]
    FSM --> AN_OUT["Anthropic SSE<br/>tool_use start + chunked<br/>input_json_delta + stop"]
    FSM --> GA_OUT["GenAI SSE<br/>thought + functionCall +<br/>thoughtSignature + usageMetadata"]
```

## Decisions

1. **Shared Null-Tolerant Deserialization Helper (`harness/crates/gorgon-serve/src/http/mod.rs`):**
   - **Decision:** Add a small `pub(crate) fn deserialize_null_default<'de, D, T>(...)` helper in `http/mod.rs` used via `#[serde(default, deserialize_with = "crate::http::deserialize_null_default")]` on optional `Vec<...>` and `String` fields across `openai.rs`, `anthropic.rs`, and `genai.rs`.
   - **Rationale:** Real harnesses (OpenCode, LiteLLM, Vercel AI SDK, Anthropic SDK) routinely serialize unset optional arrays as explicit JSON `null` (`"tools": null`, `"tool_calls": null`).
   - **Alternative considered:** Wrapping every field in `Option<Vec<T>>`. Rejected because `deserialize_null_default` keeps handler ergonomics clean and uniform across all three adapters.

2. **Multi-Turn Tool Name Resolution in Adapters (`openai.rs`, `anthropic.rs`):**
   - **Decision:** Maintain a local `HashMap<String, String>` (`tool_call_id -> function.name` / `tool_use_id -> name`) while walking `req.messages` in `build_turns`. Populate `ChatTurn.tool_name` from `msg.name` (if present) or the map lookup.
   - **Rationale:** OpenAI `role: "tool"` and Anthropic `tool_result` omit the tool name and identify the call solely by ID. Resolving the ID preserves exact `<tool_response>{"name": "read_file", ...}</tool_response>` formatting matching SFT/RLVR training data.
   - **Alternative considered:** Changing `chat_template.rs` to use `tool_call_id` instead of `name`. Rejected because the `0.1.0` model was trained on `{"name": ..., "content": ...}` in `src/data/chat_template.py`.

3. **OpenAI Streaming `delta.tool_calls` Framing & `stream_options.include_usage` (`openai.rs`):**
   - **Decision:**
     - Emit each parsed `StreamFsmEvent::ToolCall` as:
       1. Header chunk: `delta: { "tool_calls": [{ "index": idx, "id": call_id, "type": "function", "function": { "name": tc.name, "arguments": "" } }] }`
       2. One or more argument chunks (splitting serialized JSON at UTF-8 char boundaries in ~128-byte slices so multi-frame accumulation is exercised cleanly): `delta: { "tool_calls": [{ "index": idx, "function": { "arguments": slice } }] }`
     - When `stream_options.include_usage == Some(true)`, emit the `finish_reason` chunk with `usage: null` (or omitted) followed by a dedicated trailing chunk `{ "choices": [], "usage": { ... } }` before `data: [DONE]`. When `stream_options` is omitted or `include_usage == false`, keep emitting `usage` on the final `finish_reason` chunk so `gorgon-client` (`OpenAiClient`) and existing tests continue receiving usage without regression.
     - Use `SystemTime::now().duration_since(UNIX_EPOCH)` for `created`.
   - **Rationale:** Matches the OpenAI streaming specification expected by `@ai-sdk/openai-compatible` (OpenCode) and `openai` SDKs while preserving 100% compatibility with `gorgon-client/src/openai.rs::StreamAccumulator` (which merges `delta.tool_calls` by `index`, appending `function.arguments` across chunks, and reads `usage` from any chunk).
   - **Alternative considered:** Streaming raw tokens directly into `delta.tool_calls` before `</tool_call>` closes. Rejected because malformed tool JSON could not be cleanly degraded to text once `tool_calls` headers were already emitted to the client.

4. **Anthropic `thinking.type: "adaptive"`, Array `tool_result`, and `/v1/messages/count_tokens` (`anthropic.rs`, `http/mod.rs`):**
   - **Decision:**
     - Map `thinking.type == "adaptive"` to `thinking_budget = t.budget_tokens` (or `None` / default effort when omitted) instead of `400 Bad Request`.
     - Parse `tool_result.content` arrays by joining `"text"` fields from `{"type": "text", "text": "..."}` blocks (falling back to JSON stringification only for non-text blocks) and prefixing `[error] ` when `is_error == Some(true)`.
     - Register `.route("/v1/messages/count_tokens", post(anthropic::count_tokens))` in `http/mod.rs` using the same `build_turns` + `render_chatml` + `tokenizer.encode()` path as `messages`.
     - Chunk large `input_json_delta.partial_json` payloads in streaming `tool_use` blocks at UTF-8 boundaries (~128 bytes).
   - **Rationale:** Directly eliminates the top Claude Code compatibility failures (404 on `count_tokens`, 400 on `adaptive` thinking, garbled JSON arrays in tool results).

5. **Unified `tool_choice` / `toolConfig` Handling (`openai.rs`, `anthropic.rs`, `genai.rs`, `chat_template.rs`):**
   - **Decision:** Normalize protocol-specific tool policies (`OpenAI tool_choice`, `Anthropic tool_choice`, `GenAI toolConfig.functionCallingConfig`):
     - `none` / `NONE`: pass empty `&[]` tools to `render_chatml` so the model does not attempt tool calls.
     - Specific named tool (`{"type":"function","function":{"name":X}}` / `{"type":"tool","name":X}` / `allowedFunctionNames: [X]`): filter `tools` to the allowed subset and append a concise system instruction directing use of the required tool(s).
     - `required` / `any` / `ANY`: keep all tools and append a concise system instruction requiring a tool call.
     - `parallel_tool_calls: false` / `disable_parallel_tool_use: true`: accepted cleanly without error; append a concise instruction to emit at most one `<tool_call>` per turn.
   - **Rationale:** Respects harness intent across all three protocols without breaking ChatML compatibility or adding brittle logit-level hacks.

6. **JSON-String-Aware `StreamTagFsm` (`stream_fsm.rs`):**
   - **Decision:**
     - Scan for `</tool_call>` outside JSON string literals (respecting `"` and `\\` escapes, mirroring `gorgon-client/src/tool_call.rs::find_close_tag_outside_json_string_bytes`) inside `FsmMode::ToolCall`.
     - Strip stray `</think>` and `</tool_call>` tags in `FsmMode::Text` (holding back partial suffixes of all 4 control tags `<think>`, `</think>`, `<tool_call>`, `</tool_call>` so split stray tags never leak).
     - When parsing `<tool_call>` JSON in `stream_fsm.rs`, normalize omitted `"arguments"` to `{}` and double-encoded JSON-object string `"arguments": "{\"a\":1}"` to `Value::Object`, while still degrading genuinely invalid JSON safely to `TextDelta` without raw `<tool_call>` tags.
   - **Rationale:** Prevents catastrophic corruption when a coding harness edits files containing `<tool_call>` or `</tool_call>` (including Gorgon's own codebase!).

7. **Live E2E Codebase-Edit Verification Strategy:**
   - **Local checkpoint status:** Static check confirmed `runs/releases/0.1.0/` and `checkpoints/` are absent in the current local checkout (though `results/burn_throughput.json` references `runs/releases/0.1.0/weights.q4.safetensors`).
   - **Decision:**
     - Gate automated CI/PR verification on deterministic multi-turn integration tests in `harness/crates/gorgon-serve/tests/http_protocols.rs` (using `ScriptedEngine` to exercise real OpenCode, Claude Code, and Antigravity request/response payloads end-to-end).
     - During apply/QA, check for local `runs/releases/0.1.0/` weights (or R2 pull if credentials/cache exist); if present, run a live `gorgon-serve --engine burn --bundle runs/releases/0.1.0` codebase-edit session and record findings for `#602`/`#592`. If weights are unavailable on the host, document the exact command and prerequisite in the verification report without faking a live run.

## Risks / Trade-offs

- **[Risk] Changing `delta.tool_calls` from 1 chunk to header + argument chunks could affect existing `http_protocols.rs` assertions or `gorgon-client`.** → Mitigation: `gorgon-client/src/openai.rs::StreamAccumulator` already accumulates `delta.tool_calls` by `index` across multiple chunks; update/verify all `gorgon-serve` and `gorgon-client` workspace tests in the same commit.
- **[Risk] `stream_fsm.rs` holding back partial suffixes of 4 tags (`<think>`, `</think>`, `<tool_call>`, `</tool_call>`) adds up to 11 bytes of lookahead latency on text ending in `<`.** → Mitigation: Only holds bytes when the buffer suffix is an exact prefix of a control tag; flushed immediately on non-matching next character or `finish()`.
- **[Risk] Local `0.1.0` weights absent during offline/CI execution prevents live model-quality verification.** → Mitigation: Separate deterministic wire-protocol integration tests (always executed via `cargo test --workspace`) from the live-weights E2E checklist so protocol regressions are always caught, while live `0.1.0` verification runs whenever `runs/releases/0.1.0/` is mounted/downloaded.

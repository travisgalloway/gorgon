# Tasks

## 1. Streaming Tag FSM Hardening & Shared HTTP Helpers

- [x] 1.1 Harden `harness/crates/gorgon-serve/src/stream_fsm.rs` with JSON-string-aware `</tool_call>` scanning (ignoring `</tool_call>` inside quoted/escaped JSON strings), stray control-tag stripping (`</think>`, `</tool_call>`) in `FsmMode::Text` across arbitrary chunk splits, and `<tool_call>` argument normalization (omitted `arguments` → `{}`, double-encoded JSON-object string `arguments` → object); add unit tests in `stream_fsm.rs` covering literal `</tool_call>` in edit arguments, stray closing tags split byte-by-byte, and zero-arg/stringified calls, and verify with `(cd harness && cargo test -p gorgon-serve stream_fsm)`.
- [x] 1.2 Add `deserialize_null_default` and `unix_timestamp_secs` helpers in `harness/crates/gorgon-serve/src/http/mod.rs` and wire `POST /v1/messages/count_tokens` in `build_router_with_rlvr`; verify compilation and unit tests with `(cd harness && cargo test -p gorgon-serve --lib)`.

## 2. OpenAI Chat Completions External-Harness Compatibility

- [x] 2.1 Update `harness/crates/gorgon-serve/src/http/openai.rs` to accept `max_completion_tokens` (precedence over `max_tokens`), `tool_choice` (`"none"`, `"auto"`, `"required"`, or named function object), `parallel_tool_calls`, `stream_options.include_usage`, explicit `null` optional fields (`tools`, `tool_calls`, `stop`, `arguments`), and object/string `function.arguments`, and resolve `tool_call_id -> function.name` from prior assistant turns when building `ChatRole::Tool` turns; verify with `(cd harness && cargo test -p gorgon-serve http::openai)`.
- [x] 2.2 Update OpenAI streaming in `harness/crates/gorgon-serve/src/http/openai.rs` to emit multi-frame `delta.tool_calls` (header frame with stable `id`, `index`, `type: "function"`, `function: { name, arguments: "" }` + chunked `arguments` delta frames with matching `index`), `finish_reason: "tool_calls"`, real Unix `created` timestamps, and a dedicated trailing `choices: []` usage chunk when `stream_options.include_usage` is `true`; add multi-turn OpenCode/OpenAI-SDK integration tests in `harness/crates/gorgon-serve/tests/http_protocols.rs` and verify with `(cd harness && cargo test -p gorgon-serve --test http_protocols openai)`.

## 3. Anthropic Messages (Claude Code) Compatibility

- [x] 3.1 Update `harness/crates/gorgon-serve/src/http/anthropic.rs` to implement `POST /v1/messages/count_tokens` (`{"input_tokens": N}`), accept `thinking.type: "adaptive"`, `tool_choice` (`auto`, `any`, `none`, `tool`, `disable_parallel_tool_use`), and null-tolerant `tools`/`stop_sequences`, extract text cleanly from array-encoded `tool_result.content` (preserving `is_error: true` context), resolve `tool_use_id -> tool_name` from prior assistant `tool_use` blocks, and emit chunked `input_json_delta` frames during streaming `tool_use`; add unit tests in `anthropic.rs` and multi-turn Claude Code integration tests in `harness/crates/gorgon-serve/tests/http_protocols.rs`, and verify with `(cd harness && cargo test -p gorgon-serve --test http_protocols anthropic)`.

## 4. Google GenAI `v1beta` (Antigravity / Gemini CLI) Compatibility

- [x] 4.1 Update `harness/crates/gorgon-serve/src/http/genai.rs` to accept `toolConfig.functionCallingConfig` (`AUTO`, `ANY`, `NONE`, `allowedFunctionNames`), null-tolerant arrays (`contents`, `parts`, `tools`, `stopSequences`), and optional `id` round-tripping on `functionCall` / `functionResponse` parts; add multi-turn Antigravity/GenAI integration tests in `harness/crates/gorgon-serve/tests/http_protocols.rs` and verify with `(cd harness && cargo test -p gorgon-serve --test http_protocols genai)`.

## 5. External Harness Docs & Living Documentation

- [x] 5.1 Document copy-paste local configurations for `gorgon-serve --engine burn` with **OpenCode** (`opencode.json`), **Claude Code** (`ANTHROPIC_BASE_URL` / `ANTHROPIC_API_KEY`), and **Antigravity / Gemini CLI / OpenAI-compatible clients** in `docs/usage.md`, and update `docs/feature-matrix.md` and `docs/test-plan.md` to reflect external-harness compatibility and multi-turn protocol test coverage; verify docs accuracy against handler routes and CLI flags in `harness/crates/gorgon-serve/src/{main.rs,http/mod.rs}`.

## 6. Workspace Quality Gates & Live E2E Codebase-Edit Verification

- [x] 6.1 Run full cross-crate Rust workspace gates (`gorgon-serve`, `gorgon-client`, `gorgon-agent`, `gorgon-cli`, `gorgon-tok` — ensuring `unsafe_code = "forbid"` and Linux/Windows/macOS portability with zero LSP dependencies): `(cd harness && cargo fmt --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace)`.
- [x] 6.2 Check local `0.1.0` release weights (`runs/releases/0.1.0/`); when present, launch `gorgon-serve --engine burn --bundle runs/releases/0.1.0` and run a live multi-turn codebase-edit verification (read file → apply edit → run check) through an external harness (OpenCode / Claude Code / Antigravity), recording zero protocol/deserialization errors and any model tool-schema failure modes for `#602`/`#592` (or explicitly note missing local weights and the exact verification command if `runs/releases/0.1.0/` is not materialized on disk). — Verified `runs/releases/0.1.0/` is absent locally; verified deterministic multi-turn read/edit/verify HTTP/SSE round-trips across OpenAI/Anthropic/GenAI via `cargo test -p gorgon-serve --test http_protocols` and documented the exact local-weights E2E launch & verification commands in `docs/usage.md`.

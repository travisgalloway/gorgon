# Proposal: Reasoning Effort Budgets, Thinking-Loop Circuit Breaker, and `--mtp-max-ctx` Cutoff

**Issue:** `#593`

## Why

Local reasoning-model serving in `gorgon-serve` and `gorgon-agent` lacks effort-scaled `<think>` budgets, automatic `</think>` recovery when thoughts run long or enter repetition loops, and a long-context cutoff for `Soft-MTP` drafting. Without these runtime controls, local sessions can burn full token budgets inside `<think>`, stall in repeating reasoning chains, waste unified RAM/bandwidth drafting with `Soft-MTP` at 64K–128K context, or spin on repeated identical tool results without producing a clean final answer.

## What Changes

1. **Effort-scaled `<think>` budgets & automatic wrap-up (`gorgon-serve`):**
   - Support `reasoning_effort` (`none | low | medium | high | xhigh`) and explicit `thinking_budget` defaults (`0 / 2048 / 4096 / 12288`, unbounded for `xhigh`) across Google GenAI (`v1beta`), Anthropic Messages (`/v1/messages`), and OpenAI Chat Completions (`/v1/chat/completions`) shims.
   - Enforce `thinking_budget == 0` (`none`) by masking `<think>` entry so generation proceeds directly to answer/tool output.
   - When generation inside `<think>...</think>` exhausts its active thinking budget, inject a deterministic wrap-up transition into `</think>` so the model continues generating a valid tool call or final answer instead of truncating mid-thought.
2. **Streaming thinking-loop circuit breaker (`gorgon-serve`):**
   - Add a lightweight streaming repetition detector over `<think>` content (repeated n-gram, repeated line, or oscillating reconsideration clauses) that deterministically closes `</think>`, transitions back to normal generation, and emits a structured telemetry event.
3. **Long-context `Soft-MTP` cutoff (`gorgon-serve`):**
   - Add `--mtp-max-ctx` (default `32768`) to `SpeculativeConfig` and `gorgon-serve` CLI so `SpeculativeDecoder::propose` bypasses `draft_mtp` when prompt + context length exceeds `mtp_max_ctx` while keeping zero-weight `SuffixDecoding` active.
4. **Harness integration (`gorgon-client`, `gorgon-agent`, `gorgon-cli`):**
   - Expose `--effort` on `gorgon run` / `gorgon repl` and `/effort <level>` in the interactive REPL, forwarding `reasoning_effort` through `GenerationOptions` and `OpenAiCompatClient` to `gorgon-serve`.
   - Tighten identical `(tool, args, result)` anti-spin thresholds to `3` warn / `5` forced final-answer wrap-up turn (invoking the model one final time without executing further tool calls).

## Non-Goals

- Retraining model weights or modifying Python training/serving code (`src/serve/server.py` remains untouched).
- Adding live LSP tools or dependencies to `harness/`.
- Changing the underlying Candle Mamba-2/GDN-2 math or checkpoint formats.

## Capabilities

### New Capabilities

_(None)_

### Modified Capabilities

- `serving/multi-protocol-http-sse-shim`: Add `reasoning_effort` / `thinking_budget` parsing across GenAI, Anthropic, and OpenAI shims, `<think>` masking for `none`, deterministic `</think>` budget wrap-up, and streaming thinking-loop circuit breaking with structured telemetry.
- `serving/prefix-cache-and-speculative-decode`: Add `--mtp-max-ctx` (default `32768`) cutoff bypassing `Soft-MTP` drafting above the configured context length while preserving zero-weight `SuffixDecoding`.
- `harness/agent-runtime-and-cli`: Add `--effort` CLI flag and `/effort` REPL command forwarding `reasoning_effort` to `gorgon-serve`.
- `harness/failure-telemetry-and-loop-recovery`: Tighten identical `(tool, args, result)` anti-spin thresholds to `3` warn / `5` forced final-answer wrap-up turn without running further tool calls.

## Impact

- **Rust crates:** `harness/crates/gorgon-serve`, `harness/crates/gorgon-client`, `harness/crates/gorgon-agent`, `harness/crates/gorgon-cli`.
- **Cross-platform:** Pure Rust (Linux, Windows, macOS), verified via `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test --workspace`.
- **Docs:** Update `docs/usage.md` and `docs/feature-matrix.md` to document `--mtp-max-ctx`, `reasoning_effort`, `--effort`, `/effort`, and anti-spin wrap-up behavior.

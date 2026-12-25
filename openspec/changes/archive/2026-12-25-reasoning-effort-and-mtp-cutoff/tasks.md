# Tasks: Reasoning Effort Budgets, Thinking-Loop Circuit Breaker, and `--mtp-max-ctx` Cutoff (`#593`)

## 1. Long-Context `Soft-MTP` Cutoff (`gorgon-serve`)

- [x] 1.1 Add `mtp_max_ctx` (default `32768`) to `SpeculativeConfig` in `harness/crates/gorgon-serve/src/speculative.rs` and `--mtp-max-ctx` CLI flag in `harness/crates/gorgon-serve/src/main.rs`, bypassing `draft_mtp` when `history.len() > mtp_max_ctx` while keeping `SuffixDecoding` active; verify with unit tests via `(cd harness && cargo test -p gorgon-serve speculative)`.

## 2. Thinking Budgets, `<think>` Masking, Wrap-Up & Loop Circuit Breaker (`gorgon-serve`)

- [x] 2.1 Implement `ReasoningEffort`, `ThinkLoopGuard`, `ThinkLoopReason`, and `ServeTelemetryEvent` in `harness/crates/gorgon-serve/src/think_guard.rs` and expose `<think>`/`</think>` helpers on `ServeTokenizer` in `harness/crates/gorgon-serve/src/tokenizer.rs`; verify with unit tests for n-gram, repeated-line, oscillating-reconsideration loops, and benign reasoning via `(cd harness && cargo test -p gorgon-serve think_guard)`.
- [x] 2.2 Integrate `thinking_budget`, `<think>` masking (`budget == 0`), deterministic `</think>\n` wrap-up on budget exhaustion or loop detection, and structured telemetry events into `harness/crates/gorgon-serve/src/scheduler.rs`; verify with scheduler unit tests via `(cd harness && cargo test -p gorgon-serve scheduler)`.
- [x] 2.3 Wire `reasoning_effort` and explicit thinking-budget parameters across GenAI (`src/http/genai.rs`), Anthropic (`src/http/anthropic.rs`), and OpenAI (`src/http/openai.rs`) adapters with 400 validation on invalid values; verify with integration tests in `harness/crates/gorgon-serve/tests/http_protocols.rs` via `(cd harness && cargo test -p gorgon-serve --test http_protocols)`.

## 3. Harness Effort Forwarding & Anti-Spin Wrap-Up (`gorgon-client`, `gorgon-agent`, `gorgon-cli`)

- [x] 3.1 Add `ReasoningEffort` to `gorgon-client`, forward `reasoning_effort` in `OpenAiCompatClient` (`harness/crates/gorgon-client/src/openai.rs`) and `OpenAiBackend` (`harness/crates/gorgon-agent/src/backend.rs`), and wire `--effort` / `/effort` into `harness/crates/gorgon-cli/src/main.rs`; verify with client/CLI tests via `(cd harness && cargo test -p gorgon-client -p gorgon-cli)`.
- [x] 3.2 Tighten identical `(tool, args, result)` anti-spin thresholds in `harness/crates/gorgon-agent/src/runtime.rs` to `3` warn / `5` forced final-answer wrap-up turn without executing further tool calls; verify with unit tests via `(cd harness && cargo test -p gorgon-agent)`.

## 4. Full Cross-Platform Rust Workspace Verification

- [x] 4.1 Run `(cd harness && cargo fmt --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace)` and confirm zero warnings or failures.

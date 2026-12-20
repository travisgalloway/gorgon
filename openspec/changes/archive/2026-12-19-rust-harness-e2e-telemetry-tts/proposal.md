# Proposal: Rust Harness E2E Integration, Failure Telemetry & `S*` Test-Time Scaling

## Why

Gorgon's cross-platform Rust harness (`gorgon-tools`, `gorgon-client`, `gorgon-agent`, `gorgon-cli`) and pure-Rust local model server (`gorgon-serve`, `#552`) now ship in the same Cargo workspace, but three gaps block reliable autonomous coding-agent delivery:
1. `gorgon-agent` cannot yet drive `gorgon-serve` end-to-end with native OpenAI `delta.tool_calls`, file creation (`write`), and sandboxed command execution (`run_command`) alongside `src/serve/server.py`'s 5-endpoint stateful `snapshot`/`rewind` seam (`#427`).
2. Long-running autonomous trials lack structured failure-mode telemetry, periodic oscillation/debounce recovery, schema-validated tool/edit recovery envelopes, and stream/turn/tool idle timeouts needed to guarantee 100 consecutive crash-free benchmark trials (`#429`).
3. `gorgon-agent` runs single-shot only and cannot exploit `gorgon-serve`'s fast decode and $O(1)$ prefix cache/rewind for `S*` execution-grounded test-time scaling (`N=4..8` parallel candidates, bounded debug rounds, pairwise distinguishing tests, and `MODEL-11` critic selection with graceful fallback) (`#553`).

## What Changes

### Affected GitHub Issues
- **`#427` — End-to-end autonomous coding agent harness integration**
- **`#429` — Harness failure mode telemetry, loop debounce, and execution fixes**
- **`#553` — `S*` execution-grounded test-time selection and `MODEL-11` critic in `gorgon-agent`**

### Explicit Scope
- **Dual-Backend E2E Wiring & Complete Coding Toolset (`#427`)**:
  - Extend `gorgon-tools` with atomic workspace-contained `write` file creation (`resolve_contained_for_write`) and a cross-platform `CommandExecutor` abstraction (backing sandboxed `run_command` via `DockerSandboxClient`, optional WASI, or bounded workspace-contained subprocesses with strict wall-clock timeouts and process-tree cleanup).
  - Extend `gorgon-client` (`OpenAiCompatClient`) to pass `tools`, assemble streamed `delta.tool_calls`, `delta.reasoning_content`, and token `usage`, and wire `OpenAiBackend` in `gorgon-agent` to consume structured OpenAI tool calls cleanly alongside `<tool_call>` blocks.
  - Add cross-platform Rust E2E integration tests wiring `gorgon-agent` + `gorgon-cli` directly to BOTH an in-process `gorgon-serve` `axum` router (`/v1/chat/completions` + turn-boundary `PrefixStateCache`) AND a stateful 5-endpoint loopback server (`src/serve/server.py` contract), validating multi-turn ReAct (`read`, `write`, `edit`, `glob`, `grep`, `run_command`, `update_plan`), compaction, safety gates, and rewind on Linux, macOS, and Windows.
- **Failure Telemetry, Loop Debounce & 100-Trial Stability (`#429`)**:
  - Introduce a structured `FailureMode` taxonomy and `FailureTelemetry` counters in `gorgon-agent` emitted in `AgentRunResult`, `BenchmarkRunSummary`, and JSONL transcripts.
  - Upgrade `AntiSpinCircuitBreaker` with periodic oscillation / ping-pong loop detection (`A -> B -> A -> B`) and error-retry debounce/settling before burning remaining turns.
  - Route `WorkspaceToolDispatcher` through `gorgon_client::validate_tool_call` for structured schema-divergence recovery envelopes, and enrich `edit` mismatch/ambiguity errors with actionable diagnostic recovery hints.
  - Add bounded connect/request/stream-idle timeouts to `StatefulModelClient` and `OpenAiCompatClient`, per-turn/per-tool/per-run wall-clock timeouts (`RunStatus::TimedOut`) to `AgentRuntime`, resilient per-trial error isolation in `benchmark.rs`, and a deterministic 100-consecutive-trial chaos/stability test gate.
- **`S*` Execution-Grounded Test-Time Selection & `MODEL-11` Critic (`#553`)**:
  - Add `harness/crates/gorgon-agent/src/tts.rs` and CLI flags (`--tts-candidates`, `--tts-debug-rounds`, `--tts-timeout-secs`, `--tts-critic-url`, `--tts-test-cmd`), defaulting to off (`N=1`) for single-shot parity.
  - Sample `N` parallel candidates (`N=4..8`) in isolated temporary workspace copies, reusing `StateSnapshot`/`rewind` on stateful servers or shared prompt prefixes on `gorgon-serve`'s `PrefixStateCache`.
  - Run `2–3` bounded compiler/test-guided iterative debugging rounds per candidate using `gorgon-tools` sandboxes.
  - Synthesize pairwise distinguishing tests across surviving candidates that pass public tests, evaluate the distinguishing pass matrix, and rank winners by combining execution verdicts with `MODEL-11` auxiliary critic (`SERVE-6`) scores via an async `CriticScorer` trait with graceful fallback when critic scores are unavailable.
  - Emit structured `TtsTelemetry` (candidate count, rounds, distinguishing pass matrix, critic scores, fallback flag, token counts, wall-clock latency) and enforce strict candidate, round, and per-task timeout caps.

### Explicit Non-Goals
- **No live LSP integration in `harness/`**: `src/lsp/` (`tsserver`, `tsc`, `prettier`, `opengrep`) remains strictly in Python/Linux RLVR training. Debounce/settling in `harness/` applies exclusively to tool/loop repetition detection and command/stream timeout recovery.
- **No `unsafe` code**: `harness/Cargo.toml`'s `[workspace.lints.rust] unsafe_code = "forbid"` remains strictly enforced across all workspace crates.
- **No Python runtime dependency in `harness/`**: All E2E, chaos/telemetry, and `S*` TTS tests run natively via `cargo test --workspace` on Linux, macOS, and Windows.
- **No changes to training weights, `config/*.yaml`, or Python `src/model/`**: `MODEL-11` critic scoring in `gorgon-agent` consumes an optional HTTP critic seam (`SERVE-6`) with deterministic local fallback.
- **No SemVer bump in this proposal**: Version lockstep (`0.1.0` -> `0.2.0` if warranted at release) is handled separately per `CHANGELOG.md`.

## Capabilities

### New Capabilities
- `harness/failure-telemetry-and-loop-recovery`: Structured harness failure-mode telemetry, periodic oscillation detection and retry debounce/settling, schema-divergence and edit-parse recovery envelopes, bounded stream/turn/tool timeouts, and 100-consecutive-trial crash-free stability (`#429`).
- `harness/execution-grounded-tts`: Configurable `S*` execution-grounded test-time scaling (`--tts-candidates`), prefix-cache/snapshot-reusing parallel candidate sampling, bounded iterative debugging rounds, pairwise distinguishing test synthesis, `MODEL-11` critic scoring with graceful fallback, structured TTS telemetry, and strict resource caps (`#553`).

### Modified Capabilities
- `harness/native-tools-and-sandbox`: Add workspace-contained atomic `write` tool and bounded cross-platform `CommandExecutor` / `run_command` sandbox interface while preserving zero live LSP (`#427`).
- `harness/streaming-model-client`: Add OpenAI `delta.tool_calls` / `reasoning_content` / `usage` streaming assembly, `tools` payload support, and configurable connect/request/stream-idle timeouts on both `StatefulModelClient` and `OpenAiCompatClient` (`#427`, `#429`).
- `harness/agent-runtime-and-cli`: Wire `write`, `run_command`, OpenAI structured tool calls, dual-backend `gorgon-serve` + stateful E2E integration, timeout/telemetry surfaces, and `--tts-*` CLI flags into `gorgon-agent` and `gorgon-cli` (`#427`, `#429`, `#553`).

## Impact

- **Rust workspace crates**:
  - `harness/crates/gorgon-tools`: new `write.rs`, `CommandExecutor` in `sandbox/mod.rs`, updated `native_tool_descriptors()` and `ToolError`.
  - `harness/crates/gorgon-client`: updated `openai.rs`, `stateful.rs`, `error.rs` (timeout errors + OpenAI tool-call accumulation).
  - `harness/crates/gorgon-agent`: new `telemetry.rs` and `tts.rs`; updated `backend.rs`, `runtime.rs`, `benchmark.rs`, `error.rs`, `lib.rs`, `Cargo.toml` (dev-dep on `gorgon-serve`); new E2E, 100-trial chaos, and `S*` TTS integration tests.
  - `harness/crates/gorgon-cli`: updated `src/main.rs` and `tests/cli_integration.rs` with `--serve-url` / timeout / `--tts-*` flags.
- **Docs**: `docs/feature-matrix.md` and `docs/test-plan.md` updated upon implementation.
- **CI**: Zero changes to `.github/workflows/ci.yml` triggers; existing 3-OS `rust-harness` matrix (`ubuntu-latest`, `macos-latest`, `windows-latest`) gates `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test --workspace`.

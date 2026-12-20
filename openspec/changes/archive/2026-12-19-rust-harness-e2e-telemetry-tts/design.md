# Design: Rust Harness E2E Integration, Failure Telemetry & `S*` Test-Time Scaling

## Context

See `proposal.md` for motivation and affected issues (`#427`, `#429`, `#553`).

Current workspace state inside `harness/`:
- `gorgon-tools`: implements `read`, `edit`, `glob`, `grep` (4 native tools), `WorkspaceRoot` containment, `DockerSandboxClient`, and optional `WasiSandboxRunner` (`--features wasi`). Missing atomic `write` file creation and a unified `CommandExecutor` seam for agent `run_command` dispatch.
- `gorgon-client`: implements `StatefulModelClient` (`src/serve/server.py` 5-endpoint seam) and `OpenAiCompatClient` (`/v1/chat/completions`), plus `IncrementalToolCallParser`, `validate_tool_call`, and `RewindTree`. `OpenAiCompatClient` captures `delta.tool_calls` into `OpenAiStreamChunk` but does not assemble them into typed `ToolCall` structs or send `tools`, and neither HTTP client configures connect/request/stream-idle timeouts.
- `gorgon-agent`: implements `AgentRuntime`, `WorkspaceToolDispatcher`, `AntiSpinCircuitBreaker` (consecutive-only), `ContextCompactor`, `PlanManager`, `FileReadRegistry`, `StatefulBackend`, `OpenAiBackend`, `ScriptedBackend`, and `benchmark.rs`. `OpenAiBackend::generate_turn` ignores `delta.tool_calls` from `gorgon-serve`, `WorkspaceToolDispatcher` does not validate via `validate_tool_call`, `AgentRuntime::run` has no per-turn/per-tool/per-run timeouts, `TrajectoryTelemetry` lacks typed failure-mode counters, and there is no `S*` test-time scaling orchestrator.
- `gorgon-serve`: ships pure-Rust Candle v2 engine, `PrefixStateCache`, `SchedulerHandle`, and `build_router` exposing `/v1/chat/completions` with `delta.tool_calls` and `delta.reasoning_content`.

Hard architectural invariants preserved throughout:
- `harness/Cargo.toml` `[workspace.lints.rust] unsafe_code = "forbid"` (zero `unsafe`).
- Zero live LSP tools (`tsserver`, `tsc`, `lsp_*`, `diagnostics`, `VocabTrie`, `CompletionMasker`) anywhere in `harness/`.
- Zero Python runtime dependency in `harness/`; all E2E, chaos, and `S*` tests pass via `cargo test --workspace` on Linux, macOS, and Windows.

## Goals / Non-Goals

**Goals:**
- Wire `gorgon-agent` and `gorgon-cli` cleanly to BOTH `gorgon-serve` (`/v1/chat/completions` + server-side prefix cache + structured `delta.tool_calls`) and `src/serve/server.py` (5-endpoint stateful `snapshot`/`rewind`) with real in-process E2E tests.
- Add native `write` and sandboxed `run_command` tools to `gorgon-tools` and `WorkspaceToolDispatcher` with SHA-256 `FileReadRegistry` integration and strict timeout cleanup.
- Classify, count, log, and recover from harness failure modes (stream/turn/tool timeouts, schema divergence, edit parse mismatches, spin and periodic oscillation loops) so 100 consecutive chaos trials terminate cleanly with zero crashes or leaked workers.
- Implement `S*` execution-grounded test-time scaling (`N=4..8` candidates, `2–3` bounded debug rounds, pairwise distinguishing test synthesis, `MODEL-11` critic scoring with graceful fallback, strict caps, and JSONL telemetry) behind `--tts-candidates`.

**Non-Goals:**
- Live LSP integration or `src/lsp/` porting into Rust.
- Modifying Python training/serving code (`src/model/`, `src/serve/server.py`) or `config/*.yaml`.
- Adding external heavy crate dependencies (reuse existing workspace crates: `tokio`, `reqwest`, `serde_json`, `sha2`, `tempfile`, `gorgon-serve` as dev-dep only).

## Architecture Overview

```mermaid
flowchart TB
    CLI["gorgon-cli (src/main.rs)<br/>--server | --serve-url | --openai-url<br/>--turn-timeout-secs | --run-timeout-secs<br/>--tts-candidates | --tts-debug-rounds | --tts-critic-url"]

    subgraph AGENT["gorgon-agent"]
        TTS["S* Orchestrator (src/tts.rs)<br/>N=1 passthrough | N=4..8 parallel isolated clones<br/>Bounded debug rounds + Distinguishing tests + MODEL-11 Critic"]
        RT["AgentRuntime (src/runtime.rs)<br/>ReAct loop + Oscillation/Debounce Guard<br/>Per-turn/tool/run timeouts + Rewind"]
        TEL["Failure Telemetry (src/telemetry.rs)<br/>FailureMode enum + FailureCounters + JSONL"]
        DISP["WorkspaceToolDispatcher<br/>validate_tool_call + read/write/edit/glob/grep/run_command/update_plan"]
        BK["AgentModelBackend (src/backend.rs)<br/>StatefulBackend | OpenAiBackend | ScriptedBackend"]
    end

    subgraph TOOLS["gorgon-tools"]
        FS["Native FS Tools<br/>read, write, edit, glob, grep"]
        CMD["CommandExecutor (sandbox/mod.rs)<br/>DockerSandboxClient | WasiSandboxRunner | BoundedLocalCommandExecutor"]
    end

    subgraph SERVERS["Model Backends"]
        GS["gorgon-serve (axum /v1/chat/completions)<br/>Turn-Boundary PrefixStateCache + delta.tool_calls"]
        PY["src/serve/server.py (5-endpoint)<br/>/v1/sessions + snapshot/rewind"]
        CRITIC["Optional MODEL-11 Critic (SERVE-6)<br/>POST /v1/critic/score (graceful fallback)"]
    end

    CLI --> TTS
    TTS --> RT
    TTS --> CMD
    TTS -.-> CRITIC
    RT --> TEL
    RT --> DISP
    RT --> BK
    DISP --> FS
    DISP --> CMD
    BK -- "OpenAiCompatClient (timeouts + delta.tool_calls)" --> GS
    BK -- "StatefulModelClient (timeouts + snapshot/rewind)" --> PY
```

## Decisions

### 1. OpenAI Structured Tool-Call Assembly & `gorgon-serve` Wire Parity (`#427`)
- **Decision:** Extend `gorgon-client/src/openai.rs` (`OpenAiCompatClient`) to:
  1. Accept optional `tools: Vec<serde_json::Value>` on `ChatCompletionsRequest`.
  2. Accumulate streamed `choices[0].delta.tool_calls` fragments indexed by `delta.index` (concatenating `function.name` and `function.arguments` across chunks), parse each completed JSON arguments string into `gorgon_client::ToolCall`, and return `tool_calls: Vec<ToolCall>`, `reasoning_content: String`, and optional `usage: Option<OpenAiUsage>` on `OpenAiTurnResult`.
  3. Update `OpenAiBackend::generate_turn` in `harness/crates/gorgon-agent/src/backend.rs` to merge structured OpenAI `turn.tool_calls` with any inline `<tool_call>` blocks parsed from `turn.content` (deduplicating when a server emits only structured `delta.tool_calls`, as `gorgon-serve/src/http/openai.rs` does).
- **Rationale:** `gorgon-serve/src/http/openai.rs` parses `<tool_call>` via `StreamTagFsm` and emits OpenAI `delta.tool_calls` frames. Without accumulating `delta.tool_calls`, `OpenAiBackend` drops every tool call from `gorgon-serve`.
- **Alternatives considered:** Adding a raw-text bypass flag to `gorgon-serve`. Rejected because supporting standard OpenAI `delta.tool_calls` makes `gorgon-agent` compatible with both `gorgon-serve` and all standard OpenAI-compatible servers.

### 2. Atomic `write` Tool & Pluggable `CommandExecutor` (`#427`)
- **Decision:**
  - Add `harness/crates/gorgon-tools/src/write.rs` (`WriteRequest`, `WriteResult`, `write_file`) using `resolve_contained_for_write` (nearest-ancestor canonicalization + `..` rejection + symlink-escape blocking), creating missing intermediate directories inside the workspace root, writing atomically via temp file + rename in the parent directory, and returning POSIX relative path, `bytes_written`, and `sha256`. Register `"write"` in `native_tool_descriptors()` (5 native tools; 6 with `update_plan`; 7 when `run_command` is enabled).
  - Add an async `CommandExecutor` trait in `harness/crates/gorgon-tools/src/sandbox/mod.rs` (`exec(&self, workspace: &WorkspaceRoot, cmd: &[String], timeout: Duration) -> Result<ExecResult, ToolError>`) with three implementations:
    1. `DockerCommandExecutor` wrapping `DockerSandboxClient` (bind-mounting workspace `:rw`, `network_disabled: true`, force-removing container on timeout).
    2. `LocalProcessCommandExecutor` (cross-platform `tokio::process::Command` with `kill_on_drop(true)`, `current_dir(workspace.root())`, explicit `argv` without host `/bin/bash` assumptions, bounded stdout/stderr capture, and `tokio::time::timeout` termination) for hermetic cross-platform E2E and `S*` sandbox verification when Docker is unavailable.
    3. Optional WASI adapter when `--features wasi` is enabled.
  - Wire `run_command` into `WorkspaceToolDispatcher` (opt-in via `AgentConfig.command_executor: Option<Arc<dyn CommandExecutor>>` so existing unit tests expecting 5–6 tools stay deterministic while E2E/CLI/TTS sessions enable sandboxed command execution).
- **Rationale:** `run_command` is required for both autonomous coding verification (`#427`) and `S*` compiler/test-guided debugging + distinguishing test execution (`#553`), while keeping zero host-shell assumptions and strict process cleanup on Linux, macOS, and Windows.

### 3. Failure-Mode Taxonomy, Periodic Oscillation Guard & Bounded Timeouts (`#429`)
- **Decision:**
  - Create `harness/crates/gorgon-agent/src/telemetry.rs` defining `FailureMode` (`StallTimeout`, `StreamTimeout`, `ToolTimeout`, `ToolSchemaDivergence`, `ToolCallParseFailure`, `EditMatchFailure`, `ReadBeforeWriteViolation`, `PathContainmentViolation`, `SpinLoopRedirect`, `SpinLoopTerminated`, `OscillationLoopDetected`, `BackendHttpError`), `FailureEvent`, and `FailureCounters` (`BTreeMap<FailureMode, usize>` + `total_failures()`). Embed `failure_counts` in `TrajectoryTelemetry` and aggregate across tasks in `BenchmarkRunSummary`.
  - Upgrade `AntiSpinCircuitBreaker` in `runtime.rs` to keep a bounded sliding window (last `12` canonical call signatures) in addition to consecutive counts: detect 2-cycle (`A, B, A, B`) and 3-cycle (`A, B, C, A, B, C`) repetitions. Emit `CircuitBreakerAction::Redirect` with debounce/settling guidance at `oscillation_redirect_cycles = 2` and `CircuitBreakerAction::Terminate` at `oscillation_terminate_cycles = 3`.
  - Route `WorkspaceToolDispatcher::dispatch` through `gorgon_client::validate_tool_call` against active `ToolDescriptor`s before tool execution, returning structured recovery envelopes (`is_error`, `error_code`, `missing_parameters`, `expected_parameters`, `hint`) and tagging `FailureMode::ToolSchemaDivergence`. Enrich `exec_edit` mismatch errors (`ZeroMatches` / `MultipleMatches`) with `FailureMode::EditMatchFailure` and explicit recovery hints (`re-read file`, `replace_all: true`).
  - Add `ClientTimeouts { connect: Duration, request: Duration, stream_idle: Duration }` (defaults: `10s`, `120s`, `30s`) to `StatefulModelClient` and `OpenAiCompatClient`, wrapping SSE `bytes.next()` in `tokio::time::timeout(stream_idle, ...)` and returning `ClientError::StreamTimeout` / `ClientError::ConnectTimeout`.
  - Add `turn_timeout: Option<Duration>`, `tool_timeout: Option<Duration>`, `run_timeout: Option<Duration>` to `AgentConfig` and `RunStatus::TimedOut`. Ensure `AgentRuntime::run` and `benchmark::run_benchmark` isolate per-trial errors, always invoke `backend.close().await`, and never abort a multi-trial suite on a single task failure.
- **Rationale:** Addresses every root cause of hangs, spin loops, schema drift, and silent stalls without touching live LSP.

### 4. `S*` Execution-Grounded Test-Time Scaling & `MODEL-11` Critic (`#553`)

```mermaid
sequenceDiagram
    participant Caller as gorgon-cli / Caller
    participant TTS as S* Orchestrator (tts.rs)
    participant Backend as Backend (gorgon-serve / Stateful)
    participant Sandbox as Isolated Workspace + CommandExecutor
    participant Critic as MODEL-11 Critic (SERVE-6 / Fallback)

    Caller->>TTS: run_tts(prompt, workspace, TtsConfig)
    alt candidates <= 1
        TTS->>Backend: single-shot AgentRuntime::run()
    else candidates in 2..=max_candidates (default 4..8)
        TTS->>TTS: Clone base workspace into N TempDirs
        par Candidate i in 0..N (bounded concurrency)
            TTS->>Backend: Reuse StateSnapshot/rewind OR shared prefix prompt
            Backend-->>TTS: Candidate i patch
            loop round in 0..max_debug_rounds (2..3)
                TTS->>Sandbox: Run public test command
                alt tests fail & round < max_debug_rounds
                    TTS->>Backend: Feed compiler/test diagnostics
                    Backend-->>TTS: Repair edit
                end
            end
        end
        alt >= 2 passing survivors with distinct patches
            TTS->>Backend: Synthesize pairwise distinguishing tests
            TTS->>Sandbox: Execute distinguishing tests across survivors -> pass matrix
        end
        TTS->>Critic: Score surviving candidates (with timeout)
        alt critic available
            Critic-->>TTS: MODEL-11 scores
        else critic unavailable / timeout
            TTS->>TTS: Set critic_fallback_used = true (execution-grounded ranking)
        end
        TTS->>Caller: Apply winning patch atomically + return TtsRunResult & TtsTelemetry
    end
```

- **Decision:** Create `harness/crates/gorgon-agent/src/tts.rs` with:
  - `TtsConfig`: `candidates: usize` (default `1`), `max_candidates: usize` (default `8`), `max_debug_rounds: usize` (default `2`, hard cap `3`), `max_distinguishing_tests: usize` (default `4`), `per_task_timeout: Duration` (default `300s`), `candidate_temperature: f64` (default `0.7`), `public_test_cmd: Vec<String>`, `critic_timeout: Duration` (default `10s`), `critic_weight: f64` (default `0.35`).
  - `CriticScorer` async trait (`score(&self, req: &CriticRequest) -> Result<Option<f64>, AgentError>`) with `HttpCriticScorer` (`POST <critic_url>/v1/critic/score`, returning `{"score": f64}` in `[0.0, 1.0]`) and `NoopCriticScorer` (returns `Ok(None)`). Any HTTP error, timeout, or `None` sets `critic_fallback_used = true` and falls back to execution-grounded deterministic ranking: `(public_passed DESC, distinguishing_pass_count DESC, combined_score DESC, diff_bytes ASC, total_tokens ASC, candidate_index ASC)`.
  - Workspace isolation: deep-copy the base workspace (skipping `.git`/`target`/`node_modules`) into `N` `TempDir`s; compute modified/created file set vs base; apply only the winning candidate's files atomically back to the target workspace.
  - Prefix reuse:
    - When using a `StatefulBackend` (single session), capture a base `snapshot()` after the shared prompt prefix and `rewind()` before each candidate branch (or accept a `BackendFactory` for parallel `OpenAiBackend` / `gorgon-serve` requests that send identical rendered prompt prefixes so `gorgon-serve`'s `PrefixStateCache` hits across all `N` candidates).
  - Strict caps & CLI flags in `harness/crates/gorgon-cli/src/main.rs`:
    - `--serve-url <url>` (alias/ergonomic targeting of `gorgon-serve` OpenAI endpoint)
    - `--turn-timeout-secs <u64>`, `--run-timeout-secs <u64>`, `--stream-idle-timeout-secs <u64>`
    - `--tts-candidates <usize>` (default `1`), `--tts-debug-rounds <usize>` (default `2`), `--tts-timeout-secs <u64>` (default `300`), `--tts-test-cmd <string>`, `--tts-critic-url <url>`

### 5. Exact File Map
- `harness/crates/gorgon-tools/src/write.rs` *(new)*
- `harness/crates/gorgon-tools/src/sandbox/mod.rs` *(extend with `CommandExecutor` + `LocalProcessCommandExecutor` + `DockerCommandExecutor`)*
- `harness/crates/gorgon-tools/src/lib.rs` *(export `write`, `CommandExecutor`, update `native_tool_descriptors()`)*
- `harness/crates/gorgon-client/src/error.rs` *(add `ConnectTimeout`, `RequestTimeout`, `StreamTimeout`)*
- `harness/crates/gorgon-client/src/stateful.rs` *(add `ClientTimeouts` + stream idle timeout)*
- `harness/crates/gorgon-client/src/openai.rs` *(add `ClientTimeouts`, `tools` field, `delta.tool_calls` assembly, `reasoning_content`, `usage`)*
- `harness/crates/gorgon-client/src/lib.rs` *(re-export `ClientTimeouts`, `OpenAiUsage`)*
- `harness/crates/gorgon-agent/Cargo.toml` *(add `gorgon-serve = { path = "../gorgon-serve" }` to `[dev-dependencies]`)*
- `harness/crates/gorgon-agent/src/telemetry.rs` *(new: `FailureMode`, `FailureEvent`, `FailureCounters`)*
- `harness/crates/gorgon-agent/src/tts.rs` *(new: `TtsConfig`, `TtsOrchestrator`, `CriticScorer`, `HttpCriticScorer`, `TtsTelemetry`, `TtsRunResult`)*
- `harness/crates/gorgon-agent/src/backend.rs` *(consume OpenAI `delta.tool_calls`, add timeout constructors, prefix-reuse helpers)*
- `harness/crates/gorgon-agent/src/runtime.rs` *(add `write`/`run_command` dispatch, `validate_tool_call`, edit recovery hints, oscillation/debounce guard, per-turn/tool/run timeouts, `RunStatus::TimedOut`, failure telemetry)*
- `harness/crates/gorgon-agent/src/benchmark.rs` *(resilient per-trial error isolation, aggregate failure telemetry, 100-trial helper)*
- `harness/crates/gorgon-agent/src/lib.rs` *(re-export `telemetry` & `tts` modules)*
- `harness/crates/gorgon-agent/tests/e2e_dual_backend.rs` *(new: in-process `gorgon-serve` + stateful server E2E tests)*
- `harness/crates/gorgon-agent/tests/chaos_100_trials.rs` *(new: 100-consecutive-trial failure-mode & timeout recovery test)*
- `harness/crates/gorgon-agent/tests/tts_selection.rs` *(new: `S*` parallel sampling, debug rounds, distinguishing tests, critic + fallback, caps)*
- `harness/crates/gorgon-cli/src/main.rs` & `tests/cli_integration.rs` *(new CLI flags + validation tests)*

## Risks / Trade-offs

- **[Risk] Cross-platform process execution differences on Windows vs Unix in `LocalProcessCommandExecutor` and E2E tests** → **Mitigation:** Avoid `/bin/sh` or POSIX-only binaries in tests; pass explicit `argv` arrays and use cross-platform commands (or Rust-based mock/scripted executors + `std::env::current_exe()` / `cmd /C` vs `sh -c` helpers strictly inside platform-gated test helpers) with `kill_on_drop(true)`.
- **[Risk] `gorgon-agent` dev-dependency on `gorgon-serve` increases test compile time** → **Mitigation:** `gorgon-serve` is added strictly under `[dev-dependencies]` (never runtime `[dependencies]`), uses default CPU-only features, and is already compiled in `cargo test --workspace`.
- **[Risk] Parallel `S*` candidates copying large workspaces could exhaust disk/time** → **Mitigation:** Skip `.git`, `target`, `node_modules`, and `.venv` during workspace cloning; enforce strict `max_candidates` (`<= 8`), `max_debug_rounds` (`<= 3`), and `per_task_timeout` caps; clean up all `TempDir` clones via RAII drop on completion or timeout.
- **[Risk] Rust 1.100+ clippy lints (e.g., `chunks_exact_to_as_chunks`, `manual_is_multiple_of`) failing 3-OS CI** → **Mitigation:** Keep all new code idiomatic and verify `cargo fmt --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace` before commit.

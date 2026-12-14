# Design: Rust `monica-agent`, `monica-cli`, and Legacy Cutover (`#467`)

## Context

See `proposal.md` for motivation and scope. Phases 1 (`#465`) and 2 (`#466`) delivered:
- `src/serve/server.py`: 5-endpoint + `DELETE` stateful HTTP/SSE model server with $O(1)$ SSM snapshot/rewind.
- `harness/crates/monica-tools`: pure-Rust `WorkspaceRoot`, `read`, `edit`, `glob`, `grep`, Docker/Podman Engine API transport, optional WASI runner, and zero-live-LSP guard.
- `harness/crates/monica-client`: `StatefulModelClient`, `OpenAiCompatClient`, `SseDecoder`, `IncrementalToolCallParser` + schema/MCP validator, and `RewindTree<T>`.

Phase 3 (`#467`) completes the shipping Rust harness by adding `monica-agent` and `monica-cli` on top of `monica-tools` + `monica-client`, proving cross-platform benchmark parity against the stateful model server, and retiring Python `src/agent/` and Swift `MonicaLSP`/`monica-lsp`.

## Goals / Non-Goals

**Goals:**
- Provide a clean, `unsafe_code = "forbid"` Rust crate (`harness/crates/monica-agent`) with behavioral parity to `src/agent/{runtime,compaction,planning,safety,benchmark}.py`.
- Provide a single cross-platform CLI binary (`harness/crates/monica-cli`, binary `monica`) targeting Linux, macOS, and Windows.
- Support pluggable model backends (`AgentModelBackend` trait) implemented for both `StatefulModelClient` (with true server-side `snapshot`/`rewind`) and `OpenAiCompatClient` (stateless fallback with history-prefix truncation rewind), plus deterministic mock/loopback backends for hermetic testing.
- Retire `src/agent/` and `swift/Sources/MonicaLSP/` (+ `swift/Sources/monica-lsp/`) without breaking `src/lsp/`, `src/runtime/sandbox.py`, `swift/Sources/MonicaTokenizer/`, `tests/test_import_guard.py`, or `tests/test_workflow_triggers.py`.

**Non-Goals:**
- Retiring `src/lsp/` or `src/runtime/sandbox.py` (strictly retained for Python RLVR reward verifiers).
- Retiring `swift/Sources/MonicaTokenizer/` or building `gorgon-tok` (Phase 4 / `#468`).
- Adding live LSP logit masking, `tsserver` supervision, or `VocabTrie`/`CompletionMasker` to `harness/`.
- Requiring live Docker daemons or external internet access in CI unit/integration tests.

## Architecture

```mermaid
flowchart TB
    CLI["harness/crates/monica-cli (binary: monica)\nrun | repl | benchmark"]

    subgraph AGENT["harness/crates/monica-agent"]
        RT["runtime.rs\nAgentRuntime, ReAct loop, AntiSpinCircuitBreaker,\nTrajectoryTelemetry, JsonlTrajectoryLogger"]
        COMP["compaction.rs\nContextCompactor (0.60 soft elision / 0.85 hard summary),\nprotected preamble + >=2 recent turns"]
        PLAN["planning.rs\nPlanManager, PlanningPolicy (SubFrontier/Frontier/Adaptive/None),\nmarkdown parser, {PLAN} injector"]
        SAFE["safety.rs\nFileReadRegistry (SHA-256 read-before-write),\nWorkspaceRoot containment"]
        BENCH["benchmark.rs\nPOC stress suite + MVP coding suites,\nBenchmarkRunSummary, pass@k, JSON/JSONL"]
        BACK["backend.rs\nAgentModelBackend trait\nStatefulBackend | OpenAiBackend"]
    end

    TOOLS["harness/crates/monica-tools\nWorkspaceRoot, read, edit, glob, grep,\nDocker/Podman API, optional WASI"]
    CLIENT["harness/crates/monica-client\nStatefulModelClient, OpenAiCompatClient,\nIncrementalToolCallParser, RewindTree<T>"]
    SRV["Stateful Model Server (src/serve/server.py)\nor OpenAI-Compat Endpoint"]

    CLI --> RT
    CLI --> BENCH
    BENCH --> RT
    RT --> COMP
    RT --> PLAN
    RT --> SAFE
    RT --> BACK
    SAFE --> TOOLS
    RT --> TOOLS
    BACK --> CLIENT
    CLIENT -- "HTTP/SSE + O(1) snapshot/rewind" --> SRV
```

### Workspace & Module Layout

1. **`harness/Cargo.toml`**:
   - Add `"crates/monica-agent"` and `"crates/monica-cli"` to `[workspace].members`.
   - Add workspace dependencies: `clap = { version = "4", features = ["derive"] }` (for `monica-cli`), `sha2 = "0.10"` (for `FileReadRegistry` SHA-256 hashing in `monica-agent`). Retain `unsafe_code = "forbid"` and `clippy::all = "warn"`.
2. **`harness/crates/monica-agent/`**:
   - `Cargo.toml`: depends on `monica-tools`, `monica-client`, `serde`, `serde_json`, `sha2`, `thiserror`, `tokio`, `futures-util`, `regex`, `tempfile` (dev).
   - `src/lib.rs`: re-exports public API and enforces `agent_tool_descriptors()` zero-live-LSP contract test.
   - `src/error.rs`: `AgentError` enum (`Client`, `Tool`, `Safety`, `CircuitBreaker`, `Compaction`, `Planning`, `Benchmark`, `Io`, `InvalidConfig`).
   - `src/safety.rs`: `FileReadRecord`, `FileReadRegistry` (SHA-256 via `sha2::Sha256`, `register_read`, `register_write`, `is_read`, `get_hash`, `require_read_before_write`), workspace-containment wrapper delegating to `monica_tools::WorkspaceRoot`.
   - `src/compaction.rs`: `CompactionConfig` (`max_context_tokens=8192`, `soft_threshold=0.60`, `hard_threshold=0.85`, `protect_recent_turns=2`, `elision_char_threshold=200`), `CompactionReport`, `estimate_tokens`, `partition_conversation`, `ContextCompactor` (soft elision of `<tool_response>...</tool_response>` middle-turn payloads to `[Output elided: N chars]`, hard summarization of oldest middle turns via pluggable summarizer closure/default extractive summary, zero lossless-recall tool).
   - `src/planning.rs`: `PlanningPolicy` (`SubFrontier`, `Frontier`, `Adaptive`, `None`), `resolve_planning_policy`, `PlanItem`, `parse_plan_markdown`, `PlanManager` (out-of-history `{PLAN}` block rendering, `update_plan` application, frontier completion exit gate).
   - `src/backend.rs`: `AgentModelBackend` async trait (`generate_turn`, `snapshot`, `rewind`, `supports_rewind`), with:
     - `StatefulBackend`: wraps `monica_client::StatefulModelClient`, creates a server session (`POST /v1/sessions`), streams delta prompts (`POST /v1/sessions/{id}/stream`), feeds tokens into `IncrementalToolCallParser`, and maps `snapshot()`/`rewind(snapshot_id)` directly to `POST /v1/sessions/{id}/snapshot` and `/rewind`.
     - `OpenAiBackend`: wraps `monica_client::OpenAiCompatClient`, streams `/v1/chat/completions`, and implements client-side history-prefix truncation rewind via `RewindTree<Vec<ChatMessage>>`.
   - `src/runtime.rs`: `AgentConfig` (`max_turns=20`, `max_gen_tokens=512`, `redirection_threshold=5`, `termination_threshold=8`, `rewind_on_failure=true`, `system_prompt`), `canonical_call_bytes` (sorted-key compact JSON), `AntiSpinCircuitBreaker`, `ToolObservation`, `AgentTurn`, `TrajectoryTelemetry`, `AgentRunResult`, `JsonlTrajectoryLogger`, `WorkspaceToolDispatcher` (dispatches `read`, `edit`, `glob`, `grep`, `update_plan`, enforcing `FileReadRegistry` before `edit`), and `AgentRuntime::run`.
   - `src/benchmark.rs`: `BenchmarkStage` (`Poc`, `Mvp`, `All`), `BenchmarkTask`, `TaskExecutionResult`, `BenchmarkRunSummary`, built-in POC stress scenarios (anti-spin circuit breaker, staged context compaction, read-before-write safety gate, capability-adaptive planning) and MVP coding suites (`swe-bench-lite`, `humaneval`, `refactoring`), pass@k calculation, JSON summary + JSONL transcript writers, and `run_benchmark` driver operating against any `AgentModelBackend` (including a real loopback stateful HTTP/SSE server).
   - `tests/stateful_parity.rs`: integration test spinning up an in-process loopback HTTP/1.1 + SSE stateful model server implementing `src/serve/server.py`'s exact 5-endpoint + `DELETE` contract (`GET /v1/model/info`, `POST /v1/sessions`, `POST /v1/sessions/{id}/stream`, `POST /v1/sessions/{id}/snapshot`, `POST /v1/sessions/{id}/rewind`, `DELETE /v1/sessions/{id}`) and running `monica-agent` ReAct turns, rewind-on-failure, and the full POC + MVP benchmark suite end-to-end across Linux, macOS, and Windows.
3. **`harness/crates/monica-cli/`**:
   - `Cargo.toml`: `[[bin]] name = "monica"`; depends on `monica-agent`, `monica-client`, `monica-tools`, `clap`, `serde_json`, `tokio`.
   - `src/main.rs`: CLI entry point with subcommands:
     - `monica run --prompt <text> --workspace <dir> [--server <url> | --openai-url <url> --model <name>] [--max-turns 20] [--planning adaptive|sub_frontier|frontier|none] [--transcript <jsonl>]`
     - `monica repl --workspace <dir> [--server <url> | --openai-url <url> --model <name>]`
     - `monica benchmark --stage poc|mvp|all [--suite swe-bench-lite,humaneval,refactoring] [--limit N] [--server <url> | --openai-url <url>] [--output <json>] [--transcript <jsonl>] [--dry-run]`
   - `tests/cli_integration.rs`: spawns the compiled `monica` binary against a loopback stateful HTTP/SSE server to verify `run` and `benchmark --stage all --output ... --transcript ...` exit codes and JSON/JSONL artifacts on all 3 OSes.

## Decisions

1. **Trait-abstracted `AgentModelBackend` over `StatefulModelClient` and `OpenAiCompatClient`**
   - *Rationale*: Lets `AgentRuntime` and `benchmark` run identically against the stateful `src/serve/server.py` HTTP/SSE seam (with $O(1)$ server-side `snapshot`/`rewind`), an OpenAI-compatible stateless server, or deterministic test doubles without conditional branching in the ReAct loop.
   - *Alternative considered*: Hardcoding `StatefulModelClient` in `AgentRuntime`. Rejected because `docs/design/20-cross-platform-harness.md` §4 requires generic OpenAI-compatible fallback.
2. **Native Rust `WorkspaceToolDispatcher` with zero live LSP and zero host-shell assumptions**
   - *Rationale*: `monica-tools` already implements cross-platform `read`, `edit`, `glob`, `grep` and `WorkspaceRoot` containment without `/bin/bash` or `sed`. Wrapping `edit` with `FileReadRegistry` SHA-256 read-before-write enforcement directly satisfies `AGENT-3` and `HARNESS-3` on Windows, macOS, and Linux.
   - *Alternative considered*: Shelling out to `ruff`/`tsc` inside `safety.rs` post-edit hooks. Rejected because `AGENTS.md` and `docs/design/20-cross-platform-harness.md` §1 strictly forbid live LSP/compiler coupling in the shipping harness; typechecks/linters run as ordinary tool calls when needed.
3. **Clean retirement of `src/agent/` and `swift/Sources/MonicaLSP/` with surgical blast-radius cleanup**
   - *Rationale*: Leaving dead Python `src/agent/` or POSIX-only `MonicaLSP` targets behind creates dual-maintenance drift and breaks the architectural invariant. Trimming `swift/engine/Sources/monica-generate/main.swift`'s `--lsp-mask` flag and `scheduled-parity.yml`'s `monica-lsp` steps removes every reference to `MonicaLSP` while keeping `MonicaTokenizer`, `monica-tokenize`, `monica-selfcheck`, `monica-generate`, `src/lsp/`, and `src/runtime/sandbox.py` 100% functional.
   - *Alternative considered*: Keeping `src/agent/` as a deprecated stub. Rejected because `#467` explicitly requires retiring `src/agent/` and `swift/Sources/MonicaLSP/` once Rust parity passes.

## Blast Radius & Migration Plan

```mermaid
flowchart LR
    subgraph RETIRE_PY["Retire Python src/agent/"]
        PY1["Delete src/agent/*.py"]
        PY2["Delete scripts/run_agent_benchmark.py"]
        PY3["Delete tests/test_agent_*.py & test_context_compaction.py"]
        PY4["Trim AgentRuntime tests from tests/test_sandbox_execution.py\n(keep src/runtime/sandbox.py + CodeVerifier tests)"]
        PY5["Remove src.agent* from tests/test_import_guard.py\n(keep src.serve.* & src.runtime.* in LSP_ISOLATED_MODULES)"]
    end

    subgraph RETIRE_SWIFT["Retire Swift MonicaLSP"]
        SW1["Delete swift/Sources/MonicaLSP/ & swift/Sources/monica-lsp/"]
        SW2["Remove MonicaLSP & monica-lsp from swift/Package.swift\n(keep MonicaTokenizer intact)"]
        SW3["Remove MonicaLSP dep & --lsp-mask from swift/engine/"]
        SW4["Remove monica-lsp & --lsp-mask steps from scheduled-parity.yml,\nMakefile, Taskfile.yml"]
    end

    subgraph KEEP["Strictly Preserved"]
        K1["src/lsp/ (Python RLVR verifiers)"]
        K2["src/runtime/sandbox.py (Python RLVR sandbox)"]
        K3["swift/Sources/MonicaTokenizer/ (Phase 4 #468)"]
    end
```

1. Implement and test `harness/crates/monica-agent` and `harness/crates/monica-cli` (including loopback stateful-server benchmark parity tests).
2. Verify all Rust workspace checks (`cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`).
3. Retire `src/agent/` and update `tests/test_import_guard.py`, `tests/test_sandbox_execution.py`, and `AGENTS.md`; verify Python portable test suite (`pytest -q -rs`).
4. Retire `swift/Sources/MonicaLSP/` and `swift/Sources/monica-lsp/`, update `swift/Package.swift`, `swift/engine/Package.swift`, `swift/engine/Sources/monica-generate/main.swift`, `.github/workflows/scheduled-parity.yml`, `Makefile`, and `Taskfile.yml`; verify `tests/test_workflow_triggers.py`, `tests/test_ci_macos_budget.py`, and `swift build` / `swift run monica-selfcheck`.
5. Update `docs/feature-matrix.md` and `docs/test-plan.md` (`HARNESS-3`, `AGENT-*`, `LSP-9`).

## Risks / Trade-offs

- **[Risk] Removing `monica-lsp` steps from `scheduled-parity.yml` might inadvertently alter job IDs or budget guards asserted by `tests/test_workflow_triggers.py` / `tests/test_ci_macos_budget.py`** -> **Mitigation**: Keep all 11 job IDs and `timeout-minutes` intact; only remove the retired `MonicaLSP` / `monica-lsp` / `--lsp-mask` steps inside `swift-macos`, `swift-linux`, and `swift-engine`, and run both workflow contract tests to verify.
- **[Risk] Windows path separators or CRLF endings causing benchmark parity divergence** -> **Mitigation**: Delegate all workspace I/O to `monica_tools::WorkspaceRoot` (POSIX-normalized relative paths, LF/CRLF preservation) and run the full workspace + CLI parity tests across `ubuntu-latest`, `macos-latest`, and `windows-latest` in `ci.yml`.
- **[Risk] Removing `src/agent/` could leave dangling imports in `src/` or `tests/`** -> **Mitigation**: Full repo `git grep` blast-radius audit confirmed zero imports from `src/train/`, `src/eval/`, `src/data/`, `src/serve/`, `src/lsp/`, or `src/runtime/`; verified by `pytest -q -rs` and `tests/test_import_guard.py`.

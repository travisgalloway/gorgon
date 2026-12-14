# Tasks

## 1. Workspace Scaffolding (`harness/`)

- [x] 1.1 Update `harness/Cargo.toml` to add workspace members `crates/monica-agent` and `crates/monica-cli`, add workspace dependencies `sha2 = "0.10"` and `clap = { version = "4", features = ["derive"] }` while keeping `unsafe_code = "forbid"`, and scaffold `harness/crates/monica-agent/Cargo.toml` and `harness/crates/monica-cli/Cargo.toml` — verify with `cd harness && cargo metadata --format-version 1 --no-deps >/dev/null`.

## 2. `monica-agent` Safety, Compaction, and Planning Modules

- [x] 2.1 Implement `harness/crates/monica-agent/src/error.rs` (`AgentError`) and `src/safety.rs` (`FileReadRecord`, `FileReadRegistry` with SHA-256 read-before-write enforcement, and `WorkspaceRoot` containment checks) plus unit tests covering unread-file edit rejection, read-then-edit hash updates, and path-traversal/symlink rejection — verify with `cd harness && cargo test -p monica-agent safety`.
- [x] 2.2 Implement `harness/crates/monica-agent/src/compaction.rs` (`CompactionConfig`, `CompactionReport`, `estimate_tokens`, `partition_conversation`, `ContextCompactor` with `0.60` soft elision to `[Output elided: N chars]`, `0.85` hard summarization, protected preamble + `>= 2` recent turns verbatim, and zero lossless-recall tools) plus unit tests — verify with `cd harness && cargo test -p monica-agent compaction`.
- [x] 2.3 Implement `harness/crates/monica-agent/src/planning.rs` (`PlanningPolicy`, `resolve_planning_policy`, `PlanItem`, `parse_plan_markdown`, `PlanManager` with out-of-history `{PLAN}` block rendering, `update_plan` state updates, and frontier exit-gate termination) plus unit tests — verify with `cd harness && cargo test -p monica-agent planning`.

## 3. `monica-agent` Backend Seam, ReAct Loop, and Zero-LSP Guard

- [x] 3.1 Implement `harness/crates/monica-agent/src/backend.rs` (`AgentModelBackend` trait, `StatefulBackend` over `monica_client::StatefulModelClient` with server-side `snapshot`/`rewind`, and `OpenAiBackend` over `monica_client::OpenAiCompatClient` with `RewindTree` history-prefix truncation) plus unit tests — verify with `cd harness && cargo test -p monica-agent backend`.
- [x] 3.2 Implement `harness/crates/monica-agent/src/runtime.rs` (`AgentConfig`, `canonical_call_bytes`, `AntiSpinCircuitBreaker` with 5-repeat redirection and 8-repeat early termination, `WorkspaceToolDispatcher` enforcing read-before-write and zero live LSP, `TrajectoryTelemetry`, `JsonlTrajectoryLogger`, turn-boundary rewind-on-failure, and `AgentRuntime::run`) and `src/lib.rs` (including the zero-live-LSP tool registry test) plus unit tests — verify with `cd harness && cargo test -p monica-agent`.

## 4. Headless Benchmark Runner & Loopback Stateful-Server Parity

- [x] 4.1 Implement `harness/crates/monica-agent/src/benchmark.rs` (`BenchmarkStage`, `BenchmarkTask`, `TaskExecutionResult`, `BenchmarkRunSummary`, POC stress validation scenarios for anti-spin/compaction/safety/planning, MVP synthetic suites `swe-bench-lite`/`humaneval`/`refactoring`, pass@k/token/latency aggregation, and JSON/JSONL output writers) plus unit tests — verify with `cd harness && cargo test -p monica-agent benchmark`.
- [x] 4.2 Add `harness/crates/monica-agent/tests/stateful_parity.rs` spinning up an in-process loopback HTTP/1.1 + SSE stateful model server matching `src/serve/server.py`'s 5-endpoint + `DELETE` contract and exercising ReAct tool calls, `snapshot`/`rewind` rollback, and the full POC + MVP benchmark parity suite — verify with `cd harness && cargo test -p monica-agent --test stateful_parity`.

## 5. `monica-cli` Binary & End-to-End CLI Tests

- [x] 5.1 Implement `harness/crates/monica-cli/src/main.rs` (`monica` binary with `run`, `repl`, and `benchmark` subcommands, `--server` stateful vs `--openai-url` fallback selection, `--workspace`, `--planning`, `--output`, `--transcript`, and `--dry-run` flags) and `harness/crates/monica-cli/tests/cli_integration.rs` testing `monica run` and `monica benchmark --stage all` against a loopback stateful server — verify with `cd harness && cargo test -p monica-cli`.

## 6. Retire Python `src/agent/` (Preserve `src/lsp/` & `src/runtime/sandbox.py`)

- [x] 6.1 Delete `src/agent/`, `scripts/run_agent_benchmark.py`, and `src/agent`-only tests (`tests/test_agent_benchmark.py`, `tests/test_agent_fetcher.py`, `tests/test_agent_planning.py`, `tests/test_agent_runtime.py`, `tests/test_agent_search.py`, `tests/test_agent_tools_safety.py`, `tests/test_agent_web_tools.py`, `tests/test_context_compaction.py`); trim `AgentRuntime`/`WorkspaceToolExecutor` tests from `tests/test_sandbox_execution.py` while keeping all `src/runtime/sandbox.py` and `CodeVerifier` RLVR tests intact — verify with `.venv/bin/python -m pytest tests/test_sandbox_execution.py`.
- [x] 6.2 Update `tests/test_import_guard.py` (`PORTABLE_MODULES` and `LSP_ISOLATED_MODULES` removing `src.agent*` while retaining `src.serve.*`, `src.runtime.sandbox`, and `src.lsp.*`), update `AGENTS.md` (removing `src/agent/` from the portable Python list), and verify zero dangling `src.agent` imports across the repo — verify with `.venv/bin/python -m pytest tests/test_import_guard.py`.

## 7. Retire Swift `MonicaLSP` & `monica-lsp` (Preserve `MonicaTokenizer`)

- [x] 7.1 Delete `swift/Sources/MonicaLSP/` and `swift/Sources/monica-lsp/`, remove `MonicaLSP` and `monica-lsp` products/targets from `swift/Package.swift` (keeping `MonicaTokenizer`, `monica-tokenize`, and `monica-selfcheck` with `dependencies: []`), and remove the `MonicaLSP` dependency and `--lsp-mask` wiring from `swift/engine/Package.swift` and `swift/engine/Sources/monica-generate/main.swift` — verify with `cd swift && swift build && swift run monica-selfcheck && [ -z "$(swift package show-dependencies --format flatlist)" ]`.
- [x] 7.2 Remove retired `MonicaLSP` / `monica-lsp` / `--lsp-mask` steps from `.github/workflows/scheduled-parity.yml` (preserving all 11 job IDs and timeout/budget contracts), `Makefile`, and `Taskfile.yml`, and update `.github/workflows/ci.yml` comments for the 4-crate Rust workspace — verify with `.venv/bin/python -m pytest tests/test_workflow_triggers.py tests/test_ci_macos_budget.py`.

## 8. Living Docs & Full Cross-Platform Verification Gate

- [x] 8.1 Update `docs/feature-matrix.md` (`HARNESS-3` -> `Shipped`, note retirement of `src/agent/` and `MonicaLSP`), `docs/test-plan.md` (add `HARNESS-3` row with Rust unit, stateful-server parity, CLI, and 3-OS CI coverage), and `README.md` (`harness/` crate list and Phase 3 status), then run the full Rust + Python verification gates: `cd harness && cargo fmt --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace && cargo test -p monica-tools --features wasi` and `.venv/bin/python -m pytest -q -rs`.

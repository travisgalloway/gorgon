# Proposal

## Why

Phase 1 (`#465`, stateful HTTP/SSE model server) and Phase 2 (`#466`, Rust `monica-tools` and `monica-client`) established the cross-platform tool, sandbox, and streaming client foundation in `harness/`, but the coding agent loop, context compaction, planning, safety gates, and headless benchmark runner still live in Python (`src/agent/`), and the legacy POSIX-only live-LSP Swift target (`swift/Sources/MonicaLSP/`) still remains in the repository and CI. Completing Phase 3 (`#467`) delivers the standalone cross-platform Rust coding agent (`monica-agent` + `monica-cli`) with benchmark parity against the stateful model server on macOS, Linux, and Windows, and retires `src/agent/` and `swift/Sources/MonicaLSP/` cleanly.

## What Changes

- **New Rust crate `harness/crates/monica-agent`**: Ports the full autonomous coding-agent runtime from Python `src/agent/` on top of `monica-tools` and `monica-client`:
  - Multi-turn ReAct execution loop (`Thought -> Action -> Tool Observation`) with canonical-JSON anti-spin circuit breakers (redirection warning at 5 consecutive identical calls/failures; early termination at 8).
  - Staged two-tier context compaction (`0.60` soft rule-based elision of bulky middle-region tool observations to `[Output elided: N chars]`, `0.85` hard summarization of oldest middle turns, protected preamble + most recent `>= 2` turns verbatim, zero lossless-recall machinery).
  - Capability-adaptive planning scaffolding (`SubFrontier`, `Frontier`, `Adaptive`, `None`) with markdown checklist parsing, out-of-history `{PLAN}` prompt injection, `update_plan` tool handling, and frontier exit-gate termination.
  - Deterministic safety gates: session-scoped `FileReadRegistry` with SHA-256 read-before-write enforcement, workspace-root containment via `monica_tools::WorkspaceRoot`, and optional post-edit command/syntax feedback without live LSP.
  - Turn-boundary rewind-on-failure / rollback integrating `monica_client::RewindTree` with `StatefulModelClient` (`snapshot`/`rewind`) and `OpenAiCompatClient` (history prefix truncation).
  - Headless benchmark runner (`poc` stress validation + `mvp` synthetic coding suites: `swe-bench-lite`, `humaneval`, `refactoring`) with pass@k, token, trajectory, and latency summaries plus JSON/JSONL transcript emission and loopback stateful-server parity verification.
  - Zero live LSP tools or dependencies (`tsserver`, `tsc`, `lsp_*`, `diagnostics`, `VocabTrie`, `CompletionMasker` are strictly excluded).
- **New Rust binary crate `harness/crates/monica-cli`**: Cross-platform CLI (`monica`) supporting one-shot task execution, interactive REPL mode, and headless `benchmark` subcommands against either `StatefulModelClient` (default stateful HTTP/SSE seam) or `OpenAiCompatClient` (stateless fallback).
- **BREAKING — Retire Python `src/agent/`**: Remove `src/agent/` (`__init__.py`, `runtime.py`, `compaction.py`, `planning.py`, `safety.py`, `benchmark.py`, `fetcher.py`, `search.py`), `scripts/run_agent_benchmark.py`, and Python tests exclusively testing `src/agent/` (`tests/test_agent_*.py`, `tests/test_context_compaction.py`). Trim `WorkspaceToolExecutor`/`AgentRuntime` tests from `tests/test_sandbox_execution.py` while keeping all `src/runtime/sandbox.py` and `CodeVerifier` RLVR tests intact. Update `tests/test_import_guard.py` (`PORTABLE_MODULES`, `LSP_ISOLATED_MODULES`) and `AGENTS.md`.
- **BREAKING — Retire Swift `MonicaLSP` & `monica-lsp`**: Remove `swift/Sources/MonicaLSP/` and `swift/Sources/monica-lsp/`, drop `MonicaLSP`/`monica-lsp` targets from `swift/Package.swift` (keeping `MonicaTokenizer`, `monica-tokenize`, and `monica-selfcheck` untouched for Phase 4), remove the `MonicaLSP` dependency and `--lsp-mask` wiring from `swift/engine/Package.swift` and `swift/engine/Sources/monica-generate/main.swift`, and clean up retired `monica-lsp` steps from `.github/workflows/scheduled-parity.yml`, `Makefile`, and `Taskfile.yml`.
- **Cross-platform CI & living documentation**: Extend `.github/workflows/ci.yml` `rust-harness` 3-OS matrix (`ubuntu-latest`, `macos-latest`, `windows-latest`) to test `monica-agent` and `monica-cli` (via `cargo test --workspace` + clippy `-D warnings` + `cargo fmt --check`), and update `docs/feature-matrix.md` (`HARNESS-3` -> `Shipped`, `AGENT-*`/`LSP-9` notes) and `docs/test-plan.md`.

### Explicit Scope & Non-Goals

- **In Scope (`#467`)**: `harness/crates/monica-agent`, `harness/crates/monica-cli`, retirement of `src/agent/` and `swift/Sources/MonicaLSP/` (+ `swift/Sources/monica-lsp/`), cross-platform unit/integration/benchmark parity tests against the stateful model server wire contract, CI/import-guard updates, and living doc updates.
- **Non-Goals**:
  - Do NOT retire `src/lsp/` or `src/runtime/sandbox.py` — both remain strictly in Python for RLVR reward verifiers (`src/train/verifiers/`).
  - Do NOT retire `swift/Sources/MonicaTokenizer/` or implement `gorgon-tok` — that is Phase 4 (`#468`).
  - Do NOT add live LSP logit masking or `tsserver` supervision to `harness/`.
  - Do NOT modify `ci.yml` / `scheduled-parity.yml` trigger contracts (`tests/test_workflow_triggers.py`).

## Capabilities

### New Capabilities

- `harness/agent-runtime-and-cli`: Cross-platform Rust coding-agent runtime (`monica-agent`) and CLI (`monica-cli`) implementing the ReAct loop with anti-spin circuit breakers, staged context compaction, capability-adaptive planning, read-before-write/containment safety gates, turn-boundary rewind-on-failure, headless benchmark parity against the stateful model server, and zero live LSP coupling across Linux, macOS, and Windows.
- `harness/legacy-agent-and-lsp-cutover`: Clean retirement of Python `src/agent/` and Swift `MonicaLSP`/`monica-lsp` targets and CI steps while preserving Python `src/lsp/` and `src/runtime/sandbox.py` for RLVR verifiers and keeping `swift/Sources/MonicaTokenizer/` intact for Phase 4.

### Modified Capabilities

<!-- None: existing specs for native-tools-and-sandbox, streaming-model-client, and stateful-model-server-seam remain unchanged. -->

## Impact

- **Rust workspace (`harness/`)**: `harness/Cargo.toml` adds `crates/monica-agent` and `crates/monica-cli` (plus `sha2` / `clap` workspace dependencies as needed, retaining `unsafe_code = "forbid"`).
- **Python (`src/`, `tests/`, `scripts/`)**: Removes `src/agent/`, `scripts/run_agent_benchmark.py`, and `src/agent`-only tests; updates `tests/test_import_guard.py` and `tests/test_sandbox_execution.py`; leaves `src/lsp/`, `src/runtime/sandbox.py`, `src/serve/`, `src/train/`, `src/data/`, and `src/eval/` intact.
- **Swift (`swift/`, `swift/engine/`)**: Removes `swift/Sources/MonicaLSP/`, `swift/Sources/monica-lsp/`, `MonicaLSP` product/target from `swift/Package.swift`, and `MonicaLSP`/`--lsp-mask` from `swift/engine/Package.swift` and `swift/engine/Sources/monica-generate/main.swift`; keeps `MonicaTokenizer` untouched and dependency-free (`dependencies: []`).
- **CI & Tooling**: `.github/workflows/ci.yml` (`rust-harness` automatically builds/tests the expanded workspace on Linux/macOS/Windows), `.github/workflows/scheduled-parity.yml` (removes retired `monica-lsp` and `--lsp-mask` steps while preserving all job IDs and `test_workflow_triggers.py` contracts), `Makefile`, `Taskfile.yml`, `AGENTS.md`, `docs/feature-matrix.md`, `docs/test-plan.md`.
- **Affected GitHub Issues**: `#467` (Phase 3 / `HARNESS-3`).

# legacy-agent-and-lsp-cutover Specification

## Purpose

Defines the clean retirement of the legacy Python coding-agent package (`src/agent/`) and the legacy POSIX-only Swift live-LSP targets (`swift/Sources/MonicaLSP/` and `swift/Sources/monica-lsp/`), while preserving Python `src/lsp/` and `src/runtime/sandbox.py` for RLVR verifiers and keeping `swift/Sources/MonicaTokenizer/` intact for Phase 4.

## ADDED Requirements

### Requirement: Complete Retirement of Python `src/agent/`
The repository SHALL remove `src/agent/` and all Python scripts and unit test files that solely exercise `src/agent/`, while keeping `src/lsp/` and `src/runtime/sandbox.py` (and all RLVR verifier tests) fully operational and guarded by `tests/test_import_guard.py`.

#### Scenario: Python portable test suite and seam guard pass without `src/agent/`
- **WHEN** `src/agent/`, `scripts/run_agent_benchmark.py`, and `src/agent`-only test files are removed and `tests/test_import_guard.py` and `tests/test_sandbox_execution.py` are updated
- **THEN** `pytest -q -rs` passes with zero broken imports, `PORTABLE_MODULES` and `LSP_ISOLATED_MODULES` remain non-empty and green, and `src/runtime/sandbox.py` + `src/lsp/` RLVR tests continue to pass

#### Scenario: RLVR modules remain untouched and isolated
- **WHEN** the cutover completes
- **THEN** `src/lsp/` and `src/runtime/sandbox.py` remain present and functional for Python/Linux RLVR reward verification, and `LSP_ISOLATED_MODULES` (`src.serve.*`, `src.runtime.*`) continues to verify zero `src.lsp` imports

### Requirement: Complete Retirement of Swift `MonicaLSP` and `monica-lsp`
The repository SHALL remove `swift/Sources/MonicaLSP/` and `swift/Sources/monica-lsp/`, remove the `MonicaLSP` library/target and `monica-lsp` executable from `swift/Package.swift`, remove the `MonicaLSP` dependency and `--lsp-mask` wiring from `swift/engine/Package.swift` and `swift/engine/Sources/monica-generate/main.swift`, and remove retired `monica-lsp` steps from `.github/workflows/scheduled-parity.yml`, `Makefile`, and `Taskfile.yml`.

#### Scenario: Swift tokenizer package remains intact and zero-dependency
- **WHEN** `MonicaLSP` and `monica-lsp` are removed from `swift/`
- **THEN** `swift/Package.swift` retains `MonicaTokenizer`, `monica-tokenize`, and `monica-selfcheck` with `dependencies: []` for Phase 4 (`#468`), and zero files remain under `swift/Sources/MonicaLSP/` or `swift/Sources/monica-lsp/`

#### Scenario: Workflow trigger contracts remain intact after CI cleanup
- **WHEN** retired `monica-lsp` and `--lsp-mask` steps are removed from `.github/workflows/scheduled-parity.yml`
- **THEN** all job IDs and trigger rules in `.github/workflows/ci.yml` and `.github/workflows/scheduled-parity.yml` continue to pass `tests/test_workflow_triggers.py` and `tests/test_ci_macos_budget.py`

### Requirement: Cross-Platform CI Gate and Living Documentation Cutover
The repository SHALL verify the expanded Rust workspace (`monica-tools`, `monica-client`, `monica-agent`, `monica-cli`) on Linux, macOS, and Windows in `.github/workflows/ci.yml` and SHALL update `docs/feature-matrix.md`, `docs/test-plan.md`, and `AGENTS.md` in the same cutover to reflect `HARNESS-3` as `Shipped` and document the retirement of `src/agent/` and `MonicaLSP`.

#### Scenario: Rust harness 3-OS CI covers all four crates
- **WHEN** CI runs `rust-harness` on `ubuntu-latest`, `macos-latest`, and `windows-latest`
- **THEN** `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test --workspace` exercise `monica-tools`, `monica-client`, `monica-agent`, and `monica-cli` with zero warnings or failures

#### Scenario: Living documentation reflects Phase 3 completion
- **WHEN** `docs/feature-matrix.md` and `docs/test-plan.md` are inspected after cutover
- **THEN** `HARNESS-3` is marked `Shipped` with concrete Rust unit, integration, benchmark-parity, and 3-OS CI evidence, and `AGENTS.md` no longer lists `src/agent/` as an active Python package

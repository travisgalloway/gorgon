# Proposal: Rename Project Identifiers from `monica` to `gorgon`

## Why

The repository has been renamed to `travisgalloway/gorgon` and top-level branding already refers to **Gorgon**, but crate names, binary names, Swift targets/symbols, Python package metadata, environment variables (`MONICA_*`), CI jobs, build targets, active docs, and active OpenSpec specs still carry the legacy `monica` / `Monica` / `MONICA` identifiers. Aligning all active code, CLI interfaces, environment variables, CI workflows, and living documentation on `gorgon` / `Gorgon` / `GORGON` eliminates split branding and user-facing confusion across Rust, Swift, and Python.

## What Changes

- **BREAKING (Rust `harness/` workspace):**
  - Rename crate directories and package names: `monica-tools` → `gorgon-tools`, `monica-client` → `gorgon-client`, `monica-agent` → `gorgon-agent`, `monica-cli` → `gorgon-cli`, `monica-tok` → `gorgon-tok`.
  - Rename CLI binaries: `monica` → `gorgon`, `monica-tokenize` → `gorgon-tokenize` (including `src/bin/monica-tokenize.rs` → `src/bin/gorgon-tokenize.rs`).
  - Update workspace `harness/Cargo.toml`, `harness/Cargo.lock`, all Rust imports (`monica_*` → `gorgon_*`), default model name (`monica-local` → `gorgon-local`), default system prompt / REPL banner (`Monica` → `Gorgon`), and integration tests (`CARGO_BIN_EXE_gorgon`, `CARGO_BIN_EXE_gorgon-tokenize`).
  - **Preserve frozen pre-retirement golden fixtures:** Keep `harness/crates/gorgon-tok/fixtures/parity-corpus.jsonl` (including line 16's synthetic JSON text `"name": "monica"`) and `golden-checksums.json` byte-for-byte unchanged so the frozen pre-retirement Swift parity checksums remain authentic and valid.
- **BREAKING (Swift `swift/engine/` package):**
  - Rename Swift package, library product/target, and directory: `MonicaEngine` → `GorgonEngine`, and `MonicaModel.swift` (`public final class MonicaModel`) → `GorgonModel.swift` (`public final class GorgonModel`).
  - Rename executable products, targets, and source directories: `monica-parity` → `gorgon-parity`, `monica-generate` → `gorgon-generate`, `monica-bench` → `gorgon-bench`, `monica-train` → `gorgon-train`.
  - Update all Swift `import`, symbol references, comments, CLI banners, temp-dir prefixes, and env-var lookups (`MONICA_ENGINE_CPU` → `GORGON_ENGINE_CPU`, `MONICA_ENGINE_FIXTURES` → `GORGON_ENGINE_FIXTURES`, `MONICA_PARITY_TOLERANCES` → `GORGON_PARITY_TOLERANCES`, `MONICA_TOKENIZE` → `GORGON_TOKENIZE`).
- **BREAKING (Python `pyproject.toml`, `src/`, `scripts/`, `tests/`, `config/`, `.env.example`):**
  - Rename Python distribution in `pyproject.toml`: `monica-mamba-poc` → `gorgon`.
  - Rename all `MONICA_*` environment variables and prefixes to `GORGON_*`:
    - `MONICA_REQUIRE_BOTH_BACKENDS` → `GORGON_REQUIRE_BOTH_BACKENDS`
    - `MONICA_DISABLE_METAL_FAST` → `GORGON_DISABLE_METAL_FAST`
    - `MONICA_ENABLE_FLA` → `GORGON_ENABLE_FLA`
    - `MONICA_TOKENIZE` → `GORGON_TOKENIZE`
    - `MONICA_PARITY_TOLERANCES` → `GORGON_PARITY_TOLERANCES`
    - `MONICA_SANDBOX_BACKEND` → `GORGON_SANDBOX_BACKEND`
    - `MONICA_EXTERNAL_LIVE` → `GORGON_EXTERNAL_LIVE`
    - `MONICA_NEEDLE_` → `GORGON_NEEDLE_`
  - Rename Python helper functions, internal classes, defaults, user-agents, temp prefixes, container prefixes, and bucket/path defaults (`find_monica_tokenize` → `find_gorgon_tokenize`, `_MonicaLM` → `_GorgonLM`, `monica-ts-server-direct` → `gorgon-ts-server-direct`, `monica_sb_` → `gorgon_sb_`, `monica-cloud-pod/1.0` → `gorgon-cloud-pod/1.0`, `monica-cuda-poc` → `gorgon-cuda-poc`, `monica-training` → `gorgon-training`, `~/monica-data` → `~/gorgon-data`, `AWS_PROFILE=monica-swh` → `AWS_PROFILE=gorgon-swh`, and all test fixtures/assertions).
- **CI, Build Tooling, Active Docs & Active OpenSpec Specs:**
  - Update `.github/workflows/ci.yml` and `.github/workflows/scheduled-parity.yml` (Rust crate/binary names, Kani proof targets, Xcode scheme `GorgonEngine-Package`, Swift executable names, `GORGON_TRAIN_BIN` / `GORGON_GENERATE_BIN` / `GORGON_BENCH_BIN` / `GORGON_REQUIRE_BOTH_BACKENDS`) alongside CI contract tests (`tests/test_ci_backend_matrix.py`, `tests/test_ci_macos_budget.py`, `tests/test_workflow_triggers.py`).
  - Update `Makefile` and `Taskfile.yml`.
  - Update `README.md`, `AGENTS.md`, `eval_sets/*/README.md`, active `docs/` (design docs, runbooks, `docs/feature-matrix.md`, `docs/test-plan.md`, `docs/benchmarks.md`, `docs/usage.md`, `docs/roadmap.md`, `docs/infrastructure.md`, `docs/local-development.md`, `docs/parked-findings.md`, `docs/reserve/`, `docs/upstream/`), and active `openspec/specs/` files.

## Scope, Non-Goals & Issue Tracking

- **Affected GitHub Issues:** N/A (standalone repository-wide naming cutover following the GitHub repository rename to `travisgalloway/gorgon`).
- **In Scope:** All active source code, tests, CI workflows, build files, configuration files, active documentation, and active `openspec/specs/` files referencing `monica` / `Monica` / `MONICA` for this project.
- **Non-Goals (Explicitly Preserved Untouched):**
  1. `openspec/changes/archive/` — historical archived change snapshots (read-only historical record).
  2. `harness/crates/gorgon-tok/fixtures/parity-corpus.jsonl` (line 16 synthetic JSON string `"name": "monica"`) and `golden-checksums.json` — frozen pre-retirement Swift parity oracle inputs and SHA-256 digests.
  3. `docs/reviews/2026-09-23-*.md` — dated point-in-time audit reports from when the repository was named `travisgalloway/monica`.
  4. `results/*.json` — historical benchmark/eval output snapshots containing recorded filesystem paths and launch commands from past runs.
  5. No behavioral, architectural, or algorithmic changes outside identifier renaming.

## Capabilities

### New Capabilities
- `architecture/project-naming-and-identity`: Canonical `gorgon` / `Gorgon` / `GORGON` naming contract across the Rust harness workspace, Swift/MLX engine, Python training/eval/serving stack, CI workflows, build tooling, and active documentation/specs, along with explicit preservation boundaries for frozen golden fixtures and historical archives.

### Modified Capabilities
<!-- None; existing active openspec/specs/ files will have their legacy `monica-*`/`MONICA_*` references updated in lockstep during implementation without altering their behavioral requirements. -->

## Impact

- **Rust (`harness/`):** 5 crate directories renamed (`git mv`), 2 binaries renamed, `Cargo.toml` / `Cargo.lock` regenerated, all Rust tests and Kani proof targets updated.
- **Swift (`swift/engine/`):** 5 source directories and `MonicaModel.swift` renamed (`git mv`), `Package.swift` scheme/products/targets updated, all Swift CLI/library references updated.
- **Python (`pyproject.toml`, `src/`, `scripts/`, `tests/`, `config/`, `.env.example`):** Package metadata, 8 `MONICA_*` env var names/prefixes, helper functions, defaults, and ~23 test files updated.
- **CI & Build (`.github/workflows/`, `Makefile`, `Taskfile.yml`):** Workflow commands, Xcode scheme, env vars, and CI contract tests updated.
- **Docs & Specs (`README.md`, `AGENTS.md`, `docs/`, `eval_sets/`, `openspec/specs/`):** Active documentation and live specs aligned to `gorgon` / `Gorgon` / `GORGON` and `https://github.com/travisgalloway/gorgon`.

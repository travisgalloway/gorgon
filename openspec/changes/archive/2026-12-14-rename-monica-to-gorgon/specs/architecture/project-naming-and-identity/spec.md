# Spec Delta

## Purpose

Establishes `gorgon` / `Gorgon` / `GORGON` as the canonical project identifier across the Rust harness workspace, Swift/MLX engine, Python stack, CI workflows, build tooling, and active documentation/specs, while preserving frozen pre-retirement golden fixtures and historical archives.

## ADDED Requirements

### Requirement: Canonical Rust workspace crate and binary naming
The Rust workspace under `harness/` MUST expose crates named `gorgon-tools`, `gorgon-client`, `gorgon-agent`, `gorgon-cli`, and `gorgon-tok`, and CLI binaries named `gorgon` and `gorgon-tokenize`. All Rust crate paths, imports, default model identifiers, and user-facing banners MUST use `gorgon` / `Gorgon` across Linux, macOS, and Windows.

#### Scenario: Rust workspace builds and tests under Gorgon crate and binary names
- **WHEN** `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test --workspace` run in `harness/`
- **THEN** all five `gorgon-*` crates and both `gorgon` and `gorgon-tokenize` binaries compile cleanly and pass tests with zero `monica` crate or binary references

### Requirement: Preservation of frozen pre-retirement tokenizer golden fixtures
`harness/crates/gorgon-tok/fixtures/parity-corpus.jsonl` and `harness/crates/gorgon-tok/fixtures/golden-checksums.json` MUST remain byte-for-byte unchanged, including line 16's synthetic JSON text `"name": "monica"` in `parity-corpus.jsonl`, so the pre-retirement Swift parity checksums remain valid.

#### Scenario: Golden parity test verifies unchanged SHA-256 digests
- **WHEN** `cargo test -p gorgon-tok --test golden_parity` runs on Linux, macOS, or Windows
- **THEN** `gorgon-tokenize train` and `gorgon-tokenize pack` match every SHA-256 digest in `golden-checksums.json` bit-for-bit

### Requirement: Canonical Swift engine package, target, and symbol naming
The Swift/MLX package under `swift/engine/` MUST declare package and library target `GorgonEngine`, model type `GorgonModel`, and executable products `gorgon-parity`, `gorgon-generate`, `gorgon-bench`, and `gorgon-train`, reading `GORGON_ENGINE_CPU`, `GORGON_ENGINE_FIXTURES`, `GORGON_PARITY_TOLERANCES`, and `GORGON_TOKENIZE`.

#### Scenario: Swift package resolves and executes under GorgonEngine scheme
- **WHEN** `swift/engine/` is built via `swift build` or `xcodebuild -scheme GorgonEngine-Package` on macOS
- **THEN** `GorgonEngine` and all four `gorgon-*` executables build and run against `swift/engine/Fixtures/` using `GORGON_*` environment variables

### Requirement: Canonical Python package, environment variable, and helper naming
The Python distribution in `pyproject.toml` MUST be named `gorgon`, and all active Python modules, scripts, and tests MUST use `GORGON_*` environment variables (`GORGON_REQUIRE_BOTH_BACKENDS`, `GORGON_DISABLE_METAL_FAST`, `GORGON_ENABLE_FLA`, `GORGON_TOKENIZE`, `GORGON_PARITY_TOLERANCES`, `GORGON_SANDBOX_BACKEND`, `GORGON_EXTERNAL_LIVE`, `GORGON_NEEDLE_`) and `gorgon` defaults.

#### Scenario: Python test suite and portable seam guard pass under Gorgon identifiers
- **WHEN** `.venv/bin/python -m pytest -q -rs` runs after building `gorgon-tokenize`
- **THEN** `tests/test_import_guard.py`, tokenizer differential tests, CI contract tests, and the full Python test suite pass with zero references to `MONICA_*` environment variables

### Requirement: Canonical CI workflows, build tooling, active docs, and active specs
`.github/workflows/ci.yml`, `.github/workflows/scheduled-parity.yml`, `Makefile`, `Taskfile.yml`, `README.md`, `AGENTS.md`, active `docs/`, and active `openspec/specs/` MUST reference `gorgon` / `Gorgon` / `GORGON` and `https://github.com/travisgalloway/gorgon`, while historical `openspec/changes/archive/`, `docs/reviews/2026-09-23-*.md`, and `results/*.json` remain untouched.

#### Scenario: Active repository grep confirms zero unintended legacy identifiers
- **WHEN** `git grep -in "monica"` is run excluding `openspec/changes/archive/`, `harness/crates/gorgon-tok/fixtures/parity-corpus.jsonl`, `docs/reviews/2026-09-23-*.md`, and `results/`
- **THEN** zero active source, test, CI, build, or active spec/doc references remain

# Proposal

## Why

Gorgon's backend-free `portable` Python CI job in `.github/workflows/ci.yml` currently runs only on `ubuntu-latest`, leaving Windows (and macOS without backend libraries) untested for portable Python modules, configuration loaders, checkpoint/R2 utilities, and unit tests. Expanding the portable Python test suite to a 3-OS matrix (`ubuntu-latest`, `macos-latest`, `windows-latest`) establishes true platform-independent Python CI today while keeping Rust `harness/` CI cleanly deferred to Phase 4B (`#466`).

## What Changes

- **3-OS Portable Python CI Matrix (`.github/workflows/ci.yml`):**
  - Expand the existing `portable` job (no `mlx`, no `torch`) into a `strategy.matrix.os: [ubuntu-latest, macos-latest, windows-latest]` matrix with `fail-fast: false`, installing `pip install -e ".[dev,data]"` and running `pytest -q -rs` (including `tests/test_import_guard.py`) on every OS.
  - Keep the job ID (`portable`) and trigger structure unchanged so `.github/workflows/ci.yml` continues to satisfy `tests/test_workflow_triggers.py` with zero `if:` guards.
- **Workflow Contract Enforcement (`tests/test_workflow_triggers.py`):**
  - Add a contract assertion verifying that `ci.yml`'s `portable` job declares all three target operating systems (`ubuntu-latest`, `macos-latest`, `windows-latest`) in its matrix.
- **Cross-Platform Python Test & Module Hardening:**
  - Fix any Windows portability bugs in portable Python code or tests (such as explicit `encoding="utf-8"` on `Path.read_text()`/`write_text()` where Windows defaults to `cp1252`, OS-independent path normalization, and `tempfile` handle closure before deletion/rename).
  - Gate genuinely POSIX/Linux-only tests (such as `src/lsp/` subprocess/signal tests or Unix-socket/symlink checks) with explicit `@pytest.mark.skipif(sys.platform == "win32", reason=...)` markers rather than weakening assertions.

### Explicit Scope & Non-Goals

- **In scope:** 3-OS portable Python CI matrix in `.github/workflows/ci.yml`, workflow contract test update in `tests/test_workflow_triggers.py`, Windows portability fixes in portable Python code/tests, and living-doc updates (`docs/test-plan.md`). (No existing GitHub issue yet; precedes `#466` for Rust 3-OS CI.)
- **Non-goals:**
  - Rust `harness/` or `gorgon-tok` 3-OS CI jobs (tracked in `#466` / `#468` and implemented when the Rust workspace lands).
  - Adding Windows CUDA/PyTorch or MLX backend jobs (`smoke-linux`, `cuda-cpu`, `full-macos`, `parity-macos` stay unchanged).
  - Modifying `.github/workflows/scheduled-parity.yml` or adding `if:` guards to `.github/workflows/ci.yml`.
  - Porting Linux-only RLVR LSP verifiers (`src/lsp/`) to Windows.

## Capabilities

### New Capabilities
- `ci/cross-platform-python`: Automated backend-free Python test execution and hardware-seam verification across Linux, macOS, and Windows in CI, with explicit POSIX-only test gating and workflow matrix contract enforcement.

### Modified Capabilities
<!-- None — no existing specs under openspec/specs/ are modified. -->

## Impact

- **CI workflow & contract tests:**
  - `.github/workflows/ci.yml` (`portable` job matrix)
  - `tests/test_workflow_triggers.py` (3-OS matrix assertion for `portable`)
- **Portable Python modules & tests (as needed for Windows green run):**
  - Targeted `encoding="utf-8"`, path-separator, `tempfile`, or `skipif(sys.platform == "win32")` adjustments in `src/` and `tests/`
- **Living docs:**
  - `docs/test-plan.md` (document 3-OS portable Python CI coverage)

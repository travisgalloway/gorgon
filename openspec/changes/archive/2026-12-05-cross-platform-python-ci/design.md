# Design

## Context

See [proposal.md](proposal.md) for motivation and scope.

`.github/workflows/ci.yml` currently defines 9 `PR_PUSH_JOBS` (enforced literally by `tests/test_workflow_triggers.py`). Job 1 (`portable`) installs `pip install -e ".[dev,data]"` (no `mlx`, no `torch`) and runs `pytest -q -rs`, but only on `ubuntu-latest`. Meanwhile, `tests/test_workflow_triggers.py` forbids `if:` guards on `ci.yml` jobs and enforces exact job ID sets.

## Goals / Non-Goals

**Goals:**
- Expand `portable` in `.github/workflows/ci.yml` to a 3-OS matrix (`ubuntu-latest`, `macos-latest`, `windows-latest`) with `fail-fast: false` while keeping the job ID `portable` and preserving all existing `tests/test_workflow_triggers.py` invariants.
- Enforce the 3-OS matrix in `tests/test_workflow_triggers.py`.
- Fix Windows portability bugs in portable Python code/tests and explicitly gate POSIX/Linux-only tests (such as `src/lsp/` RLVR subprocess/signal tests) with `@pytest.mark.skipif(sys.platform == "win32", ...)`.

**Non-Goals:**
- Rust `harness/` / `gorgon-tok` 3-OS CI (`#466`, `#468`) — deferred until the Rust workspace exists.
- Installing `torch` or `mlx` on `windows-latest`.
- Modifying `.github/workflows/scheduled-parity.yml`.

## Architecture Overview

```mermaid
flowchart LR
    PR["PR / Push / Monthly Cron<br/>(.github/workflows/ci.yml)"] --> MAT["portable job<br/>strategy.matrix.os (fail-fast: false)"]
    MAT --> LIN["ubuntu-latest<br/>Python 3.12 · .[dev,data]"]
    MAT --> MAC["macos-latest<br/>Python 3.12 · .[dev,data]"]
    MAT --> WIN["windows-latest<br/>Python 3.12 · .[dev,data]"]
    LIN --> PYTEST["pytest -q -rs<br/>+ test_import_guard.py"]
    MAC --> PYTEST
    WIN --> PYTEST
    CONTRACT["tests/test_workflow_triggers.py"] -.->|"asserts 3-OS matrix +<br/>no if: guards"| MAT
```

## Decisions

### Decision 1: Matrix-Expand Existing `portable` Job Instead of Adding Separate OS Jobs
- **File:** `.github/workflows/ci.yml`
- **Config:**
  ```yaml
  portable:
    name: portable (${{ matrix.os }}, no backend)
    runs-on: ${{ matrix.os }}
    timeout-minutes: 30
    strategy:
      fail-fast: false
      matrix:
        os: [ubuntu-latest, macos-latest, windows-latest]
  ```
- **Rationale:** Keeps `PR_PUSH_JOBS` clean (same single job ID `portable`), uses `fail-fast: false` so a Windows failure never cancels Linux/macOS feedback, and guarantees identical install/test commands (`python -m pip install --upgrade pip`, `pip install -e ".[dev,data]"`, `pytest -q -rs`) across all three OSes.
- **Alternative considered:** Creating a separate `portable-windows` workflow file. Rejected because `tests/test_workflow_triggers.py` governs the two-file split (`ci.yml` vs `scheduled-parity.yml`) and a matrix avoids duplicating setup/cache steps.

### Decision 2: Pin 3-OS Matrix Coverage in `tests/test_workflow_triggers.py`
- **File:** `tests/test_workflow_triggers.py`
- **Change:** Add a dedicated test asserting `ci.yml`'s `portable` job sets `runs-on: ${{ matrix.os }}`, `strategy.fail-fast: false`, and `set(strategy.matrix.os) == {"ubuntu-latest", "macos-latest", "windows-latest"}`.

### Decision 3: Static Audit + CI-Driven Windows Portability Fixes
- **Known Windows hazards to audit before pushing:**
  1. `Path.read_text()` / `Path.write_text()` without `encoding="utf-8"` on files containing non-ASCII characters (box drawing, em-dashes, arrows in docs/specs/tests) — Windows defaults to `cp1252`.
  2. `NamedTemporaryFile(delete=True)` opened twice or unlinked while open — Windows raises `PermissionError`.
  3. Hardcoded `/` path string comparisons against `str(Path(...))` — normalize via `.as_posix()` or `Path` equality.
  4. Genuinely POSIX/Linux-only modules/tests (e.g., `src/lsp/` subprocess/signal/fd handling, `os.chmod` executable bits, `fcntl`) — gate those tests with `@pytest.mark.skipif(sys.platform == "win32", reason="POSIX/Linux-only ...")`.

## Risks / Trade-offs

- **[Risk] First `windows-latest` CI run may surface subtle Windows-only failures not reproducible on macOS** → Mitigation: Audit UTF-8, `tempfile`, and POSIX-only test files statically first, push a PR with `fail-fast: false`, and remediate any remaining `windows-latest` CI failures cleanly on the PR branch.
- **[Risk] `pip install -e ".[dev,data]"` wheel availability on Windows Python 3.12** → Mitigation: All `[dev,data]` deps (`pytest`, `pyyaml`, `numpy`, `pyarrow`, `fsspec`, `safetensors`, `datasets`, `transformers`) ship standard Windows `cp312` wheels; verify on the PR's `windows-latest` runner.

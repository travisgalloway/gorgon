# Tasks

## 1. Expand Portable CI Job to 3-OS Matrix

- [x] 1.1 Update the `portable` job in `.github/workflows/ci.yml` to run on `strategy.matrix.os: [ubuntu-latest, macos-latest, windows-latest]` with `fail-fast: false` and `runs-on: ${{ matrix.os }}`, preserving zero `if:` guards and zero backend installs (`pip install -e ".[dev,data]"`). Add a 3-OS matrix contract assertion to `tests/test_workflow_triggers.py` and verify with `.venv/bin/python -m pytest tests/test_workflow_triggers.py -q`.

## 2. Cross-Platform Python & Test Portability Audit

- [x] 2.1 Audit portable modules and tests (`src/`, `tests/`) for Windows portability hazards (explicit `encoding="utf-8"` on `read_text`/`write_text` of non-ASCII files, `Path.as_posix()` vs OS separators, `tempfile` handle closure before unlink/rename) and fix any issues found. Verify with `.venv/bin/python -m pytest tests/test_import_guard.py -q`.
- [x] 2.2 Gate genuinely POSIX/Linux-only tests (such as `src/lsp/` subprocess/signal/fd tests or POSIX permission checks) with explicit `@pytest.mark.skipif(sys.platform == "win32", reason=...)` markers without weakening Linux/macOS assertions. Verify with `.venv/bin/python -m pytest tests/ -q -k "lsp or workflow_triggers or import_guard"`.

## 3. Living Docs & End-to-End 3-OS CI Verification

- [x] 3.1 Update `docs/test-plan.md` to document 3-OS (`ubuntu-latest`, `macos-latest`, `windows-latest`) portable Python CI coverage, run the full local suite (`.venv/bin/python -m pytest -q -rs`), and verify all 3 matrix legs (`ubuntu-latest`, `macos-latest`, `windows-latest`) pass on GitHub Actions PR CI.

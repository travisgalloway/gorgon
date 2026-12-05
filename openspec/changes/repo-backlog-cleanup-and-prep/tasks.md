# Tasks

## 1. Repo, Docs & Branch Baseline Cleanup

- [x] 1.1 Prune merged/gone local git branches safely (`git branch -d` only, preserving any unmerged branches) and run `git worktree prune`; verify with `git branch -vv` and `git worktree list`
- [x] 1.2 Update `docs/feature-matrix.md` to clearly distinguish code-complete/simulated POC/MVP rows (`#421`–`#423`) from hardware-verified rows and add planned rows for P0/P1 upgrades, 2026 corpus refresh (`#469`), and Rust harness crates (`#465`–`#468`); verify formatting and links cleanly
- [ ] 1.3 Commit the consolidated docs (`README.md`, `CLAUDE.md`, `docs/roadmap.md`, `docs/design/08`, `17`–`22`, `docs/feature-matrix.md`) and `openspec/` baseline on a feature branch; verify clean `git status -sb`

## 2. Atomic R2 Checkpoint Upload Ordering (#440)

- [ ] 2.1 Update `upload_dir` in `src/data/r2_sync.py` to upload all non-pointer payload files (sorted) before `LATEST` / commit pointer files, aborting without publishing `LATEST` on any payload upload failure; verify with unit tests in `tests/test_r2_sync.py` covering both normal upload ordering and mid-sync failure

## 3. Idempotent & Parameterized RunPod Provisioning (#441, #442)

- [ ] 3.1 Rewrite GraphQL mutations in `scripts/cloud_pod.py` to use static query documents with JSON `variables` instead of string interpolation; verify with unit tests in `tests/test_cloud_pod.py` passing quotes, newlines, and braces in pod names and env vars
- [ ] 3.2 Add an existing-pod lookup in `scripts/cloud_pod.py` `launch()` so retries reuse/report an existing active pod with the same name (unless `--force-new` is passed); verify with unit tests in `tests/test_cloud_pod.py` asserting `create_pod` is not called on duplicate active names

## 4. Portable Seam & Verifier Package Hygiene (#444, #445)

- [ ] 4.1 Convert `src/train/verifiers.py` into a standard acyclic package (`src/train/verifiers/__init__.py` + `core.py` if needed), removing the runtime `__path__` hack; verify direct submodule imports (`python -c "import src.train.verifiers.execution"`) and full verifier pytest suite (`pytest tests/test_*verifier*.py`)
- [ ] 4.2 Register `src/runtime/sandbox.py` and the 5 missing `src/train/verifiers/*.py` submodules in `tests/test_import_guard.py::PORTABLE_MODULES`; verify with `pytest tests/test_import_guard.py`

## 5. Fused Metal Kernel Keep-or-Drop Gate (#443)

- [ ] 5.1 Benchmark `src/model/metal_kernels.py` vs standard MLX scan on local Apple Silicon (`config/poc-small.yaml` and `config/code-small-dense.yaml`) and record the provenance-tagged results in `docs/benchmarks.md`
- [ ] 5.2 Based on measured results, either retain `src/model/metal_kernels.py` with documented speedup or remove it cleanly (updating `CLAUDE.md` and `docs/feature-matrix.md`); verify with `pytest tests/test_mlx_parity.py tests/test_import_guard.py`

## 6. Integration Verification

- [ ] 6.1 Run changed-file-scoped verification (`pytest tests/test_r2_sync.py tests/test_cloud_pod.py tests/test_import_guard.py tests/test_workflow_triggers.py`) and confirm zero regressions before archiving the change

## Workflow follow-up

- Review and archive `repo-backlog-cleanup-and-prep` via `/openspec-archive-change` once all tracked tasks pass.
- Close GitHub issues `#440`, `#441`, `#442`, `#443`, `#444`, `#445` upon merge.

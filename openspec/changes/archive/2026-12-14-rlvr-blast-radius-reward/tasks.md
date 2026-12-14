# Tasks: RLVR Blast-Radius Verifier Reward (#439)

## 1. Toolchain Resolver & Verifier Call-Path Hardening

- [x] 1.1 In `src/train/verifiers/repository_context.py`, add `resolve_blast_radius_toolchain(toolchain: str = "auto") -> list[str] | None` (resolving pinned `tsc` / `PATH` `tsc` and `PATH` `pyright`), align `run_compiler_diagnostics` to use the shared `tsc` resolver, treat blank string `reference=""` as absent in `BlastRadiusVerifier.evaluate` so `repo`/`mutated_file`/`mutated_content` fall through cleanly, and catch `(subprocess.TimeoutExpired, TimeoutError)` around `self.ground_truth_diagnostics(...)` (recording `n_timeouts` in `telemetry()` and returning `reward: 0.0, timed_out: True`).
- [x] 1.2 Re-export `BlastRadiusVerifier`, `CallSiteLocation`, `resolve_blast_radius_toolchain`, `inprocess_blast_radius_diagnostics`, `run_compiler_diagnostics`, `score_blast_radius_prediction`, and `parse_predicted_locations` in `src/train/verifiers/__init__.py`.
- [x] 1.3 Verification: `.venv/bin/python -m pytest tests/test_code_recall.py tests/test_import_guard.py -q`

## 2. Wire `--reward blast-radius` into `scripts/rlvr.py`

- [x] 2.1 Add `"blast-radius"` to `--reward` choices and add `--blast-radius-toolchain {auto,tsc,pyright}` (default `"auto"`) and `--blast-radius-timeout-s` (default `5.0`) in `scripts/rlvr.py`.
- [x] 2.2 Add the fail-fast toolchain preflight for `args.reward == "blast-radius"` before any backend import or checkpoint load in `scripts/rlvr.py`, raising `SystemExit` with a message naming `tsc` / `pyright`.
- [x] 2.3 Instantiate `BlastRadiusVerifier(toolchain=args.blast_radius_toolchain, fail_fast=args.fail_fast, timeout_s=args.blast_radius_timeout_s)` inside the `ExitStack` and forward `repo`, `mutated_file`, `mutated_content`, and `ground_truth` from each problem record in `extra_kwargs`.
- [x] 2.4 Verification: `.venv/bin/python -m pytest tests/test_rlvr_concurrency.py -q`

## 3. Unit, Edge-Case, and Backend-Guarded E2E Tests

- [x] 3.1 Create `tests/test_rlvr_blast_radius.py` covering:
  - Toolchain preflight exiting nonzero before checkpoint load and naming `tsc`/`pyright` (for `auto`, `tsc`, and `pyright` modes).
  - Precision/recall/F1-derived rewards and signed GRPO `group_advantages` on a multi-file fixture repo for exact, partial, and incorrect predictions (including empty `reference=""` fallthrough).
  - Edge case: empty prediction list (`"[]"`, `'{"call_sites": []}'`) -> reward `0.0`, no exception.
  - Edge case: predictions naming files outside the fixture repo (`"../outside.ts:5"`, `"/etc/passwd:1"`, `"nonexistent/ghost.ts:12"`) -> reward `0.0` (and lower precision when mixed with a valid site), no exception.
  - Edge case: toolchain timeout (`subprocess.TimeoutExpired` fallback in `run_compiler_diagnostics` and oracle timeout in `BlastRadiusVerifier.evaluate`).
  - Backend-guarded E2E test (`skip` if neither `mlx` nor `torch` is installed) driving `scripts/rlvr.py --reward blast-radius` on a toy checkpoint and fixture JSONL, asserting `weights.safetensors` and `telemetry.json` (`verifier == "blast_radius"`).
- [x] 3.2 Verification: `.venv/bin/python -m pytest tests/test_rlvr_blast_radius.py -q`

## 4. Living Documentation & Full Verification

- [x] 4.1 Update `docs/design/11-post-training.md` (#345 section) to document the `--reward blast-radius` wiring and pre-load `tsc`/`pyright` toolchain preflight (#439).
- [x] 4.2 Update `docs/feature-matrix.md` (POST-3 row) and `docs/test-plan.md` (POST-3 row) to name `test_rlvr_blast_radius.py` and record the blast-radius RLVR coverage.
- [x] 4.3 Run full verification suite: `.venv/bin/python -m pytest -q -rs` and `.venv/bin/python -m pytest tests/test_import_guard.py -q`.

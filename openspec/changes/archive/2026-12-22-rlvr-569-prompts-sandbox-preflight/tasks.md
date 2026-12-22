# Tasks

## 1. Stratified Sandbox Verifier Pre-Flight & Quarantine Engine

- [x] 1.1 Implement `src/runtime/sandbox_preflight.py` (deterministic `(source, language)` stratified sampler covering TypeScript/Rust/Python/Bash-CLI, Docker/Podman image availability inspector with optional pull and caching, `#488` `:ro` `/tests` mount write-rejection probe via `ContainerSandbox`, repeated isolated baseline health checks with `repeat_runs >= 2` flake/timeout/crash quarantine classification, `quarantine.jsonl` and `preflight_report.json` writers, and injectable runner seam for offline testing) and register `src.runtime.sandbox_preflight` in `tests/test_import_guard.py::PORTABLE_MODULES`; verify with `.venv/bin/python -m pytest tests/test_import_guard.py -q`.
- [x] 1.2 Add hermetic unit and integration tests in `tests/test_sandbox_preflight.py` covering deterministic stratification across TypeScript, Rust, Python, and Bash/CLI, missing image quarantine, `:ro` `/tests` tamper-resistance pass/violation, timeout/crash/flaky-nondeterministic quarantine (including `SWE-Gym` and `UltraTerminal` cases), and healthy deterministic verification across all 6 RLVR sources; verify with `.venv/bin/python -m pytest tests/test_sandbox_preflight.py -q`.
- [x] 1.3 Update `AGENT-5` in `docs/test-plan.md` with `test_sandbox_preflight.py` coverage and verify row alignment with `docs/feature-matrix.md`.

## 2. RLVR 0.1.0-569 Prompt-Set Materializer, Decontamination & Atomic R2 Publisher

- [x] 2.1 Implement `src/data/rlvr_569.py` (`STAGE6_EVAL_BENCHMARKS`, `EvalDecontaminationIndex` enforcing instance-ID, `owner/repo` blocklist, and `#498` canary/n-gram decontamination against `ByteDance-Seed/Multi-SWE-bench`, `SWE-bench Verified/Lite`, `SkillsBench`, `MCP-Atlas`, and `MCP-Universe`; `materialize_rlvr_569` ingesting `swe_rebench_v2`, `multi_swe_rl`, `swe_gym_env`, multilingual procedural `swe_smith_env`, `commit0`, and `ultraterminal` with `assert_dataset_allowed()`, `is_permissive_spdx()`, `strict_reject_trajectories=True`, and `procedural_only=True`; pre-flight quarantine exclusion; and atomic payload-before-manifest publication to local/`memory://`/`s3://` URIs) and register `src.data.rlvr_569` in `tests/test_import_guard.py::PORTABLE_MODULES`; verify with `.venv/bin/python -m pytest tests/test_import_guard.py -q`.
- [x] 2.2 Implement `verify_rlvr_569_uri()` and `python -m src.data.rlvr_569` CLI (`--sources`, `--swe-smith-langs`, `--out`, `--max-per-source`, `--eval-blocklist`, `--preflight-engine`, `--preflight-sample-per-stratum`, `--preflight-repeats`, `--preflight-timeout-s`, `--pull-missing-images`, `--skip-preflight`, `--verify`, `--verify-only`) in `src/data/rlvr_569.py`; verify with `.venv/bin/python -m pytest tests/test_rlvr_569.py -k cli -q`.
- [x] 2.3 Add hermetic unit and integration tests in `tests/test_rlvr_569.py` covering multi-source materialization, permissive SPDX / `strict_reject_trajectories=True` / `procedural_only=True` enforcement, `HARD_EXCLUDED_DATASETS` rejection, 5-benchmark decontamination and `zero_overlap_verified: true`, quarantine filtering from active JSONLs, atomic payload-before-manifest `memory://` R2 publication, and `verify_rlvr_569_uri()` negative cases (corrupted SHA-256, leaked canary/eval ID, forbidden trajectory key, quarantined ID in active file, empty corpus); verify with `.venv/bin/python -m pytest tests/test_rlvr_569.py -q`.

## 3. RunPod Self-Terminating Offload Command

- [x] 3.1 Add `build_rlvr_569_offload_command()` to `scripts/cloud_pod.py` composing `python3 -m src.data.rlvr_569 ... --verify` inside `build_self_terminating_command(..., heartbeat_mode="process", verify_terminated=True)` with input validation, and add unit tests in `tests/test_cloud_pod.py` asserting flags, `heartbeat_mode="process"`, `verify_terminated=True`, invalid-input rejection, and `bash -n` syntax validity; verify with `.venv/bin/python -m pytest tests/test_cloud_pod.py -k rlvr_569 -q`.

## 4. Living Documentation & End-to-End Integration Verification

- [x] 4.1 Update `docs/feature-matrix.md` (`DATA-14`) and `docs/test-plan.md` (`DATA-14`) to record the `#572` RLVR `0.1.0-569` prompt-set builder, Stage 6 5-benchmark decontamination verifier, stratified Docker/Podman pre-flight and quarantine log, atomic R2 manifest publisher/verifier, and RunPod offload command; verify 1:1 ID alignment across both files.
- [x] 4.2 Run integrated verification across seam guards, pre-flight, RLVR materializer, cloud pod, and existing sandbox/pipeline suites: `.venv/bin/python -m pytest tests/test_import_guard.py tests/test_sandbox_preflight.py tests/test_rlvr_569.py tests/test_cloud_pod.py tests/test_sandbox.py tests/test_data_pipeline.py -q -rs`.

## Workflow follow-up

- Execute live RunPod offload (`build_rlvr_569_offload_command`) with active `RUNPOD_API_KEY`, `R2_*`, and `HF_TOKEN` credentials to materialize and pre-flight verify `s3://gorgon-training/data/rlvr/0.1.0-569/manifest.json` on production R2 and record live task counts in `docs/feature-matrix.md` (`DATA-14`).
- Archive the OpenSpec change after PR review and merge requirements are satisfied.

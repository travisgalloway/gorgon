# Proposal

## Why

PR #569 added clean-license multilingual and CLI RLVR dataset loaders (`SWE-rebench-V2`, `Multi-SWE-RL`, `SWE-Gym`, multilingual procedural `SWE-smith`, `commit0`, and `UltraTerminal`) in `src/data/rlvr_sources.py`, but Stage 4 GSPO RLVR rollouts still lack a materializer that normalizes, decontaminates against all held-out Stage 6 eval benchmarks, pre-flight verifies container images and `:ro` `/tests` mounts (`#488`), quarantines flaky or brittle test harnesses, and atomically publishes `s3://gorgon-training/data/rlvr/0.1.0-569/manifest.json`. Without an automated prompt-set builder and sandbox pre-flight gate, Stage 4 RLVR risks eval leakage, wasted GPU rollout budget on broken containers or flaky harnesses (notably in `SWE-Gym` and `UltraTerminal`), and untrusted test-mount isolation.

## What Changes

- **Portable RLVR 0.1.0-569 prompt-set materializer & verifier (`src/data/rlvr_569.py`)**:
  - Materializes normalized per-source JSONL prompt sets (`sources/<source>.jsonl`) and a combined verified prompt set from `swe_rebench_v2`, `multi_swe_rl`, `swe_gym_env`, multilingual procedural `swe_smith_env` (`SWE-smith-[lang]`), `commit0`, and `ultraterminal` while enforcing `assert_dataset_allowed()`, `is_permissive_spdx()`, `strict_reject_trajectories=True`, and `procedural_only=True`.
  - Runs multi-layer decontamination (exact/normalized instance ID, repo `owner/repo` blocklist, and `#498` canary + n-gram text matching) against held-out Stage 6 eval benchmarks (`ByteDance-Seed/Multi-SWE-bench`, `SWE-bench Verified/Lite`, `SkillsBench`, `MCP-Atlas`, `MCP-Universe`) with per-benchmark drop accounting and `zero_overlap_verified: true`.
  - Atomically publishes payload JSONLs, `quarantine.jsonl`, and `preflight_report.json` before `manifest.json` strictly last to `s3://gorgon-training/data/rlvr/0.1.0-569/` (or local/`memory://` URIs) via `r2_sync.upload_dir`, recording task counts by source, language, and SPDX license, SHA-256 digests, decontamination verification, and quarantine counts.
  - Adds `verify_rlvr_569_uri()` and a `python -m src.data.rlvr_569` CLI (`--verify`, `--verify-only`, `--skip-preflight`, `--preflight-engine`).
- **Stratified sandbox verifier pre-flight & quarantine engine (`src/runtime/sandbox_preflight.py`)**:
  - Deterministically draws a stratified sample across `(source, language)` strata covering TypeScript, Rust, Python, and Bash/CLI.
  - Checks Docker/Podman container image availability (`image inspect`, optional `--pull-missing`) for `swe_rebench_v2`, `multi_swe_rl`, `swe_gym_env`, `commit0`, `ultraterminal` (and `swe_smith_env`).
  - Probes `#488` read-only `/tests:ro` mount enforcement (`ContainerSandbox` disjoint bind mounts plus write-rejection check inside `/tests` while `/workspace` remains writable).
  - Executes repeated baseline verifier health checks (`repeat_runs >= 2` default) inside isolated containers (`--network none`, `--cap-drop ALL`, CPU/memory/PIDs/timeout limits) to detect and quarantine missing images, `:ro` mount violations, timeouts, harness crashes, and non-deterministic flaky tests (`quarantine.jsonl`), removing quarantined IDs from the active verified prompt set.
- **RunPod offload command (`scripts/cloud_pod.py`)**:
  - Adds `build_rlvr_569_offload_command()` wrapping `python3 -m src.data.rlvr_569 ... --verify` in `build_self_terminating_command(..., heartbeat_mode="process", verify_terminated=True)`.
- **Seam registration, tests, and living docs**:
  - Registers `src.data.rlvr_569` and `src.runtime.sandbox_preflight` in `tests/test_import_guard.py::PORTABLE_MODULES` (also enforcing `src.lsp` isolation on `src.runtime.sandbox_preflight`).
  - Adds hermetic offline unit/integration tests (`tests/test_rlvr_569.py`, `tests/test_sandbox_preflight.py`, `tests/test_cloud_pod.py`) using fake/mocked Docker/Podman runners and `memory://` R2 storage.
  - Updates `docs/feature-matrix.md` (`DATA-14`) and `docs/test-plan.md` (`DATA-14`, `AGENT-5`).

## Scope & Non-Goals

- **Affected GitHub Issues**: `#572` (parent data expansion `#569`, read-only test mount `#488`, canary decontamination `#498`).
- **In Scope**:
  - Portable Python prompt-set materializer, cross-benchmark decontamination verifier, stratified Docker/Podman pre-flight + quarantine engine, atomic R2 manifest publisher/verifier, RunPod self-terminating offload command builder, seam-guard registration, hermetic tests, and `docs/feature-matrix.md` / `docs/test-plan.md` updates.
- **Non-Goals**:
  - Running live Stage 4 GSPO RLVR training (`scripts/rlvr.py`) or live cloud GPU rollouts.
  - Executing live Docker pulls or production Cloudflare R2 writes inside CI/unit tests (credentials- and Docker-daemon-gated; verified offline via hermetic mocks and `memory://` fsspec).
  - Modifying hardware backends (`cuda_*`, `mlx_*`), `src/lsp/`, or the Rust `harness/` workspace.

## Capabilities

### New Capabilities

_(None — extends existing data and runtime capabilities.)_

### Modified Capabilities

- `data/posttrain-corpus`: Adds normalized RLVR `0.1.0-569` prompt-set materialization with permissive SPDX/procedural/zero-trajectory enforcement, cross-benchmark Stage 6 eval decontamination (`Multi-SWE-bench`, `SWE-bench Verified/Lite`, `SkillsBench`, `MCP-Atlas`, `MCP-Universe`), atomic manifest-last R2 publication and verification, and a self-terminating RunPod offload command builder.
- `runtime/sandbox-test-isolation`: Adds stratified `(source, language)` sandbox verifier pre-flight checking Docker/Podman container image availability, probing `#488` read-only `/tests:ro` mount enforcement, detecting brittle/flaky test harnesses across repeated runs, and emitting a structured quarantine log.

## Impact

- **New Modules**: `src/data/rlvr_569.py`, `src/runtime/sandbox_preflight.py` (both strictly above the `src/model/interface.py` hardware seam; `src/runtime/sandbox_preflight.py` also isolated from `src/lsp/`).
- **Modified Code**: `src/data/rlvr_sources.py` (optional minor helper exposure if needed without breaking existing loader contracts), `scripts/cloud_pod.py` (`build_rlvr_569_offload_command`).
- **Tests**: `tests/test_rlvr_569.py`, `tests/test_sandbox_preflight.py`, `tests/test_cloud_pod.py`, `tests/test_import_guard.py`.
- **Docs**: `docs/feature-matrix.md` (`DATA-14`), `docs/test-plan.md` (`DATA-14`, `AGENT-5`).
- **Dependencies**: Zero new Python or system dependencies; uses stdlib, `src.data.r2_sync`, `src.data.dedup`, `src.data.corpus_registry`, `src.data.rlvr_sources`, and `src.runtime.sandbox`.

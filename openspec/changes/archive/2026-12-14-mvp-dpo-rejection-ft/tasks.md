# Tasks: MVP Post-Train Direct Preference Optimization (DPO) and Rejection Fine-Tuning (#435)

## 1. Circular Reasoning Loop Detector, Trajectory Quality Scorer, and DPO/RFT Dataset Builder
- [x] 1.1 Create `src/data/dpo_trajectories.py` implementing `LoopDetectionResult`, `detect_circular_reasoning_loop()` (repeated sentences, n-gram cycles, oscillating reconsideration markers, duplicate `<tool_call>` invocations), `TrajectoryQualityScore`, and `score_code_trajectory()` (functional pass, syntax cleanliness via Python `ast.parse` / TS structural check, typing quality, conciseness, loop penalty).
- [x] 1.2 Add `filter_rejection_sampling_trajectories()`, `build_dpo_preference_pairs()` (with `assert_dataset_allowed()` clean-license provenance), and `write_mvp_dpo_and_rft_datasets()` (ChatML `chat_template.response_spans` with `CHAT_EOS = "<|im_end|>"`, drop-not-truncate over-length guard, deterministic `train.jsonl`/`val.jsonl` splits + manifests compatible with `DPOLoader` and `SFTLoader`).
- [x] 1.3 Register `"src.data.dpo_trajectories"` in `tests/test_import_guard.py::PORTABLE_MODULES` and verify `.venv/bin/python -m pytest tests/test_import_guard.py`.

## 2. Single-Driver `scripts/dpo.py` Config Overrides & Portable Orchestrator (`src/train/mvp_dpo.py`)
- [x] 2.1 Create `src/train/mvp_dpo.py` implementing `apply_dpo_config_overrides()`, `MVPDPOPlan` (targeting `config/code-large-v2.yaml` with `validate()`, `build_rft_command()`, `build_dpo_command()`, `to_dict()`), `MvpDpoBenchmarkTask`, `DEFAULT_MVP_DPO_BENCHMARK` (10 Python/TS coding tasks with `>= 5` assertions each + 4 multi-turn agent dialogues), and `build_default_mvp_trajectories()`.
- [x] 2.2 Implement `evaluate_mvp_dpo_gate()` in `src/train/mvp_dpo.py` enforcing statistically significant preference win-rate (`preference_win_rate > 0.5`, paired permutation `p_value < alpha`, 95% bootstrap CI), reduced generation verbosity (tokens & chars), 100% test pass rate preserved, zero circular reasoning loops, and zero syntax errors, plus `MvpDpoStubModel` with fault-injection modes (`unaligned_baseline`, `dpo_aligned`, `dpo_unimproved`, `dpo_verbose`, `dpo_broken_tests`, `dpo_circular_loop`).
- [x] 2.3 Wire optional `--seq-len` and `--rope-base` overrides into `scripts/dpo.py` validated fail-fast via `apply_dpo_config_overrides()` before backend or weight initialization, without duplicating DPO/SFT trainers.
- [x] 2.4 Register `"src.train.mvp_dpo"` in `tests/test_import_guard.py::PORTABLE_MODULES` and verify `.venv/bin/python -m pytest tests/test_import_guard.py`.

## 3. CLI Orchestrator (`scripts/mvp_dpo.py`)
- [x] 3.1 Create `scripts/mvp_dpo.py` (zero `from scripts.*` imports) with `plan`, `build-data`, and `verify` (`--stub-model`, `--stub-aligned-mode`, `--real-python-exec`, `--baseline-weights`, `--aligned-weights`, `--strict`, `--json-out`) subcommands.
- [x] 3.2 Verify CLI smoke execution: `.venv/bin/python scripts/mvp_dpo.py plan --config config/code-large-v2.yaml` and `.venv/bin/python scripts/mvp_dpo.py verify --stub-model --byte-fallback --strict`.

## 4. Comprehensive Tests & Real-Backend E2E Verification
- [x] 4.1 Create `tests/test_mvp_dpo.py` covering: circular reasoning loop detection edge cases, trajectory quality scoring hierarchy, rejection sampling filtering & telemetry, DPO preference pair construction & `DPOLoader`/`SFTLoader` ChatML round-trip, `apply_dpo_config_overrides()` and `MVPDPOPlan` validation/command emission, `evaluate_mvp_dpo_gate()` passing case + all 4 fault-injection failure modes (`dpo_unimproved`, `dpo_verbose`, `dpo_broken_tests`, `dpo_circular_loop`) + real Python `pytest` execution, and `scripts/mvp_dpo.py` CLI subcommands (`plan`, `build-data`, `verify --strict`).
- [x] 4.2 Add a real-backend `scripts/dpo.py` E2E test in `tests/test_mvp_dpo.py` guarded with `importlib.util.find_spec("torch") is None and importlib.util.find_spec("mlx") is None` skip check (so `portable (pytest, no backend)` CI passes cleanly) verifying `--seq-len`/`--rope-base` overrides, DPO step convergence, and `weights.safetensors` export on toy MoE.
- [x] 4.3 Run targeted tests: `.venv/bin/python -m pytest tests/test_mvp_dpo.py tests/test_import_guard.py tests/test_dpo_data.py tests/test_dpo_loader.py tests/test_dpo_math.py -q`.

## 5. Living Documentation & Feature Matrix Updates
- [x] 5.1 Document MVP DPO & Rejection Sampling Fine-Tuning (`#435`) in `docs/design/11-post-training.md` with architecture summary and CLI recipes.
- [x] 5.2 Add capability row `POST-10` to `docs/feature-matrix.md` and matching test coverage row `POST-10` to `docs/test-plan.md` in the same commit.

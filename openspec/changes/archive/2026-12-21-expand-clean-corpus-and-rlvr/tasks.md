# Tasks

## 1. Corpus Registry, Hard-Exclusion Guardrails, and Blend Expansion

- [x] 1.1 Update `src/data/corpus_registry.py` with `PERMISSIVE_SPDX_LICENSES`, `is_permissive_spdx()`, expanded `HARD_EXCLUDED_DATASETS`/`_FORBIDDEN_SUBSTRINGS` (`Anthropic/hh-rlhf`, `nuprl/AgentPack`, `SALT-NLP/SWE-chat`, `ByteDance-Seed/Multi-SWE-bench`), narrowed `swe-gym-trajectories` exclusion (permitting `SWE-Gym/SWE-Gym` Docker-only envs while keeping `R2E-Gym` blocked), rebalanced `BASE_PRETRAIN_BLEND` (`stack-github-issues`, `finepdfs-edu`), rebalanced `WSD_ANNEAL_BLEND` (`commitpackft`), and expanded `UPSTREAM_OFFICIAL_DOCS` (`nodejs-docs`, `nextjs-docs`, `docker-docs`, `llvm-docs`); update and run `.venv/bin/python -m pytest tests/test_filters.py tests/test_agentic_eval_suite.py -q`.
- [x] 1.2 Add row-level permissive SPDX filtering for `bigcode/commitpackft` and `bigcode/the-stack-github-issues` plus `_format_commitpack_row()` diff formatting in `src/data/datatrove_pipeline.py`; add unit tests in `tests/test_datatrove_pipeline.py` and verify with `.venv/bin/python -m pytest tests/test_datatrove_pipeline.py -k "commitpack or github_issues or official_docs" -q`.

## 2. Clean-License Human-Authored SFT and DPO Loaders

- [x] 2.1 Add `load_oasst2`, `load_aya_dataset`, and `load_taco_sft` to `src/data/sft_sources.py` (with `SOURCE_LICENSES`, `_LOADERS`, and `assert_dataset_allowed()`); extend `tests/test_sft_sources.py` and `tests/test_dual_mode_sft.py` and verify with `.venv/bin/python -m pytest tests/test_sft_sources.py tests/test_dual_mode_sft.py -q`.
- [x] 2.2 Add `load_oasst2_prefs` and `build_helpsteer2_prefs`/`load_helpsteer2_prefs` to `src/data/dpo_sources.py` (with `SOURCE_LICENSES`, `_LOADERS`, and `assert_dataset_allowed()`); extend `tests/test_dpo_sources.py` and verify with `.venv/bin/python -m pytest tests/test_dpo_sources.py -q`.

## 3. Multilingual SWE, Greenfield, and CLI RLVR Loaders

- [x] 3.1 Add `load_swe_rebench_v2_tasks`, `load_multi_swe_rl_tasks`, `load_swe_gym_tasks` (`strict_reject_trajectories=True`), `load_commit0_tasks`, `load_ultraterminal_tasks`, and multilingual/procedural filtering on `load_swe_smith_tasks` in `src/data/rlvr_sources.py` (wired into `SOURCE_LICENSES` and `_LOADERS`); extend `tests/test_data_pipeline.py` and verify with `.venv/bin/python -m pytest tests/test_data_pipeline.py -q`.

## 4. Portable Seam & Full Integration Verification

- [x] 4.1 Verify portable seam integrity and run the full affected data test suite via `.venv/bin/python -m pytest tests/test_import_guard.py tests/test_filters.py tests/test_data_pipeline.py tests/test_datatrove_pipeline.py tests/test_sft_sources.py tests/test_dpo_sources.py tests/test_dual_mode_sft.py tests/test_agentic_eval_suite.py -q`.

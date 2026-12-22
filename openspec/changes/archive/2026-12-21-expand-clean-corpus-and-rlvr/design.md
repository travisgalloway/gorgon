# Design

## Context

See `proposal.md` for motivation and scope. Gorgon's portable data layer sits strictly above the `src/model/interface.py` hardware seam (zero `mlx`/`torch` imports, enforced by `tests/test_import_guard.py`). All five target modules (`src/data/corpus_registry.py`, `src/data/datatrove_pipeline.py`, `src/data/sft_sources.py`, `src/data/dpo_sources.py`, `src/data/rlvr_sources.py`) already follow a consistent pattern: central `assert_dataset_allowed()` gate, offline `rows=` fixture injection for deterministic testing, and lazy `from datasets import load_dataset` inside HF loaders.

```mermaid
flowchart TD
    Reg["src/data/corpus_registry.py<br/>HARD_EXCLUDED_DATASETS<br/>is_permissive_spdx()<br/>BASE_PRETRAIN_BLEND / WSD_ANNEAL_BLEND<br/>UPSTREAM_OFFICIAL_DOCS"]
    Pipe["src/data/datatrove_pipeline.py<br/>iter_source_records()<br/>SPDX filter + CommitPackFT diff format"]
    SFT["src/data/sft_sources.py<br/>oasst2, aya_dataset, taco_sft"]
    DPO["src/data/dpo_sources.py<br/>oasst2, helpsteer2"]
    RLVR["src/data/rlvr_sources.py<br/>swe_rebench_v2, multi_swe_rl,<br/>swe_gym_env, commit0, ultraterminal,<br/>multilingual/procedural swe_smith_env"]

    Reg --> Pipe
    Reg --> SFT
    Reg --> DPO
    Reg --> RLVR
```

## Goals / Non-Goals

**Goals:**
- Expand Stage A/B pretraining blends without breaking the invariant that slice weights and per-slice source weights each sum to `1.0` (`validate_blend_specs`).
- Provide a single canonical `is_permissive_spdx()` predicate in `src/data/corpus_registry.py` reused across `datatrove_pipeline.py` and `rlvr_sources.py`.
- Keep all new loaders 100% testable offline via `rows=` fixture arguments with zero network calls.
- Preserve Option A (additive clean-license policy) while adding newly identified contaminated/eval-only datasets to `HARD_EXCLUDED_DATASETS`.

**Non-Goals:**
- Removing existing permissive open-weight sources (`Cosmopedia-v2`, `SmolTalk2`, `OpenThoughts3`, `Toucan-1.5M`, etc.).
- Modifying Rust `harness/`, training loops, or model backends.

## Decisions

1. **Reusable Permissive SPDX Filter in `src/data/corpus_registry.py`:**
   - Define `PERMISSIVE_SPDX_LICENSES: FrozenSet[str]` and `is_permissive_spdx(license_value: str | Sequence[str] | None) -> bool` directly in `corpus_registry.py` (stdlib-only, above the seam).
   - Accepts standard permissive SPDX strings (`mit`, `apache-2.0`, `bsd-2-clause`, `bsd-3-clause`, `bsd`, `isc`, `unlicense`, `0bsd`, `cc0-1.0`, `cc0`, `cc-by-4.0`, `odc-by`, `zlib`, `mpl-2.0`, `wtfpl`, `psfl`, `artistic-2.0`, `bsl-1.0`, `apache-2.0-with-llvm-exception`). Rejects `gpl*`, `agpl*`, `lgpl*`, `cc-by-nc*`, `noassertion`, `unknown`, `other`, empty, or `None`.
   - *Alternative considered:* Importing `src/data/filters.py::PERMISSIVE_LICENSES` into `corpus_registry.py`. Rejected because `filters.py` imports `corpus.py`, which would risk circular dependencies when `corpus_registry.py` is the leaf single source of truth.

2. **Narrowing `SWE-Gym` Exclusion while Keeping `R2E-Gym` Blocked (`src/data/corpus_registry.py`):**
   - Remove bare `"swe-gym"` from `HARD_EXCLUDED_DATASETS` and `_FORBIDDEN_SUBSTRINGS`, keeping `"swe-gym/swe-gym-trajectories"` and `"swe-gym-trajectories"` hard-excluded.
   - Keep `"r2e-gym"`, `"r2e-gym/r2e-gym-trajectories"`, and `"r2e-gym-trajectories"` hard-excluded because `R2E-Gym`'s `SWE-GEN` pipeline synthesizes problem statements via Claude/GPT back-translation.
   - Add `"anthropic/hh-rlhf"` / `"hh-rlhf"` (`commercial_distilled`), `"nuprl/agentpack"` / `"agentpack"` (`claude_contaminated`), `"salt-nlp/swe-chat"` / `"swe-chat"` (`claude_contaminated`), and `"bytedance-seed/multi-swe-bench"` / `"multi-swe-bench"` (`eval_only`, also added to `AGENTIC_EVAL_ONLY_DATASETS` or `HARD_EXCLUDED_DATASETS`).
   - Enforce `strict_reject_trajectories=True` by default in `load_swe_gym_tasks` (`src/data/rlvr_sources.py`).

3. **Exact Blend Rebalancing (`src/data/corpus_registry.py`):**
   - **Stage A `BASE_PRETRAIN_BLEND` (slice weights unchanged: `0.45 / 0.10 / 0.28 / 0.17`):**
     - `code_web_docs` (`0.10`): add `stack-github-issues` (`bigcode/the-stack-github-issues`, `0.02`, `domain="code_docs"`); adjust `opc-fineweb-code` `0.04 -> 0.03` and `common-pile-stackexchange` `0.02 -> 0.01` (`0.03 + 0.01 + 0.01 + 0.01 + 0.02 + 0.02 = 0.10`).
     - `recent_web_prose` (`0.28`): add `finepdfs-edu` (`HuggingFaceFW/finepdfs-edu`, subset `"finepdfs_edu_100BT"`, `0.04`, `domain="web_prose"`); adjust `fineweb-v1.4` `0.08 -> 0.06` and `fineweb-edu` `0.07 -> 0.05` (`0.06 + 0.05 + 0.04 + 0.05 + 0.02 + 0.04 + 0.02 = 0.28`).
   - **Stage B `WSD_ANNEAL_BLEND` (slice weights unchanged: `0.45 / 0.20 / 0.20 / 0.15`):**
     - `anneal_code` (`0.45`): add `commitpackft` (`bigcode/commitpackft`, `0.04`, `domain="code"`, `is_code=True`); adjust `stack-edu-anneal` `0.22 -> 0.20` and `official-docs-anneal` `0.10 -> 0.08` (`0.20 + 0.08 + 0.10 + 0.03 + 0.04 = 0.45`).
   - **`UPSTREAM_OFFICIAL_DOCS`:** Append `nodejs-docs` (`mit`), `nextjs-docs` (`mit`), `docker-docs` (`apache-2.0`), and `llvm-docs` (`apache-2.0-with-llvm-exception`).

4. **CommitPackFT Diff Formatting & SPDX Row Filtering (`src/data/datatrove_pipeline.py`):**
   - Add `bigcode/commitpackft` and `bigcode/the-stack-github-issues` to the per-row permissive license gate in `iter_source_records()` using `is_permissive_spdx()`.
   - Format `commitpackft` rows with a helper `_format_commitpack_row(row)` that emits a deterministic edit header (`# Commit: <subject>\n# File: <old_file> -> <new_file>\n<old_contents>\n---\n<new_contents>`) when `old_contents` and `new_contents` are present.

5. **SFT, DPO, and RLVR Loader Contracts:**
   - `src/data/sft_sources.py`:
     - `load_oasst2`: reuses `build_oasst1_threads` with source tag `"oasst2"` (`apache-2.0`).
     - `load_aya_dataset`: maps `{inputs, targets, language}` -> `{messages, source="aya_dataset", license="apache-2.0"}` with optional `lang` filter (default `"English"` / `None` for all).
     - `load_taco_sft`: parses `question` + `solutions` (JSON list or list of strings) -> `{messages, source="taco_sft", license="apache-2.0"}`, picking the first non-empty human Python solution.
   - `src/data/dpo_sources.py`:
     - `load_oasst2_prefs`: reuses `build_oasst1_prefs` with source tag `"oasst2"` (`apache-2.0`).
     - `build_helpsteer2_prefs` / `load_helpsteer2_prefs`: groups rows by `prompt`, scores each response by `helpfulness + correctness` (falling back to `helpfulness`), and pairs max-scored vs. min-scored responses (skipping ties/degenerate pairs) with `source="helpsteer2"`, `license="cc-by-4.0"`.
   - `src/data/rlvr_sources.py`:
     - `load_swe_rebench_v2_tasks`: streams `nebius/SWE-rebench-V2`, enforces `assert_dataset_allowed()`, filters per-row `license` / `repo_license` / `spdx_license` via `is_permissive_spdx()`, strips/rejects trajectories, preserves `language` tag (`typescript`, `rust`, etc.).
     - `load_multi_swe_rl_tasks`: streams `ByteDance-Seed/Multi-SWE-RL`, enforces `assert_dataset_allowed()`, filters per-row repo license via `is_permissive_spdx()`, drops any row whose `split`/`source`/`benchmark` marks `multi-swe-bench` eval overlap, preserves `language` tag.
     - `load_swe_gym_tasks`: streams `SWE-Gym/SWE-Gym` with `strict_reject_trajectories=True` default.
     - `load_swe_smith_tasks`: adds optional `lang: Optional[str] = None` (resolves `SWE-bench/SWE-smith-{lang}` when set) and `procedural_only: bool = True` (drops rows whose `bug_type`/`generation_method`/`source` indicates LLM-synthesized bugs).
     - `load_commit0_tasks`: streams `commit0/commit0` (`mit`), extracting `repo`, `spec`/`prompt`, `test_cmd`, `base_commit`, `docker_image`.
     - `load_ultraterminal_tasks`: streams `harness-hub/UltraTerminal`, requiring `is_permissive_spdx(row_license)` AND `not is_synthetic`, emitting `domain="terminal"` / `docker_image` / `test_cmd`.

## Risks / Trade-offs

- **[Risk] Existing unit tests assert exact `UPSTREAM_OFFICIAL_DOCS_LICENSES` dict equality and block bare `"SWE-Gym"`.** → **Mitigation:** Update `tests/test_filters.py`, `tests/test_data_pipeline.py`, and `tests/test_dual_mode_sft.py` in lockstep with the registry changes so bare `SWE-Gym` tests verify `SWE-Gym/SWE-Gym-trajectories` remains blocked while `SWE-Gym/SWE-Gym` Docker-only envs pass and reject embedded trajectories.
- **[Risk] Multi-repo datasets (`SWE-rebench-V2`, `Multi-SWE-RL`, `UltraTerminal`, `commitpackft`, `the-stack-github-issues`) may omit or use non-standard license field names on live HF rows.** → **Mitigation:** Fail closed (`is_permissive_spdx()` returns `False` on missing/unknown licenses) and check multiple standard column aliases (`license`, `repo_license`, `spdx_license`, `license_spdx`, `detected_licenses`).
- **[Risk] `Multi-SWE-RL` / `SWE-bench` contamination against held-out Stage 6 evals.** → **Mitigation:** Hard-exclude `ByteDance-Seed/Multi-SWE-bench` in `corpus_registry.py` and reject eval-tagged rows in `load_multi_swe_rl_tasks`.

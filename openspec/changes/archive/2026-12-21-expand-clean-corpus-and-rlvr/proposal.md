# Proposal

## Why

Gorgon's clean-license training and RLVR corpus (`corpus_registry.py`, `sft_sources.py`, `dpo_sources.py`, `rlvr_sources.py`) currently lacks natural-language-to-diff pretraining priors (`old_contents -> new_contents`), GitHub issue/PR threads, technical web PDFs, multilingual (TypeScript and Rust) Dockerized SWE RLVR environments, greenfield/CLI RLVR sandboxes, and non-distilled multi-turn human preference datasets beyond `oasst1`. Closing these gaps under Option A (additive clean-license expansion: zero Claude, zero commercial-API distillation, permissive open-weight sources retained) alongside tightened hard-exclusion guardrails prepares the corpus for Stage 3/4 pretraining, SFT, DPO, and GSPO RLVR.

## What Changes

- **Hard-exclusion & permissive SPDX hygiene (`src/data/corpus_registry.py`):**
  - Add `Anthropic/hh-rlhf` (`commercial_distilled`), `nuprl/AgentPack` (`claude_contaminated`), `SALT-NLP/SWE-chat` (`claude_contaminated`), and `ByteDance-Seed/Multi-SWE-bench` (`eval_only`) to `HARD_EXCLUDED_DATASETS` and `_FORBIDDEN_SUBSTRINGS`.
  - Narrow the `"swe-gym"` exclusion to `"swe-gym-trajectories"` (`swe-gym/swe-gym-trajectories`, `swe-gym-trajectories`) so Docker-only `SWE-Gym/SWE-Gym` task environments can be ingested with `strict_reject_trajectories=True` while `R2E-Gym` remains fully hard-excluded (`SWE-GEN` uses LLM-back-translated problem statements).
  - Add a portable `is_permissive_spdx()` helper and canonical permissive SPDX allowlist (`PERMISSIVE_SPDX_LICENSES`) in `corpus_registry.py` for row-level filtering of multi-repo datasets.
- **Pretraining & WSD Annealing blends (`src/data/corpus_registry.py`, `src/data/datatrove_pipeline.py`):**
  - Add `bigcode/commitpackft` (SPDX-filtered diff editing priors) to `WSD_ANNEAL_BLEND` (`anneal_code`).
  - Add `HuggingFaceFW/finepdfs-edu` (`finepdfs_edu_100BT`) to `BASE_PRETRAIN_BLEND` (`recent_web_prose`) and `bigcode/the-stack-github-issues` (SPDX-filtered) to `BASE_PRETRAIN_BLEND` (`code_web_docs`), keeping all slice weights summing to `1.0`.
  - Expand `UPSTREAM_OFFICIAL_DOCS` with `nodejs-docs` (`nodejs/node`, `mit`), `nextjs-docs` (`vercel/next.js`, `mit`), `docker-docs` (`docker/docs`, `apache-2.0`), and `llvm-docs` (`llvm/llvm-project`, `apache-2.0-with-llvm-exception`).
  - Support row-level SPDX filtering and commit-diff formatting (`old_contents -> new_contents` with `subject`/`message`) in `datatrove_pipeline.py` without breaking existing source extraction.
- **SFT & DPO clean-license loaders (`src/data/sft_sources.py`, `src/data/dpo_sources.py`):**
  - Add `OpenAssistant/oasst2` (`apache-2.0`), `CohereLabs/aya_dataset` (`apache-2.0`), and `BAAI/TACO` human Python solutions (`apache-2.0`) to `src/data/sft_sources.py`.
  - Add `OpenAssistant/oasst2` ranked preference trees (`apache-2.0`) and `nvidia/HelpSteer2` (`cc-by-4.0`, Option A) to `src/data/dpo_sources.py`.
- **Multilingual SWE, Greenfield, and CLI RLVR loaders (`src/data/rlvr_sources.py`):**
  - Add `nebius/SWE-rebench-V2` (SPDX-filtered, Docker-only, 20 languages including TypeScript and Rust, `cc-by-4.0`), `ByteDance-Seed/Multi-SWE-RL` (SPDX-filtered, decontaminated against `Multi-SWE-bench`, `cc0-1.0`), `SWE-Gym/SWE-Gym` (Docker-only with `strict_reject_trajectories=True`, `mit`), `commit0/commit0` (greenfield library specs/tests, `mit`), and `harness-hub/UltraTerminal` (per-task permissive non-synthetic license filter).
  - Extend `load_swe_smith_tasks` with optional `lang` / multilingual dataset routing (`SWE-bench/SWE-smith-*`) and a `procedural_only=True` filter that drops LLM-synthesized bug splits.

### Explicit Scope, Non-Goals, and Issues

- **Scope:** Portable Python data-layer modules (`src/data/corpus_registry.py`, `src/data/datatrove_pipeline.py`, `src/data/sft_sources.py`, `src/data/dpo_sources.py`, `src/data/rlvr_sources.py`), unit/contract tests (`tests/`), and corpus documentation (`docs/design/08-corpus-pipeline.md`, `docs/feature-matrix.md`, `docs/test-plan.md`).
- **Non-Goals:**
  - Not adopting strict zero-distillation (Option B): existing permissive open-weight sources (`Cosmopedia-v2`, `SmolTalk2`, `OpenThoughts3-1.2M`, `OpenR1-Math-220k`, `OpenCodeInstruct`, `Toucan-1.5M`, `Nemotron-Post-Training-v2`, `Nemotron-Agentic-v1`, `Nemotron-SWE-v1`) remain enabled.
  - Not adding `cerebras/SlimPajama-627B` (`books3` risk / superseded), `R2E-Gym` (LLM-back-translated problem statements), `Anthropic/hh-rlhf` (commercial model outputs), raw unverified `BAAI/TACO` to RLVR (already covered by `DeepCoder-Preview-Dataset` TACO-Verified), or unverified-provenance datasets (`open-thoughts/TaskTrove`, `unix-ctf`).
  - No changes to Rust `harness/`, model architecture, or hardware backends (`mlx`/`torch` remain forbidden above the seam).
- **Related Issues:** Builds on `#469` (2026 clean-license corpus refresh), `#494` (agentic/search RLVR loaders & eval-only exclusions), `#544`/`#546` (Stage A/B corpus packing).

## Capabilities

### New Capabilities
<!-- None; all additions extend existing cohesive data specifications. -->

### Modified Capabilities
- `data/corpus-hygiene-and-filtering`: Expand `HARD_EXCLUDED_DATASETS` (`Anthropic/hh-rlhf`, `nuprl/AgentPack`, `SALT-NLP/SWE-chat`, `ByteDance-Seed/Multi-SWE-bench`), narrow `"swe-gym"` block to trajectory datasets so Docker-only `SWE-Gym/SWE-Gym` environments are permitted, and standardize reusable permissive SPDX row-level filtering.
- `data/pretrain-and-anneal-corpus`: Add `bigcode/commitpackft` to Stage B WSD Annealing, add `HuggingFaceFW/finepdfs-edu` and `bigcode/the-stack-github-issues` to Stage A Base Pretraining, expand `UPSTREAM_OFFICIAL_DOCS` (`nodejs-docs`, `nextjs-docs`, `docker-docs`, `llvm-docs`), and add commit-diff extraction + row-level SPDX filtering in the Datatrove pipeline.
- `data/posttrain-corpus`: Add `oasst2`, `aya_dataset`, and `taco_sft` to SFT sources; add `oasst2` and `helpsteer2` to DPO sources; add `swe_rebench_v2`, `multi_swe_rl`, `swe_gym_env`, `commit0`, `ultraterminal`, and procedural/multilingual `swe_smith_env` filtering to RLVR sources.

## Impact

- **Code:** `src/data/corpus_registry.py`, `src/data/datatrove_pipeline.py`, `src/data/sft_sources.py`, `src/data/dpo_sources.py`, `src/data/rlvr_sources.py` (all strictly above the hardware seam; zero `mlx`/`torch` imports).
- **Tests:** `tests/test_filters.py`, `tests/test_data_pipeline.py`, `tests/test_datatrove_pipeline.py`, `tests/test_sft_sources.py`, `tests/test_dpo_sources.py`, `tests/test_dual_mode_sft.py`, `tests/test_import_guard.py`.
- **Docs:** `docs/design/08-corpus-pipeline.md`, `docs/feature-matrix.md`, `docs/test-plan.md`, `docs/usage.md`.

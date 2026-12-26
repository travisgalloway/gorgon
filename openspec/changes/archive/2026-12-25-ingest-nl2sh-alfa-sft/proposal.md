# Proposal: Ingest `westenfelder/NL2SH-ALFA` (MIT) into Stage 4.1 SFT with Held-Out Test Split Guard

**Issue:** `#603`

## Why

Gorgon's Stage 4.1 SFT blend needs clean-license natural-language-to-Bash supervision to strengthen `run_command` and CLI shell synthesis before Stage 4.3 Tier 2 CLI RLVR (`UltraTerminal`). `westenfelder/NL2SH-ALFA` (MIT License) provides ~40,639 deduplicated NL-to-Bash training pairs plus a 600-row manually verified test split that must be strictly held out from all training pipelines to prevent CLI benchmark leakage.

## What Changes

1. **Registry & leakage guard (`src/data/corpus_registry.py`):**
   - Register `westenfelder/NL2SH-ALFA` (`split="train"`, MIT license) as an approved clean-license Stage 4.1 SFT source.
   - Hard-exclude the 600-row `test` split via `HARD_EXCLUDED_DATASETS`, `HELD_OUT_EVAL_SPLITS`, and `assert_dataset_split_allowed()` so test rows can never enter SFT, DPO, or RLVR training shards.
2. **Stage 4.1 SFT loader & shell safety/syntax filter (`src/data/sft_sources.py`):**
   - Add `load_nl2sh_alfa` (`nl2sh_alfa` source) streaming `westenfelder/NL2SH-ALFA` (`train` split only).
   - Filter unverified training rows through `bash -n` syntax validation (with graceful fallback when `bash` is unavailable), drop empty/malformed rows, and reject destructive host commands (`rm -rf /`, fork bombs, raw block-device writes).
   - Format a balanced mix of direct NL-to-Bash responses and `run_command` tool-call trajectories compatible with `src/data/chat_template.py`.
3. **Stage 4.1 SFT integration (`src/data/dual_mode_sft.py`, `scripts/mvp_sft.py`):**
   - Wire `nl2sh_alfa` into `DUAL_MODE_SOURCES`, `compose_dual_mode_sources`, and `scripts/mvp_sft.py build-data` for the `0.1.0` Stage 4.1 SFT blend (`#574`).
4. **Portable seam & unit tests:**
   - Keep all touched modules strictly above `src/model/interface.py` (`tests/test_import_guard.py`) and add unit tests covering split leakage guard, syntax/destructive filtering, ChatML/`run_command` formatting, and Stage 4.1 wiring.

## Non-Goals

- Running GPU SFT training or downloading the full remote Hugging Face dataset to R2 during unit testing (remote HF streaming remains lazy).
- Executing shell commands from training rows (only syntax-checked via `bash -n`, never executed).

## Capabilities

### New Capabilities

_(None)_

### Modified Capabilities

- `data/posttrain-corpus`: Register `westenfelder/NL2SH-ALFA` (`train`, MIT) as an approved clean-license SFT source, hard-exclude its `test` split as eval-only, add the `nl2sh_alfa` syntax/safety-filtered ChatML + `run_command` loader, and wire it into Stage 4.1 SFT.

## Impact

- **Python modules (above hardware seam):** `src/data/corpus_registry.py`, `src/data/sft_sources.py`, `src/data/dual_mode_sft.py`, `scripts/mvp_sft.py`.
- **Tests:** `tests/test_sft_sources.py`, `tests/test_dual_mode_sft.py`, `tests/test_import_guard.py`.
- **Docs:** Update `docs/feature-matrix.md` and `docs/test-plan.md` for `nl2sh_alfa` Stage 4.1 SFT provenance and leakage-guard coverage.

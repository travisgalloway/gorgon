# Proposal

## Why

Several Hugging Face dataset identifiers and config/split names across the pretrain, SFT, and tool-use loaders fail to resolve against current Hugging Face Hub metadata (`when2call/When2Call`, unversioned `nvidia/Nemotron-Post-Training-Dataset`, invalid `HuggingFaceTB/smoltalk2` split `qwen3_32b_sft` without config `"SFT"`, and unversioned `allenai/dolma3_mix-6T`). At the same time, two commercial-model-distilled datasets (`HuggingFaceH4/ultrachat_200k` and `glaiveai/glaive-function-calling-v2`) remain wired into active loaders, `assert_dataset_allowed()` is not enforced uniformly across tool, DPO, and reasoning (`load_topup`) loaders, SFT/DPO CLIs still default to the legacy OLMo tokenizer instead of the M12 49,152-vocab tokenizer, and `docs/design/17-agent-harness.md` still documents a live `TsLspService` hook that contradicts the LSP-strictly-in-RLVR architectural invariant.

Affected GitHub issue: **#493** (`[Data / P1] Fix broken HF dataset IDs, enforce license guards across all loaders, and fix 17-agent-harness.md LSP doc drift`).

## What Changes

- **Fix broken / unversioned Hugging Face dataset IDs & configs**:
  - `src/data/tool_sources.py`: change `when2call/When2Call` → `nvidia/When2Call` (`cc-by-4.0`).
  - `src/data/sft_sources.py`: change `nvidia/Nemotron-Post-Training-Dataset` → `nvidia/Nemotron-Post-Training-Dataset-v2` while retaining per-row `license == "cc-by-4.0"` filtering.
  - `src/data/sft_sources.py` & `src/data/corpus_registry.py`: update `HuggingFaceTB/smoltalk2` loading to pass config `"SFT"` and valid Qwen3-32B split names (e.g. `smoltalk-everyday-convs-reasoning-Qwen3-32B`, `smoltalk-systemchats-Qwen3-32B`, `smoltalk-multilingual8-Qwen3-32B`).
  - `src/data/corpus_registry.py`: pin `allenai/dolma3_mix-6T` → `allenai/dolma3_mix-6T-1025`.
  - `src/data/corpus_registry.py`: replace blanket `"mit"` on `upstream/official-docs` `SourceSpec` entries with `"per-source"` and ensure `UPSTREAM_OFFICIAL_DOCS` carries accurate per-source license tags (`mit-or-apache-2.0`, `cc-by-4.0`, `cc-by-sa-4.0`, `psfl`, `ietf-trust`).
- **BREAKING — Remove commercial-distillation leaks & enforce `assert_dataset_allowed()` across all loaders**:
  - Remove `HuggingFaceH4/ultrachat_200k` (`ultrachat_row_to_messages`, `load_ultrachat`, `"ultrachat"` loader/license entry) from `src/data/sft_sources.py`.
  - Remove `glaiveai/glaive-function-calling-v2` (`glaive_row_to_messages`, `load_glaive`, `"glaive"` loader/license entry) from `src/data/tool_sources.py`.
  - Add both `HuggingFaceH4/ultrachat_200k` (and aliases) and `glaiveai/glaive-function-calling-v2` (and aliases) to `HARD_EXCLUDED_DATASETS` and `_FORBIDDEN_SUBSTRINGS` in `src/data/corpus_registry.py`, and export `FORBIDDEN_DATASETS = HARD_EXCLUDED_DATASETS` as a canonical alias.
  - Enforce `assert_dataset_allowed()` in `src/data/tool_sources.py` (all HF loaders + `iter_tool_sft`), `src/data/dpo_sources.py` (all HF loaders + `iter_clean_dpo`), `src/data/reasoning_traces.py` (`load_topup` + all HF loaders), and the remaining legacy HF loaders in `src/data/sft_sources.py` (`load_oasst1`, `load_flan_slice`, `load_dolly`).
- **Fix stale CLI tokenizer defaults**:
  - Update `src/data/sft_sources.py:main()` and `src/data/dpo_sources.py:main()` from `load_olmo_tokenizer` to `--tokenizer` defaulting to `"m12"` (`load_m12_tokenizer`), matching `src/data/instruct_sft.py`, `src/data/tool_sft.py`, and `src/data/reasoning_sft.py`.
- **Fix LSP doc drift**:
  - Update `docs/design/17-agent-harness.md` to remove the stale live `TsLspService` post-edit hook and align diagnostic documentation with `AGENTS.md` (LSP runs strictly in Python/Linux RLVR verification, never in live user-facing inference or the cross-platform Rust harness).

### Non-Goals

- Changing runtime code inside `src/agent/safety.py` or `src/lsp/` (only `docs/design/17-agent-harness.md` is in scope for the LSP doc drift fix).
- Running live Hugging Face dataset downloads in unit tests (all unit tests remain hermetic and offline using mocks/fixtures).
- Refactoring unrelated tokenizers in `src/data/tokenize.py` or `src/data/shard.py`.

## Capabilities

### New Capabilities

_(None — all behavioral changes refine existing data pipeline capabilities.)_

### Modified Capabilities

- `data/corpus-hygiene-and-filtering`: Expand hard-exclusion enforcement to block commercial-model-distilled datasets (`HuggingFaceH4/ultrachat_200k`, `glaiveai/glaive-function-calling-v2`), expose `FORBIDDEN_DATASETS` alongside `HARD_EXCLUDED_DATASETS`, and mandate `assert_dataset_allowed()` across SFT, tool, reasoning (`load_topup`), DPO, and RLVR loaders.
- `data/posttrain-corpus`: Pin versioned/valid Hugging Face dataset IDs and configs (`nvidia/When2Call`, `nvidia/Nemotron-Post-Training-Dataset-v2`, `HuggingFaceTB/smoltalk2` config `"SFT"` with valid Qwen3 splits), remove `ultrachat` and `glaive` from active loaders, and default `sft_sources.py` / `dpo_sources.py` CLIs to the M12 49,152-vocab tokenizer.
- `data/pretrain-and-anneal-corpus`: Pin `allenai/dolma3_mix-6T-1025`, specify config `"SFT"` and a valid Qwen3 split on the `smoltalk2-qwen` anneal spec, and tag `UPSTREAM_OFFICIAL_DOCS` with accurate per-source licenses instead of blanket `"mit"`.

## Impact

- **Code**: `src/data/corpus_registry.py`, `src/data/sft_sources.py`, `src/data/tool_sources.py`, `src/data/dpo_sources.py`, `src/data/reasoning_traces.py`.
- **Docs**: `docs/design/17-agent-harness.md` (plus living docs `docs/feature-matrix.md` and `docs/test-plan.md` updated during apply).
- **Tests**: `tests/test_filters.py`, `tests/test_sft_sources.py`, `tests/test_tool_sft.py`, `tests/test_dpo_sources.py`, `tests/test_reasoning_traces.py`, `tests/test_import_guard.py`.
- **Compatibility**: Callers passing `"ultrachat"` to `iter_clean_sft` or `"glaive"` to `iter_tool_sft` will now receive a `ValueError` from `assert_dataset_allowed()`. All modified modules remain strictly above the hardware seam (pure Python stdlib, zero `mlx`/`torch`/`bitsandbytes` imports).

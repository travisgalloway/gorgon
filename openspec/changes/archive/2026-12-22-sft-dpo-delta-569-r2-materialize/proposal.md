# Proposal

## Why

PR #569 added clean-license human-authored SFT loaders (`oasst2`, `aya_dataset`, `taco_sft` in `src/data/sft_sources.py`) and DPO preference loaders (`oasst2`, `helpsteer2` in `src/data/dpo_sources.py`) while hard-excluding `Anthropic/hh-rlhf`. However, there is no atomic, CLI-driven pipeline to materialize, canary-decontaminate (`#498`), `uint16`-tokenize with the frozen `49,152`-vocab M12 HuggingFace tokenizer (`s3://gorgon-training/tokenizer/`), publish manifests to R2 (`s3://gorgon-training/data/sft/delta-569/` and `s3://gorgon-training/data/dpo/delta-569/`), and smoke-validate the published artifacts through `SFTLoader` and `DPOLoader`. Issue `#571` closes this gap so Stage 4 post-training can consume verified `#569` SFT and DPO delta corpora on R2.

## Scope, Non-Goals, and Affected Issues

- **Affected GitHub Issues:** `#571` (primary; builds on `#569`, `#498`, and mirrors the `#570` pretrain delta offload pattern).
- **In Scope:**
  - Remote fsspec/R2 URI support (`s3://`, `memory://`, `file://`) in `load_m12_tokenizer` so `s3://gorgon-training/tokenizer/` and `s3://gorgon-training/tokenizer/tokenizer.json` resolve cleanly above the hardware seam.
  - Manifest & `uint16` contract upgrades in `src/data/instruct_sft.py` (`vocab_size`, `token_dtype: "uint16"`, `licenses`, default `"m12"` tokenizer, strict `< vocab_size` and `uint16` bounds checks).
  - ChatML response-masked DPO materialization with default-on `#498` canary decontamination (`enforce_canaries=True`), cleaned JSONL emission, `uint16`-validated tokenized JSONL, and manifest generation (`chat_eos == "<|im_end|>"`, `template == "qwen-chatml"`, `vocab_size == 49152`, `token_dtype == "uint16"`, `n_decontam_dropped`, `sources`, `licenses`, SHA-256 digests).
  - Structural record validation (`load_dpo_records`) in `src/data/dpo_loader.py` matching `SFTLoader`'s `load_sft_records` contract (rejecting malformed lines, missing keys, non-numeric elements, or mismatched `chosen_*`/`rejected_*` lengths).
  - Portable CLI & orchestration module `src/data/posttrain_delta.py` (registered in `tests/test_import_guard.py::PORTABLE_MODULES`) supporting local and fsspec/R2 atomic publication (`r2_sync.upload_dir`, payload-first, `manifest.json` strictly last) for both SFT (`oasst2`, `aya_dataset`, `taco_sft`) and DPO (`oasst2`, `helpsteer2`), plus end-to-end `SFTLoader`/`DPOLoader` smoke verification (`--verify` / `--verify-only`).
  - Self-terminating RunPod offload helper `build_sft_dpo_delta_569_offload_command` in `scripts/cloud_pod.py` (`heartbeat_mode="process"`, `verify_terminated=True`).
  - Hermetic offline unit and E2E tests (`memory://` / `tmp_path`, zero live network/RunPod/production R2 writes) and same-commit updates to `docs/usage.md`, `docs/feature-matrix.md`, and `docs/test-plan.md`.
- **Non-Goals:**
  - Live RunPod pod launches or production R2 writes during automated tests or CI.
  - Modifying pretrain/anneal WSD shard pipelines (`#570`), RLVR reward verifiers, or `scripts/sft.py` / `scripts/dpo.py` training loops.
  - Introducing `torch`, `mlx`, or `bitsandbytes` imports anywhere above `src/model/interface.py`.

## What Changes

- **Remote M12 tokenizer URI loading (`src/data/tokenize.py`):** Extend `load_m12_tokenizer` to resolve fsspec URIs (directory prefix containing `tokenizer.json` or direct `.json` URI) via lazy `r2_sync._fs_for` into a temporary file, enforcing `vocab_size <= 49152`.
- **SFT manifest & `uint16` metadata (`src/data/instruct_sft.py`):** Default `build_instruct_sft` to `tokenizer="m12"`, record `vocab_size`, `token_dtype` (`"uint16"` when `vocab_size <= 65536`), `licenses`, and `zero_canary_overlap`, and enforce strict `uint16` bounds for `<= 65536` vocabularies.
- **DPO structural loader validation (`src/data/dpo_loader.py`):** Add `load_dpo_records(jsonl_path)` with `path:line` error context for malformed JSON, missing `chosen_*`/`rejected_*` keys, non-list/non-numeric elements, and length mismatches across `(input_ids, target_ids, mask)` on either side; support in-memory `records=` parity with `SFTLoader`.
- **Portable SFT+DPO delta-569 materializer & verifier (`src/data/posttrain_delta.py`):**
  - Materialize and tokenize SFT (`oasst2`, `aya_dataset`, `taco_sft`) and DPO (`oasst2`, `helpsteer2`) with `assert_dataset_allowed()` enforcement (blocking `Anthropic/hh-rlhf` and all `HARD_EXCLUDED_DATASETS`), default-on `#498` canary decontamination, Qwen ChatML (`chat_eos == "<|im_end|>"`), `uint16` token-ID validation (`< vocab_size`), per-file SHA-256 digests, and two-phase atomic fsspec/R2 upload (`manifest.json` strictly last).
  - Verify published SFT and DPO URIs (`verify_sft_delta_uri`, `verify_dpo_delta_uri`) by checking manifest invariants, SHA-256 digests, zero canary overlap, and streaming batches through `SFTLoader` and `DPOLoader` with zero token IDs `>= vocab_size` and positive response masks.
- **RunPod offload command builder (`scripts/cloud_pod.py`):** Add `build_sft_dpo_delta_569_offload_command` composing `python3 -m src.data.posttrain_delta` with `--verify` inside `build_self_terminating_command(..., heartbeat_mode="process", verify_terminated=True)`.

## Capabilities

### New Capabilities
<!-- None; this extends the existing post-training corpus capability. -->

### Modified Capabilities
- `data/posttrain-corpus`: Add requirements for atomic SFT/DPO delta-569 materialization (`uint16` tokenization with the frozen `49,152`-vocab M12 tokenizer, `#498` canary decontamination, `chat_eos`/`vocab_size`/`n_decontam_dropped`/SHA-256 manifest publication to fsspec/R2), `SFTLoader`/`DPOLoader` published-URI smoke validation, `DPOLoader` structural record validation, and RunPod offload command composition.

## Impact

- **Code:**
  - `src/data/tokenize.py` (remote fsspec URI resolution in `load_m12_tokenizer`)
  - `src/data/instruct_sft.py` (manifest `vocab_size`, `token_dtype`, `licenses`, default `"m12"`)
  - `src/data/dpo_loader.py` (`load_dpo_records` structural validation + `records=` parameter)
  - `src/data/posttrain_delta.py` (new portable module + CLI)
  - `scripts/cloud_pod.py` (`build_sft_dpo_delta_569_offload_command`)
- **Tests:**
  - `tests/test_import_guard.py` (register `src.data.posttrain_delta` in `PORTABLE_MODULES`)
  - `tests/test_posttrain_delta.py` (new hermetic unit + `memory://` E2E materialization, atomic publication, hard-exclusion, canary-drop, and `SFTLoader`/`DPOLoader` verification tests)
  - `tests/test_dpo_loader.py` (structural validation tests for `load_dpo_records`)
  - `tests/test_instruct_sft.py` (manifest `vocab_size` / `token_dtype` / `m12` default tests)
  - `tests/test_cloud_pod.py` (`build_sft_dpo_delta_569_offload_command` flags & bash syntax test)
- **Docs:**
  - `docs/usage.md`, `docs/feature-matrix.md`, `docs/test-plan.md`

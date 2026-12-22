# Spec Delta

## ADDED Requirements

### Requirement: Remote M12 49,152-Vocab Tokenizer URI Resolution
The M12 tokenizer loader SHALL resolve both local filesystem paths and remote fsspec/R2 URIs (either a directory prefix containing `tokenizer.json` or a direct `.json` URI) and SHALL reject any tokenizer whose vocabulary size exceeds `49152`.

#### Scenario: Remote directory prefix resolves tokenizer.json
- **WHEN** the M12 tokenizer loader is invoked with a remote fsspec directory URI containing `tokenizer.json` (such as `s3://gorgon-training/tokenizer/` or `memory://<ns>/tokenizer/`)
- **THEN** it MUST fetch `tokenizer.json` into a temporary local file, load the M12 tokenizer, and report `vocab_size <= 49152`

#### Scenario: Oversized tokenizer vocabulary is rejected
- **WHEN** the M12 tokenizer loader is given a `tokenizer.json` whose vocabulary size exceeds `49152`
- **THEN** it MUST raise a `ValueError` refusing to load a vocabulary that exceeds the frozen `49,152`-vocab `uint16` ceiling

### Requirement: SFT Delta-569 Materialization and Atomic R2 Publication
The SFT delta materializer SHALL ingest clean-license SFT sources (`oasst2`, `aya_dataset`, `taco_sft`), enforce `assert_dataset_allowed()` and default-on `#498` canary decontamination, render Qwen ChatML response-masked `uint16`-validated records, and publish cleaned JSONL, tokenized JSONL, and `manifest.json` atomically to a local or fsspec/R2 destination.

#### Scenario: SFT delta-569 materializes and publishes atomically with full manifest invariants
- **WHEN** the SFT delta materializer runs over `oasst2`, `aya_dataset`, and `taco_sft` with the `49,152`-vocab M12 tokenizer and `enforce_canaries=True`
- **THEN** it MUST emit `cleaned/records.jsonl`, `tokenized/instruct.jsonl`, and `manifest.json` (uploading payload files before `manifest.json` strictly last)
- **AND** `manifest.json` MUST record `chat_eos == "<|im_end|>"`, `template == "qwen-chatml"`, `vocab_size == 49152`, `token_dtype == "uint16"`, `n_decontam_dropped`, `zero_canary_overlap == True`, per-source counts, license provenance, and SHA-256 digests for all payload files
- **AND** any record containing a `#498` benchmark canary string MUST be dropped and counted in `n_decontam_dropped`

#### Scenario: Hard-excluded datasets are rejected before SFT materialization
- **WHEN** the SFT delta materializer is invoked with `Anthropic/hh-rlhf` or any dataset in `HARD_EXCLUDED_DATASETS`
- **THEN** it MUST raise a `ValueError` before reading rows or writing any output files

### Requirement: DPO Delta-569 Materialization and Atomic R2 Publication
The DPO delta materializer SHALL ingest clean-license preference sources (`oasst2`, `helpsteer2`), enforce `assert_dataset_allowed()` and default-on `#498` canary decontamination across prompt, chosen, and rejected text, render Qwen ChatML response-masked `uint16`-validated preference records, and publish cleaned JSONL, tokenized JSONL, and `manifest.json` atomically to a local or fsspec/R2 destination.

#### Scenario: DPO delta-569 materializes and publishes atomically with full manifest invariants
- **WHEN** the DPO delta materializer runs over `oasst2` and `helpsteer2` with the `49,152`-vocab M12 tokenizer and `enforce_canaries=True`
- **THEN** it MUST emit `cleaned/records.jsonl`, `tokenized/dpo.jsonl`, and `manifest.json` (uploading payload files before `manifest.json` strictly last)
- **AND** `manifest.json` MUST record `chat_eos == "<|im_end|>"`, `template == "qwen-chatml"`, `vocab_size == 49152`, `token_dtype == "uint16"`, `n_decontam_dropped`, `zero_canary_overlap == True`, per-source counts, license provenance (`apache-2.0`, `cc-by-4.0`), and SHA-256 digests for all payload files
- **AND** any preference pair whose prompt, chosen, or rejected text contains a `#498` benchmark canary string MUST be dropped and counted in `n_decontam_dropped`

#### Scenario: Anthropic/hh-rlhf and hard-excluded datasets remain blocked in DPO materialization
- **WHEN** the DPO delta materializer is invoked with `Anthropic/hh-rlhf` or any dataset in `HARD_EXCLUDED_DATASETS`
- **THEN** it MUST raise a `ValueError` before reading rows or writing any output files

### Requirement: Published SFT and DPO Delta Loader Smoke Validation
The post-training delta verifier SHALL read published SFT and DPO manifests and payloads from local or fsspec/R2 URIs, verify SHA-256 digests, manifest invariants, and zero canary overlap, and stream batches through `SFTLoader` and `DPOLoader` confirming valid response masks and zero token IDs `>= vocab_size`.

#### Scenario: Valid published SFT and DPO delta URIs pass smoke verification
- **WHEN** the verifier checks published SFT and DPO delta URIs produced by the materializer
- **THEN** it MUST confirm `chat_eos == "<|im_end|>"`, `template == "qwen-chatml"`, `vocab_size == 49152` (or configured expected vocab), `token_dtype == "uint16"`, matching payload SHA-256 digests, zero canary overlap in cleaned records, and valid `SFTLoader`/`DPOLoader` batches with positive response masks and all token IDs strictly below `vocab_size`

#### Scenario: Corrupted payload, manifest drift, canary leak, or out-of-range token ID fails smoke verification
- **WHEN** a published SFT or DPO artifact has a mismatched SHA-256 digest, wrong `chat_eos`, a canary string in cleaned records, or any token ID `>= vocab_size`
- **THEN** the verifier MUST raise a descriptive `ValueError` identifying the failed invariant

### Requirement: DPO Loader Structural Record Validation
`DPOLoader` SHALL validate every JSONL record at load time with `path:line` error context, rejecting malformed JSON, missing `chosen_*`/`rejected_*` keys, non-list or non-numeric fields, or length mismatches across `(input_ids, target_ids, mask)` on either side.

#### Scenario: Malformed or length-mismatched DPO JSONL record fails fast at load time
- **WHEN** `DPOLoader` loads a JSONL file containing a malformed JSON line, a missing required key, a non-numeric element, or unequal lengths among `chosen_input_ids`/`chosen_target_ids`/`chosen_mask` (or `rejected_*`)
- **THEN** it MUST raise a `ValueError` including the file path and 1-based line number before batch collation

### Requirement: Self-Terminating RunPod Offload Command for Post-Training Delta Materialization
The cloud pod runner SHALL provide a command builder that composes SFT and DPO delta-569 materialization and `--verify` smoke validation against R2 URIs inside a self-terminating `heartbeat_mode="process"` wrapper.

#### Scenario: Post-training delta offload command composes materialization, verification, and self-termination
- **WHEN** `build_sft_dpo_delta_569_offload_command` is called with target R2 bucket, tokenizer URI, and SFT/DPO delta URIs
- **THEN** the generated bash script MUST invoke `src.data.posttrain_delta` with `--sft-sources oasst2 aya_dataset taco_sft`, `--dpo-sources oasst2 helpsteer2`, `--tokenizer`, `--sft-out`, `--dpo-out`, and `--verify`, wrapped with `heartbeat_mode="process"` and `verify_terminated=True`, and MUST pass `bash -n` syntax validation

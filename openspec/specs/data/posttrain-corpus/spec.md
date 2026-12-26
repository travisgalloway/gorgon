# posttrain-corpus Specification

## Purpose

Supplies clean-license 2026 SFT, on-policy DPO, and verifiable RLVR/Docker-only task environment dataset loaders integrated with the M12 49,152-vocabulary tokenizer.

## Requirements

### Requirement: M12 49,152-Vocab Tokenizer Wiring in SFT Drivers
The instruct, reasoning, tool SFT, clean SFT source, and clean DPO source preparation drivers SHALL default to the M12 49,152-vocabulary tokenizer and pack tokenized shards as `uint16` unless an explicit alternative tokenizer or offline byte-fallback flag is selected.

#### Scenario: SFT drivers tokenize and pack with M12 vocabulary
- **WHEN** `instruct_sft`, `reasoning_sft`, or `tool_sft` is invoked with the default M12 tokenizer option and a 49,152-vocab tokenizer artifact
- **THEN** each driver MUST tokenize chat messages, validate all token IDs are strictly below `49152`, emit `uint16` packed shards, and record the M12 tokenizer in its manifest

#### Scenario: SFT and DPO source CLIs default to M12 tokenizer
- **WHEN** the SFT source CLI or DPO source CLI is invoked without `--byte-fallback` and without an explicit `--tokenizer` override
- **THEN** each CLI MUST select the M12 49,152-vocab tokenizer loader rather than the legacy OLMo tokenizer

### Requirement: Clean-License 2026 SFT Dataset Loaders
The SFT, tool-use, and reasoning trace loaders SHALL resolve versioned, valid Hugging Face repo IDs, configs, and splits for approved non-Claude, non-commercial-distilled datasets (`OpenCodeInstruct`, `OpenThoughts3-1.2M`, `Mixture-of-Thoughts`, `smoltalk2` config `"SFT"` Qwen3 splits, `Nemotron-Post-Training-Dataset-v2`, `Dolci-Instruct-SFT`, `nvidia/When2Call`, `OpenAssistant/oasst2`, `CohereLabs/aya_dataset`, and `BAAI/TACO`), SHALL exclude `ultrachat_200k` and `glaive-function-calling-v2` from active loaders, and SHALL filter out non-approved sub-splits.

#### Scenario: SmolTalk2 loader restricts ingestion to Qwen splits
- **WHEN** the SmolTalk2 loader ingests rows from Hugging Face Hub or fixture data
- **THEN** it MUST pass config `"SFT"` and an approved Qwen3 split name (such as `smoltalk-everyday-convs-reasoning-Qwen3-32B`, `smoltalk-systemchats-Qwen3-32B`, or `smoltalk-multilingual8-Qwen3-32B`), yield only approved Qwen-generated splits, and reject or skip non-Qwen or Claude-attributed splits

#### Scenario: Nemotron Post-Training loader enforces CC-BY-4.0 license filter
- **WHEN** the Nemotron Post-Training loader ingests rows from Hugging Face Hub or fixture data with mixed license metadata
- **THEN** it MUST reference `nvidia/Nemotron-Post-Training-Dataset-v2`, retain only rows explicitly tagged `cc-by-4.0`, and drop all other rows

#### Scenario: When2Call loader resolves nvidia/When2Call with CC-BY-4.0 provenance
- **WHEN** the When2Call tool-abstention loader is invoked
- **THEN** it MUST reference `nvidia/When2Call` (not `when2call/When2Call`) and tag emitted abstention records with license `cc-by-4.0`

#### Scenario: Commercial-distilled sources are absent from active SFT and tool loaders
- **WHEN** a caller inspects active SFT or tool source registries or attempts to load `ultrachat` or `glaive`
- **THEN** neither `ultrachat` nor `glaive` MUST appear in active loader or license tables, and requesting them MUST fail with a hard-exclusion validation error

#### Scenario: Clean-license 2026 SFT sources normalize to chat message schema
- **WHEN** fixture rows from `OpenCodeInstruct`, `OpenThoughts3-1.2M`, `Mixture-of-Thoughts`, `Dolci-Instruct-SFT`, `OpenAssistant/oasst2`, `CohereLabs/aya_dataset`, or `BAAI/TACO` are loaded
- **THEN** each loader MUST emit normalized `{messages, source, license}` records compatible with the SFT drivers

### Requirement: Verifiable 2026 RLVR and Docker-Only Task Environment Loaders
The RLVR prompt preparation pipeline SHALL support clean-license verifiable coding and math problem sets (`DeepCoder-Preview-Dataset`, `verifiable-coding-problems`, `DAPO-Math-17k`, `DeepScaleR-Preview-Dataset`) and Docker-only or sandboxed task environments from `SWE-smith` (including multilingual procedural splits), `SWE-rebench`, `nebius/SWE-rebench-V2`, `ByteDance-Seed/Multi-SWE-RL`, `SWE-Gym/SWE-Gym`, `commit0/commit0`, and `harness-hub/UltraTerminal` without loading trajectory solutions.

#### Scenario: Verifiable coding and math RLVR loaders emit normalized prompts
- **WHEN** fixture rows from `DeepCoder-Preview-Dataset`, `verifiable-coding-problems`, `DAPO-Math-17k`, or `DeepScaleR-Preview-Dataset` are loaded
- **THEN** the loader MUST emit normalized verifiable prompt records with unique IDs, prompt text, verification metadata or ground-truth answers, and clean-license provenance

#### Scenario: Docker-only SWE task loaders strip or reject trajectories and enforce permissive SPDX filtering
- **WHEN** task records are loaded from `SWE-smith`, `SWE-rebench`, `nebius/SWE-rebench-V2`, `ByteDance-Seed/Multi-SWE-RL`, or `SWE-Gym/SWE-Gym`
- **THEN** each loader MUST extract only problem statements, repository/Docker image specifications, and test/evaluation harnesses, MUST enforce `strict_reject_trajectories=True` on `SWE-Gym/SWE-Gym`, MUST filter `SWE-rebench-V2` and `Multi-SWE-RL` rows to permissive SPDX repo licenses, and MUST exclude any `Multi-SWE-bench` eval-only instance markers

#### Scenario: Multilingual SWE-smith loader filters to procedural bug-injection splits
- **WHEN** `load_swe_smith_tasks` is called with `procedural_only=True` (default) over fixture rows containing procedural/AST/PR-mirror tasks alongside LLM-synthesized bug tasks
- **THEN** only procedural/AST/PR-mirror tasks MUST be yielded, and LLM-synthesized bug rows MUST be dropped

#### Scenario: Greenfield Commit0 and permissive-filtered UltraTerminal loaders emit sandbox tasks
- **WHEN** fixture rows from `commit0/commit0` or `harness-hub/UltraTerminal` (with mixed per-task licenses and synthetic flags) are loaded
- **THEN** `commit0` MUST emit normalized MIT greenfield library tasks, and `UltraTerminal` MUST yield only tasks whose per-task license is permissive SPDX and not marked synthetic

### Requirement: 2026 Coding Agent, MCP, and SWE SFT Loaders
The tool-use SFT loader registry SHALL support `Agent-Ark/Toucan-1.5M`, `nvidia/Nemotron-Agentic-v1`, `nvidia/Nemotron-SWE-v1`, and `nvidia/Open-SWE-Traces`, converting trajectories into Gorgon's `<tools>` / `<tool_call>` / `<tool_response>` ChatML format, enforcing `assert_dataset_allowed()`, namespacing MCP tools as `mcp__<server>__<tool>`, and rejecting any Claude or proprietary-model rows.

#### Scenario: Toucan-1.5M rows convert to MCP-namespaced ChatML format
- **WHEN** fixture rows from `Agent-Ark/Toucan-1.5M` with server and tool declarations are converted
- **THEN** tool schemas in `<tools>` and calls in `<tool_call>` MUST use valid `mcp__<server>__<tool>` identifiers verified by `validate_mcp_tool_name`, tool outputs MUST render inside `<tool_response>` user turns, and records MUST carry `apache-2.0` license provenance

#### Scenario: Nemotron-Agentic-v1 and Nemotron-SWE-v1 rows normalize to tool ChatML
- **WHEN** fixture rows from `nvidia/Nemotron-Agentic-v1` or `nvidia/Nemotron-SWE-v1` are loaded
- **THEN** each loader MUST enforce `assert_dataset_allowed()`, emit valid `{messages, source, license}` ChatML records with `cc-by-4.0` provenance, and drop malformed or empty rows cleanly

#### Scenario: Open-SWE-Traces enforces row-level open-weight model provenance
- **WHEN** fixture rows from `nvidia/Open-SWE-Traces` contain mixed generator/model metadata including open-weight models (`Qwen`, `DeepSeek`, `MiniMax`, `GLM`) alongside Claude or proprietary models (`claude-*`, `anthropic`, `gpt-4*`, `openai`, `gemini-*`)
- **THEN** only rows verified as open-weight teacher provenance MUST be yielded, and all Claude, proprietary, or unverified-teacher rows MUST be rejected

### Requirement: Web Search and Research RLVR Loaders
The RLVR prompt loader registry SHALL support `inclusionAI/ASearcher-train-data`, `RLinf/Search-R1-Data`, and `callanwu/WebWalkerQA` for on-policy search and browsing rollouts using Gorgon's `web_search` and `fetch_web_page` / Firecrawl tools, enforcing `assert_dataset_allowed()` before loading.

#### Scenario: Web search RLVR loaders emit normalized verifiable search prompts
- **WHEN** fixture rows from `inclusionAI/ASearcher-train-data`, `RLinf/Search-R1-Data`, or `callanwu/WebWalkerQA` are loaded
- **THEN** each loader MUST enforce `assert_dataset_allowed()` and emit normalized RLVR prompt records containing unique `id`, `prompt`, `answer` (or verifiable target), `domain="web_search"`, declared allowed search/browse tool names, `source`, and clean-license provenance

#### Scenario: Web search RLVR sources are registered in aggregator
- **WHEN** a caller iterates `asearcher`, `search_r1`, or `webwalker_qa` through the RLVR source aggregator
- **THEN** the aggregator MUST dispatch to the corresponding loader after passing the central hard-exclusion check

### Requirement: Dual-Mode SFT Corpus Builder for FIM Direct and Multi-Turn Code Reasoning
The post-training data pipeline SHALL provide a portable, clean-license dual-mode SFT corpus builder (`src/data/dual_mode_sft.py`) combining response-masked direct-mode FIM completions (zero `<think>`/`</think>` tokens) and multi-turn ChatML (`<|im_start|>`/`<|im_end|>`) refactoring, bugfixing, and code generation conversations with balanced `<think>...</think>` traces on complex prompts.

#### Scenario: Offline handauthored dual-mode corpus builds cleanly with strict masking
- **WHEN** `build_dual_mode_sft` is invoked on `handauthored_dual_mode_records()` with `byte_fallback=True`
- **THEN** it writes cleaned records to `<out_root>/sft/cleaned/dual_mode/records.jsonl`, tokenized masked records to `<out_root>/sft/tokenized/<tok>-<k>/dual_mode.jsonl`, and manifest metadata to `dual_mode-manifest.json`
- **AND** `dual_mode-manifest.json` records `chat_eos == "<|im_end|>"`, `template == "qwen-chatml"`, `dual_mode == True`, and positive `mode_counts` for both `direct_fim` and `reasoning`
- **AND** every emitted record has `len(input_ids) == len(target_ids) == len(loss_mask)` with at least one masked target token (`sum(loss_mask) > 0`) and `loss_mask == 0` on all system, user, and `<|im_start|>assistant\n` header positions

#### Scenario: Direct-mode FIM record with leaked reasoning tags is rejected at build time
- **WHEN** a direct-mode or FIM SFT record contains `<think>` or `</think>` in its target completion span
- **THEN** `validate_dual_mode_record` raises a `ValueError` identifying the mode violation so tainted records cannot enter training

#### Scenario: Reasoning-mode record with unbalanced or empty thinking tags is rejected at build time
- **WHEN** a reasoning-mode SFT record has an unclosed `<think>` tag, a stray `</think>` tag, empty reasoning content, or missing final answer content after `</think>`
- **THEN** `validate_dual_mode_record` raises a `ValueError` identifying the malformed reasoning trace

#### Scenario: Clean-license and canary decontamination guards are enforced
- **WHEN** `build_dual_mode_sft` ingests records with `enforce_canaries=True` (default) or composes external HF sources
- **THEN** any benchmark canary-contaminated record is dropped and counted in `n_decontam_dropped`, and any external source loader passes `assert_dataset_allowed()` before loading

### Requirement: Dual-Mode Form Resolution in Single SFT Driver
`src/data/sft_corpus.py` SHALL register `"dual_mode": ("dual_mode.jsonl", "dual_mode-manifest.json")` in `FORMS` so `scripts/sft.py --corpus-form dual_mode` (and `auto` / multi-form mixing) resolves, validates, filters, and splits dual-mode corpora through the single SFT driver.

#### Scenario: Single SFT driver resolves and validates dual_mode form
- **WHEN** `resolve_sft_corpus(tok_dir, forms=["dual_mode"])` is called on a valid dual-mode tokenized directory
- **THEN** it validates `chat_eos == "<|im_end|>"`, `template == "qwen-chatml"`, and positive `direct_fim` and `reasoning` mode counts in `dual_mode-manifest.json`
- **AND** returns deterministic train/val splits ready for `SFTLoader` and `scripts/sft.py`

#### Scenario: Dual-mode manifest missing required mode balance fails fast
- **WHEN** `resolve_sft_corpus(tok_dir, forms=["dual_mode"])` is called on a `dual_mode-manifest.json` whose `mode_counts` has zero `direct_fim` or zero `reasoning` records
- **THEN** it raises a descriptive `ValueError` refusing to train an unbalanced dual-mode corpus

### Requirement: Clean-License Human-Authored SFT and DPO Expansion
The SFT and DPO source registries SHALL support `OpenAssistant/oasst2` (multi-turn threads and ranked sibling preferences), `CohereLabs/aya_dataset` (human-authored multilingual SFT), `BAAI/TACO` (human Python solutions for SFT), and `nvidia/HelpSteer2` (`cc-by-4.0` preference pairs ranked by multi-attribute helpfulness/correctness scores).

#### Scenario: OASST2, Aya, and TACO SFT loaders emit clean chat records
- **WHEN** fixture rows from `OpenAssistant/oasst2`, `CohereLabs/aya_dataset`, or `BAAI/TACO` are passed to their respective loaders in `sft_sources.py`
- **THEN** each loader MUST enforce `assert_dataset_allowed()`, reconstruct valid user/assistant `{messages}` turns (skipping empty or solution-less rows), and tag every record with `apache-2.0` license provenance

#### Scenario: OASST2 and HelpSteer2 DPO loaders emit ranked chosen/rejected pairs
- **WHEN** fixture rows from `OpenAssistant/oasst2` or `nvidia/HelpSteer2` (grouped by prompt with distinct quality scores) are passed to their respective loaders in `dpo_sources.py`
- **THEN** each loader MUST enforce `assert_dataset_allowed()`, pair higher-scored responses as `chosen` against lower-scored responses as `rejected` (skipping ties or degenerate pairs), and tag provenance as `apache-2.0` (`oasst2`) or `cc-by-4.0` (`helpsteer2`)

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

### Requirement: RLVR 0.1.0-569 Prompt-Set Materialization and Atomic R2 Publication
The RLVR prompt-set materializer SHALL ingest clean-license Docker-only and sandboxed task environments from `swe_rebench_v2`, `multi_swe_rl`, `swe_gym_env`, multilingual procedural `swe_smith_env`, `commit0`, and `ultraterminal`, enforce permissive SPDX filtering, `strict_reject_trajectories=True`, and `procedural_only=True`, exclude quarantined task IDs, and publish per-source JSONLs and `manifest.json` atomically to local or fsspec/R2 storage with `manifest.json` uploaded strictly last.

#### Scenario: Expanded RLVR prompt sets materialize and publish atomically with provenance counts
- **WHEN** the RLVR 0.1.0-569 materializer runs over clean-license fixture rows from `swe_rebench_v2`, `multi_swe_rl`, `swe_gym_env`, multilingual `swe_smith_env`, `commit0`, and `ultraterminal` targeting a local or `memory://` R2 URI
- **THEN** it MUST write normalized per-source JSONL files (`sources/<source>.jsonl`), `quarantine.jsonl`, and `manifest.json` with all payload files uploaded strictly before `manifest.json`
- **AND** `manifest.json` MUST record `release_id == "0.1.0-569"`, verified task counts by source, language, and SPDX license, SHA-256 digests and byte sizes for every published file, and quarantine summary counts

#### Scenario: Trajectory fields, non-permissive licenses, LLM-synthesized SWE-smith bugs, and empty outputs are rejected
- **WHEN** input rows contain forbidden trajectory keys on Docker-only SWE tasks, non-permissive SPDX licenses, LLM-synthesized `SWE-smith` bugs under `procedural_only=True`, or yield zero verified records after filtering
- **THEN** trajectory-bearing rows MUST raise a `ValueError`, non-permissive or LLM-synthesized rows MUST be dropped, and an empty verified prompt set MUST fail fast with a `ValueError` without publishing `manifest.json`

#### Scenario: Hard-excluded datasets are rejected before RLVR materialization
- **WHEN** the RLVR 0.1.0-569 materializer is invoked with `Multi-SWE-bench`, `SWE-smith-trajectories`, `SWE-Gym-trajectories`, `R2E-Gym`, or any dataset in `HARD_EXCLUDED_DATASETS`
- **THEN** it MUST raise a `ValueError` before reading rows or writing any output files

### Requirement: Cross-Benchmark RLVR Decontamination Against Stage 6 Eval Suites
The RLVR prompt-set materializer SHALL decontaminate candidate tasks against held-out Stage 6 evaluation benchmarks (`ByteDance-Seed/Multi-SWE-bench`, `SWE-bench Verified`, `SWE-bench Lite`, `SkillsBench`, `MCP-Atlas`, and `MCP-Universe`) across normalized instance IDs, normalized `owner/repo` blocklists, and `#498` canary/n-gram text matching, recording per-benchmark drop counters and `zero_overlap_verified: true` in `manifest.json`.

#### Scenario: Overlapping eval instances, held-out repos, and canary strings are dropped and audited
- **WHEN** candidate RLVR tasks include an instance ID matching `Multi-SWE-bench` or `SWE-bench Verified/Lite`, a repository matching a configured held-out eval repo blocklist, or prompt text containing a `SkillsBench`, `MCP-Atlas`, or `MCP-Universe` canary or held-out n-gram
- **THEN** every overlapping task MUST be dropped before writing verified prompt JSONLs
- **AND** `manifest.json` MUST record per-benchmark decontamination counts across all five held-out Stage 6 benchmark families and set `decontamination.zero_overlap_verified == True`

### Requirement: Published RLVR 0.1.0-569 Manifest and Artifact Verification
The RLVR 0.1.0-569 artifact verifier SHALL read published artifacts from local or fsspec/R2 URIs and verify `manifest.json` schema completeness, payload SHA-256 digests and byte sizes, permissive SPDX licenses, absence of forbidden trajectory keys, absence of quarantined task IDs in active prompt files, and zero overlap with held-out Stage 6 eval benchmarks and canaries.

#### Scenario: Valid published RLVR 0.1.0-569 URI passes verification
- **WHEN** the artifact verifier inspects a published RLVR 0.1.0-569 URI created by the materializer
- **THEN** it MUST confirm all payload SHA-256 digests match `manifest.json`, task counts by source/language/license match the JSONL contents, no quarantined IDs appear in active prompt JSONLs, and zero eval-benchmark overlap exists

#### Scenario: Corrupted payload, leaked canary, or quarantined task in active JSONL fails verification
- **WHEN** a published RLVR 0.1.0-569 URI has a mismatched SHA-256 digest, a missing benchmark entry in `decontamination`, an active record containing a held-out eval instance/canary or forbidden trajectory key, or a quarantined ID still present in an active prompt file
- **THEN** the verifier MUST raise a descriptive `ValueError` identifying the violated invariant

### Requirement: Self-Terminating RunPod Offload Command for RLVR 0.1.0-569 Prompt Build and Pre-Flight
The cloud pod runner SHALL provide a command builder that composes RLVR 0.1.0-569 prompt-set materialization, stratified sandbox pre-flight, and `--verify` publication validation against R2 URIs inside a self-terminating `heartbeat_mode="process"` wrapper.

#### Scenario: RLVR 0.1.0-569 offload command composes build, pre-flight, verification, and self-termination
- **WHEN** `build_rlvr_569_offload_command` is called with target R2 bucket and RLVR output URI
- **THEN** the generated bash script MUST invoke `src.data.rlvr_569` with `--out`, `--preflight-engine`, `--preflight-sample-per-stratum`, and `--verify`, wrapped with `heartbeat_mode="process"` and `verify_terminated=True`, and MUST pass `bash -n` syntax validation

### Requirement: NL2SH-ALFA MIT Provenance and Held-Out Test Split Leakage Guard
The corpus registry SHALL register `westenfelder/NL2SH-ALFA` (`split="train"`, MIT license) as an approved clean-license Stage 4.1 SFT source and SHALL hard-exclude its 600-row `test` split from all training pipelines as `eval_only` so held-out CLI evaluation pairs never leak into SFT, DPO, or RLVR shards.

#### Scenario: Approved train split passes split guard while test split raises `ValueError`
- **WHEN** a caller checks `assert_dataset_split_allowed("westenfelder/NL2SH-ALFA", "train")` versus `assert_dataset_split_allowed("westenfelder/NL2SH-ALFA", "test")` (or passes `"westenfelder/NL2SH-ALFA:test"` to `assert_dataset_allowed`)
- **THEN** the `train` split is allowed and the `test` split raises `ValueError` citing `eval_only`

### Requirement: NL2SH-ALFA Stage 4.1 SFT Loader with Syntax and Safety Filtering
The SFT source pipeline SHALL provide an `nl2sh_alfa` loader streaming `westenfelder/NL2SH-ALFA` (`train` split only) that drops empty or malformed rows, validates shell syntax via `bash -n` (with graceful offline fallback if `bash` is unavailable), rejects destructive host commands (including `rm -rf /`, fork bombs, and raw block-device writes), formats a balanced mix of direct NL-to-Bash and `run_command` tool-call ChatML trajectories, and is wired into Stage 4.1 dual-mode SFT (`scripts/mvp_sft.py`).

#### Scenario: Syntax-invalid and destructive commands are filtered before emission
- **WHEN** `load_nl2sh_alfa` processes rows containing valid shell commands, unclosed-quote syntax errors, `rm -rf /`, fork bombs, or `dd of=/dev/sda`
- **THEN** only syntactically valid, non-destructive commands are emitted, tagged with `source="nl2sh_alfa"` and `license="mit"`

#### Scenario: Balanced direct and `run_command` tool-call ChatML formatting
- **WHEN** `load_nl2sh_alfa` emits multiple valid examples with default `tool_call_ratio=0.5`
- **THEN** it emits both direct NL-to-Bash assistant responses and `run_command` `<tool_call>` trajectories that render cleanly through `src/data/chat_template.py` and pass `validate_dual_mode_record`

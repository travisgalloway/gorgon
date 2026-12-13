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
The SFT, tool-use, and reasoning trace loaders SHALL resolve versioned, valid Hugging Face repo IDs, configs, and splits for approved non-Claude, non-commercial-distilled datasets (`OpenCodeInstruct`, `OpenThoughts3-1.2M`, `Mixture-of-Thoughts`, `smoltalk2` config `"SFT"` Qwen3 splits, `Nemotron-Post-Training-Dataset-v2`, `Dolci-Instruct-SFT`, and `nvidia/When2Call`), SHALL exclude `ultrachat_200k` and `glaive-function-calling-v2` from active loaders, and SHALL filter out non-approved sub-splits.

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
- **WHEN** fixture rows from `OpenCodeInstruct`, `OpenThoughts3-1.2M`, `Mixture-of-Thoughts`, or `Dolci-Instruct-SFT` are loaded
- **THEN** each loader MUST emit normalized `{messages, source, license}` records compatible with the SFT drivers

### Requirement: Verifiable 2026 RLVR and Docker-Only Task Environment Loaders
The RLVR prompt preparation pipeline SHALL support clean-license verifiable coding and math problem sets (`DeepCoder-Preview-Dataset`, `verifiable-coding-problems`, `DAPO-Math-17k`, `DeepScaleR-Preview-Dataset`) and Docker-only task environment definitions from `SWE-smith` and `SWE-rebench` without loading trajectory solutions.

#### Scenario: Verifiable coding and math RLVR loaders emit normalized prompts
- **WHEN** fixture rows from `DeepCoder-Preview-Dataset`, `verifiable-coding-problems`, `DAPO-Math-17k`, or `DeepScaleR-Preview-Dataset` are loaded
- **THEN** the loader MUST emit normalized verifiable prompt records with unique IDs, prompt text, verification metadata or ground-truth answers, and clean-license provenance

#### Scenario: SWE-smith and SWE-rebench loaders extract task environments only
- **WHEN** task records are loaded from `SWE-smith` or `SWE-rebench`
- **THEN** the loader MUST extract only problem statements, repository/Docker image specifications, and test/evaluation harnesses, and MUST strip or reject any trajectory or assistant rollout fields

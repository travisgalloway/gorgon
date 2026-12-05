# posttrain-corpus Specification

## Purpose

Supplies clean-license 2026 SFT, on-policy DPO, and verifiable RLVR/Docker-only task environment dataset loaders integrated with the M12 49,152-vocabulary tokenizer.

## Requirements

### Requirement: M12 49,152-Vocab Tokenizer Wiring in SFT Drivers
The instruct, reasoning, and tool SFT preparation drivers SHALL support the M12 49,152-vocabulary tokenizer and pack tokenized SFT shards as `uint16`.

#### Scenario: SFT drivers tokenize and pack with M12 vocabulary
- **WHEN** `instruct_sft`, `reasoning_sft`, or `tool_sft` is invoked with the M12 tokenizer option and a 49,152-vocab tokenizer artifact
- **THEN** each driver MUST tokenize chat messages, validate all token IDs are strictly below `49152`, emit `uint16` packed shards, and record the M12 tokenizer in its manifest

### Requirement: Clean-License 2026 SFT Dataset Loaders
The SFT and reasoning trace source loaders SHALL support the approved 2026 non-Claude datasets (`nvidia/OpenCodeInstruct`, `open-thoughts/OpenThoughts3-1.2M`, `open-r1/Mixture-of-Thoughts`, `HuggingFaceTB/smoltalk2` Qwen splits, `nvidia/Nemotron-Post-Training-Dataset` filtered to `cc-by-4.0`, and `allenai/Dolci-Instruct-SFT`) and filter out non-approved sub-splits.

#### Scenario: SmolTalk2 loader restricts ingestion to Qwen splits
- **WHEN** the SmolTalk2 loader ingests rows from fixture or Hugging Face data
- **THEN** it MUST yield only approved Qwen-generated splits and reject or skip non-Qwen or unapproved splits

#### Scenario: Nemotron Post-Training loader enforces CC-BY-4.0 license filter
- **WHEN** the Nemotron Post-Training loader ingests rows with mixed license metadata
- **THEN** it MUST retain only rows explicitly tagged `cc-by-4.0` and drop all other rows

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

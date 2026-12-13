## MODIFIED Requirements

### Requirement: Hard-Exclusion Enforcement for Contaminated and Restricted Datasets
The corpus pipeline SHALL reject any dataset identifier belonging to the hard-exclusion list for Claude-contaminated trajectories, commercial-model-distilled corpora, or license-restricted/non-commercial splits before reading or downloading data, and SHALL enforce this exclusion check across all pretrain, SFT, tool-use, reasoning (including top-up), DPO, and RLVR dataset loaders.

#### Scenario: Claude-contaminated trajectory dataset is requested
- **WHEN** a caller requests ingestion of `SWE-bench/SWE-smith-trajectories`, `SWE-Gym` trajectories, or `R2E-Gym` trajectories
- **THEN** the pipeline MUST raise a validation error identifying the dataset as excluded due to Claude-generated trajectory contamination and MUST NOT yield any records

#### Scenario: License-restricted or non-commercial split is requested
- **WHEN** a caller requests ingestion of `allenai/llama-3.1-tulu-3-8b-preference-mixture`, `allenai/tulu-3-sft-mixture`, `facebook/natural_reasoning`, `LogiQA 2.0`, `nvidia/Nemotron-CC-v2`, or `nvidia/Nemotron-CC-Math-v1`
- **THEN** the pipeline MUST raise a validation error identifying the dataset as excluded due to license restrictions and MUST NOT yield any records

#### Scenario: Commercial-model-distilled dataset is requested
- **WHEN** a caller requests ingestion of `HuggingFaceH4/ultrachat_200k` (or `ultrachat`) or `glaiveai/glaive-function-calling-v2` (or `glaive`) through any loader or aggregator
- **THEN** the pipeline MUST raise a validation error identifying the dataset as hard-excluded due to commercial-model distillation and MUST NOT yield any records

#### Scenario: Exclusion guard is enforced across all loader categories
- **WHEN** an excluded dataset identifier is passed to an SFT, tool-use, reasoning (including top-up), DPO, or RLVR loader or aggregator
- **THEN** the loader MUST invoke the central exclusion check before attempting any dataset download or row iteration and raise a validation error immediately

#### Scenario: Clean-license dataset passes exclusion check
- **WHEN** a caller requests ingestion of an approved clean-license dataset such as `HuggingFaceTB/stack-edu`, `nvidia/OpenCodeInstruct`, `nvidia/When2Call`, or `nvidia/Nemotron-Post-Training-Dataset-v2`
- **THEN** the hard-exclusion check succeeds and allows dataset reading to proceed

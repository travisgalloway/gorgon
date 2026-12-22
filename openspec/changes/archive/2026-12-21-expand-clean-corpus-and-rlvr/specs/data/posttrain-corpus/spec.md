## MODIFIED Requirements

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

## ADDED Requirements

### Requirement: Clean-License Human-Authored SFT and DPO Expansion
The SFT and DPO source registries SHALL support `OpenAssistant/oasst2` (multi-turn threads and ranked sibling preferences), `CohereLabs/aya_dataset` (human-authored multilingual SFT), `BAAI/TACO` (human Python solutions for SFT), and `nvidia/HelpSteer2` (`cc-by-4.0` preference pairs ranked by multi-attribute helpfulness/correctness scores).

#### Scenario: OASST2, Aya, and TACO SFT loaders emit clean chat records
- **WHEN** fixture rows from `OpenAssistant/oasst2`, `CohereLabs/aya_dataset`, or `BAAI/TACO` are passed to their respective loaders in `sft_sources.py`
- **THEN** each loader MUST enforce `assert_dataset_allowed()`, reconstruct valid user/assistant `{messages}` turns (skipping empty or solution-less rows), and tag every record with `apache-2.0` license provenance

#### Scenario: OASST2 and HelpSteer2 DPO loaders emit ranked chosen/rejected pairs
- **WHEN** fixture rows from `OpenAssistant/oasst2` or `nvidia/HelpSteer2` (grouped by prompt with distinct quality scores) are passed to their respective loaders in `dpo_sources.py`
- **THEN** each loader MUST enforce `assert_dataset_allowed()`, pair higher-scored responses as `chosen` against lower-scored responses as `rejected` (skipping ties or degenerate pairs), and tag provenance as `apache-2.0` (`oasst2`) or `cc-by-4.0` (`helpsteer2`)

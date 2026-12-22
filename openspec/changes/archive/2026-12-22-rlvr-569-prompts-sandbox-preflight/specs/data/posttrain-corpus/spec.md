# Spec Delta

## ADDED Requirements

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

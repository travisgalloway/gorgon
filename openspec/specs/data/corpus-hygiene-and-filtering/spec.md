# corpus-hygiene-and-filtering Specification

## Purpose

Enforces clean-license and non-Claude dataset hygiene, syntax-aware code quality filtering, secret and PII redaction, and multi-benchmark evaluation decontamination across all corpus preparation stages.

## Requirements

### Requirement: Hard-Exclusion Enforcement for Contaminated and Restricted Datasets
The corpus pipeline SHALL reject any dataset identifier belonging to the hard-exclusion list for Claude-contaminated trajectories, commercial-model-distilled corpora, license-restricted/non-commercial splits, or eval-only held-out benchmarks before reading or downloading data, and SHALL enforce this exclusion check across all pretrain, mid-train, SFT, tool-use, reasoning (including top-up), DPO, and RLVR dataset loaders.

#### Scenario: Claude-contaminated trajectory dataset is requested
- **WHEN** a caller requests ingestion of `SWE-bench/SWE-smith-trajectories`, `SWE-Gym` trajectories, or `R2E-Gym` trajectories
- **THEN** the pipeline MUST raise a validation error identifying the dataset as excluded due to Claude-generated trajectory contamination and MUST NOT yield any records

#### Scenario: License-restricted or non-commercial split is requested
- **WHEN** a caller requests ingestion of `allenai/llama-3.1-tulu-3-8b-preference-mixture`, `allenai/tulu-3-sft-mixture`, `facebook/natural_reasoning`, `LogiQA 2.0`, `nvidia/Nemotron-CC-v2`, `nvidia/Nemotron-CC-Math-v1`, `Salesforce/APIGen-MT-5k`, `nvidia/Nemotron-Pretraining-Code-v2`, `nvidia/Nemotron-Pretraining-Code-v3`, or `nvidia/Nemotron-AIQ-Agentic-Safety-Dataset`
- **THEN** the pipeline MUST raise a validation error identifying the dataset as excluded due to license restrictions and MUST NOT yield any records

#### Scenario: Eval-only benchmark dataset is requested for training
- **WHEN** a caller requests ingestion of `benchflow/skillsbench`, `benchflow/skillsbench-data`, `ScaleAI/MCP-Atlas`, `Salesforce/MCP-Universe`, `MCP-Universe`, or `firecrawl/scrape-content-dataset-v1`
- **THEN** the pipeline MUST raise a validation error identifying the dataset as hard-excluded (eval-only benchmark) and MUST NOT yield any records

#### Scenario: Commercial-model-distilled dataset is requested
- **WHEN** a caller requests ingestion of `HuggingFaceH4/ultrachat_200k` (or `ultrachat`) or `glaiveai/glaive-function-calling-v2` (or `glaive`) through any loader or aggregator
- **THEN** the pipeline MUST raise a validation error identifying the dataset as hard-excluded due to commercial-model distillation and MUST NOT yield any records

#### Scenario: Exclusion guard is enforced across all loader categories
- **WHEN** an excluded dataset identifier is passed to a pretrain, mid-train, SFT, tool-use, reasoning (including top-up), DPO, or RLVR loader or aggregator
- **THEN** the loader MUST invoke the central exclusion check before attempting any dataset download or row iteration and raise a validation error immediately

#### Scenario: Clean-license dataset passes exclusion check
- **WHEN** a caller requests ingestion of an approved clean-license dataset such as `HuggingFaceCode/stack-v3-train`, `HuggingFaceTB/stack-edu`, `FayeZC/SkillMD-138K`, `Agent-Ark/Toucan-1.5M`, `nvidia/Nemotron-Agentic-v1`, `nvidia/Nemotron-SWE-v1`, `nvidia/Open-SWE-Traces`, `inclusionAI/ASearcher-train-data`, `RLinf/Search-R1-Data`, or `callanwu/WebWalkerQA`
- **THEN** the hard-exclusion check succeeds and allows dataset reading to proceed

### Requirement: AST Syntax-Parse and Code Quality Filtering
The code cleaning filter SHALL validate source files using syntax parsing and structural code quality heuristics rather than isolated-file TypeScript compiler diagnostics.

#### Scenario: Valid source file with unresolved external imports passes
- **WHEN** a syntactically valid TypeScript or Python file containing external module imports is passed through the code cleaning filter
- **THEN** the filter MUST retain the file and increment the clean record count

#### Scenario: Syntactically broken or degenerate code file is dropped
- **WHEN** a code file with unbalanced delimiters, unparseable syntax, or degenerate line/token structure is passed through the code cleaning filter
- **THEN** the filter MUST drop the file and increment the dirty record count

### Requirement: Expanded Secret and PII Scrubbing
The secret scrubber SHALL redact IPv4 and IPv6 addresses, JSON Web Tokens, and `sk-` / `sk-ant-` API keys in addition to private keys, cloud credentials, tokens, and email addresses.

#### Scenario: Secrets and PII are redacted with redaction counts recorded
- **WHEN** a document contains an IPv4 address, a JWT bearer token, an `sk-` API key, or an `sk-ant-` API key
- **THEN** the scrubber MUST replace each matched value with its corresponding redaction placeholder and record the total redaction count in document metadata

#### Scenario: Benign code and version numbers are preserved
- **WHEN** a document contains ordinary source code, semantic version numbers, or non-secret identifiers
- **THEN** the scrubber MUST leave the document text unmodified and report zero redactions

### Requirement: Multi-Benchmark Decontamination Blocklist
The decontamination blocklist builder SHALL populate a deterministic, sorted blocklist and provenance manifest covering HumanEval, MBPP, LiveCodeBench, RepoBench, Multi-SWE-bench, GSM8K, MATH, `skills-bench-canary`, `ScaleAI/MCP-Atlas`, `MCP-Universe`, and `firecrawl/scrape-content-dataset-v1` benchmarks.

#### Scenario: Offline blocklist build is deterministic and complete
- **WHEN** the decontamination blocklist builder runs in offline mode without network access
- **THEN** it MUST produce a non-empty sorted blocklist file and a companion manifest containing per-source counts and a reproducible SHA-256 digest covering all required benchmark suites including `skills-bench-canary`, `ScaleAI/MCP-Atlas`, `MCP-Universe`, and `firecrawl/scrape-content-dataset-v1`

#### Scenario: Contaminated training document is dropped during corpus build
- **WHEN** a training document shares a 13-gram or 7-gram overlap with an entry in the rebuilt decontamination blocklist or matches a `skills-bench-canary`, `ScaleAI/MCP-Atlas`, `MCP-Universe`, or `firecrawl/scrape-content-dataset-v1` canary marker
- **THEN** the decontamination filter MUST drop the document and record the drop in pipeline statistics

### Requirement: Default-On Canary Decontamination Across Training Builders
Pretrain, mid-train (WSD annealing), and SFT corpus builders (instruct, reasoning, and tool SFT) SHALL enforce built-in benchmark canary decontamination (`skills-bench-canary`, `ScaleAI/MCP-Atlas`, `MCP-Universe`, `firecrawl/scrape-content-dataset-v1`) by default even when no external decontamination blocklist file is supplied.

#### Scenario: Pretrain and mid-train corpus builders drop canary-contaminated records by default
- **WHEN** `build_corpus` or `clean_pipeline` runs with default arguments on records containing `skills-bench-canary` or `ScaleAI/MCP-Atlas` prompt markers
- **THEN** the contaminated records MUST be dropped before writing output shards while clean records are preserved unchanged

#### Scenario: SFT builders drop canary-contaminated chat rows and record drop counts
- **WHEN** `build_instruct_sft`, `build_reasoning_sft`, or `build_tool_sft` processes chat rows where any message contains `skills-bench-canary` or `ScaleAI/MCP-Atlas`
- **THEN** the builder MUST drop those rows before writing cleaned and tokenized JSONL artifacts and MUST record the non-zero `n_decontam_dropped` count in its manifest

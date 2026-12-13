# Spec Delta

## MODIFIED Requirements

### Requirement: Weighted 2026 Base Pretraining and WSD Annealing Blends
The corpus pipeline SHALL provide configurable weighted blends for Stage A Base Pretraining (~85–88% token budget) and Stage B WSD Annealing (final 12–15% token budget) using versioned, Hub-resolvable 2026 clean-license sources with accurate per-source license metadata.

#### Scenario: Base Pretraining blend streams all four curriculum slices
- **WHEN** a Base Pretraining corpus build is executed over mocked or fixture shards or validated against the registry
- **THEN** the pipeline MUST read and blend records across filtered/repo code (including full-dataset all-language `HuggingFaceCode/stack-v3-train`, `HuggingFaceTB/stack-edu`, and `common-pile/stackv2_edu_filtered`), code web/docs/architecture, recent web/English prose (pinning `HuggingFaceFW/fineweb` to the configurable 2026 snapshot `CC-MAIN-2026-04` and `allenai/dolma3_mix-6T-1025`), and math/logic/reasoning sources according to configured slice weights summing to 1.0

#### Scenario: WSD Annealing blend builds dedicated high-purity shards
- **WHEN** a WSD Annealing corpus build is executed over mocked or fixture shards or validated against the registry
- **THEN** the pipeline MUST assemble the high-purity anneal mixture (including permissive-filtered `FayeZC/SkillMD-138K` and `HuggingFaceTB/smoltalk2` configured with subset `"SFT"` and an approved Qwen3 split) into a separate anneal shard output with its own manifest and slice weights summing to 1.0

#### Scenario: Upstream official documentation sources carry accurate per-source licenses
- **WHEN** the registry defines upstream official documentation sources and references `upstream/official-docs` in pretrain or anneal blends
- **THEN** each upstream documentation source (including 2026 snapshots of MCP specification, Agent Skills spec, Firecrawl docs, Rust/Cargo, TypeScript, and Python) MUST carry its accurate individual license tag in the programmatic license lookup table

## ADDED Requirements

### Requirement: All-Language Permissive-Filtered Stack-v3 and Code Domain Mapping
Coding corpus loaders SHALL ingest full-dataset, all-language `HuggingFaceCode/stack-v3-train` (filtered via `detected_licenses` to permissive licenses), `HuggingFaceTB/stack-edu`, and `common-pile/stackv2_edu_filtered` without an 8-language restriction, and domain resolution SHALL map any code record or language flagged as code to the canonical `code` domain ID while preserving arbitrary language tags.

#### Scenario: Stack-v3 loader filters by permissive detected_licenses across arbitrary languages
- **WHEN** `HuggingFaceCode/stack-v3-train` fixture rows containing diverse languages (such as Zig, Elixir, Haskell, TypeScript, and Python) with mixed licenses are streamed
- **THEN** rows with permissive `detected_licenses` MUST be yielded with their normalized arbitrary language tag preserved and `is_code=True`, while copyleft or unknown-license rows MUST be dropped

#### Scenario: Arbitrary code languages map to canonical code domain ID
- **WHEN** domain resolution is called for an arbitrary language tag (such as `"zig"`, `"elixir"`, or `"ocaml"`) with `is_code=True`
- **THEN** it MUST return `DOMAIN_IDS["code"]` without requiring the language to appear in a static 8-language allowlist

#### Scenario: Legacy Stack-v2 symbols remain backward-compatible
- **WHEN** existing callers or tests import legacy Stack-v2 helper symbols or language constants
- **THEN** those exports MUST remain importable without breaking existing offline SWH resolution behavior

### Requirement: Permissive-Filtered SkillMD Mid-Training Ingestion
Stage B mid-training ingestion SHALL include a dedicated loader and filter helper for `FayeZC/SkillMD-138K` that enforces hard-exclusion checks and retains only files whose source repository carries a permissive license.

#### Scenario: SkillMD loader filters individual files by permissive repository license
- **WHEN** `FayeZC/SkillMD-138K` fixture rows with mixed repository licenses (`MIT`, `Apache-2.0`, `GPL-3.0`, missing/unknown) are streamed
- **THEN** only rows with permissive repository licenses MUST be yielded, tagged with `source="skillmd-138k"`, normalized license metadata, and Stage B domain metadata, while non-permissive or unlicensed rows MUST be dropped

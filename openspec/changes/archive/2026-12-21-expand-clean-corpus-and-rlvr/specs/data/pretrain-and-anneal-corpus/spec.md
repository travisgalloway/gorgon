## MODIFIED Requirements

### Requirement: Weighted 2026 Base Pretraining and WSD Annealing Blends
The corpus pipeline SHALL provide configurable weighted blends for Stage A Base Pretraining (~85–88% token budget) and Stage B WSD Annealing (final 12–15% token budget) using versioned, Hub-resolvable 2026 clean-license sources with accurate per-source license metadata.

#### Scenario: Base Pretraining blend streams all four curriculum slices
- **WHEN** a Base Pretraining corpus build is executed over mocked or fixture shards or validated against the registry
- **THEN** the pipeline MUST read and blend records across filtered/repo code (`HuggingFaceCode/stack-v3-train`, `HuggingFaceTB/stack-edu`, `common-pile/stackv2_edu_filtered`), code web/docs/architecture (including permissive-filtered `bigcode/the-stack-github-issues`), recent web/English prose (including `HuggingFaceFW/fineweb`, `HuggingFaceFW/finepdfs-edu` `finepdfs_edu_100BT`, and `allenai/dolma3_mix-6T-1025`), and math/logic/reasoning sources according to configured slice weights summing to 1.0

#### Scenario: WSD Annealing blend builds dedicated high-purity shards
- **WHEN** a WSD Annealing corpus build is executed over mocked or fixture shards or validated against the registry
- **THEN** the pipeline MUST assemble the high-purity anneal mixture (including permissive-filtered `bigcode/commitpackft`, `FayeZC/SkillMD-138K`, and `HuggingFaceTB/smoltalk2` configured with subset `"SFT"` and an approved Qwen3 split) into a separate anneal shard output with its own manifest and slice weights summing to 1.0

#### Scenario: Upstream official documentation sources carry accurate per-source licenses
- **WHEN** the registry defines upstream official documentation sources and references `upstream/official-docs` in pretrain or anneal blends
- **THEN** each upstream documentation source (including TypeScript, MDN, Rust/Cargo, Kubernetes, Python, RFCs, MCP spec, Agent Skills spec, Firecrawl docs, Node.js docs, Next.js docs, Docker docs, and LLVM docs) MUST carry its accurate individual license tag in the programmatic license lookup table

## ADDED Requirements

### Requirement: Commit-Diff and GitHub Issue Permissive Row-Level Ingestion
The Datatrove source streaming pipeline SHALL enforce row-level permissive SPDX filtering on `bigcode/commitpackft` and `bigcode/the-stack-github-issues`, and SHALL format `commitpackft` rows (`old_contents`, `new_contents`, `subject`/`message`) into unified text records preserving language and normalized license provenance.

#### Scenario: CommitPackFT rows filter by permissive license and format diff context
- **WHEN** `iter_source_records` streams `bigcode/commitpackft` fixture rows containing `old_contents`, `new_contents`, `subject`, `lang`, and mixed `license` values (`mit`, `apache-2.0`, `gpl-3.0`, missing)
- **THEN** only rows with permissive SPDX licenses MUST be yielded with formatted commit instruction and before/after file contents, normalized `lang`, `is_code=True`, and normalized license metadata, while copyleft or unlicensed rows MUST be dropped

#### Scenario: Stack GitHub issues rows filter by permissive repository license
- **WHEN** `iter_source_records` streams `bigcode/the-stack-github-issues` fixture rows with mixed repository `license` values (`mit`, `bsd-3-clause`, `gpl-3.0`, `unknown`)
- **THEN** only rows carrying permissive SPDX repository licenses MUST be yielded with `domain="code_docs"` metadata, while copyleft or unknown-license rows MUST be dropped

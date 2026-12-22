# pretrain-and-anneal-corpus Specification

## Purpose

Provides clean-license 2026 Base Pretraining and WSD Annealing corpus ingestion, weighted multi-source blending, M12 49,152-vocab tokenization, and per-token domain sidecar generation for packed training shards.

## Requirements

### Requirement: Multi-Crawl Essential-Web Taxonomy Ingestion
The Essential-Web reader SHALL support multi-crawl discovery across the 2013–2024 taxonomy rather than pinning to a single 2013 crawl directory, and SHALL allow filtering by taxonomy categories.

#### Scenario: Multi-crawl shard discovery spans configured crawls
- **WHEN** the Essential-Web reader is invoked without a single-file override
- **THEN** it MUST discover parquet shards across the configured multi-crawl 2013–2024 directories rather than restricting discovery to `CC-MAIN-2013-20`

#### Scenario: Taxonomy category filtering retains matching rows
- **WHEN** taxonomy category filters (such as STEM or reference slices) are specified on the Essential-Web reader
- **THEN** only documents matching the requested taxonomy categories MUST be yielded

### Requirement: Multi-Language Stack-v2 Ingestion with Unified SWH Authentication
The Stack-v2 ingestion pipeline SHALL support TypeScript as the anchor language alongside Python, Rust, Go, Java, C++, SQL, and Bash, and SHALL use consistent Software Heritage S3 authentication across both standalone and datatrove readers.

#### Scenario: Multi-language Stack-v2 records are tagged accurately
- **WHEN** Stack-v2 ingestion is configured for multiple languages including TypeScript, Python, Rust, Go, Java, C++, SQL, and Bash
- **THEN** every emitted record MUST carry the matching normalized language tag and pass permissive-license pre-filtering before content download

#### Scenario: Unified SWH S3 resolution uses authenticated credentials consistently
- **WHEN** AWS credentials are configured in the environment or an S3 client is injected
- **THEN** both the standalone Stack-v2 loader and the datatrove Stack-v2 reader MUST resolve Software Heritage blobs through the same authenticated client path without falling back to incompatible anonymous requests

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

### Requirement: Default M12 49,152-Vocab Tokenization
The corpus build driver SHALL default to the M12 49,152-vocabulary tokenizer rather than the legacy 32,768 vocabulary size and pack token IDs as `uint16`.

#### Scenario: Default tokenizer discovery prefers 49,152 vocabulary
- **WHEN** the corpus build driver resolves a default tokenizer without an explicit path override
- **THEN** it MUST prefer `vocab-49152.json` and train fallback sample tokenizers at vocabulary size `49152`

### Requirement: Per-Token Domain Sidecar Emission on Packed Shards
Packed shard writers SHALL emit a uint8 `.domains` sidecar alongside every `.bin` and `.bounds` shard and record the domain-to-ID mapping in `manifest.json`.

#### Scenario: Packed shard emits aligned bin, bounds, and domains files
- **WHEN** documents tagged with domain labels are tokenized and packed into shards
- **THEN** each emitted shard `part-XXXXX` MUST have `.bin`, `.bounds`, and `.domains` files of identical token length, and `manifest.json` MUST record the `domain_map` mapping domain names to uint8 IDs

#### Scenario: End-to-end sample slice passes decontamination and sidecar checks
- **WHEN** the end-to-end sample corpus build runs for both Base Pretraining and WSD Annealing slices
- **THEN** both output directories MUST contain valid `.bin`, `.bounds`, `.domains`, and `manifest.json` files with zero decontamination overlap against the blocklist

### Requirement: Stream-Partitioned Stage Extraction and Pre-Tokenization
The corpus build driver and Datatrove pipeline SHALL support combining `--stage {base,anneal,both}` with `--extract-raw` and `--pretokenize` to stream `BASE_PRETRAIN_BLEND` and `WSD_ANNEAL_BLEND` across parallel Datatrove tasks with license/quality filters, PII scrubbing, cross-source MinHash LSH deduplication, and default-on benchmark canary decontamination (`#498`), writing partitioned cleaned `.jsonl.gz` or Parquet files directly to local storage or Cloudflare R2 (`s3://`).

#### Scenario: Stage extraction streams blend records across parallel tasks to partitioned storage
- **WHEN** `--stage base --extract-raw --tasks 4 --out <uri>` (or `--stage anneal --extract-raw`) is invoked over fixture or remote sources
- **THEN** the pipeline MUST stream the configured stage blend through Datatrove parallel tasks without loading the full corpus into memory and emit partitioned raw `.jsonl` / `.jsonl.gz` files with a stage extraction `manifest.json`

#### Scenario: Stage pre-tokenization applies hygiene filters, MinHash dedup, and default-on canary decontamination
- **WHEN** `--stage base --pretokenize --out <uri>` (or `--stage anneal --pretokenize`) is invoked with default decontamination enabled
- **THEN** the pipeline MUST apply license filtering, text/syntax quality filtering, secret/PII scrubbing, cross-source MinHash LSH deduplication (when enabled), and default-on `#498` benchmark canary decontamination, emitting partitioned cleaned `.jsonl.gz` or Parquet files and recording `decontamination.zero_overlap_verified: true` in `manifest.json`

### Requirement: Explicit Upstream Official Documentation Ingestion or Renormalized Skip
The stage corpus pipeline SHALL NOT silently drop `upstream/official-docs` with an empty return. It SHALL either ingest staged official documentation snapshots from a configured local or R2 path with per-source licenses from `UPSTREAM_OFFICIAL_DOCS_LICENSES`, or accept `--skip-official-docs` to drop the source, renormalize remaining blend weights to `1.0`, and record the adjustment in `manifest.json`.

#### Scenario: Official documentation snapshots are ingested with per-source license provenance
- **WHEN** a stage build is invoked with `--official-docs-dir <path_or_r2_uri>` containing staged snapshot files (`.jsonl`, `.jsonl.gz`, `.md`, `.txt`, or `.parquet`) for upstream documentation sources such as `mcp-spec`, `agent-skills-spec`, or `rust-book`
- **THEN** `upstream/official-docs` MUST yield normalized records tagged with `domain="official_docs"` and the corresponding per-source license from `UPSTREAM_OFFICIAL_DOCS_LICENSES`

#### Scenario: Explicit skip flag renormalizes blend weights and logs manifest provenance
- **WHEN** a stage build is invoked with `--skip-official-docs` (and no official-docs snapshot directory)
- **THEN** the pipeline MUST drop `upstream/official-docs` from the active blend, renormalize all remaining source weights so they sum to `1.0` within `1e-6`, and record the skipped source and original/renormalized weights under `official_docs` / `blend_weights` in `manifest.json`

#### Scenario: Missing official docs without explicit skip fails fast
- **WHEN** a stage build runs without `--official-docs-dir` (and without offline `rows_by_source` fixtures for `official-docs`) and without `--skip-official-docs`
- **THEN** the pipeline MUST raise a descriptive error instructing the operator to pass either `--official-docs-dir <path>` or `--skip-official-docs` instead of silently returning zero records

### Requirement: Commit-Diff and GitHub Issue Permissive Row-Level Ingestion
The Datatrove source streaming pipeline SHALL enforce row-level permissive SPDX filtering on `bigcode/commitpackft` and `bigcode/the-stack-github-issues`, and SHALL format `commitpackft` rows (`old_contents`, `new_contents`, `subject`/`message`) into unified text records preserving language and normalized license provenance.

#### Scenario: CommitPackFT rows filter by permissive license and format diff context
- **WHEN** `iter_source_records` streams `bigcode/commitpackft` fixture rows containing `old_contents`, `new_contents`, `subject`, `lang`, and mixed `license` values (`mit`, `apache-2.0`, `gpl-3.0`, missing)
- **THEN** only rows with permissive SPDX licenses MUST be yielded with formatted commit instruction and before/after file contents, normalized `lang`, `is_code=True`, and normalized license metadata, while copyleft or unlicensed rows MUST be dropped

#### Scenario: Stack GitHub issues rows filter by permissive repository license
- **WHEN** `iter_source_records` streams `bigcode/the-stack-github-issues` fixture rows with mixed repository `license` values (`mit`, `bsd-3-clause`, `gpl-3.0`, `unknown`)
- **THEN** only rows carrying permissive SPDX repository licenses MUST be yielded with `domain="code_docs"` metadata, while copyleft or unknown-license rows MUST be dropped

### Requirement: Incremental source-subset extraction and atomic R2 delta manifest merge
The corpus pipeline MUST support `--only-sources` to extract, clean, and AST-FIM-pack a subset of sources into collision-free append-only delta shards, and atomically merge them into one or more local or fsspec/R2 stage manifests (`stage1-8k`, `stage2-32k`, `stage3-64k`) without mutating existing shards.

#### Scenario: Delta sources merged into existing 62.93B R2 stage manifests
- **WHEN** `scripts/build_corpus.py` runs with `--only-sources stack-github-issues,finepdfs-edu,official-docs` and a collision-free delta shard prefix (e.g., `delta-569-stage1-part-`) against an existing R2 or fsspec stage manifest containing `part-00000`
- **THEN** only the named sources are extracted and packed (with `is_permissive_spdx()`, secret scrubbing preserving `commitpack_new_offset`, cross-source MinHash dedup, and default-on `#498` canary decontamination), every delta shard is uploaded with `.bin`, `.bounds`, and `.domains` sidecars strictly before `manifest.json` is atomically replaced, each appended entry records `sha256`, `bounds_sha256`, `domains_sha256`, `bytes`, `size_bytes`, `n_tokens`, and `source` provenance, existing shard entries remain untouched, and top-level `has_domains`, `domain_map`, `fim_metadata`, `decontamination.zero_overlap_verified`, and rebalanced blend metadata are preserved

#### Scenario: Stage B delta merges into both stage2-32k and stage3-64k manifests
- **WHEN** Stage B delta shards (`commitpackft` and expanded `official-docs-anneal`) are published to both `stage2-32k` and `stage3-64k` target manifests
- **THEN** both target stage manifests MUST atomically append the collision-free delta shard entries with verified `.bin`, `.bounds`, and `.domains` checksums and record their respective `delta_merges` history entries without mutating existing baseline shards

#### Scenario: Unknown source name rejected before execution
- **WHEN** `--only-sources` includes a source name not present in the configured corpus registry
- **THEN** the pipeline fails fast with a descriptive validation error before writing or modifying any manifest

#### Scenario: Unprefixed shard name collision with different digest fails fast
- **WHEN** an atomic delta merge attempts to append a shard whose name already exists in the target manifest with a different `sha256` or `n_tokens`
- **THEN** the merge MUST raise a collision error without uploading conflicting payloads or modifying `manifest.json`

### Requirement: Per-stage token capping and source priority weighting for 0.1.0
The corpus pipeline MUST support per-stage token caps and source/domain priority weights so the lean `30B` `0.1.0` WSD slice prioritizes `stack-edu`, `official-docs`, `stack-github-issues`, `finepdfs-edu`, `commitpackft`, and `finemath`/`MegaMath` ahead of generic `fineweb-v1.4`.

#### Scenario: Stage token cap enforces priority order over generic web text
- **WHEN** a stage build specifies a token cap smaller than the total available tokens across all sources
- **THEN** higher-priority code, docs, issue, and math sources are retained up to their allocations before generic `fineweb-v1.4` fills remaining capacity, and the applied caps and weights are recorded in `manifest.json`

### Requirement: Automated Upstream Official Documentation Snapshot Staging
The corpus pipeline SHALL provide a portable snapshot stager for `UPSTREAM_OFFICIAL_DOCS` (including `nodejs-docs`, `nextjs-docs`, `docker-docs`, and `llvm-docs`) that extracts documentation subtrees from configured repositories or local mirrors, supports subset selection via `--only-doc-sources`, and writes normalized `.jsonl.gz` partitions with a `manifest.json` carrying per-source licenses from `UPSTREAM_OFFICIAL_DOCS_LICENSES` ready for `--official-docs-dir` ingestion.

#### Scenario: Staging the four new #569 documentation repositories emits licensed snapshots
- **WHEN** the official-docs stager is invoked with `--only-doc-sources nodejs-docs,nextjs-docs,docker-docs,llvm-docs` against local mirror fixtures or upstream git repositories
- **THEN** it MUST extract only documentation files from each selected repository, tag every emitted record with its `doc_source` name and exact license from `UPSTREAM_OFFICIAL_DOCS_LICENSES` (`mit`, `mit`, `apache-2.0`, `apache-2.0-with-llvm-exception`), and write a `manifest.json` accepted directly by `--official-docs-dir`

#### Scenario: Unknown official-docs source name fails fast
- **WHEN** `--only-doc-sources` contains a repository name not registered in `UPSTREAM_OFFICIAL_DOCS`
- **THEN** the stager MUST fail fast with a validation error listing valid `UPSTREAM_OFFICIAL_DOCS` names before cloning or writing output

### Requirement: Bounded-Cache Streaming Smoke Verification of Merged Stage Shards
The streaming shard loader SHALL provide a bounded-cache smoke verification entrypoint that validates merged R2/fsspec stage manifests (`stage1-8k`, `stage2-32k`, `stage3-64k`) by streaming sample batches with SHA-256 verification enabled and confirming `.bin`, `.bounds`, and `.domains` presence, exact token-length alignment, sidecar checksums, and `decontamination.zero_overlap_verified: true`.

#### Scenario: Merged stage manifest passes bounded-cache streaming and sidecar alignment verification
- **WHEN** smoke verification runs against a merged stage manifest (`stage1-8k`, `stage2-32k`, or `stage3-64k`) containing both baseline `part-XXXXX` shards and appended delta shards
- **THEN** it MUST stream at least one batch within the bounded shard cache (`max_cache_shards <= 2`), verify `.bin` `sha256`, `.bounds` `bounds_sha256`, and `.domains` `domains_sha256` digests, confirm `len(bin_tokens) == len(bounds_bytes) == len(domains_bytes)` for every verified shard, and confirm `has_domains: true` and `decontamination.zero_overlap_verified: true`

#### Scenario: Misaligned or missing sidecar fails smoke verification
- **WHEN** a shard in a merged manifest is missing its `.bounds` or `.domains` sidecar or has a byte length mismatch relative to its `uint16` `.bin` token count
- **THEN** smoke verification MUST fail with a descriptive error naming the offending shard and sidecar

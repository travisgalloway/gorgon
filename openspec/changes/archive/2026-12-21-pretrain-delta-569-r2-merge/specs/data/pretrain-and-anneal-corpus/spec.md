# Delta for pretrain-and-anneal-corpus

## ADDED Requirements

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

## MODIFIED Requirements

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

# Spec Delta

## ADDED Requirements

### Requirement: Incremental source-subset extraction and atomic R2 delta manifest merge
The corpus pipeline MUST support `--only-sources` to extract, clean, and AST-FIM-pack a comma-separated subset of sources and atomically append the resulting delta shards into existing R2 stage manifests (`stage1-8k`, `stage2-32k`, `stage3-64k`) without re-packing or mutating existing shards.

#### Scenario: Delta sources merged into existing 62.93B R2 stage manifests
- **WHEN** `scripts/build_corpus.py` runs with `--only-sources stack-github-issues,finepdfs-edu,commitpackft,official-docs` against an existing R2 stage manifest
- **THEN** only the named sources are extracted and packed, new shard entries are appended with SHA-256 checksums, existing shard entries remain untouched, and updated manifests are published atomically

#### Scenario: Unknown source name rejected before execution
- **WHEN** `--only-sources` includes a source name not present in the configured corpus registry
- **THEN** the pipeline fails fast with a descriptive validation error before writing or modifying any manifest

### Requirement: Per-stage token capping and source priority weighting for 0.1.0
The corpus pipeline MUST support per-stage token caps and source/domain priority weights so the lean `30B` `0.1.0` WSD slice prioritizes `stack-edu`, `official-docs`, `stack-github-issues`, `finepdfs-edu`, `commitpackft`, and `finemath`/`MegaMath` ahead of generic `fineweb-v1.4`.

#### Scenario: Stage token cap enforces priority order over generic web text
- **WHEN** a stage build specifies a token cap smaller than the total available tokens across all sources
- **THEN** higher-priority code, docs, issue, and math sources are retained up to their allocations before generic `fineweb-v1.4` fills remaining capacity, and the applied caps and weights are recorded in `manifest.json`

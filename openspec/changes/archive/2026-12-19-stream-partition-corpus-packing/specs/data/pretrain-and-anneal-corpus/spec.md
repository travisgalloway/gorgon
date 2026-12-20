## ADDED Requirements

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

# Proposal: Stream-Partitioned Stage Extraction, Bounded AST-FIM Packing, Official-Docs Ingestion, and Atomic R2 Manifest Publication

## Why

Production 2025–2026 Base Pretraining (`BASE_PRETRAIN_BLEND`) and WSD Annealing (`WSD_ANNEAL_BLEND`) corpus builds currently cannot scale to full token budgets (~50B+ tokens) on bounded-RAM pods or publish safely to Cloudflare R2: `scripts/build_corpus.py --stage` bypasses Datatrove parallel tasks, MinHash LSH dedup, and Rust `gorgon-tokenize pack`; `build_stage_shards` and `run_tokenization_packing` materialize entire corpora into Python lists (`kept_records`, `docs_list`, `doc_records`, `transformed_records`); `iter_source_records` silently returns zero records for `upstream/official-docs`; and packed shard manifests lack consistent per-shard byte sizes / SHA-256 checksums with strict manifest-last R2 publication ordering. Resolving these gaps now (#544) unblocks at-scale Stage A and Stage B shard generation on RunPod / SkyPilot without OOMs, silent blend skew, or partial shard visibility in `R2ShardStreamLoader`.

## What Changes

- **Wire `--stage {base,anneal,both}` with `--extract-raw`, `--pretokenize`, and `--tokenize-pack`** across `scripts/build_corpus.py` and `src/data/datatrove_pipeline.py` so `BASE_PRETRAIN_BLEND` and `WSD_ANNEAL_BLEND` stream through parallel Datatrove tasks with license/quality filtering, PII scrubbing, cross-source MinHash LSH dedup, and default-on `#498` benchmark canary decontamination into partitioned cleaned `.jsonl.gz` (or Parquet) files on local disk or Cloudflare R2 (`s3://`).
- **Refactor `run_tokenization_packing` and `build_stage_shards` to bounded-memory streaming chunked AST-FIM + Rust packing**: stream cleaned partitions in bounded chunks (eliminating full-corpus `kept_records`, `docs_list`, `doc_records`, and `transformed_records` list accumulation), apply deterministic per-chunk `ast_fim` with continuous global document indexing, invoke Rust `gorgon-tokenize pack` (or explicit `allow_fallback=True` offline Python packing), emit aligned uint8 `.domains` sidecars per shard, upload each completed shard immediately to R2 when targeting a remote URI, and reclaim chunk scratch storage immediately.
- **Implement explicit `upstream/official-docs` handling**: replace the silent `return` in `iter_source_records` with snapshot ingestion from a configured local or R2 path (`--official-docs-dir` / `official_docs_uri`, supporting `.jsonl`, `.jsonl.gz`, `.md`, `.txt`, and `.parquet` files tagged with `UPSTREAM_OFFICIAL_DOCS_LICENSES`) OR an explicit `--skip-official-docs` flag that renormalizes the remaining blend weights to sum to `1.0` and logs the weight adjustment in `manifest.json`; fail fast when neither snapshots nor `--skip-official-docs` is supplied.
- **Enforce atomic manifest-last R2 shard publication with per-shard integrity metadata**: record per-shard `sha256`, `bounds_sha256`, `domains_sha256`, `bytes`, `size_bytes`, and `n_tokens` alongside top-level `has_domains`, `domain_map`, `fim_metadata`, and `decontamination.zero_overlap_verified` in `manifest.json`, and publish `manifest.json` strictly last after all shard payload files (`.bin`, `.bounds`, `.domains`) succeed on R2 so `src/data/r2_shard_stream.py` never observes partial shard sets.
- **Add regression test coverage** in `tests/test_datatrove_pipeline.py` and `tests/test_tokenization_packing.py` verifying stage-wired extraction/pretokenization, bounded chunked AST-FIM packing, `.domains` alignment, official-docs snapshot ingestion and `--skip-official-docs` renormalization, and manifest-last R2 upload with SHA-256 verification.

### Scope & Non-Goals

- **In Scope (#544)**:
  - `scripts/build_corpus.py` CLI wiring and stage dispatch.
  - `src/data/datatrove_pipeline.py` stage extraction, pretokenization, bounded streaming chunked packing, official-docs ingestion/skip-renormalization, and atomic R2 shard publication.
  - `src/data/ast_fim.py` (only if a `doc_index_offset` parameter is needed on `apply_ast_fim_to_docs` for chunk-invariant deterministic seeding).
  - `src/data/shard.py` and `src/data/r2_sync.py` (helper reuse for per-shard SHA-256/byte sizing and manifest-last atomic upload).
  - Regression tests in `tests/test_datatrove_pipeline.py` and `tests/test_tokenization_packing.py`, plus `tests/test_import_guard.py` registration if any new portable module is added.
  - Living documentation updates (`docs/feature-matrix.md`, `docs/test-plan.md`, `docs/usage.md` if CLI flags change).
- **Non-Goals**:
  - Modifying the Rust `gorgon-tokenize` binary CLI or token shard binary format (`.bin` uint16 / `.bounds` uint8 / `.domains` uint8).
  - Live web crawling or scraping upstream official documentation sites at build time (ingestion reads pre-staged local/R2 snapshots only).
  - Adding new datasets or changing clean-license policy / hard-exclusion rules in `src/data/corpus_registry.py`.
  - Touching hardware backend modules (`src/model/cuda_*.py`, `src/model/mlx_*.py`) or breaking the single hardware seam.

## Capabilities

### New Capabilities
<!-- No new top-level capabilities required; all changes extend existing data pipeline capabilities. -->

### Modified Capabilities
- `data/pretrain-and-anneal-corpus`: Add stream-partitioned Datatrove stage extraction/pretokenization wiring (`--stage` + `--extract-raw`/`--pretokenize`), explicit `upstream/official-docs` snapshot ingestion vs. `--skip-official-docs` blend weight renormalization with manifest logging, and partitioned `.jsonl.gz`/Parquet output on local disk or R2.
- `data/ast-fim-packing`: Require bounded-memory streaming chunked AST-FIM + Rust `gorgon-tokenize pack` with chunk-invariant determinism, aligned `.domains` sidecar emission, immediate per-shard R2 upload and scratch reclamation, and atomic manifest-last R2 publication carrying per-shard `sha256`, `bytes`/`size_bytes`, `n_tokens`, `has_domains`, `fim_metadata`, and `decontamination.zero_overlap_verified`.

## Impact

- **Affected GitHub Issues**: `#544` (builds on `#418`, `#419`, `#420`, `#469`, `#490`, `#498`, `#543`).
- **Affected Code**: `scripts/build_corpus.py`, `src/data/datatrove_pipeline.py`, `src/data/ast_fim.py` (optional `doc_index_offset`), `src/data/shard.py`, `tests/test_datatrove_pipeline.py`, `tests/test_tokenization_packing.py`.
- **Downstream Consumers**: `src/data/r2_shard_stream.py` (`R2ShardStreamLoader` with `verify_checksums=True`), `src/data/loader.py` (`PackedLoader`), and `scripts/build_corpus.py` pod/cluster operators.
- **Architectural Invariants**: Strictly above the hardware seam (zero `mlx`/`torch`/`bitsandbytes` imports, verified by `tests/test_import_guard.py`); clean-license corpora only; backward-compatible default manifest keys (`size_bytes` preserved alongside `bytes`).

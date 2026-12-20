# Design: Stream-Partitioned Stage Extraction, Bounded AST-FIM Packing, Official-Docs Ingestion, and Atomic R2 Publication

## Context

See `proposal.md` for motivation and scope (#544). Current gaps observed in the codebase:
- `scripts/build_corpus.py`: `--stage {base,anneal,both}` short-circuits directly to `datatrove_pipeline.build_stage_shards(...)`, bypassing `--extract-raw`, `--pretokenize`, `--tokenize-pack`, Datatrove parallel tasks, MinHash LSH dedup, AST-FIM, Rust `gorgon-tokenize pack`, and R2 upload.
- `src/data/datatrove_pipeline.py`:
  - `build_stage_shards` accumulates the entire filtered corpus into `kept_records: List[Record]` and `token_docs`.
  - `run_tokenization_packing` accumulates the entire cleaned corpus into `docs_list`, `doc_records`, and `transformed_records` before invoking `gorgon-tokenize pack`, and only uploads the entire directory at the very end via `upload_dir`.
  - `iter_source_records` has `if spec.dataset == "upstream/official-docs": return`, silently dropping `upstream/official-docs` (2% of `BASE_PRETRAIN_BLEND`, 10% of `WSD_ANNEAL_BLEND`) without renormalizing weights or logging an adjustment.
  - `run_raw_extraction` is hardcoded to legacy `stack_v2` and `essential_web` readers rather than supporting `stage="base" | "anneal"`.
  - `run_pretokenization` consolidates everything into a single local `cleaned.jsonl` and holds `surviving_docs = []` in memory.
- `src/data/r2_shard_stream.py`: `R2ShardStreamLoader` reads `manifest.json` first and checks `entry.get("size_bytes")`, `entry.get("n_tokens")`, and `entry.get("sha256")` (with `verify_checksums=True`).

All modified modules sit strictly above the hardware seam (`src/model/interface.py`) and MUST NOT import `mlx`, `torch`, or `bitsandbytes`.

## Goals / Non-Goals

**Goals:**
- Unify `--stage {base,anneal,both}` with `--extract-raw`, `--pretokenize`, and `--tokenize-pack` so full 2025–2026 Stage A and Stage B corpora execute via parallel Datatrove tasks into partitioned `.jsonl.gz` or Parquet outputs on local disk or R2.
- Bound peak RAM and local scratch disk during `run_tokenization_packing` and `build_stage_shards` to a configurable chunk budget (`pack_chunk_docs` / `pack_chunk_bytes`).
- Guarantee explicit handling of `upstream/official-docs` via staged snapshot ingestion (`--official-docs-dir`) or explicit `--skip-official-docs` blend weight renormalization logged in `manifest.json`.
- Guarantee atomic manifest-last publication to R2 with per-shard `sha256`, `bounds_sha256`, `domains_sha256`, `bytes`, `size_bytes`, and `n_tokens`, plus top-level `has_domains`, `domain_map`, `fim_metadata`, and `decontamination.zero_overlap_verified`.

**Non-Goals:**
- Changing the Rust `gorgon-tokenize` binary or `.bin`/`.bounds`/`.domains` binary layouts.
- Live HTTP scraping of upstream docs websites.
- Modifying `R2ShardStreamLoader` read behavior (instead, we conform the producer manifest strictly to `R2ShardStreamLoader`'s existing contract while adding `bytes` alongside `size_bytes`).

## Architecture & Data Flow

```mermaid
flowchart LR
    subgraph StageA_B["Stage Blend Sources (BASE_PRETRAIN_BLEND / WSD_ANNEAL_BLEND)"]
        HF["HF Streaming Datasets\n(Stack-v3, Stack-Edu, FineWeb, FineMath, ...)"]
        OD["upstream/official-docs\n(--official-docs-dir OR --skip-official-docs)"]
    end

    subgraph Extract["1. --stage + --extract-raw (Parallel Datatrove)"]
        SBR["stage_blend_reader(stage, official_docs_uri, skip_official_docs)"]
        RAW["Partitioned Raw Output\n(raw/*.jsonl.gz or *.parquet + manifest.json)"]
    end

    subgraph Pretok["2. --stage + --pretokenize (Parallel Datatrove)"]
        FILT["License + Quality + CodeSyntax + Minified/Autogen\n+ SecretScrubber + Default-On #498 Canary Decontam"]
        DEDUP["4-Stage MinHash LSH Dedup"]
        CLEAN["Partitioned Cleaned Output\n(cleaned/*.jsonl.gz or *.parquet + manifest.json)"]
    end

    subgraph Pack["3. Bounded Streaming AST-FIM + Rust Packing"]
        CHUNK["Stream Partition Chunks\n(bounded by pack_chunk_docs / pack_chunk_bytes)"]
        FIM["apply_ast_fim_to_docs(..., doc_index_offset=global_idx)"]
        TOK["gorgon-tokenize pack --fim-mode off\n(or allow_fallback=True pack_sequences)"]
        DOM["emit_domains_from_bounds + SHA-256 + byte sizes"]
        UP["Immediate Per-Shard R2 Upload\n(.bin, .bounds, .domains) -> rm chunk scratch"]
    end

    subgraph Publish["4. Atomic Manifest-Last Publication"]
        MAN["upload_json_atomic(manifest.json)\n(LAST after all shards succeed)"]
        R2LOAD["R2ShardStreamLoader\n(verify_checksums=True)"]
    end

    HF --> SBR
    OD --> SBR
    SBR --> RAW --> FILT --> DEDUP --> CLEAN
    CLEAN --> CHUNK --> FIM --> TOK --> DOM --> UP
    UP -->|"all chunks done"| MAN --> R2LOAD
```

## Decisions

### 1. CLI & Stage Dispatch in `scripts/build_corpus.py`
- **Decision**: Support composing `--stage {base,anneal,both}` with `--extract-raw`, `--pretokenize`, and `--tokenize-pack` (as well as standalone `--stage` for backwards-compatible all-in-one local/sample runs). Add CLI flags:
  - `--official-docs-dir <path_or_uri>` (default `None`)
  - `--skip-official-docs` (boolean flag, default `False`)
  - `--output-format {jsonl.gz,parquet}` (default `jsonl.gz`) for partitioned raw/cleaned output
  - `--pack-chunk-docs <int>` (default `50000`) and `--pack-chunk-bytes <int>` (default `256 * 1024 * 1024`, i.e., 256 MiB) for bounded streaming packing
- **Rationale**: Keeps existing single-flag invocations (`--stage base --out ...`, `--extract-raw`, `--pretokenize`, `--tokenize-pack`) backward-compatible while enabling production multi-stage runs (`--stage base --extract-raw --tasks 64 --out s3://...`, `--stage base --pretokenize --from-raw s3://... --out s3://...`, `--stage base --tokenize-pack --from-cleaned s3://... --shards-out s3://... --fim-mode ast`).
- **Alternative Considered**: Creating a separate `scripts/build_stage_corpus.py`. Rejected because `scripts/build_corpus.py` is already the documented driver in `docs/usage.md`, `docs/infrastructure.md`, and tests.

### 2. Official-Docs Snapshot Ingestion vs. Explicit `--skip-official-docs` Renormalization
- **Decision**: Add helper `resolve_stage_blend(stage, *, official_docs_uri=None, skip_official_docs=False, rows_by_source=None)` in `src/data/datatrove_pipeline.py`:
  - Returns `(active_specs, blend_provenance_dict)`.
  - If `rows_by_source` is provided (offline unit tests), behave deterministically on provided fixture sources without requiring `--official-docs-dir` unless `official-docs` is explicitly requested without fixtures.
  - If `official_docs_uri` is provided, `iter_official_docs_records(official_docs_uri)` streams local or fsspec (`s3://`/`memory://`) snapshot files (`.jsonl`, `.jsonl.gz`, `.parquet`, `.md`, `.txt`), resolving each document's source name (from record metadata `source`/`doc_source` or parent directory/filename stem matching `UPSTREAM_OFFICIAL_DOCS_LICENSES`) and attaching `license=UPSTREAM_OFFICIAL_DOCS_LICENSES[src]`, `domain="official_docs"`, `is_code=False`.
  - If `skip_official_docs=True`, filter out specs where `spec.dataset == "upstream/official-docs"`, renormalize remaining weights (`w_new = w / sum_remaining`) so `sum(w_new) == 1.0`, and populate `blend_provenance_dict = {"official_docs": {"skipped": True, "reason": "explicit --skip-official-docs", "dropped_sources": [...], "original_weights": {...}, "renormalized_weights": {...}}}`.
  - If neither `official_docs_uri`, `skip_official_docs=True`, nor offline `rows_by_source` is supplied, raise `ValueError` immediately before starting Datatrove tasks.
- **Rationale**: Eliminates silent 2% (Stage A) / 10% (Stage B) blend skew while keeping air-gapped or pre-snapshot pod runs ergonomic via `--skip-official-docs`.

### 3. Partitioned Cleaned Output Without Full-Corpus `cleaned.jsonl` Consolidation
- **Decision**:
  - In `run_pretokenization` (and `stage` pretokenization), write partitioned cleaned files under `<out_uri>/cleaned/` (`.jsonl.gz` via `JsonlWriter` or `.parquet` via `ParquetWriter` when `output_format="parquet"`) and, when `dedup=True`, keep deduplicated partitions under `<out_uri>/dedup/deduplicated/`.
  - Avoid loading all surviving documents into a `surviving_docs = []` list; compute manifest statistics (`total_documents`, `total_volume_bytes`, `language_mix`, `source_breakdown`, `pii_scrubbing`, `prettier`, and streaming zero-overlap verification) in a single streaming pass over the partition files.
  - Maintain backward compatibility for small local runs when callers expect `cleaned.jsonl` by streaming partition lines into `cleaned.jsonl` only when `consolidate_single_file=True` (default `True` for legacy local non-stage calls, `False` for partitioned `--stage` / `s3://` runs).
  - Always enforce default-on `#498` canary decontamination (`default_canary_decontaminator()` merged with any explicit blocklist) and record `decontamination.zero_overlap_verified`.

### 4. Bounded-Memory Streaming Chunked AST-FIM + Rust Packing
- **Decision**:
  - Add an optional `doc_index_offset: int = 0` parameter to `apply_ast_fim_to_docs(...)` in `src/data/ast_fim.py` so chunk `k` starting at global document index `N` derives the exact same per-document PRNG (`_doc_rng(seed, doc_index_offset + local_idx)`) as an unchunked pass.
  - Refactor `run_tokenization_packing` in `src/data/datatrove_pipeline.py` to:
    1. Discover all input partition files across `cleaned_uri` (supporting single `.jsonl`, `.jsonl.gz`, `.parquet`, local directory, or remote `s3://`/`memory://` prefix containing `cleaned/` or `dedup/deduplicated/` partitions, as well as in-memory `docs` iterables).
    2. Stream records lazily via `_iter_cleaned_partition_records(...)` into bounded chunks capped by `pack_chunk_docs` (default `50_000`) and `pack_chunk_bytes` (default `256 MiB`). Never materialize `docs_list`, `doc_records`, or `transformed_records` across the full corpus.
    3. For each chunk:
       - Extract per-doc `domain_id_for(...)` into chunk-local `chunk_domains: List[int]`.
       - If `fim_mode == "ast"`, run `apply_ast_fim_to_docs(chunk_records, doc_index_offset=global_doc_idx, ...)` and accumulate counts into `total_ast_fim_stats`.
       - Pack the chunk inside an ephemeral `tempfile.TemporaryDirectory(prefix="gorgon_chunk_")`:
         - Rust path (`tok_bin` + `tok_json`): write chunk JSONL to `chunk_tmp/input.jsonl`, run `gorgon-tokenize pack --fim-mode off --fim-rate 0.0 ... --out chunk_tmp/shards`, then call `emit_domains_from_bounds(chunk_tmp/shards, chunk_domains)`.
         - Explicit offline fallback (`allow_fallback=True` without `tok_bin`): call `pack_sequences(..., doc_domains=chunk_domains)` into `chunk_tmp/shards`.
       - Renumber every emitted shard in `chunk_tmp/shards` to the global index `part-{global_shard_idx:05d}` (`.bin`, `.bounds`, `.domains`), compute `sha256` (`.bin`), `bounds_sha256` (`.bounds`), `domains_sha256` (`.domains`), `bytes` and `size_bytes` (`.bin` byte length), `n_sequences`, and `n_tokens`.
       - Immediately publish each shard's `.bin`, `.bounds`, and `.domains` files to `shards_out_uri` (via `fs.put_file` for remote URIs, or `shutil.move` for local destinations), then let `TemporaryDirectory` exit and immediately reclaim local chunk scratch disk and chunk Python lists.
    4. After all chunks complete, write `manifest.json` **strictly last** (via `upload_json_atomic` for remote URIs or atomic local write).
  - Refactor `build_stage_shards` to stream records in bounded chunks (eliminating `kept_records: List[Record]`) and delegate to the same bounded streaming packing & atomic manifest publication path (supporting `allow_fallback=True` for unit tests and Rust `gorgon-tokenize` when configured).
- **Rationale**: Peak memory is `O(chunk_bytes)` and peak local scratch disk is `O(chunk_bytes)` regardless of whether the corpus is 10 MB or 500 GB.
- **Trade-off**: Because each chunk flushes complete `seq_len` sequences independently, up to `seq_len - 1` trailing tokens at the end of a chunk are dropped (same semantics as `pack_sequences`'s partial tail drop). At 256 MiB chunks (~64M tokens) with `seq_len=8192`, tail loss is `< 0.013%`.

### 5. Atomic Manifest-Last Publication & Checksum Schema
- **Decision**: Every shard entry in `manifest.json` includes:
  ```json
  {
    "name": "part-00000",
    "n_sequences": 1024,
    "n_tokens": 8388608,
    "bytes": 16777216,
    "size_bytes": 16777216,
    "sha256": "<hex>",
    "bounds_sha256": "<hex>",
    "domains_sha256": "<hex>"
  }
  ```
  Top-level manifest fields always include `has_domains: true`, `domain_map`, `fim_metadata` (when AST-FIM is active), `decontamination` (including `zero_overlap_verified`), and `official_docs` / `blend_weights` (when stage blend provenance is present).
  For remote destinations (`s3://`, `memory://`), shard payloads are uploaded per-chunk via `fs.put_file`; `manifest.json` is NEVER uploaded until the final chunk succeeds, and is then written via `upload_json_atomic`.
- **Rationale**: `R2ShardStreamLoader` checks `manifest.json` first and reads `size_bytes`, `n_tokens`, and `sha256`; publishing `manifest.json` strictly last makes shard publication atomic from the reader's perspective and prevents partial shard sets on upload interruption.

## Risks / Trade-offs

- **[Risk] Tail-token drop on very small test chunks** → When unit tests set a tiny `pack_chunk_docs` (e.g., 4 docs) with a large `seq_len`, a chunk with `< seq_len` tokens would emit 0 sequences. **Mitigation**: Only flush a chunk to packing once it reaches the chunk doc/byte threshold AND (when streaming) tests/callers size `seq_len` appropriately; document the tail-drop bound and handle 0-shard chunks gracefully without advancing `global_shard_idx` or failing.
- **[Risk] Remote `s3://` partition discovery across `cleaned/` vs `dedup/deduplicated/`** → **Mitigation**: `_discover_cleaned_partitions(uri)` checks `dedup/deduplicated/` first if present and non-empty, then `cleaned/`, then root `*.jsonl*` / `*.parquet`, matching Datatrove's exact directory layout.
- **[Risk] Breaking existing `run_tokenization_packing` / `build_stage_shards` unit tests** → **Mitigation**: Preserve all existing function signatures and defaults (`allow_fallback`, `r2_upload`, `rows_by_source`, `size_bytes`, `total_token_count`), adding new parameters strictly as keyword-only with safe defaults.
- **[Risk] Importing hardware backends above the seam** → **Mitigation**: Keep all new/modified code in `src/data/` and `scripts/` strictly free of `mlx`/`torch`/`bitsandbytes` and run `pytest tests/test_import_guard.py` as part of the acceptance gate.

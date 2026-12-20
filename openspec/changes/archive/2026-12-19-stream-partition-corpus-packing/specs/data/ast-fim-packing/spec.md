## ADDED Requirements

### Requirement: Bounded-Memory Streaming Chunked AST-FIM Packing
The tokenization and shard packing pipeline SHALL stream cleaned partitions in bounded chunks rather than accumulating full-corpus document lists in memory. For each chunk, it SHALL apply deterministic AST-FIM with continuous global document indexing, pack via `gorgon-tokenize pack` (or explicit `allow_fallback=True` Python packing), emit aligned uint8 `.domains` sidecars per shard, and immediately reclaim local chunk scratch.

#### Scenario: Multi-chunk AST-FIM packing emits globally numbered shards with aligned domains and bounded scratch
- **WHEN** cleaned multi-partition documents are packed with `fim_mode="ast"` and a bounded chunk size (`pack_chunk_docs` or `pack_chunk_bytes`) smaller than the total corpus
- **THEN** the packer MUST emit sequentially numbered shards (`part-00000`, `part-00001`, ...), produce `.bin`, `.bounds`, and `.domains` files of identical token length for every shard, preserve exact `.domains` document-to-token alignment across chunk boundaries, and remove temporary per-chunk scratch directories after each chunk completes

#### Scenario: Chunked AST-FIM seeding is deterministic across runs
- **WHEN** the same multi-partition corpus is packed twice with identical `fim_mode="ast"`, `fim_rate`, `ast_node_rate`, `fim_seed`, and chunk budget
- **THEN** both runs MUST produce identical per-shard SHA-256 digests and identical aggregate `fim_metadata` counts

### Requirement: Atomic Manifest-Last R2 Shard Publication with Integrity Checksums
When publishing packed shards to Cloudflare R2 or any remote fsspec URI, the packer SHALL record per-shard `sha256`, `bounds_sha256`, `domains_sha256`, `bytes`, `size_bytes`, and `n_tokens` alongside top-level `has_domains`, `domain_map`, `fim_metadata`, and `decontamination.zero_overlap_verified` in `manifest.json`. It SHALL upload all shard payload files before publishing `manifest.json` strictly last.

#### Scenario: Shard payloads are uploaded strictly before manifest publication
- **WHEN** bounded streaming packing publishes multiple shards to a remote fsspec / R2 destination (`s3://` or `memory://`)
- **THEN** every shard's `.bin`, `.bounds`, and `.domains` files MUST be uploaded and completed before `manifest.json` is written to the destination URI, and local per-shard scratch files MUST be deleted after each shard upload

#### Scenario: Published manifest passes R2ShardStreamLoader SHA-256 verification
- **WHEN** `R2ShardStreamLoader` opens the published remote URI with `verify_checksums=True`
- **THEN** every shard entry in `manifest.json` MUST contain matching `sha256`, `bytes`, `size_bytes`, and `n_tokens` values, `has_domains` MUST be `True`, `fim_metadata` and `decontamination.zero_overlap_verified` MUST be recorded, and `R2ShardStreamLoader` MUST stream batches without checksum or missing-shard errors

#### Scenario: Mid-upload shard failure leaves remote manifest unpublished
- **WHEN** an upload error occurs while pushing a shard payload file to R2
- **THEN** the packer MUST propagate the error and MUST NOT write `manifest.json` to the destination URI

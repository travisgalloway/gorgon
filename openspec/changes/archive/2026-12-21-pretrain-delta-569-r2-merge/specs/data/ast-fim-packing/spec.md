# Delta for ast-fim-packing

## MODIFIED Requirements

### Requirement: Bounded-Memory Streaming Chunked AST-FIM Packing
The tokenization and shard packing pipeline SHALL stream cleaned partitions in bounded chunks, apply deterministic AST-FIM with continuous global document indexing, emit aligned uint8 `.domains` sidecars, support an optional collision-free `shard_prefix` (default `"part-"`) and `source` tag for append-only delta builds, and immediately reclaim chunk scratch.

#### Scenario: Multi-chunk AST-FIM packing emits globally numbered shards with aligned domains and bounded scratch
- **WHEN** cleaned multi-partition documents are packed with `fim_mode="ast"` and a bounded chunk size (`pack_chunk_docs` or `pack_chunk_bytes`) smaller than the total corpus
- **THEN** the packer MUST emit sequentially numbered shards (`part-00000`, `part-00001`, ...), produce `.bin`, `.bounds`, and `.domains` files of identical token length for every shard, preserve exact `.domains` document-to-token alignment across chunk boundaries, and remove temporary per-chunk scratch directories after each chunk completes

#### Scenario: Custom shard prefix emits collision-free append-only delta shards
- **WHEN** bounded streaming AST-FIM packing is invoked with `--shard-prefix delta-569-stage1-part-` (and optional source tag)
- **THEN** emitted shard payloads and `manifest.json` entries MUST be named `delta-569-stage1-part-00000`, `delta-569-stage1-part-00001`, ..., with aligned `.bin`, `.bounds`, and `.domains` files, SHA-256 digests, and `source` provenance recorded in `manifest.json`

#### Scenario: Invalid shard prefix containing path separators is rejected
- **WHEN** a caller supplies a `shard_prefix` containing `/`, `\`, or `..`
- **THEN** the packer MUST reject the prefix with a validation error before writing any files

#### Scenario: Chunked AST-FIM seeding is deterministic across runs
- **WHEN** the same multi-partition corpus is packed twice with identical `fim_mode="ast"`, `fim_rate`, `ast_node_rate`, `fim_seed`, `shard_prefix`, and chunk budget
- **THEN** both runs MUST produce identical per-shard SHA-256 digests and identical aggregate `fim_metadata` counts

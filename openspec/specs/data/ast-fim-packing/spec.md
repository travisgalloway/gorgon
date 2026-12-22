# ast-fim-packing Specification

## Purpose

Defines deterministic Tree-sitter AST-FIM (arXiv:2506.00204) code span masking mixed with UTF-8/line-level structural fallback cuts and integrated into shard packing manifests.

## Requirements

### Requirement: Deterministic Tree-sitter AST-FIM and structural fallback cuts
The AST-FIM transformer SHALL select code documents at the configured rate (default `0.50`) using a seeded deterministic PRNG and mask either a complete parse-error-free AST subtree (when a language grammar is available) or a line-level/structural span fallback, producing identical PSM/SPM FIM text across macOS and Linux.

#### Scenario: Supported language masks a complete AST node deterministically
- **WHEN** a TypeScript or Python source document is transformed twice with the same seed and `ast_rate=1.0` with `tree-sitter` installed
- **THEN** both runs MUST emit byte-identical FIM text whose middle span corresponds to a complete AST node (never splitting mid-statement or mid-token)

#### Scenario: Unavailable grammar falls back cleanly to structural line-level cuts
- **WHEN** an arbitrary language without an installed Tree-sitter grammar (such as Zig or Rust) is transformed with `fim_rate=1.0`
- **THEN** the transformer MUST fall back to deterministic line-level/character-boundary cuts without raising an import or parser error

### Requirement: Zero sub-token or UTF-8 mid-codepoint cut corruption
Every FIM cut boundary produced by the AST-FIM transformer MUST align to valid UTF-8 character boundaries and preserve exact round-trip reconstruction (`prefix + middle + suffix == original`) for both ASCII and multi-byte Unicode source files.

#### Scenario: Multi-byte Unicode source files preserve exact round-trip text
- **WHEN** a code file containing multi-byte UTF-8 characters (comments, strings, identifiers) is transformed into `<|fim_prefix|>`, `<|fim_suffix|>`, and `<|fim_middle|>`
- **THEN** concatenating the extracted prefix, middle, and suffix MUST equal the original source string verbatim with zero UTF-8 decoding errors

### Requirement: Deterministic shard packing integration and FIM manifest provenance
The shard packing pipeline SHALL support applying AST-FIM to code-tagged documents before tokenization and packing, producing byte-identical `.bin`, `.bounds`, and `.domains` shards for a fixed seed and recording FIM mode, rate, AST ratio, and seed in `manifest.json`. The `scripts/build_corpus.py` CLI SHALL accept `--fim-mode ast` (in addition to `psm`, `spm`, `joint`) and `--ast-node-rate` (default `0.70`), forwarding both to `run_tokenization_packing`.

#### Scenario: Repeated AST-FIM shard packing runs produce identical SHA-256 digests
- **WHEN** the same set of code and prose documents is packed twice with `fim_mode="ast"`, `fim_rate=0.50`, and `fim_seed=42`
- **THEN** both runs MUST produce identical shard SHA-256 checksums, leave non-code documents unmasked, and record `fim_mode`, `fim_rate`, `ast_node_rate`, and `fim_seed` in `manifest.json`

#### Scenario: `build_corpus.py` CLI exposes and forwards `--fim-mode ast` and `--ast-node-rate`
- **WHEN** `scripts/build_corpus.py` is invoked with `--tokenize-pack --fim-mode ast --ast-node-rate 0.75`
- **THEN** the CLI parser SHALL accept `ast` as a valid `--fim-mode` choice and forward `fim_mode="ast"` and `ast_node_rate=0.75` to `run_tokenization_packing`

### Requirement: Fail-fast tokenizer and binary validation in corpus packing
Corpus packing SHALL NOT silently fall back to `vocab-32768.json`, parity-fixture auto-training, or `ByteTokenizer`. `run_tokenization_packing` SHALL fail fast when `gorgon-tokenize` is missing, `tokenizer.json` is missing, or `vocab_size != 49152`, unless `allow_fallback=True` is explicitly passed for offline unit tests.

#### Scenario: Missing binary or tokenizer fails fast by default
- **WHEN** `run_tokenization_packing` is called with default `allow_fallback=False` and either `gorgon-tokenize` or `tokenizer.json` does not exist
- **THEN** it SHALL raise an actionable error instead of silently falling back to `ByteTokenizer`

#### Scenario: Mismatched vocab_size fails fast by default
- **WHEN** `run_tokenization_packing` is called with default `allow_fallback=False` and a tokenizer whose `vocab_size != 49152`
- **THEN** it SHALL raise a `ValueError` naming the observed `vocab_size` and the required `49152`

#### Scenario: Explicit offline fallback remains available for unit tests
- **WHEN** `run_tokenization_packing` is called with `allow_fallback=True` without `gorgon-tokenize`
- **THEN** it SHALL execute the offline Python packing path and emit valid `.bin`, `.bounds`, `.domains`, and `manifest.json` artifacts

#### Scenario: `find_default_tokenizer` never auto-trains or returns `vocab-32768.json`
- **WHEN** no 49,152-vocab `tokenizer.json` / `vocab-49152.json` exists in default search paths (even if `vocab-32768.json` or `gorgon-tokenize` exists)
- **THEN** `find_default_tokenizer()` SHALL return `None` without spawning a subprocess or returning `vocab-32768.json`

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

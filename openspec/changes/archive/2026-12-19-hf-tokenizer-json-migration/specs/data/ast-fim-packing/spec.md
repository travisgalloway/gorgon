## MODIFIED Requirements

### Requirement: Deterministic shard packing integration and FIM manifest provenance
The shard packing pipeline SHALL support applying AST-FIM to code-tagged documents before tokenization and packing, producing byte-identical `.bin`, `.bounds`, and `.domains` shards for a fixed seed and recording FIM mode, rate, AST ratio, and seed in `manifest.json`. The `scripts/build_corpus.py` CLI SHALL accept `--fim-mode ast` (in addition to `psm`, `spm`, `joint`) and `--ast-node-rate` (default `0.70`), forwarding both to `run_tokenization_packing`.

#### Scenario: Repeated AST-FIM shard packing runs produce identical SHA-256 digests
- **WHEN** the same set of code and prose documents is packed twice with `fim_mode="ast"`, `fim_rate=0.50`, and `fim_seed=42`
- **THEN** both runs MUST produce identical shard SHA-256 checksums, leave non-code documents unmasked, and record `fim_mode`, `fim_rate`, `ast_node_rate`, and `fim_seed` in `manifest.json`

#### Scenario: `build_corpus.py` CLI exposes and forwards `--fim-mode ast` and `--ast-node-rate`
- **WHEN** `scripts/build_corpus.py` is invoked with `--tokenize-pack --fim-mode ast --ast-node-rate 0.75`
- **THEN** the CLI parser SHALL accept `ast` as a valid `--fim-mode` choice and forward `fim_mode="ast"` and `ast_node_rate=0.75` to `run_tokenization_packing`

## ADDED Requirements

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

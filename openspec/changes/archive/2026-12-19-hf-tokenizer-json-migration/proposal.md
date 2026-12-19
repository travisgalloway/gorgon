# Proposal: Migrate `gorgon-tok` to HuggingFace `tokenizer.json`, Fix Pretokenizer Bugs, Reserve ChatML/Tool Tokens, and Remove Silent Fallbacks

## Why

`gorgon-tok` currently emits a custom legacy `v1` JSON artifact that cannot be loaded natively by HuggingFace `tokenizers`/`AutoTokenizer`, carries pretokenizer bugs that mangle single-quoted code strings (`'string'`, `'true'`, `'return'`) and attach leading spaces to digits, lacks reserved ChatML/reasoning/tool special tokens needed for SFT/RLVR and `gorgon-serve`, and uses an $O(V \cdot P)$ linear-scan BPE trainer that does not scale to 2–4 GB corpora. Simultaneously, `scripts/build_corpus.py` and `src/data/datatrove_pipeline.py` still harbor silent fallbacks (`vocab-32768.json`, auto-training on a tiny parity fixture, and silent `ByteTokenizer` fallback) and do not expose `--fim-mode ast` / `--ast-node-rate` on the CLI. Migrating now unblocks `#543`, `#545` (tokenizer evaluation including Picky BPE), and clean-license pretraining shard packing (`#544`/`#546`) with guaranteed Rust ↔ Python bit-identity across macOS, Linux, and Windows.

## What Changes

- **BREAKING (on-disk tokenizer artifact format):** Replace the custom `v1` `tokenizer.json` schema in `harness/crates/gorgon-tok` with standard HuggingFace `tokenizer.json` (version `"1.0"`, `Sequence([Split(Regex, behavior="Isolated"), ByteLevel(add_prefix_space=false, use_regex=false)])`, `decoders.ByteLevel()`, `AddedToken` special tokens, GPT-2 byte-level vocabulary + seeded 2/4/8/12/16-space `Ġ` merges at the top of `model.merges`) alongside a companion `tokenizer_config.json`.
- **Unified Rust & Python runtime engine:** Load standard HF `tokenizer.json` natively in Rust `harness/crates/gorgon-tok` (via the `tokenizers` crate with pure-Rust `fancy-regex` for 3-OS compatibility) and in Python (`src/data/tokenize.py::M12Tokenizer` / `AutoTokenizer`) so Rust and Python execute the exact same tokenization engine with bit-identical output across macOS, Linux, and Windows.
- **BREAKING (pretokenizer semantics — Option A):**
  - Drop the unconditional English contraction rule (`'(s|t|re|ve|m|ll|d)`), fixing single-quoted code strings (`'string'`, `'true'`, `'return'`).
  - Remove optional leading-space attachment on digits (`" 123"` -> `[" ", "1", "2", "3"]`), keeping unspaced single-digit `\p{N}`.
  - Include Unicode combining marks (`\p{M}`) in letter runs (` ?[\p{L}\p{M}]+`).
  - Preserve isolated `\n`/`\r`, non-lookahead horizontal indentation (`"    const"` -> `["    ", "const"]`), and seeded 2/4/8/12/16-space merges.
- **Reserved 16 special tokens (`vocab_size == 49152`):** Fix single-ID `AddedToken` entries for `<|endoftext|>` (ID 0, pretrain EOS), `<|fim_prefix|>`, `<|fim_middle|>`, `<|fim_suffix|>`, `<|fim_pad|>`, `<mask|>`, `<|repo_name|>`, `<|file_sep|>`, `<|im_start|>`, `<|im_end|>` (chat EOS in `tokenizer_config.json`), `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<tool_response>`, and `</tool_response>`.
- **Scalable BPE trainer + optional Picky BPE (`--picky-ios`):** Replace the $O(V \cdot P)$ linear-scan trainer in `harness/crates/gorgon-tok/src/trainer.rs` with a `rayon`-parallelized, `BinaryHeap`-backed BPE trainer capable of training on 2–4 GB corpora in minutes, and expose `--picky-ios <float>` (Picky BPE, `arXiv:2409.04599`) for the `#545` evaluation.
- **CLI wiring & fail-fast packing guards:**
  - Add `"ast"` to `--fim-mode` and add `--ast-node-rate` (default `0.70`) in `scripts/build_corpus.py`, forwarding both to `run_tokenization_packing`.
  - Remove `vocab-32768.json` and parity-fixture auto-train fallbacks from `scripts/build_corpus.py::find_default_tokenizer`.
  - Make `src/data/datatrove_pipeline.py::run_tokenization_packing` fail fast when `gorgon-tokenize` or `tokenizer.json` is missing or `vocab_size != 49152` (gated behind explicit `allow_fallback=False` for offline unit tests).
- **Documentation & golden checksums:** Update stale `≤3` digit-run references in `docs/design/13-code-model-moe.md` and `docs/design/README.md`, refresh `harness/crates/gorgon-tok/fixtures/golden-checksums.json`, and update `docs/feature-matrix.md` and `docs/test-plan.md`.

### Scope & Non-Goals

- **In scope (GitHub issue `#543`):** `harness/crates/gorgon-tok`, `harness/Cargo.toml`, `src/data/tokenize.py`, `src/data/datatrove_pipeline.py`, `scripts/build_corpus.py`, affected unit/integration tests, and design/tracking docs.
- **Non-goals:**
  - Running the multi-GB corpus sweep or selecting the final production Picky BPE IoS threshold (tracked in `#545`).
  - Changing the uint16 shard binary format (`.bin`/`.bounds`/`.domains`/`manifest.json`), Parquet V1 reader codecs (ZSTD remains out of scope), or SplitMix64 FIM math.
  - Modifying model architecture configs (`config/*.yaml`) or backend modules (`src/model/`).

## Capabilities

### New Capabilities

None — this change evolves existing tokenizer and AST-FIM packing capabilities in place.

### Modified Capabilities

- `harness/bpe-tokenizer-and-packer`: Migrates pretokenization to Option A (no contraction split, unspaced digits, `\p{M}` combining marks), migrates artifact format to standard HF `tokenizer.json` + `tokenizer_config.json` with 16 reserved special tokens (`vocab_size == 49152`), upgrades the trainer to a parallel heap-backed implementation with optional `--picky-ios`, and guarantees Rust ↔ Python bit-identity across macOS, Linux, and Windows.
- `data/ast-fim-packing`: Exposes `--fim-mode ast` and `--ast-node-rate` on `scripts/build_corpus.py`, removes silent legacy tokenizer/auto-train fallbacks in `find_default_tokenizer`, and enforces fail-fast binary/tokenizer/`vocab_size == 49152` validation in `run_tokenization_packing` (with explicit `allow_fallback=False` opt-in for offline tests).

## Impact

- **Rust workspace (`harness/`):** `harness/Cargo.toml` (add `tokenizers` workspace dependency with `default-features = false, features = ["fancy-regex"]`), `harness/crates/gorgon-tok/Cargo.toml`, `src/pretokenizer.rs`, `src/format.rs`, `src/bpe.rs`, `src/trainer.rs`, `src/tokenizer.rs`, `src/bin/gorgon-tokenize.rs`, `tests/golden_parity.rs`, and `fixtures/golden-checksums.json`. Must compile with `unsafe_code = "forbid"` and pass on macOS, Linux, and Windows.
- **Python data pipeline (portable above `src/model/interface.py`):** `src/data/tokenize.py` (`M12Tokenizer`, `load_m12_tokenizer`), `src/data/datatrove_pipeline.py` (`run_tokenization_packing`), `scripts/build_corpus.py` (`find_default_tokenizer`, CLI args). Zero `torch`/`mlx`/`bitsandbytes` imports (verified by `tests/test_import_guard.py`).
- **Tests:** `tests/test_tokenization_packing.py`, `tests/test_datatrove_pipeline.py`, `tests/test_ast_fim.py`, `tests/test_import_guard.py`, `harness/crates/gorgon-tok` unit & `golden_parity` tests.
- **Docs:** `docs/design/13-code-model-moe.md`, `docs/design/README.md`, `docs/feature-matrix.md`, `docs/test-plan.md`.

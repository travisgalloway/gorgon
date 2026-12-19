# Design: HF `tokenizer.json` Migration, Option A Pretokenizer, Scalable Trainer, and Fail-Fast Packing (`#543`)

## Context

See `proposal.md` for motivation and scope. Today `harness/crates/gorgon-tok` implements a custom `v1` JSON schema (`format.rs`), a hand-rolled pretokenizer (`pretokenizer.rs`), a custom BPE runtime (`bpe.rs`/`tokenizer.rs`), and an $O(V \cdot P)$ linear-scan trainer (`trainer.rs`). Meanwhile, Python (`src/data/tokenize.py`, `src/data/datatrove_pipeline.py`, `scripts/build_corpus.py`) either shells out to `gorgon-tokenize` or silently degrades to `ByteTokenizer` / `vocab-32768.json` / fixture auto-training.

Hard invariants that constrain this design:
- **3-OS cross-platform determinism:** `harness/crates/gorgon-tok` must compile with `unsafe_code = "forbid"` and produce bit-identical `tokenizer.json`, `tokenizer_config.json`, `manifest.json`, and shards on macOS, Linux, and Windows.
- **Single hardware seam:** `src/data/tokenize.py`, `src/data/datatrove_pipeline.py`, and `scripts/build_corpus.py` live above `src/model/interface.py` and MUST NEVER import `torch`, `mlx`, or `bitsandbytes` (`tests/test_import_guard.py`).
- **Shard/FIM compatibility:** Existing `uint16` shard packing (`packing.rs`), Parquet V1 reader (`parquet/`), and SplitMix64 FIM math (`fim.rs`, with `<|endoftext|>=0`, `<|fim_prefix|>=1`, `<|fim_middle|>=2`, `<|fim_suffix|>=3`) remain intact.

## Architecture Overview

```mermaid
flowchart LR
    subgraph Train["gorgon-tokenize train (Rust)"]
        CORPUS["Clean Corpus\n(Parquet/JSONL/Dir)"] --> PRE["Option A Pretokenizer\n(Non-lookahead Regex)"]
        PRE --> HEAP["Parallel BinaryHeap BPE Trainer\n+ Seeded 2/4/8/12/16-space merges\n+ Optional --picky-ios"]
        HEAP --> HFJSON["HF tokenizer.json (v1.0)\n+ tokenizer_config.json"]
    end

    subgraph Runtime["Unified HF Runtime Engine (Bit-Identical)"]
        HFJSON --> RUST["Rust gorgon-tok\n(tokenizers crate, fancy-regex)"]
        HFJSON --> PY["Python M12Tokenizer / AutoTokenizer\n(tokenizers.Tokenizer.from_file)"]
    end

    subgraph Pack["Corpus Packing (Fail-Fast)"]
        CLI["scripts/build_corpus.py\n--fim-mode {psm,spm,joint,ast}\n--ast-node-rate 0.70"] --> PIPE["src/data/datatrove_pipeline.py\nrun_tokenization_packing\n(allow_fallback=False)"]
        PIPE -->|"vocab_size == 49152"| RUST
        RUST --> SHARDS["uint16 part-*.bin\n+ .bounds + .domains + manifest.json"]
    end
```

## Goals / Non-Goals

**Goals:**
- Emit and load standard HuggingFace `tokenizer.json` (v1.0) + `tokenizer_config.json` from `gorgon-tok`.
- Guarantee bit-identical encoding and decoding between Rust `gorgon-tok` and Python `tokenizers`/`AutoTokenizer` across macOS, Linux, and Windows.
- Fix pretokenizer bugs via Option A non-lookahead regex (no contraction split, unspaced digits, `\p{M}` combining marks, isolated `\n`/`\r`, non-lookahead indentation).
- Reserve 16 fixed single-ID special tokens (`0..16`, `vocab_size == 49152` default) covering pretrain EOS, FIM, repo context, ChatML, reasoning, and tool calls.
- Upgrade the BPE trainer to $O((V + P) \log P)$ with `rayon` parallelism and optional Picky BPE (`--picky-ios`).
- Wire `--fim-mode ast` and `--ast-node-rate` in `scripts/build_corpus.py` and enforce fail-fast binary/tokenizer/`vocab_size == 49152` checks in `run_tokenization_packing`.

**Non-Goals:**
- Running the multi-GB `#545` corpus sweep or tuning the production `--picky-ios` value.
- Supporting backward-compatible loading of legacy `v1` `tokenizer.json` files (clean break per `#543`; golden checksums are refreshed).
- Adding C/C++ build dependencies (e.g., Oniguruma `onig`) that complicate Windows/macOS cross-platform builds.

## Decisions

### Decision 1: Pure-Rust `tokenizers` Crate (`default-features = false, features = ["fancy-regex"]`)
- **Choice:** Add `tokenizers = { version = "0.21", default-features = false, features = ["fancy-regex"] }` to `harness/Cargo.toml` and depend on it in `harness/crates/gorgon-tok/Cargo.toml`.
- **Rationale:** Disabling default features avoids the C `onig` (Oniguruma) native build dependency, keeping `cargo build` and `cargo test` 100% pure-Rust and painless across `ubuntu-latest`, `macos-latest`, and `windows-latest` CI runners while remaining identical to the Rust core backing Python's `tokenizers` wheel.
- **Alternatives considered:** Keeping a custom Rust BPE runtime and only serializing HF JSON was rejected because subtle differences in `AddedToken` matching, ByteLevel remapping, or Unicode regex semantics could cause silent Rust ↔ Python drift.

### Decision 2: Option A Non-Lookahead Pretokenizer Regex
- **Choice:** Standardize on the Option A non-lookahead regex pattern (parameterized by `digit_group`, default `1`):
  - For `digit_group == 1`:
    ```text
     ?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+|[\r\n]|[^\S\r\n]+
    ```
  - For general `digit_group >= 1`: replace `\p{N}` with `\p{N}{1,<digit_group>}`.
- **Rationale:**
  - Dropping `'(s|t|re|ve|m|ll|d)` fixes single-quoted code strings (`'string'` -> `["'", "string", "'"]`, `'true'` -> `["'", "true", "'"]`, `'return'` -> `["'", "return", "'"]`).
  - Removing ` ?` before `\p{N}` ensures `" 123"` splits into `[" ", "1", "2", "3"]`.
  - Adding `\p{M}` keeps combining diacritics attached to their base letter (`"cafe\u0301"` -> `["cafe\u0301"]`).
  - Placing ` ?[\p{L}\p{M}]+` and ` ?[^\s\p{L}\p{M}\p{N}]+` before `[^\S\r\n]+` isolates multi-space indentation without lookahead: on `"    const"`, position 0 is `' '` followed by `' '`, so the first four alternatives fail and `[^\S\r\n]+` consumes `"    "`, leaving `"const"` as the next token.
  - Because the regex uses zero lookahead/lookbehind, it executes in linear time with identical match boundaries in `regex`, `fancy-regex`, and HF `Split(Regex, behavior="Isolated")`.
- **Implementation:** Update `harness/crates/gorgon-tok/src/pretokenizer.rs` to use this exact regex (compiled via `regex::Regex` or `pretokenizer::OPTION_A_PATTERN`) so training pretokenization and HF `Split` pretokenization are guaranteed identical.

### Decision 3: Standard HF `tokenizer.json` Layout & 16 Special Tokens
- **Choice:** Emit HF `tokenizer.json` (schema version `"1.0"`) with:
  - `added_tokens`: 16 fixed single-ID `AddedToken` entries (`special: true`, `single_word: false`, `lstrip: false`, `rstrip: false`, `normalized: false`):
    | ID | Token | Role |
    |---:|---|---|
    | 0 | `<\|endoftext\|>` | Pretrain EOS / document separator (`eos_token_id` in `gorgon-tok` pack) |
    | 1 | `<\|fim_prefix\|>` | FIM prefix sentinel |
    | 2 | `<\|fim_middle\|>` | FIM middle sentinel |
    | 3 | `<\|fim_suffix\|>` | FIM suffix sentinel |
    | 4 | `<\|fim_pad\|>` | FIM pad sentinel |
    | 5 | `<mask\|>` | Mask sentinel |
    | 6 | `<\|repo_name\|>` | Repo-DAG header sentinel |
    | 7 | `<\|file_sep\|>` | Repo-DAG file separator |
    | 8 | `<\|im_start\|>` | ChatML turn start |
    | 9 | `<\|im_end\|>` | ChatML turn end (chat EOS in `tokenizer_config.json`) |
    | 10 | `<think>` | Reasoning trace start |
    | 11 | `</think>` | Reasoning trace end |
    | 12 | `<tool_call>` | Tool call block start |
    | 13 | `</tool_call>` | Tool call block end |
    | 14 | `<tool_response>` | Tool response block start |
    | 15 | `</tool_response>` | Tool response block end |
  - `pre_tokenizer`: `Sequence([Split(Regex(OPTION_A_PATTERN), behavior="Isolated", invert=false), ByteLevel(add_prefix_space=false, trim_offsets=true, use_regex=false)])`.
  - `decoder`: `ByteLevel(add_prefix_space=true, trim_offsets=true, use_regex=true)` (standard HF `decoders.ByteLevel()` matching `ByteLevel` pre-tokenizer).
  - `model`: `BPE` with `vocab` assigning IDs `0..16` to the 16 specials, IDs `16..272` to the 256 GPT-2 ByteLevel base characters (canonical `bytes_to_unicode()` order for bytes `0..=255`), and IDs `272..vocab_size` to merges in rank order; `merges` starts with the 5 seeded indentation merges (`"Ġ Ġ"`, `"ĠĠ ĠĠ"`, `"ĠĠĠĠ ĠĠĠĠ"`, `"ĠĠĠĠĠĠĠĠ ĠĠĠĠ"`, `"ĠĠĠĠĠĠĠĠ ĠĠĠĠĠĠĠĠ"`).
  - Companion `tokenizer_config.json` written next to `tokenizer.json` with `tokenizer_class: "PreTrainedTokenizerFast"`, `eos_token: "<|im_end|>"`, `bos_token: null`, `unk_token: null`, `pad_token: "<|endoftext|>"`, `clean_up_tokenization_spaces: false`, and `added_tokens_decoder` for all 16 specials.
- **Canonical serialization:** Serialize both JSON files with deterministic sorted keys (`BTreeMap` / alphabetical struct fields) and LF (`\n`) line endings so SHA-256 digests are bit-identical across macOS, Linux, and Windows.

### Decision 4: Parallel `BinaryHeap`-Backed BPE Trainer + Optional Picky BPE (`--picky-ios`)
- **Choice:** Replace the $O(V \cdot P)$ linear scan in `harness/crates/gorgon-tok/src/trainer.rs` with:
  1. **Parallel pretokenization & counting (`rayon`):** Map-reduce across document chunks to build a deterministic `Vec<(Vec<u32>, u64)>` word table sorted by raw bytes (ensuring identical word-ID assignment across thread counts and OSes).
  2. **Seeded space merges:** Apply the 5 seeded 2/4/8/12/16-space merges first, marking them (along with the 16 specials and 256 base bytes) as protected.
  3. **Max-heap with lazy invalidation:** Store `HeapEntry { count: u64, key: u64 }` in `std::collections::BinaryHeap` ordered by `(count, Reverse(key))` so pops are $O(\log P)$ with exact deterministic tie-breaking by smallest `(left << 32) | right`. Stale entries are discarded on pop when `entry.count != pair_counts[entry.key]`.
  4. **Incremental pair-count updates:** Maintain `pair_to_words: HashMap<u64, Vec<usize>>` (or compact `HashSet`/deduped index) and update only the words containing the merged pair, pushing updated pair counts onto the heap.
  5. **Optional Picky BPE (`--picky-ios <float>`, `arXiv:2409.04599`):** When `picky_ios: Option<f64>` is `Some(threshold)` (validated in `(0.0, 1.0]`):
     - Track per-token frequency `token_freq[id]` incrementally alongside `pair_counts`.
     - When merging `(a, b) -> new_id` with pair frequency $f(a, b)$, compute $\text{IoS}(a) = f(a, b) / f(a)$ and $\text{IoS}(b) = f(a, b) / f(b)$.
     - For either `a` or `b` that is **not protected** (i.e., `id >= base_offset + 5`) and has $\text{IoS} \ge \text{threshold}$, record it as a split/removed intermediate token (re-splitting remaining occurrences back into its constituent pair and freeing its vocab slot so the final vocabulary reaches `vocab_size` without dead intermediate tokens).
     - Note: To remain 100% compatible with standard HF `Model::BPE` inference, Picky BPE prunes under-used intermediate tokens during training by excluding pruned tokens from the final emitted merge list or re-assigning ranks cleanly so the exported HF `tokenizer.json` has exact `vocab_size` valid BPE merges (every merge references only existing parent tokens).
- **Alternatives considered:** Delegating training to HF `tokenizers::models::bpe::BpeTrainer` was considered, but HF's `BpeTrainer` does not support seeded 2/4/8/12/16-space merges at the top of `merges` or Picky BPE (`--picky-ios`) with deterministic tie-breaking. Our own parallel heap-backed trainer exports directly into standard HF `tokenizer.json` and gives full control over both.

### Decision 5: Python `M12Tokenizer`, CLI Wiring, and Fail-Fast Guards
- **Choice:**
  - `src/data/tokenize.py`:
    - Update `M12_TOKENIZER_CANDIDATES` to prefer `data/tokenizer/tokenizer.json`, `configs/tokenizer/tokenizer.json`, and `vocab-49152.json`.
    - In `M12Tokenizer` / `load_m12_tokenizer`, load `tokenizer.json` via `tokenizers.Tokenizer.from_file` (or directory via `tokenizer.json` inside it), validate `vocab_size <= M12_VOCAB_SIZE`, expose all 16 special tokens, and keep `tokenizers` / `transformers` lazily imported inside functions so `tests/test_import_guard.py` stays green.
  - `scripts/build_corpus.py`:
    - Update `--fim-mode` choices to `("psm", "spm", "joint", "ast")` and add `--ast-node-rate` (`type=float, default=0.70`), forwarding both to `dt.run_tokenization_packing` and `run_corpus_pipeline`.
    - In `find_default_tokenizer`, remove `vocab-32768.json`, `configs/tokenizer/vocab.json`, and the `swift/Fixtures/parity-corpus.jsonl` auto-train subprocess block. Search only 49,152-vocab `tokenizer.json` / `vocab-49152.json` paths and return `None` if absent.
  - `src/data/datatrove_pipeline.py::run_tokenization_packing`:
    - Add `allow_fallback: bool = False` keyword parameter.
    - When `allow_fallback=False` (default):
      - If `tok_bin` is `None` or does not exist -> raise `FileNotFoundError("gorgon-tokenize binary not found; build with `cd harness && cargo build --release -p gorgon-tok` or pass allow_fallback=True for offline tests")`.
      - If `tok_json` is `None` or does not exist -> raise `FileNotFoundError("tokenizer.json not found; pass --tokenizer <path> or allow_fallback=True for offline tests")`.
      - Inspect `tok_json` vocab size (reading HF `model.vocab` + `added_tokens` count without requiring `torch`/`mlx`): if `vocab_size != 49152` -> raise `ValueError(f"tokenizer {tok_json} has vocab_size={vocab_size}, expected 49152")`.
    - When `allow_fallback=True`: preserve the offline `ByteTokenizer` fallback path for unit tests that explicitly opt in.

## Risks / Trade-offs

- **[Risk] HF `tokenizers` crate version or feature mismatch with `unsafe_code = "forbid"`** → `unsafe_code = "forbid"` applies to workspace crates (`gorgon-tok`), not transitive dependencies, and `default-features = false, features = ["fancy-regex"]` avoids C `onig` compilation on Windows/macOS/Linux. Verify with `cargo clippy --workspace --all-targets -- -D warnings` and `cargo test --workspace`.
- **[Risk] Picky BPE token pruning could leave dangling parent references in `model.merges`** → Protect base 256 bytes, 16 specials, and 5 seeded space merges from removal, and emit only a topologically valid `model.vocab` + `model.merges` sequence where every merge's `(a, b)` exists in `vocab` before it is referenced.
- **[Risk] Existing offline Python unit tests call `run_tokenization_packing` with a nonexistent `tokenize_bin`** → Update those specific offline unit tests in `tests/test_tokenization_packing.py` and `tests/test_datatrove_pipeline.py` to pass `allow_fallback=True`, and add dedicated tests verifying default `allow_fallback=False` raises on missing binary, missing tokenizer, and `vocab_size != 49152`.
- **[Risk] Golden checksums change due to breaking format + pretokenizer migration** → Refresh `harness/crates/gorgon-tok/fixtures/golden-checksums.json` after verifying deterministic output and cross-engine Rust ↔ Python bit-identity.

## Migration Plan

1. Add `tokenizers` dependency to `harness/Cargo.toml` and `harness/crates/gorgon-tok/Cargo.toml`.
2. Implement Option A pretokenizer, HF `tokenizer.json` + `tokenizer_config.json` format/validation, parallel `BinaryHeap` trainer + `--picky-ios`, and `tokenizers`-backed `Tokenizer` runtime in `gorgon-tok`.
3. Update `gorgon-tokenize` CLI (`SPECIAL_TOKENS` 16 entries, `--picky-ios`, companion `tokenizer_config.json`) and refresh `golden-checksums.json` + Rust unit/parity tests.
4. Update Python `M12Tokenizer`, `scripts/build_corpus.py`, and `src/data/datatrove_pipeline.py` fail-fast guards + `--fim-mode ast` / `--ast-node-rate` wiring.
5. Add Rust ↔ Python bit-identity tests, CLI tests, and fail-fast tests; update `docs/design/13-code-model-moe.md`, `docs/design/README.md`, `docs/feature-matrix.md`, and `docs/test-plan.md`.
6. Run full acceptance gates (`cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, `pytest tests/test_import_guard.py tests/test_tokenization_packing.py tests/test_ast_fim.py tests/test_datatrove_pipeline.py`).

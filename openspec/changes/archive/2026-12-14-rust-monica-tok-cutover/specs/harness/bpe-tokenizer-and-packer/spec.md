# bpe-tokenizer-and-packer Specification

## Purpose

Provide a cross-platform Rust byte-level BPE tokenizer, pure-Rust Parquet reader, deterministic SplitMix64 FIM/SPM/joint document transformer, uint16 binary shard and repository-DAG packer, and `monica-tokenize` CLI (`train`, `encode`, `decode`, `pack`, `stats`) in `harness/crates/monica-tok` with bit-identical output across macOS, Linux, and Windows.

## ADDED Requirements

### Requirement: Code-oriented o200k-style pretokenization
The pretokenizer SHALL split UTF-8 text into byte pre-tokens using exact Unicode General Category classification (`\p{L}`, `\p{N}`, Unicode `White_Space`) with first-match-wins rules: case-insensitive English contractions (`'s|'t|'re|'ve|'m|'ll|'d`), optional leading ASCII space + letter run, optional leading space + digit run capped at `digit_group` (default `1`), optional leading space + symbol run, isolated single `\n`/`\r` newlines, and contiguous horizontal whitespace runs.

#### Scenario: Newlines and horizontal indentation runs are separated
- **WHEN** the pretokenizer processes `"  \n    const x = 1;"` with `digit_group = 1`
- **THEN** it SHALL produce the exact pre-token sequence `["  ", "\n", "    ", "const", " x", " =", " 1", ";"]`

#### Scenario: Digit runs are capped by digit_group and contractions split
- **WHEN** the pretokenizer processes `"1234567"` and `"it's"` with `digit_group = 1`
- **THEN** `"1234567"` SHALL split into seven single-digit pre-tokens `["1","2","3","4","5","6","7"]` and `"it's"` SHALL split into `["it", "'s"]`

#### Scenario: Non-positive digit_group is rejected
- **WHEN** pretokenization or format validation receives `digit_group <= 0`
- **THEN** it SHALL fail deterministically rather than entering an infinite loop

### Requirement: Deterministic byte-level BPE training, encoding, decoding, and v1 artifact validation
The tokenizer SHALL assign IDs positionally: specials `[0..N)` (`"<|endoftext|>"` at `0`), 256 base bytes `[N..N+256)`, and merges `[N+256..)`. Training SHALL seed 2/4/8/12/16-space merges and greedily merge the most frequent pair (ties broken by smallest `(left << 32) | right`). Encoding SHALL match specials longest-first and apply lowest-rank merges; decoding SHALL be lossless UTF-8. Loading `tokenizer.json` SHALL validate `version == 1`, `digit_group > 0`, EOS at `0`, and parent bounds.

#### Scenario: Training determinism and strict prefix invariant
- **WHEN** BPE training runs twice on the same corpus with `vocab_size = 2000`, and once with `vocab_size = special_count + 256 + half`
- **THEN** both 2000-vocab runs SHALL produce identical `merges`, and the smaller run's `merges` SHALL be an exact prefix of the larger run's `merges`

#### Scenario: Indentation vocabulary seeding and no composite newline tokens
- **WHEN** a tokenizer is trained with default settings
- **THEN** runs of 2, 4, 8, 12, and 16 spaces and single tabs SHALL each encode to 1 token, and no token in the vocabulary containing `\n` or `\r` SHALL decode to more than that single character

#### Scenario: Lossless UTF-8 round-trip with specials and Unicode
- **WHEN** text containing ASCII code, CJK, emoji, tabs, newlines, and embedded special tokens (`<|endoftext|>`, `<|fim_prefix|>`, `<|repo_name|>`, `<|file_sep|>`) is encoded and decoded
- **THEN** `decode(encode(text))` SHALL equal `text` verbatim

#### Scenario: Corrupt tokenizer.json artifacts are rejected with actionable errors
- **WHEN** a `tokenizer.json` with unsupported `version`, `digit_group <= 0`, `special_tokens[0] != "<|endoftext|>"`, non-pair merge, or out-of-range parent ID is loaded
- **THEN** validation SHALL return a structured error instead of panicking

### Requirement: Pure-Rust minimal Parquet string-column reader
The Parquet reader SHALL read a flat, non-repeated `BYTE_ARRAY` string column (default `"text"`) from `UNCOMPRESSED` or `SNAPPY` Parquet files (`DATA_PAGE` V1, `DICTIONARY_PAGE`, `PLAIN`/`PLAIN_DICTIONARY`/`RLE_DICTIONARY`), resetting the dictionary per row group, skipping nulls while counting `nulls_skipped`, and keeping empty strings. Unsupported codecs (`ZSTD`), unsupported pages/encodings, nested/repeated schemas, missing columns, and corrupted inputs SHALL return actionable errors.

#### Scenario: Snappy dictionary-encoded Parquet with nulls
- **WHEN** reading `parquet-snappy-dict.parquet`
- **THEN** it SHALL return values `["a", "", "ccc", "a", ""]` and `nulls_skipped == 2`

#### Scenario: Multi-row-group PLAIN multipage Parquet
- **WHEN** reading `parquet-plain-multipage.parquet`
- **THEN** it SHALL return all 24 documents in row-group and page order with `nulls_skipped == 0`

#### Scenario: ZSTD codec and corrupted files are rejected cleanly
- **WHEN** reading `parquet-zstd.parquet` or truncated/corrupted Parquet inputs
- **THEN** reading `parquet-zstd.parquet` SHALL return an error naming both `"ZSTD"` and `"snappy"`, and corrupted inputs SHALL return structured errors without panicking

### Requirement: Deterministic integer-only SplitMix64 FIM transform (PSM, SPM, Joint, Off)
The FIM transformer SHALL use wrapping 64-bit `SplitMix64` seeded per document via Weyl mixing and integer basis-point rates (`0..=10000`) with zero floats. It SHALL skip documents shorter than 3 UTF-8 bytes or containing special tokens, sample prefix cuts via the 8th order statistic of 9 draws (Beta(8, 2)) with 10% empty suffix, snap byte offsets forward to UTF-8 scalar boundaries, and emit `psm`, `spm`, or 50/50 `joint` frames. Mode `off` or rate `0` SHALL be an exact no-op.

#### Scenario: SplitMix64 matches published known-answer vector
- **WHEN** `SplitMix64::new(0)` produces its first three outputs
- **THEN** they SHALL equal `0xE220_A839_7B1D_CDAF`, `0x6E78_9E6A_A1B9_65F4`, and `0x06C4_5D18_8009_454F`

#### Scenario: PSM, SPM, and Joint frames reassemble losslessly across Unicode
- **WHEN** FIM transforms ASCII and multi-byte UTF-8 documents under `psm`, `spm`, and `joint` modes at `rate_basis_points = 10000`
- **THEN** each frame SHALL contain each sentinel exactly once in mode order and `decode(prefix) + decode(middle) + decode(suffix)` SHALL equal the original document

#### Scenario: Rate 0 and mode off are exact no-ops
- **WHEN** FIM runs with `rate_basis_points == 0` or `mode == off`
- **THEN** the output token stream SHALL be identical to plain `encode(document)` with `transformed == 0`

### Requirement: uint16 shard packing and repository-DAG context packing
The packer SHALL write `part-NNNNN.bin` (little-endian `u16`), `part-NNNNN.bounds` (`u8` start flags), and `manifest.json` (`seq_len`, `dtype: "uint16"`, `tokenizer`, `n_documents`, `n_sequences`, `n_tokens`, `shards[]`), dropping trailing partial sequences, validating uint16 bounds and `chunk_align`, and packing multi-file `RepoProject` manifests with `<|repo_name|>`/`<|file_sep|>` delimiters and `.bounds = 1` ONLY at repository start.

#### Scenario: Standard packing emits valid uint16 shards and manifest
- **WHEN** packing tokenized documents with `seq_len = 16` and `shard_size_mb = 1`
- **THEN** `part-00000.bin` SHALL have length `n_tokens * 2`, `part-00000.bounds` SHALL have length `n_tokens`, `n_tokens % 16 == 0`, and `manifest.json` SHALL record exact counts and shard list

#### Scenario: Repository-DAG packing suppresses internal file boundaries
- **WHEN** packing a multi-file repository manifest
- **THEN** the packed stream SHALL begin with `<|repo_name|>` at index 0 with `bounds[0] == 1`, contain `<|file_sep|>` for every file, and have `bounds[pos] == 0` at every internal token including every `<|file_sep|>` position

### Requirement: `monica-tokenize` CLI subcommands and cross-platform determinism
The `monica-tokenize` binary SHALL implement `train`, `encode`, `decode`, `pack`, and `stats` with flags and stdout/stderr output compatible with existing Python callers. Generated JSON files (`tokenizer.json`, `manifest.json`) SHALL use sorted keys and LF (`\n`) line endings on all OSes, and directory traversal SHALL sort POSIX-normalized paths deterministically with Parquet-wins precedence.

#### Scenario: Cross-OS bit-identical train and pack outputs
- **WHEN** `monica-tokenize train` and `monica-tokenize pack` (both FIM off and `--fim-rate 0.5 --fim-seed 1234` across `psm`, `spm`, `joint`) run on `fixtures/parity-corpus.jsonl` on macOS, Linux, and Windows
- **THEN** the resulting `tokenizer.json`, `manifest.json`, `part-*.bin`, and `part-*.bounds` files SHALL be bit-identical across all three operating systems

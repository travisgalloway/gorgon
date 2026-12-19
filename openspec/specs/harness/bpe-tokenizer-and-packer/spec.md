# bpe-tokenizer-and-packer Specification

## Purpose

Provide a cross-platform Rust byte-level BPE tokenizer, pure-Rust Parquet reader, deterministic SplitMix64 FIM/SPM/joint document transformer, uint16 binary shard and repository-DAG packer, and `gorgon-tokenize` CLI (`train`, `encode`, `decode`, `pack`, `stats`) in `harness/crates/gorgon-tok` with bit-identical output across macOS, Linux, and Windows.

## Requirements

### Requirement: Option A non-lookahead code pretokenization
The pretokenizer SHALL split UTF-8 text using non-lookahead Unicode rules (`\p{L}`, `\p{M}`, `\p{N}`, Unicode `White_Space`): optional leading ASCII space + letter/combining-mark run, unspaced digit run capped at `digit_group` (default `1`), optional leading ASCII space + symbol run, isolated single `\n`/`\r`, and contiguous horizontal whitespace runs. It SHALL NOT apply unconditional English contraction splitting.

#### Scenario: Single-quoted code strings are not mangled by contraction rules
- **WHEN** the pretokenizer processes `"'string'"`, `"'true'"`, and `"'return'"`
- **THEN** it SHALL emit `["'", "string", "'"]`, `["'", "true", "'"]`, and `["'", "return", "'"]` respectively

#### Scenario: Digits are unspaced and capped by digit_group
- **WHEN** the pretokenizer processes `" 123"` and `"1234567"` with `digit_group = 1`
- **THEN** `" 123"` SHALL split into `[" ", "1", "2", "3"]` and `"1234567"` SHALL split into `["1", "2", "3", "4", "5", "6", "7"]`

#### Scenario: Newlines, horizontal indentation, and Unicode combining marks are preserved
- **WHEN** the pretokenizer processes `"  \n    const x = 1;"` and `"cafe\u0301"` with `digit_group = 1`
- **THEN** `"  \n    const x = 1;"` SHALL emit `["  ", "\n", "    ", "const", " x", " =", " ", "1", ";"]`, `"    const"` SHALL emit `["    ", "const"]`, and `"cafe\u0301"` SHALL stay a single pre-token `["cafe\u0301"]`

#### Scenario: Non-positive digit_group is rejected
- **WHEN** pretokenization or format validation receives `digit_group <= 0`
- **THEN** it SHALL fail deterministically rather than entering an infinite loop

### Requirement: Standard HuggingFace tokenizer.json and 16 reserved special tokens
The tokenizer SHALL emit and load standard HuggingFace `tokenizer.json` (v1.0, `Sequence([Split(Regex, behavior="Isolated"), ByteLevel(add_prefix_space=false, use_regex=false)])`, `decoders.ByteLevel()`, seeded 2/4/8/12/16-space `Ġ` merges) and `tokenizer_config.json`. Sixteen special tokens SHALL be reserved as fixed single-ID `AddedToken` entries at IDs `0..16` (`<|endoftext|>` at `0`, `<|im_end|>` as chat EOS), with default `vocab_size == 49152`, and corrupt or out-of-range (`> 65536`) artifacts SHALL be rejected.

#### Scenario: Rust and Python load the same HF tokenizer.json with bit-identical output
- **WHEN** a tokenizer trained by `gorgon-tokenize train` is loaded in both Rust `gorgon-tok` and Python (`tokenizers.Tokenizer.from_file` / `M12Tokenizer` / `AutoTokenizer`)
- **THEN** both engines SHALL produce identical token IDs and decoded UTF-8 strings across code, prose, indentation, digits, Unicode combining marks, and all 16 special tokens

#### Scenario: All 16 special tokens encode and decode as fixed single IDs
- **WHEN** each of `<|endoftext|>`, `<|fim_prefix|>`, `<|fim_middle|>`, `<|fim_suffix|>`, `<|fim_pad|>`, `<mask|>`, `<|repo_name|>`, `<|file_sep|>`, `<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<tool_response>`, and `</tool_response>` is encoded individually or embedded in text
- **THEN** each SHALL map to its fixed single ID in `0..16`, `decode(encode(text))` SHALL equal `text` verbatim, and `tokenizer_config.json` SHALL set `eos_token` to `"<|im_end|>"`

#### Scenario: Corrupt tokenizer.json artifacts are rejected with actionable errors
- **WHEN** a malformed `tokenizer.json`, an artifact missing `<|endoftext|>` at ID 0, or an artifact with `vocab_size > 65536` is loaded
- **THEN** validation SHALL return a structured error instead of panicking

### Requirement: Parallel heap-backed BPE training and optional Picky BPE
BPE training SHALL use a parallel heap-backed algorithm with deterministic tie-breaking by smallest `(left << 32) | right`, seeding 2/4/8/12/16-space merges at the top of `model.merges` and preventing composite `\n`/`\r` tokens. Training SHALL support optional Picky BPE (`--picky-ios <float>`, `arXiv:2409.04599`) while protecting special tokens, base 256 bytes, and seeded space merges.

#### Scenario: Training determinism, seeded indentation, and no composite newline tokens
- **WHEN** BPE training runs twice on the same corpus with the same `--vocab-size`
- **THEN** both runs SHALL produce bit-identical `tokenizer.json` and `tokenizer_config.json`, runs of 2, 4, 8, 12, and 16 spaces and single tabs SHALL each encode to 1 token, and no token containing `\n` or `\r` SHALL decode to more than that single character

#### Scenario: Picky BPE validates IoS threshold and protects base and special tokens
- **WHEN** `gorgon-tokenize train` is invoked with `--picky-ios 0.9` versus out-of-range values (`<= 0`, `> 1`, `NaN`, `inf`)
- **THEN** `--picky-ios 0.9` SHALL produce a valid deterministic `tokenizer.json` with all 16 specials, 256 base bytes, and seeded space merges intact, and out-of-range values SHALL fail with an actionable error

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

### Requirement: `gorgon-tokenize` CLI subcommands and cross-platform determinism
The `gorgon-tokenize` binary SHALL implement `train` (including optional `--picky-ios <float>`), `encode`, `decode`, `pack`, and `stats` with flags and stdout/stderr output compatible with Python callers. Generated JSON files (`tokenizer.json`, `tokenizer_config.json`, `manifest.json`) SHALL use canonical sorted keys and LF (`\n`) line endings on macOS, Linux, and Windows, and directory traversal SHALL sort POSIX-normalized paths deterministically with Parquet-wins precedence.

#### Scenario: Cross-OS bit-identical train and pack outputs
- **WHEN** `gorgon-tokenize train` and `gorgon-tokenize pack` (both FIM off and `--fim-rate 0.5 --fim-seed 1234` across `psm`, `spm`, `joint`) run on `fixtures/parity-corpus.jsonl` on macOS, Linux, and Windows
- **THEN** the resulting `tokenizer.json`, `tokenizer_config.json`, `manifest.json`, `part-*.bin`, and `part-*.bounds` files SHALL be bit-identical across all three operating systems

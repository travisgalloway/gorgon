# Rust BPE Tokenizer & Shard Packer (`gorgon-tok` / `gorgon-tokenize`) — Operator & Developer Workflows

[← Usage Guide](../usage.md) | [Rust Harness Foundation](rust-harness-foundation.md) | [Rust Agent & CLI Runbook](rust-agent-cli.md) | [Design Spec](../design/20-cross-platform-harness.md) | [Feature Matrix](../feature-matrix.md) | [Test Plan](../test-plan.md)

This runbook covers operator and developer workflows for **`gorgon-tok`** (`harness/crates/gorgon-tok/`) and its cross-platform **`gorgon-tokenize`** CLI binary (`train`, `encode`, `decode`, `pack`, `stats`).

`gorgon-tok` replaces the retired Swift `GorgonTokenizer` package with a pure-Rust (`#![forbid(unsafe_code)]`) byte-level BPE tokenizer, Snappy/uncompressed Parquet reader, integer-only SplitMix64 FIM transformer, and `uint16` shard / repository-DAG packer that produces **bit-identical outputs across macOS, Linux, and Windows**.

```mermaid
flowchart LR
    Input["Corpus Inputs\n.parquet (Snappy/Uncompressed)\n.jsonl · .txt · Directory\n--repo-manifest (RepoProject)"]
    CLI["gorgon-tokenize\n(harness/crates/gorgon-tok)"]
    Tok["tokenizer.json (HF v1.0)\n+ tokenizer_config.json\nsorted-key LF JSON"]
    Shards["Packed Shards\npart-NNNNN.bin (u16 LE)\npart-NNNNN.bounds (u8)\nmanifest.json (LF JSON)"]
    Consumers["Downstream Consumers\nPython Training/Tests · swift/engine (gorgon-generate)"]

    Input -->|"train"| CLI
    CLI --> Tok
    Input -->|"pack (+ optional FIM / repo-DAG)"| CLI
    Tok --> CLI
    CLI --> Shards
    Tok -.->|"encode / decode / stats"| Consumers
    Shards --> Consumers
```

---

## Workflow 1: Building & Running `gorgon-tokenize` (macOS / Linux / Windows)

### Goal / When to use
Build the native release binary for local corpus preparation, Python differential tests, or `swift/engine` (`gorgon-generate`) invocation on any supported OS.

### Prerequisites
- Stable Rust toolchain (`rustup` with `cargo`, `rustfmt`, `clippy`).

### Step-by-step workflow

Run from the `harness/` directory (identical commands on macOS, Linux, and Windows PowerShell/cmd):

```bash
cd harness

# Build the optimized release binary
cargo build --release -p gorgon-tok
```

Binary path after building:
- **macOS / Linux:** `harness/target/release/gorgon-tokenize`
- **Windows:** `harness\target\release\gorgon-tokenize.exe`

Verify the binary responds:

```bash
# macOS / Linux
./target/release/gorgon-tokenize encode --help 2>&1 || true

# Or run directly via Cargo without manual path resolution
cargo run --release -p gorgon-tok --bin gorgon-tokenize -- --help
```

> **Tip:** Python scripts/tests and `swift/engine` (`gorgon-generate`) auto-discover `harness/target/release/gorgon-tokenize[.exe]` (falling back to `harness/target/debug/gorgon-tokenize[.exe]`, `GORGON_TOKENIZE`, or `PATH`).

---

## Workflow 2: Training, Encoding, Decoding & Corpus Stats

### Goal / When to use
Train a deterministic code-oriented 49,152-vocab byte-level BPE tokenizer emitting standard HuggingFace `tokenizer.json` (`version: "1.0"`, GPT-2 `ByteLevel`, Option A non-lookahead pretokenizer) and companion `tokenizer_config.json` (`<|im_end|>` chat EOS), inspect tokenizations via CLI or pipes, and measure compression (`bytes/token`) across languages.

### Reserved vocabulary layout
`gorgon-tokenize train` assigns token IDs positionally:
- **`0..16` (16 special tokens):** `<|endoftext|>` (`0`, pretrain EOS), `<|fim_prefix|>` (`1`), `<|fim_middle|>` (`2`), `<|fim_suffix|>` (`3`), `<|fim_pad|>` (`4`), `<mask|>` (`5`), `<|repo_name|>` (`6`), `<|file_sep|>` (`7`), `<|im_start|>` (`8`), `<|im_end|>` (`9`, chat EOS), `<think>` (`10`), `</think>` (`11`), `<tool_call>` (`12`), `</tool_call>` (`13`), `<tool_response>` (`14`), `</tool_response>` (`15`).
- **`16..272`:** 256 base bytes (GPT-2 `ByteLevel` alphabet).
- **`272..vocab_size`:** Learned BPE merges (seeded with 2/4/8/12/16-space `Ġ` indentation merges; no composite `\n`/`\r` tokens; Option A single-digit pretokenizer with `digit_group = 1`).

### 2a. Train a tokenizer (`train`)

```bash
harness/target/release/gorgon-tokenize train \
  --in harness/crates/gorgon-tok/fixtures/parity-corpus.jsonl \
  --out data/tokenizer.json \
  --vocab-size 49152
```

| Flag | Default | Notes |
|---|---|---|
| `--in <corpus>` | *required* | `.parquet` (`"text"` column), `.jsonl` (`"text"` field), plain text file, or directory (walks `.ts`, `.tsx`, `.js`, `.jsx`, `.py`, `.txt`, `.md`, `.json`, `.swift`, `.parquet` in sorted POSIX path order; Parquet files take precedence if present in a directory). |
| `--out <tokenizer.json>` | *required* | Writes canonical sorted-key LF HuggingFace `tokenizer.json` (`version: "1.0"`) plus sibling `tokenizer_config.json` (`eos_token: "<\|im_end\|>"`). |
| `--vocab-size <N>` | `49152` | Must be in `272..=65536` (`16 specials + 256 base bytes` minimum; `uint16` ceiling). |
| `--picky-ios <float>` | *off* | Optional Picky BPE IoS merge-pruning threshold in `(0.0, 1.0]`. |

Expected stdout:
```text
trained 49152 tokens (48880 merges, 16 special) -> data/tokenizer.json
```

### 2b. Encode & decode (`encode`, `decode`)

```bash
# Space-separated token IDs from stdin
printf 'fn main() {}\n' | harness/target/release/gorgon-tokenize encode \
  --tokenizer data/tokenizer.json

# JSON array output from a file
harness/target/release/gorgon-tokenize encode \
  --tokenizer data/tokenizer.json --in src/lib.rs --json

# Decode space-, comma-, or newline-separated token IDs back to UTF-8
printf '102 110 32\n' | harness/target/release/gorgon-tokenize decode \
  --tokenizer data/tokenizer.json
```

| Subcommand | Flags | Notes |
|---|---|---|
| `encode` | `--tokenizer <path>` (required), `--in <file>` (optional; stdin if omitted), `--json` (optional) | Emits space-separated IDs by default, or `[id0,id1,...]` with `--json`. |
| `decode` | `--tokenizer <path>` (required), `--in <file>` (optional; stdin if omitted) | Accepts whitespace- or comma-separated non-negative integer IDs and prints lossless UTF-8 (no trailing newline added). |

### 2c. Per-language compression statistics (`stats`)

Input must be JSONL with a `"text"` string field and an optional `"lang"` string field (missing `"lang"` groups under `"untagged"`):

```bash
# Human-readable table
harness/target/release/gorgon-tokenize stats \
  --tokenizer data/tokenizer.json \
  --in harness/crates/gorgon-tok/fixtures/parity-corpus.jsonl

# Machine-readable LF JSON (by_lang, overall, vocab_size)
harness/target/release/gorgon-tokenize stats \
  --tokenizer data/tokenizer.json \
  --in harness/crates/gorgon-tok/fixtures/parity-corpus.jsonl \
  --json
```

Each document's `tokens` count includes `+1` for the trailing EOS token (`<|endoftext|>`).

---

## Workflow 3: Packing `uint16` Shards, FIM & Repository-DAG Contexts (`pack`)

### Goal / When to use
Tokenize raw corpora (JSONL, plain text, directory, or Snappy/uncompressed Parquet) into training-ready `uint16` binary shards with document-boundary masks, optional deterministic Fill-in-the-Middle (FIM), or multi-file repository-DAG packing.

### Output layout
Every `pack` run writes three artifact types into `--out <dir>`:
- `part-NNNNN.bin` — little-endian `uint16` token IDs (`n_tokens * 2` bytes; trailing partial sequence `< seq_len` is dropped).
- `part-NNNNN.bounds` — `uint8` boundary-reset mask (`1` at document/repo start, `0` everywhere else; length `n_tokens`).
- `manifest.json` — canonical sorted-key LF JSON (`dtype: "uint16"`, `n_documents`, `n_sequences`, `n_tokens`, `seq_len`, `shards`, `tokenizer`).

### 3a. Standard packing (JSONL, text, directory, or Parquet)

```bash
# Pack from JSONL, plain text, a single .parquet file, or a directory of .parquet shards
harness/target/release/gorgon-tokenize pack \
  --tokenizer data/tokenizer.json \
  --in data/cleaned_parquet_dir \
  --out data/packed_shards \
  --seq-len 8192 \
  --shard-size-mb 512
```

**Parquet reader support:** `gorgon-tok` uses a pure-Rust minimal Parquet reader for flat, non-repeated `BYTE_ARRAY` `"text"` columns compressed with **`UNCOMPRESSED`** or **`SNAPPY`** (`DATA_PAGE` V1, `DICTIONARY_PAGE`, `PLAIN`/`PLAIN_DICTIONARY`/`RLE_DICTIONARY`). Null `"text"` rows are skipped with a stderr warning; empty strings are preserved. **ZSTD-compressed Parquet files are rejected** with an actionable error (see [Common Errors & Recovery](#reference-common-errors--recovery)).

### 3b. Deterministic Fill-in-the-Middle (FIM) packing

`gorgon-tokenize pack` transforms documents with an integer-only `SplitMix64` PRNG (zero float drift across OSes):

```bash
# 50% FIM in Joint (50/50 PSM/SPM) mode with deterministic seed
harness/target/release/gorgon-tokenize pack \
  --tokenizer data/tokenizer.json \
  --in data/corpus.jsonl \
  --out data/packed_fim_joint \
  --seq-len 8192 \
  --shard-size-mb 512 \
  --fim-rate 0.5 \
  --fim-seed 1234 \
  --fim-mode joint
```

| Flag | Default | Notes |
|---|---|---|
| `--seq-len <N>` | `8192` (`32768` for repo-DAG) | Positive sequence length. |
| `--shard-size-mb <N>` | `512` | Positive target shard size in MiB. |
| `--chunk-align <N>` | *none* | Optional positive alignment divisor; `--seq-len` must be a multiple of `--chunk-align`. |
| `--fim-rate <0..1>` | `0.0` | Probability in `[0, 1]`, rounded to integer basis points (`0..=10000`). Non-zero rates outside `0.4–0.5` emit a warning (`#215`) and proceed. |
| `--fim-seed <u64>` | `0` | Non-negative 64-bit integer seed. |
| `--fim-mode <mode>` | `psm` | One of `psm`, `spm`, `joint` (50/50 PSM/SPM), or `off`. FIM is a strict no-op when `--fim-rate 0.0` or `--fim-mode off`. |

Documents shorter than 3 UTF-8 bytes or already containing special tokens are skipped from FIM transformation and emitted verbatim.

### 3c. Repository-DAG topological packing (`--repo-manifest` or `--repo`)

Pack multi-file repositories with `<|repo_name|>` and `<|file_sep|>` delimiters so `.bounds = 1` **only** at repository start (`0` at every internal token including every `<|file_sep|>`):

```bash
# From a JSON / JSONL RepoProject manifest (defaults to --seq-len 32768)
harness/target/release/gorgon-tokenize pack \
  --tokenizer data/tokenizer.json \
  --repo-manifest data/repos.jsonl \
  --out data/packed_repos \
  --seq-len 32768 \
  --shard-size-mb 512

# Or pack a local source directory directly as a single named repository
harness/target/release/gorgon-tokenize pack \
  --tokenizer data/tokenizer.json \
  --in path/to/my-repo \
  --repo my-repo \
  --out data/packed_my_repo \
  --seq-len 32768
```

`--repo-manifest` accepts a single JSON object, a JSON array, or JSONL of `RepoProject` objects:
```json
{"repo": "org/project", "files": [{"path": "src/a.ts", "content": "export const x = 1;\n"}, {"path": "src/b.ts", "content": "import { x } from './a';\n"}]}
```
(`repo_name` is accepted as an alias for `repo`; each file entry may provide `content`, `text`, or pre-tokenized `tokens`.)

---

## Workflow 4: 3-OS Golden SHA-256 Parity Gate & Swift Tokenizer Retirement

### Goal / When to use
Verify bit-identical cross-platform output against the pre-retirement Swift `GorgonTokenizer` golden checksums and confirm Python/Swift engine integration after retirement.

### 4a. Running the golden parity suite

```bash
cd harness
cargo test -p gorgon-tok --test golden_parity
```

What `golden_parity` verifies against `harness/crates/gorgon-tok/fixtures/golden-checksums.json`:
1. `gorgon-tokenize train` on `fixtures/parity-corpus.jsonl` (`--vocab-size 2000`) matches `tokenizer_json_sha256` bit-for-bit.
2. `gorgon-tokenize pack` (`--seq-len 64 --shard-size-mb 1`) across all four FIM modes (`off`, and `--fim-rate 0.5 --fim-seed 1234` for `psm`, `spm`, `joint`) matches every SHA-256 for `manifest.json`, `part-00000.bin`, and `part-00000.bounds`.
3. This exact suite runs in `.github/workflows/ci.yml` (`rust-harness` matrix) across `ubuntu-latest`, `macos-latest`, and `windows-latest` with zero `if:` guards.

To run the full crate unit + integration suite (including Parquet, FIM, pretokenizer, and BPE tests):
```bash
cd harness
cargo test -p gorgon-tok
```

To run Python differential and workflow contract tests from the repo root (after building `gorgon-tokenize`):
```bash
.venv/bin/python -m pytest \
  tests/test_swift_fim.py \
  tests/test_swift_parquet.py \
  tests/test_repo_packing.py \
  tests/test_tokenization_packing.py \
  tests/test_m12_tokenization_packing.py \
  tests/test_workflow_triggers.py \
  tests/test_ci_macos_budget.py
```

### 4b. Swift tokenizer retirement & `swift/engine/` decoupling

- **Retired (removed from the tree):** root `swift/Package.swift`, `swift/Sources/GorgonTokenizer/`, `swift/Sources/gorgon-tokenize/`, `swift/Sources/gorgon-selfcheck/`, `swift/Fixtures/`, and the scheduled Swift tokenizer CI jobs (`swift-macos`, `swift-linux`, `swift-parity`).
- **Retained and decoupled:** `swift/engine/` (Apple Silicon MLX inference engine: `GorgonEngine`, `gorgon-generate`, `gorgon-parity`, `gorgon-bench`, `gorgon-train`) depends **only** on `mlx-swift` with zero dependency on `..`.
- **How `gorgon-generate` calls `gorgon-tokenize`:** `gorgon-generate` validates `tokenizer.json` metadata directly and shells out to Rust `gorgon-tokenize` (`encode`/`decode`), resolving the binary in order:
  1. `--tokenizer-bin <path>`
  2. `GORGON_TOKENIZE` environment variable
  3. `harness/target/{release,debug}/gorgon-tokenize` (or `../../harness/target/...`)
  4. `gorgon-tokenize` on `PATH`

---

## Reference: Common Errors & Recovery

| Error Message / Pattern | Cause | Recovery |
|---|---|---|
| `unsupported Parquet codec ZSTD in <file>; re-write the shards with compression="snappy" (src/data/corpus.py write_shards)` | Input Parquet file uses `ZSTD` (or another unsupported codec instead of `SNAPPY`/`UNCOMPRESSED`). | Re-write the Parquet shards with `compression="snappy"` (e.g. via `src/data/corpus.py::write_shards` or `pyarrow.parquet.write_table(..., compression="snappy")`) and re-run. |
| `column 'text' not found in <file>` / `unsupported Parquet schema` | Parquet file lacks a flat, non-repeated `BYTE_ARRAY` `"text"` column (e.g., nested struct or list column). | Project/flatten the string column to a top-level `"text"` string column before packing. |
| `--fim-mode must be one of 'psm', 'spm', 'joint', 'off', got '<val>'` | Invalid value passed to `--fim-mode`. | Pass one of `psm`, `spm`, `joint`, or `off`. |
| `--fim-rate must be a number in [0, 1], got '<val>'` / `--fim-rate must be in [0, 1], got '<val>'` | Non-numeric, `NaN`/`inf`, negative, or `> 1.0` value for `--fim-rate`. | Pass a finite decimal in `[0.0, 1.0]` (recommended FIM band is `0.4`–`0.5`; `0.0` disables FIM). |
| `--vocab-size must be >= 272 (specials + 256 base bytes), got <N>` / `--vocab-size must be <= 65536 for the uint16 packing path, got <N>` | `--vocab-size` is below the minimum base vocabulary or exceeds the `uint16` ceiling. | Choose `--vocab-size` in `272..=65536` (default `49152`). |
| `--picky-ios must be a finite number in (0.0, 1.0], got '<val>'` | Invalid or out-of-range value passed to `--picky-ios`. | Pass a finite decimal in `(0.0, 1.0]` (e.g., `0.9`), or omit `--picky-ios`. |
| `pack: failed to load --repo-manifest <path>` | Manifest file does not exist, is empty, or is not valid `RepoProject` JSON/JSONL. | Verify the file path and ensure each record has a `"files"` array of `{ "path": "...", "content": "..." }` objects (with `"repo"` or `"repo_name"`). |
| `invalid pack argument: seqLen <S> must be a multiple of chunkAlign <C>` / `chunkAlign must be positive, got 0` | `--chunk-align` is `0` or does not evenly divide `--seq-len`. | Set `--chunk-align` to a positive divisor of `--seq-len` (e.g., `64` or `128` for `--seq-len 8192`), or omit `--chunk-align`. |
| `invalid tokenizer format: unsupported version ...` / `special_tokens[0] must be "<\|endoftext\|>"` | Corrupt or non-HF-v1.0 `tokenizer.json` artifact. | Re-train or restore a valid HF v1.0 `tokenizer.json` generated by `gorgon-tokenize train`. |
| `decode: non-integer token id '<token>'` | Non-numeric token passed to `gorgon-tokenize decode` (e.g. raw JSON brackets `[1,2]`). | Strip brackets or pass whitespace-/comma-separated integer IDs only. |

# Design

## Context

See `proposal.md` for motivation and scope (#468, Phase 4 of `docs/design/20-cross-platform-harness.md`).

Currently, `harness/` is a 4-crate Cargo workspace (`monica-tools`, `monica-client`, `monica-agent`, `monica-cli`) with `#![forbid(unsafe_code)]`, verified on `ubuntu-latest`, `macos-latest`, and `windows-latest` in `.github/workflows/ci.yml`. Meanwhile, `swift/Sources/MonicaTokenizer/` (~1,900 lines of Swift across 11 files) plus `swift/Sources/monica-tokenize/main.swift` and `swift/Sources/monica-selfcheck/main.swift` implement the BPE tokenizer, pure-Swift Parquet reader, SplitMix64 FIM transformer, and uint16 shard/repo-DAG packer on macOS and Linux only.

Blast radius traced across the repository:
- `swift/engine/Package.swift` and `swift/engine/Sources/monica-generate/main.swift` depend on `.package(path: "..")` (`MonicaTokenizer`).
- `.github/workflows/scheduled-parity.yml` defines `swift-macos`, `swift-linux`, `swift-parity`, a `swift build` step in `full-macos`, a `swift run monica-tokenize train` step in `swift-engine`, and `swift package show-dependencies` guards in `poc-parity`, `swift-macos`, and `swift-engine`.
- `tests/test_workflow_triggers.py` pins `PR_PUSH_JOBS` (4) and `HEAVY_JOBS` (11 → 8 after retiring `swift-macos`, `swift-linux`, `swift-parity`).
- `tests/test_ci_macos_budget.py` pins `MACOS_JOBS` (removing `swift-macos`, leaving `full-macos`, `parity-macos`, `swift-engine`).
- Python scripts & tests locating `swift/.build/.../monica-tokenize` and `swift/Fixtures/parity-corpus.jsonl`: `scripts/build_corpus.py`, `scripts/vocab_sweep.py`, `scripts/build_ts_clean_corpus.py`, `tests/test_swift_fim.py`, `tests/test_swift_parquet.py`, `tests/test_repo_packing.py`, `tests/test_m12_tokenization_packing.py`, `tests/test_tokenization_packing.py`, `Makefile`, `Taskfile.yml`.

## Architecture Overview

```mermaid
flowchart TB
    subgraph CRATE["harness/crates/monica-tok (Rust — macOS / Linux / Windows)"]
        PRE["pretokenizer.rs\n(o200k Unicode GeneralCategory + ASCII fast path)"]
        BPE["bpe.rs + trainer.rs + format.rs\n(v1 JSON, seeded 2/4/8/12/16-space merges)"]
        TOK["tokenizer.rs\n(longest-first special match + parallel batch)"]
        PQ["parquet/\n(Thrift Compact, RLE, Snappy, DATA_PAGE V1)"]
        FIM["fim.rs\n(SplitMix64 integer-only, Beta(8,2), PSM/SPM/Joint/Off)"]
        PACK["packing.rs\n(uint16 .bin, uint8 .bounds, manifest.json, RepoDAG)"]
        CLI["src/bin/monica-tokenize.rs\n(train | encode | decode | pack | stats)"]
        CLI --> TOK
        CLI --> BPE
        CLI --> PQ
        CLI --> FIM
        CLI --> PACK
        TOK --> PRE
        TOK --> BPE
    end

    subgraph CONSUMERS["Callers & Verification"]
        CI["ci.yml rust-harness\n(ubuntu / macos / windows)\nGolden SHA-256 Gate"]
        PY["Python Pipeline & Tests\n(build_corpus.py, datatrove_pipeline.py,\ntest_swift_fim/parquet, test_repo_packing)"]
        ENG["swift/engine/monica-generate\n(Process -> monica-tokenize encode/decode)"]
    end

    CI --> CRATE
    PY --> CLI
    ENG --> CLI
```

## Goals / Non-Goals

**Goals:**
- 100% safe Rust (`#![forbid(unsafe_code)]`, workspace lints) in `harness/crates/monica-tok` with minimal dependencies and fast CI compilation across macOS, Linux, and Windows.
- Exact algorithmic parity with Swift `MonicaTokenizer`: identical BPE merges, identical `SplitMix64` draws, identical `part-*.bin` and `part-*.bounds` bytes, and identical `monica-tokenize` CLI surface.
- Zero regression to `swift/engine/` (`MonicaEngine`, `monica-parity`, `monica-generate`, `monica-bench`, `monica-train`), Python `src/data/shard.py`, or CI contract tests.

**Non-Goals:**
- Pulling in `arrow`/`parquet` (heavy transitive tree) or HuggingFace `tokenizers`.
- Modifying `swift/engine/Sources/MonicaEngine/` or `src/model/`.
- Supporting ZSTD Parquet decompression (must continue returning an actionable error naming `ZSTD` and `snappy`).

## Decisions

### 1. Crate Structure & Dependencies (`harness/crates/monica-tok/`)
- **Decision:** Add `crates/monica-tok` to `harness/Cargo.toml` workspace members, producing library `monica_tok` and binary `monica-tokenize` (`src/bin/monica-tokenize.rs`).
- **Dependencies:** Reuse workspace `serde`, `serde_json`, `sha2`, `thiserror`, `walkdir`, `tempfile` (dev). Add only `unicode-general-category = "1"` (zero-dependency Unicode General Category table for exact `\p{L}` / `\p{N}` parity with Swift's `Unicode.Scalar.Properties.generalCategory`) and `rayon = "1"` (bounded deterministic parallel `batch_encode` and `pack` doc tokenization).
- **Alternative considered:** Using `char::is_alphabetic()` / `char::is_numeric()` from Rust `std`. Rejected because `char::is_alphabetic()` includes `Other_Alphabetic` (slightly broader than General Category `L`), which could diverge from Swift on rare Unicode scalars. `unicode-general-category` matches `Lu|Ll|Lt|Lm|Lo` and `Nd|Nl|No` exactly.

### 2. Pure-Rust Minimal Parquet Reader (`src/parquet/`)
- **Decision:** Port Swift's ~500-line pure-Swift Parquet reader directly into `harness/crates/monica-tok/src/parquet/` (`mod.rs`, `metadata.rs`, `thrift_compact.rs`, `rle.rs`, `snappy.rs`).
- **Rationale:** Compiles in <1s on all 3 OSes, adds zero transitive crates, enforces `#![forbid(unsafe_code)]`, and preserves the exact error contract (`ParquetError::UnsupportedCodec` naming `"ZSTD"` and `"snappy"`, `UnsupportedPageType`, `UnsupportedSchema`, `ColumnNotFound`, `Truncated`, `Malformed`, `NotParquet`).
- **Alternative considered:** Apache Arrow `parquet` crate. Rejected due to ~100+ transitive crates, +60s CI build overhead on Windows/macOS, and difficulty matching the exact ZSTD error contract.

### 3. Canonical JSON Serialization & Pre-Retirement Golden Parity Strategy
- **Decision:**
  1. **Before deleting Swift:** Run the existing Swift `monica-tokenize` on `swift/Fixtures/parity-corpus.jsonl` to capture golden outputs:
     - Binary shards (`part-00000.bin`, `part-00000.bounds`) for `--seq-len 64 --shard-size-mb 1` under: (a) FIM off, (b) `--fim-rate 0.5 --fim-seed 1234 --fim-mode psm`, (c) `--fim-mode spm`, (d) `--fim-mode joint`.
     - Trained `tokenizer.json` (`--vocab-size 2000`) semantic JSON (`version`, `digit_group`, `special_tokens`, `merges`).
     - `manifest.json` semantic JSON fields.
  2. **Verify Rust against Swift golden:** Assert Rust `monica-tok` produces **byte-identical** `part-*.bin` and `part-*.bounds` (identical SHA-256 to Swift) AND **element-for-element identical** `tokenizer.json` (`version`, `digit_group`, `special_tokens`, `merges`) and `manifest.json` fields.
  3. **Canonical Rust JSON for 3-OS bit-identity:** Serialize `tokenizer.json` and `manifest.json` using deterministic sorted keys (`BTreeMap` / struct field order matching alphabetical key order: `digit_group`, `merges`, `special_tokens`, `version` for `tokenizer.json`; `dtype`, `n_documents`, `n_sequences`, `n_tokens`, `seq_len`, `shards`, `tokenizer` for `manifest.json`) with `serde_json::to_string_pretty` and explicit `\n` (LF) line endings (never `\r\n` on Windows). Record SHA-256 checksums of all golden files (`.json`, `.bin`, `.bounds`) in `harness/crates/monica-tok/fixtures/golden-checksums.json` and assert them in `harness/crates/monica-tok/tests/golden_parity.rs` on macOS, Linux, and Windows.
- **Note on `--fim-mode off`:** Support `psm`, `spm`, `joint`, and `off` in CLI parsing (where `off` disables FIM cleanly, matching `src/data/datatrove_pipeline.py:1602`), while continuing to reject invalid modes (`foo`, `prefix`, `suffix`, `123`) with an error naming `fim-mode`.

### 4. Exact Path Normalization on Windows
- **Decision:** When reading directories in `read_docs` or `--repo` directory mode, normalize relative paths to POSIX `/` separators before sorting and embedding in `<|file_sep|> <path>\n`, and normalize `\r\n` only where appropriate (never mutating document text bytes). This ensures identical doc ordering and repo headers on Windows vs macOS/Linux.

### 5. Decoupling `swift/engine/Sources/monica-generate/main.swift`
- **Decision:** Remove `.package(path: "..")` and `.product(name: "MonicaTokenizer", package: "swift")` from `swift/engine/Package.swift`. In `swift/engine/Sources/monica-generate/main.swift`, add a lightweight `ExternalTokenizer` (~70 lines using `Foundation.Process` + `JSONDecoder` for `tokenizer.json` `vocabSize`/`eosTokenId`) that shells out to `monica-tokenize encode --tokenizer <path> --json` and `monica-tokenize decode --tokenizer <path>`, resolving the binary via `--tokenizer-bin`, `MONICA_TOKENIZE`, `../../harness/target/{release,debug}/monica-tokenize`, or `PATH`.
- **Rationale:** Keeps `swift/engine` 100% self-contained without duplicating BPE logic in Swift, and lets `scheduled-parity.yml`'s `swift-engine` job build Rust `monica-tokenize` and run `monica-generate --tokenizer ... --prompt 'function '` end-to-end.

### 6. CI Workflow & Contract Updates
- **`.github/workflows/ci.yml`:**
  - `rust-harness` (already 3-OS: `ubuntu-latest`, `macos-latest`, `windows-latest`, zero `if:` guards) automatically builds and tests `monica-tok` via `cargo test --workspace`, including `golden_parity.rs` (verifying bit-identical `tokenizer.json`, `manifest.json`, `part-*.bin`, `part-*.bounds` against `fixtures/golden-checksums.json`).
  - Add an explicit CLI parity verification step in `rust-harness` running `monica-tokenize train` and `monica-tokenize pack` on `crates/monica-tok/fixtures/parity-corpus.jsonl` across all 3 OSes and verifying SHA-256 against `golden-checksums.json`.
- **`.github/workflows/scheduled-parity.yml`:**
  - Retire `swift-macos`, `swift-linux`, and `swift-parity` jobs (superseded by 3-OS `rust-harness` in `ci.yml`).
  - In `full-macos`: replace `Build the Swift tokenizer` (`cd swift && swift build`) with building Rust `monica-tokenize` (`cargo build --manifest-path harness/Cargo.toml -p monica-tok --bin monica-tokenize`) so `tests/test_swift_parquet.py`, `tests/test_swift_fim.py`, and `tests/test_repo_packing.py` continue gating on `full-macos`.
  - In `swift-engine`: build Rust `monica-tokenize` for the `monica-generate AC2` step (training from `harness/crates/monica-tok/fixtures/parity-corpus.jsonl` and passing `--tokenizer-bin`), and remove the obsolete `Guard — swift/ (MonicaTokenizer) stays dependency-free` step.
  - In `poc-parity`: remove the obsolete `Guard — swift/ (MonicaTokenizer) stays dependency-free` step.
- **`tests/test_workflow_triggers.py` & `tests/test_ci_macos_budget.py`:**
  - Remove `"swift-macos"`, `"swift-linux"`, `"swift-parity"` from `HEAVY_JOBS` (`ALL_JOBS` count updates from `15` to `12`).
  - Remove `"swift-macos"` from `MACOS_JOBS` in `tests/test_ci_macos_budget.py`.

## Risks / Trade-offs

- **[Risk] Subtle BPE trainer tie-breaking or pretokenizer Unicode divergence vs Swift** → Mitigation: Capture Swift golden outputs on `parity-corpus.jsonl` *before* deleting `swift/Sources/MonicaTokenizer/`, and assert exact merge-list equality + byte-identical `.bin`/`.bounds` shards before retirement.
- **[Risk] Windows CRLF or backslash path divergence breaking 3-OS bit-identity** → Mitigation: Explicitly write `\n` line endings for JSON outputs, normalize directory paths to `/` before sorting, and enforce golden SHA-256 checks on `windows-latest` in `ci.yml`.
- **[Risk] Python callers fail to find Rust binary when `MONICA_TOKENIZE` is unset** → Mitigation: Update binary discovery helpers in `scripts/build_corpus.py`, `scripts/vocab_sweep.py`, and all 5 Python test files to check `MONICA_TOKENIZE`, then `harness/target/{release,debug}/monica-tokenize[.exe]`, then `shutil.which("monica-tokenize")`.

## Migration Plan

1. Implement `harness/crates/monica-tok` (all modules + CLI + unit/integration tests ported from `monica-selfcheck`).
2. Copy `swift/Fixtures/*` into `harness/crates/monica-tok/fixtures/`.
3. Run existing Swift `monica-tokenize` on `parity-corpus.jsonl` to capture golden reference hashes/merges; verify Rust `monica-tok` matches Swift byte-for-byte on `.bin`/`.bounds` and element-for-element on `tokenizer.json`/`manifest.json`; commit `fixtures/golden-checksums.json` and `tests/golden_parity.rs`.
4. Decouple `swift/engine/Package.swift` and `swift/engine/Sources/monica-generate/main.swift` from `MonicaTokenizer`.
5. Update Python scripts, Python tests, `Makefile`, `Taskfile.yml`, `.github/workflows/ci.yml`, `.github/workflows/scheduled-parity.yml`, `tests/test_workflow_triggers.py`, and `tests/test_ci_macos_budget.py`.
6. Delete `swift/Package.swift`, `swift/Sources/MonicaTokenizer/`, `swift/Sources/monica-tokenize/`, `swift/Sources/monica-selfcheck/`, and `swift/Fixtures/`.
7. Update living docs (`docs/design/20-cross-platform-harness.md`, `docs/feature-matrix.md`, `docs/test-plan.md`, `README.md`, `AGENTS.md`).
8. Run full Rust (`cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`) and Python (`pytest -q -rs`) verification gates.

# Proposal

## Why

Gorgon's cross-platform Rust harness (`harness/`) already delivers `monica-tools`, `monica-client`, `monica-agent`, and `monica-cli` across Linux, macOS, and Windows (Phases 1–3 of `docs/design/20-cross-platform-harness.md`), leaving the BPE tokenizer and uint16 FIM/SPM shard packer in a separate Swift package (`swift/Sources/MonicaTokenizer/`) that only runs on macOS and Linux. Porting `MonicaTokenizer` into `harness/crates/monica-tok` completes Phase 4 (#468): one zero-Swift, cross-platform Rust binary (`monica-tokenize`) that produces bit-identical `tokenizer.json` and packed `.bin`/`.bounds`/`manifest.json` shards across macOS, Linux, and Windows, allowing retirement of `swift/Sources/MonicaTokenizer/` and its three dedicated Swift CI jobs.

## What Changes

- **Add `harness/crates/monica-tok` workspace crate** exposing both the `monica_tok` library and the `monica-tokenize` CLI binary (`train`, `encode`, `decode`, `pack`, `stats`) under `#![forbid(unsafe_code)]`:
  - Exact o200k-style code pretokenizer (`Pretokenizer`, `digit_group = 1`, Unicode General Category `\p{L}`/`\p{N}` + whitespace + newline isolation + horizontal indentation runs + case-insensitive contractions).
  - Deterministic byte-level BPE trainer (seeded 2/4/8/12/16-space indentation merges, max-frequency + smallest packed-key tie-break) and lossless BPE encoder/decoder with `v1` `tokenizer.json` schema validation.
  - Pure-Rust minimal Parquet reader (`UNCOMPRESSED` and `SNAPPY`, `DATA_PAGE` V1 + `DICTIONARY_PAGE`, flat non-repeated `BYTE_ARRAY` columns, Thrift Compact Protocol, RLE/bit-packed hybrid) with explicit actionable rejection of `ZSTD` and corrupt inputs.
  - Deterministic `SplitMix64` integer-only FIM transform (`psm`, `spm`, `joint`, and `off` modes, Beta(8,2) 8th-order-statistic prefix cut, 10% empty-suffix mode, table-free UTF-8 scalar boundary snapping, sentinel-bearing/short-doc guards).
  - uint16 little-endian shard packer (`part-NNNNN.bin`, `part-NNNNN.bounds`, `manifest.json`) with optional `--chunk-align` and repository DAG context packing (`<|repo_name|>`, `<|file_sep|>`, suppressed internal `.bounds`).
- **Capture Swift golden parity references before retirement and enforce 3-OS bit-identity**:
  - Relocate `swift/Fixtures/` (`parity-corpus.jsonl`, `parquet-snappy-dict.parquet`, `parquet-plain-multipage.parquet`, `parquet-zstd.parquet`, `make-parquet-fixtures.py`) to `harness/crates/monica-tok/fixtures/`.
  - Record golden reference outputs and SHA-256 checksums (`fixtures/golden-checksums.json`) verified against the existing Swift `monica-tokenize` output before retiring Swift, and gate byte-for-byte identity on `ubuntu-latest`, `macos-latest`, and `windows-latest` in `.github/workflows/ci.yml`.
- **BREAKING — Retire `swift/Sources/MonicaTokenizer/` and root Swift tokenizer package**:
  - Remove `swift/Package.swift`, `swift/Sources/MonicaTokenizer/`, `swift/Sources/monica-tokenize/`, `swift/Sources/monica-selfcheck/`, and `swift/Fixtures/`.
  - Decouple `swift/engine/Package.swift` and `swift/engine/Sources/monica-generate/main.swift` from `.package(path: "..")` by invoking the Rust `monica-tokenize` binary for `--tokenizer` encode/decode paths (preserving `--prompt-ids`, `--dump-activations`, `--bench-prefill`, and `--self-test`).
  - Update Python binary discovery and fixture paths across `scripts/build_corpus.py`, `scripts/vocab_sweep.py`, `scripts/build_ts_clean_corpus.py`, `tests/test_swift_fim.py`, `tests/test_swift_parquet.py`, `tests/test_repo_packing.py`, `tests/test_m12_tokenization_packing.py`, `tests/test_tokenization_packing.py`, `Makefile`, and `Taskfile.yml` to locate `harness/target/{release,debug}/monica-tokenize` (and `.exe` on Windows).
  - Update CI workflows and contract tests: retire `swift-macos`, `swift-linux`, and `swift-parity` from `.github/workflows/scheduled-parity.yml`; remove Swift tokenizer build/guard steps from `full-macos`, `poc-parity`, and `swift-engine` (replacing `swift-engine`'s tokenizer train step with Rust `monica-tokenize`); update `tests/test_workflow_triggers.py` and `tests/test_ci_macos_budget.py`; extend `ci.yml`'s 3-OS `rust-harness` job to verify cross-OS bit-identical `tokenizer.json` and FIM-packed shards.
  - Update living documentation (`docs/design/20-cross-platform-harness.md`, `docs/feature-matrix.md`, `docs/test-plan.md`, `README.md`, `AGENTS.md`).

### Scope & Non-Goals

- **In Scope (#468):** Full Rust port of `MonicaTokenizer` + `monica-tokenize` CLI in `harness/crates/monica-tok`, golden parity capture against Swift before deletion, 3-OS CI bit-identity verification, retirement of `swift/Sources/MonicaTokenizer/` + root `swift/Package.swift`, decoupling `swift/engine` (`monica-generate`), updating all Python callers/tests/workflows/docs.
- **Non-Goals:**
  - Retiring `swift/engine/` (`MonicaEngine`, `monica-parity`, `monica-generate`, `monica-bench`, `monica-train`) — the Apple-only `mlx-swift` inference engine stays intact.
  - Adding ZSTD Parquet decoding or HuggingFace `tokenizers` JSON format compatibility (explicitly out of scope; the native `v1` format and `UNCOMPRESSED`/`SNAPPY` Parquet contract are preserved).
  - Modifying Python training loops, `src/data/shard.py`, `src/model/`, or `src/lsp/` (RLVR-only boundary unchanged).

## Capabilities

### New Capabilities

- `harness/bpe-tokenizer-and-packer`: Cross-platform Rust byte-level BPE tokenizer, pure-Rust Parquet reader, deterministic SplitMix64 FIM/SPM/joint document transformer, uint16 shard and repository-DAG packer, and `monica-tokenize` CLI (`train`, `encode`, `decode`, `pack`, `stats`).
- `harness/swift-tokenizer-retirement`: Golden parity verification against Swift outputs prior to retirement, 3-OS (macOS/Linux/Windows) bit-identity CI gating, removal of `swift/Sources/MonicaTokenizer/` and root `swift/Package.swift`, decoupling of `swift/engine` (`monica-generate`), and cutover of Python scripts, tests, and CI workflows to Rust `monica-tokenize`.

### Modified Capabilities

<!-- None: no existing capability spec under openspec/specs/ has requirement changes. -->

## Impact

- **Affected GitHub Issues:** #468 (Phase 4D — primary target); preserves contracts from #191, #215, #245, #246, #247, #251, #357, #358, #359, #420, #466, #467, #490.
- **New Code:** `harness/crates/monica-tok/` (Cargo.toml, `src/`, `tests/`, `fixtures/`), updated `harness/Cargo.toml` and `harness/Cargo.lock`.
- **Removed Code:** `swift/Package.swift`, `swift/Sources/MonicaTokenizer/`, `swift/Sources/monica-tokenize/`, `swift/Sources/monica-selfcheck/`, `swift/Fixtures/`.
- **Modified Code & Config:** `swift/engine/Package.swift`, `swift/engine/Sources/monica-generate/main.swift`, `.github/workflows/ci.yml`, `.github/workflows/scheduled-parity.yml`, `tests/test_workflow_triggers.py`, `tests/test_ci_macos_budget.py`, `tests/test_swift_fim.py`, `tests/test_swift_parquet.py`, `tests/test_repo_packing.py`, `tests/test_m12_tokenization_packing.py`, `tests/test_tokenization_packing.py`, `scripts/build_corpus.py`, `scripts/vocab_sweep.py`, `scripts/build_ts_clean_corpus.py`, `Makefile`, `Taskfile.yml`, `docs/design/20-cross-platform-harness.md`, `docs/feature-matrix.md`, `docs/test-plan.md`, `README.md`, `AGENTS.md`.

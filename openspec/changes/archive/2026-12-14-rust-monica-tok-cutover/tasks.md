# Tasks

## 1. Workspace Scaffolding & Relocated Fixtures

- [x] 1.1 Add `crates/monica-tok` to `harness/Cargo.toml` (`members`, `unicode-general-category`, `rayon`), create `harness/crates/monica-tok/Cargo.toml` with `#![forbid(unsafe_code)]` workspace lints and `[[bin]] name = "monica-tokenize"`, and copy `swift/Fixtures/*` into `harness/crates/monica-tok/fixtures/`. Verify with `cargo check --manifest-path harness/Cargo.toml -p monica-tok`.

## 2. Pretokenizer, BPE Core, Trainer & v1 Format

- [x] 2.1 Implement `pretokenizer.rs` (o200k-style ASCII fast path + `unicode-general-category` `\p{L}`/`\p{N}` + whitespace/newline isolation + contractions + `digit_group` validation) with unit tests matching `monica-selfcheck` pretokenizer cases. Verify with `cargo test --manifest-path harness/Cargo.toml -p monica-tok pretokenizer`.
- [x] 2.2 Implement `format.rs` (`TokenizerFormat` v1 schema, canonical sorted-key LF JSON serialization, `validate()`), `bpe.rs` (`BPE` merge rank lookup + lossless UTF-8 `decode`), `trainer.rs` (2/4/8/12/16-space seeded merges, greedy max-freq + smallest packed-key tie-break), and `tokenizer.rs` (longest-first special token splitting, `encode_repo_header`, `encode_file_separator`, rayon `batch_encode`) with unit tests covering determinism, strict prefix invariant, indentation tokens, no composite newline tokens, round-trip Unicode, and corrupt artifact rejection. Verify with `cargo test --manifest-path harness/Cargo.toml -p monica-tok`.

## 3. Pure-Rust Minimal Parquet Reader

- [x] 3.1 Implement `src/parquet/` (`thrift_compact.rs`, `rle.rs`, `snappy.rs`, `metadata.rs`, `mod.rs`) supporting `UNCOMPRESSED`/`SNAPPY`, `DATA_PAGE` V1 + `DICTIONARY_PAGE`, `PLAIN`/`PLAIN_DICTIONARY`/`RLE_DICTIONARY`, multi-row-group dictionary resets, null counting, and actionable errors (`ZSTD` naming both `ZSTD` and `snappy`, plus corrupt/truncated/nested/missing-column rejection). Add unit tests against `fixtures/parquet-snappy-dict.parquet`, `fixtures/parquet-plain-multipage.parquet`, `fixtures/parquet-zstd.parquet`, and mutated corrupt inputs. Verify with `cargo test --manifest-path harness/Cargo.toml -p monica-tok parquet`.

## 4. Deterministic SplitMix64 FIM & uint16 Shard / Repo-DAG Packer

- [x] 4.1 Implement `fim.rs` (`SplitMix64`, `FIMMode::{Psm, Spm, Joint, Off}`, `FIMOptions`, `FIMStats`, per-doc Weyl seed mixing, integer-only Beta(8, 2) 8th-order-statistic prefix cut, 10% empty-suffix mode, table-free UTF-8 scalar boundary snapping, short/sentinel skip guards) with unit tests covering published SplitMix64 reference vectors, PSM/SPM/Joint lossless round-trips over Unicode, Beta(8,2) distribution, and no-op `rate == 0`/`off` mode. Verify with `cargo test --manifest-path harness/Cargo.toml -p monica-tok fim`.
- [x] 4.2 Implement `packing.rs` (`ShardInfo`, `Manifest`, `RepoFileEntry`, `RepoProject`, `PackedDoc`, `pack`, `pack_repos`) emitting little-endian `part-NNNNN.bin`, `part-NNNNN.bounds`, and canonical sorted-key LF `manifest.json`, with `--chunk-align` padding, uint16 range checks, and suppressed internal repo boundaries. Add unit tests covering standard packing, error paths, and repository-DAG packing. Verify with `cargo test --manifest-path harness/Cargo.toml -p monica-tok packing`.

## 5. `monica-tokenize` CLI Binary & Pre-Retirement Golden Parity Gate

- [x] 5.1 Implement `src/bin/monica-tokenize.rs` (`train`, `encode`, `decode`, `pack`, `stats` subcommands, stdin/file/jsonl/parquet/directory input with POSIX-normalized sorted paths and Parquet-wins precedence, `--fim-mode psm|spm|joint|off`, `--fim-rate`, `--fim-seed`, `--repo-manifest`, `--repo`, `--chunk-align`, `--json`). Verify with `cargo build --manifest-path harness/Cargo.toml -p monica-tok --bin monica-tokenize`.
- [x] 5.2 **Before retiring Swift:** Run the existing Swift `monica-tokenize` on `swift/Fixtures/parity-corpus.jsonl` (`train --vocab-size 2000`; `pack --seq-len 64 --shard-size-mb 1` for FIM off, PSM, SPM, and Joint at `--fim-rate 0.5 --fim-seed 1234`), assert Rust `monica-tokenize` matches Swift's `part-*.bin` and `part-*.bounds` **byte-for-byte** and `tokenizer.json`/`manifest.json` **element-for-element**, commit `harness/crates/monica-tok/fixtures/golden-checksums.json`, and add `harness/crates/monica-tok/tests/golden_parity.rs` enforcing every golden SHA-256 checksum on macOS, Linux, and Windows. Verify with `cargo test --manifest-path harness/Cargo.toml -p monica-tok --test golden_parity`.

## 6. Decouple `swift/engine`, Cut Over Python/CI, and Retire `swift/Sources/MonicaTokenizer/`

- [x] 6.1 Decouple `swift/engine/Package.swift` (remove `.package(path: "..")` and `MonicaTokenizer` product dependency) and update `swift/engine/Sources/monica-generate/main.swift` to validate `tokenizer.json` directly and shell out to Rust `monica-tokenize` (`--tokenizer-bin` / `MONICA_TOKENIZE` / `harness/target/...` / `PATH`) for `encode`/`decode`. Verify `swift/engine/Package.swift` resolves cleanly without `swift/Package.swift`.
- [x] 6.2 Delete `swift/Package.swift`, `swift/Sources/MonicaTokenizer/`, `swift/Sources/monica-tokenize/`, `swift/Sources/monica-selfcheck/`, and `swift/Fixtures/`. Verify no retired Swift tokenizer files remain via `git status`.
- [x] 6.3 Update Rust binary discovery and fixture paths in `scripts/build_corpus.py`, `scripts/vocab_sweep.py`, `scripts/build_ts_clean_corpus.py`, `tests/test_swift_fim.py`, `tests/test_swift_parquet.py`, `tests/test_repo_packing.py`, `tests/test_m12_tokenization_packing.py`, `tests/test_tokenization_packing.py`, `Makefile`, and `Taskfile.yml`. Verify with `.venv/bin/python -m pytest tests/test_swift_fim.py tests/test_swift_parquet.py tests/test_repo_packing.py tests/test_tokenization_packing.py tests/test_m12_tokenization_packing.py tests/test_build_ts_clean_corpus.py tests/test_datatrove_pipeline.py`.
- [x] 6.4 Update `.github/workflows/ci.yml` (add 3-OS CLI golden SHA-256 parity check to `rust-harness`), `.github/workflows/scheduled-parity.yml` (retire `swift-macos`, `swift-linux`, `swift-parity`; remove obsolete `swift/` dependency guards; switch `full-macos` and `swift-engine` tokenizer build steps to Rust `monica-tokenize`), `tests/test_workflow_triggers.py`, and `tests/test_ci_macos_budget.py`. Verify with `.venv/bin/python -m pytest tests/test_workflow_triggers.py tests/test_ci_macos_budget.py`.
- [x] 6.5 Update living docs (`docs/design/20-cross-platform-harness.md`, `docs/feature-matrix.md`, `docs/test-plan.md`, `README.md`, `AGENTS.md`) to reflect Phase 4 completion, Rust `monica-tok` ownership, and `swift/Sources/MonicaTokenizer/` retirement.

## 7. Final Cross-Workspace Verification

- [x] 7.1 Run full Rust quality and workspace gates (`cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` in `harness/`) and full Python portable + import-guard test suite (`.venv/bin/python -m pytest -q -rs`), confirming zero warnings, zero regressions, and passing golden parity.

## Workflow follow-up

- Run `/code-review` and adversarial QA verification across Rust and Python surfaces before PR creation.
- Sync delta specs to `openspec/specs/` and archive `rust-monica-tok-cutover` once implementation is complete and verified.

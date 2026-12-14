# swift-tokenizer-retirement Specification

## Purpose

Gate byte-for-byte parity of Rust `gorgon-tok` against the existing Swift `GorgonTokenizer` outputs before retiring `swift/Sources/GorgonTokenizer/`, decouple `swift/engine/` from the retired tokenizer package, cut over all Python scripts, tests, and CI workflows to Rust `gorgon-tokenize`, and enforce 3-OS (macOS, Linux, Windows) bit-identity in CI.

## Requirements

### Requirement: Pre-retirement golden parity capture and 3-OS CI bit-identity gate
Before deleting `swift/Sources/GorgonTokenizer/`, golden outputs SHALL be captured from Swift `gorgon-tokenize` on `parity-corpus.jsonl` and verified against Rust `gorgon-tok` (byte-identical `.bin`/`.bounds` shards; element-identical `tokenizer.json` and `manifest.json`). Fixtures and `golden-checksums.json` SHALL live under `harness/crates/gorgon-tok/fixtures/` and be gated across `ubuntu-latest`, `macos-latest`, and `windows-latest` in `.github/workflows/ci.yml`.

#### Scenario: Golden binary shards match retired Swift reference byte-for-byte
- **WHEN** `cargo test -p gorgon-tok` runs on macOS, Linux, or Windows
- **THEN** training on `fixtures/parity-corpus.jsonl` (`--vocab-size 2000`) and packing (`--seq-len 64 --shard-size-mb 1`, FIM off and `--fim-rate 0.5 --fim-seed 1234` for `psm`, `spm`, `joint`) SHALL match every SHA-256 checksum recorded in `fixtures/golden-checksums.json`

#### Scenario: 3-OS CI matrix verifies tokenizer and shard bit-identity
- **WHEN** `.github/workflows/ci.yml` executes `rust-harness` across `ubuntu-latest`, `macos-latest`, and `windows-latest`
- **THEN** all three OS runners SHALL pass `cargo test --workspace` including the golden checksum parity tests and CLI end-to-end checks with zero `if:` guards

### Requirement: Retirement of `swift/Sources/GorgonTokenizer/` and root `swift/Package.swift`
Once Rust golden parity passes, the root Swift tokenizer package (`swift/Package.swift`, `swift/Sources/GorgonTokenizer/`, `swift/Sources/gorgon-tokenize/`, `swift/Sources/gorgon-selfcheck/`, and `swift/Fixtures/`) SHALL be removed from the repository, while keeping `swift/engine/` intact.

#### Scenario: No retired Swift tokenizer sources remain
- **WHEN** checking the repository tree after cutover
- **THEN** `swift/Package.swift`, `swift/Sources/`, and `swift/Fixtures/` SHALL NOT exist, and `swift/engine/Package.swift` SHALL remain valid with zero dependency on `..`

### Requirement: Decoupling `swift/engine` (`gorgon-generate`) from `GorgonTokenizer`
`swift/engine/Package.swift` SHALL remove its `.package(path: "..")` and `GorgonTokenizer` product dependency. `swift/engine/Sources/gorgon-generate/main.swift` SHALL validate `tokenizer.json` metadata directly and invoke Rust `gorgon-tokenize` (`--tokenizer-bin`, `GORGON_TOKENIZE`, `harness/target/...`, or `PATH`) for `encode`/`decode`, preserving `--prompt-ids`, `--dump-activations`, `--bench-prefill`, and `--self-test`.

#### Scenario: `swift/engine` builds without `swift/Package.swift`
- **WHEN** `swift/engine/Package.swift` is resolved after retiring `swift/Package.swift`
- **THEN** `swift/engine` SHALL declare only `mlx-swift` as an external dependency and `gorgon-generate` SHALL encode/decode `--prompt` and `--chat` via Rust `gorgon-tokenize`

### Requirement: Python toolchain, test suite, and CI workflow cutover
Python scripts, tests, build files, and CI workflows SHALL resolve Rust `harness/target/{release,debug}/gorgon-tokenize[.exe]` and `harness/crates/gorgon-tok/fixtures/parity-corpus.jsonl`. Retired Swift tokenizer jobs (`swift-macos`, `swift-linux`, `swift-parity`) and obsolete `swift/` dependency guards SHALL be removed from `.github/workflows/scheduled-parity.yml`, with `tests/test_workflow_triggers.py` and `tests/test_ci_macos_budget.py` updated in lockstep.

#### Scenario: Workflow trigger and macOS budget contracts pass after Swift tokenizer job retirement
- **WHEN** `pytest tests/test_workflow_triggers.py tests/test_ci_macos_budget.py` runs
- **THEN** both contract suites SHALL pass with `swift-macos`, `swift-linux`, and `swift-parity` retired and `ci.yml` remaining strictly free of `if:` guards

#### Scenario: Python differential tests execute against Rust `gorgon-tokenize`
- **WHEN** `gorgon-tokenize` is built in `harness/` and `pytest tests/test_swift_fim.py tests/test_swift_parquet.py tests/test_repo_packing.py tests/test_tokenization_packing.py tests/test_m12_tokenization_packing.py` runs
- **THEN** all non-datatrove tests SHALL discover the Rust binary automatically and pass against `harness/crates/gorgon-tok/fixtures/`

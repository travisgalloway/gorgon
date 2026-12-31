# rust-train-integration-tests Specification

## Purpose

Integration test suite for the Rust Burn/CubeCL training harness (`gorgon-train`) verifying CLI subcommands (`inspect`, `train`, `smoke`, `soup`), toy-config forward/backward training and checkpoint save/resume exactness, and portable `gorgon-train` to `gorgon-serve` fp32 round-trip parity on CPU across Linux, macOS, and Windows.

## Requirements

### Requirement: `gorgon-train` CLI Integration Coverage
`harness/crates/gorgon-train/tests/cli_integration.rs` SHALL invoke the compiled `gorgon-train` binary (`env!("CARGO_BIN_EXE_gorgon-train")`) on CPU with deterministic toy-scale configurations and synthetic packed `.bin` shards so the suite executes quickly and hermetically on Linux, macOS, and Windows CI runners.

#### Scenario: `inspect` validates configs and rejects malformed configs
- **WHEN** `gorgon-train inspect --config <toy.json>` is executed with a valid toy `ModelConfig` JSON file
- **THEN** the command exits with status `0` and prints resolved model dimensions and parameter counts, whereas passing an invalid config JSON exits with a non-zero status

#### Scenario: `train` executes forward/backward steps, checkpointing, and resume exactness
- **WHEN** `gorgon-train train --backend cpu --steps 4 --batch-size 2 --ckpt-every 2 --out-dir <dir> --out-weights <weights.safetensors>` is run continuously for 4 steps and compared against a 2-step run resumed to 4 steps from the same `--out-dir`
- **THEN** both runs exit with status `0`, emit finite losses in `metrics.jsonl` and `heartbeat.json`, export portable `weights.safetensors` + `.config.json` sidecars, and produce resumed weights and step losses matching the uninterrupted 4-step run within `<= 1e-4` relative tolerance in `fp32`

#### Scenario: `train` rejects `--precision bf16` on `--backend cpu`
- **WHEN** `gorgon-train train --backend cpu --precision bf16` is invoked
- **THEN** the binary fails fast with a non-zero exit status and an actionable diagnostic error without writing partial checkpoints

#### Scenario: `smoke` subcommand passes M4 resume-exactness and val-perplexity gate
- **WHEN** `gorgon-train smoke --config <toy.json> --train-shard <train.bin> --val-shard <val.bin> --backend cpu --steps 4 --batch-size 2` is executed
- **THEN** the command exits with status `0` after verifying checkpoint save/resume exactness and finite validation perplexity

#### Scenario: `soup` subcommand averages checkpoints with sidecar preservation and input validation
- **WHEN** `gorgon-train soup --inputs <a.safetensors> <b.safetensors> --weights 0.25 0.75 --output <souped.safetensors>` is executed
- **THEN** the command exits with status `0`, writes `<souped.safetensors>` whose tensors match the exact `0.25 * a + 0.75 * b` fp32 weighted mean, copies the `.config.json` sidecar, and rejects mismatched tensor shapes or negative weights with a non-zero exit status

### Requirement: `gorgon-train` to `gorgon-serve` Round-Trip Integration Parity
`harness/crates/gorgon-train/tests/train_serve_roundtrip.rs` SHALL exercise the public `gorgon_train` and `gorgon_serve` APIs end to end by training a toy hybrid model on CPU, exporting and souping portable `.safetensors` checkpoints, and loading them into `BurnGorgonEngine` to verify `<= 1e-4` relative `fp32` parity across `forward`, `prefill`, and `step`.

#### Scenario: Trained and souped portable checkpoints load cleanly into `BurnGorgonEngine`
- **WHEN** two toy hybrid checkpoints trained via `gorgon_train` are exported and averaged via `soup_safetensors`, and loaded into `BurnGorgonEngine` on `BurnDevice::Cpu`
- **THEN** `BurnGorgonEngine` loads the checkpoints with zero missing or unexpected keys and its `prefill` and `step` logits match `gorgon_train` forward logits within `<= 1e-4` relative tolerance in `fp32`

### Requirement: Living Test-Plan Traceability for Rust Training and Serving Tests
`docs/test-plan.md` rows `TRAIN-20`, `HARNESS-9`, and `HARNESS-10` SHALL record the exact new test file names and updated coverage status in the same commit as the test suites.

#### Scenario: Test-plan rows reflect new Rust integration and engine tests
- **WHEN** the new `gorgon-train` integration tests and `gorgon-serve` `burn_engine` tests are added
- **THEN** `docs/test-plan.md` rows `TRAIN-20`, `HARNESS-9`, and `HARNESS-10` cite `gorgon-train/tests/cli_integration.rs`, `gorgon-train/tests/train_serve_roundtrip.rs`, and the `burn_engine` submodule and integration test files

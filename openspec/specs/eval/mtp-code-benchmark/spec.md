# eval/mtp-code-benchmark Specification

## Purpose

Measures native Multi-Token Prediction (MTP) speculative draft acceptance rates over checked-in code-completion prompt sets with greedy-equivalence verification, strict provenance reporting, and honest claim reconciliation against the `>60%` target.

## Requirements

### Requirement: Real Code-Benchmark MTP Draft Acceptance Measurement
The MTP code benchmark SHALL measure native Multi-Token Prediction (MTP) speculative draft acceptance rates over checked-in code-completion prompt sets (`eval_sets/humaneval_ts/humaneval_ts.jsonl` or `eval_sets/code_recall/fixture_repo.jsonl`) using a trained checkpoint with `mtp_depth >= 1`, reporting aggregate acceptance rate, per-prompt statistics, throughput, and full provenance.

#### Scenario: Benchmark measures MTP acceptance over checked-in code prompts
- **WHEN** the MTP code benchmark executes with a trained checkpoint (`mtp_depth >= 1`) against `eval_sets/humaneval_ts/humaneval_ts.jsonl` or `eval_sets/code_recall/fixture_repo.jsonl`
- **THEN** it MUST run native MTP speculative decoding across the selected prompts and emit a JSON artifact (`results/mtp_code_benchmark.json`) containing `total_drafted`, `total_accepted`, `accept_rate`, `mean_prompt_accept_rate`, `tokens_per_round`, `tokens_per_second`, `checkpoint`, `config`, `eval_set`, `mtp_depth`, `mtp_soft_kl_weight`, and the exact reproducible CLI command

#### Scenario: Native MTP speculative decoding preserves exact greedy equivalence
- **WHEN** greedy verification is enabled on the MTP code benchmark
- **THEN** the benchmark MUST compare MTP speculative generation against unspeculated greedy decoding on the same prompt and fail if any generated token diverges

#### Scenario: Model without active MTP heads fails fast
- **WHEN** the MTP code benchmark is invoked with a model configuration where `mtp_depth < 1`
- **THEN** the benchmark MUST exit with a descriptive validation error instead of silently falling back to prompt-lookup drafting and mislabeling the result as MTP acceptance

### Requirement: Honest 60% Claim Verification and Documentation Provenance
The benchmark report and living documentation SHALL evaluate the measured code-benchmark acceptance rate against the `> 60%` target (`accept_rate > 0.60`), record the exact provenance in `docs/benchmarks.md`, and reconcile documentation claims whenever the measured rate is `<= 60%`.

#### Scenario: Acceptance rate at or below 60% triggers honest claim reconciliation
- **WHEN** the measured MTP draft acceptance rate on the checked-in code eval set is `<= 0.60`
- **THEN** the JSON report MUST record `meets_60pct_claim: false`
- **AND** `docs/benchmarks.md`, `docs/feature-matrix.md` (`MODEL-13`), and design documentation MUST record the honest measured rate and note that the `>60%` claim remains unverified pending full-scale MTP checkpoint training (paired with Soft-MTP KL gradient recovery)

#### Scenario: Acceptance rate above 60% records verified provenance
- **WHEN** a trained checkpoint achieves `accept_rate > 0.60` on the checked-in code eval set with greedy equivalence verified
- **THEN** the JSON report MUST record `meets_60pct_claim: true` and `docs/benchmarks.md` MUST record the rate, checkpoint identifier, eval set path, and reproducible command

### Requirement: Accurate Synthetic Unit Test Naming
Unit tests that train a toy model on a repeating synthetic token cycle to exercise native MTP speculative decoding mechanics SHALL be named and documented accurately so they do not misrepresent synthetic cycle acceptance as a real code-completion benchmark.

#### Scenario: Synthetic cycle MTP test accurately describes its scope
- **WHEN** the MTP test suite is inspected and executed
- **THEN** the repeating-integer cycle test MUST be named to reflect synthetic cycle testing (for example `test_spec_decode_native_mtp_synthetic_cycle`) and its docstring MUST explicitly state that it tests native MTP mechanics on a synthetic repeating token cycle rather than a real code completion benchmark

### Requirement: Portable Seam Hygiene for MTP Code Benchmarking
The MTP code benchmark library module above `src/model/interface.py` SHALL remain strictly portable without module-level imports of `mlx`, `torch`, or `bitsandbytes`, and MUST be registered in the fresh-subprocess import guard.

#### Scenario: Fresh-subprocess import guard passes for MTP benchmark module
- **WHEN** the repository import guard test imports all registered portable modules in fresh Python subprocesses
- **THEN** the MTP code benchmark module MUST be listed in `PORTABLE_MODULES` and MUST import cleanly without loading `mlx`, `torch`, or `bitsandbytes`

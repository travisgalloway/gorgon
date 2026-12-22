# Proposal

## Why

Two open evaluation and verification gaps block honest readiness sign-off for Gorgon's POC post-training and Multi-Token Prediction (MTP) speculative decoding claims:

1. **Issue #426 (`[POC Post-Train] Diagnostic code evaluation suite execution`)**: There is no unified, provenance-tracked driver bridging `scripts/eval_code_suite.py` (cross-file symbol recall, long-context needle up to 32k tokens, FIM prefix/suffix completion, and external multi-file dependency resolution) into `src/train/small_moe_run.py`'s acceptance report (`verify_recall_acceptance` / `verify_small_moe_acceptance`) and `results/poc_post_train_eval.json`. Specifically, `verify_recall_acceptance()` expects flat keys (`rank_top1`/`top1`) that differ from `eval_code_suite.py`'s nested `summaries.recall.overall.rank_top1_rate` schema, and stub-model runs are not prevented from falsely satisfying acceptance checks.
2. **Issue #446 (`REQ-0fa5914d Validate MTP draft acceptance rate on a code benchmark (#356)`)**: Issue `#356` claimed `>60%` native MTP draft acceptance on code completion benchmarks, yet the only backing check (`tests/test_mtp.py::test_spec_decode_native_mtp_code_benchmark`) trains a 2-layer toy model on a repeating 6-integer cycle `[1, 2, 4, 8, 16, 32]`. No real code-benchmark MTP acceptance measurement or reproducible harness exists in `results/` or `docs/benchmarks.md`.

## What Changes

- **POC post-train diagnostic evaluation orchestrator & acceptance bridge (#426)**:
  - Add portable module `src/eval/poc_post_train_eval.py` (above the hardware seam, registered in `tests/test_import_guard.py::PORTABLE_MODULES`) and CLI `scripts/eval_poc_post_train.py` that orchestrates `scripts/eval_code_suite.py` across `recall`, `needle` (supporting context lengths up to `32768`), `fim`, and `external`, adapts the suite output into `src/train/small_moe_run.py::verify_small_moe_acceptance()`, and writes `results/poc_post_train_eval.json` with full provenance (`checkpoint`, `config`, `backend`, `tokenizer`, `command`, `provenance_kind`, `gate_status`).
  - Update `src/train/small_moe_run.py::verify_recall_acceptance()` to natively accept `eval_code_suite.py`'s `summaries.recall.overall` schema (`rank_top1_rate`, `ce`, `mrr`, `token_accuracy`) and fail closed when `mrr` is missing (`BLIND`) or when provenance indicates a stub/untrained model.
  - Record an honest, reproducible `results/poc_post_train_eval.json` artifact and corresponding `docs/benchmarks.md` entry reflecting the exact measured run on available local checkpoints (explicitly marking full 685M post-trained Small MoE gate sign-off as `hardware_pending` if no trained 685M checkpoint is present locally — zero fabricated metrics).
- **MTP code-completion acceptance benchmark & claim reconciliation (#446)**:
  - Add portable module `src/eval/mtp_code_bench.py` (registered in `tests/test_import_guard.py::PORTABLE_MODULES`) and CLI `scripts/eval_mtp_code_bench.py` that evaluates `src/serve/spec_decode.py::spec_decode(..., use_mtp=True)` over checked-in code-completion prompts (`eval_sets/humaneval_ts/humaneval_ts.jsonl` and `eval_sets/code_recall/fixture_repo.jsonl`), verifies greedy token-equivalence against unspeculated decode, and computes aggregate and per-prompt draft acceptance rates with full provenance (including optional Soft-MTP KL weight metadata).
  - Execute `scripts/eval_mtp_code_bench.py` on a real trained local checkpoint over `eval_sets/humaneval_ts/humaneval_ts.jsonl`, writing `results/mtp_code_benchmark.json` and recording the exact acceptance rate, checkpoint, eval set, and reproducible command in `docs/benchmarks.md`.
  - Rename `test_spec_decode_native_mtp_code_benchmark` in `tests/test_mtp.py` to `test_spec_decode_native_mtp_synthetic_cycle` and update its docstring/header to accurately describe the synthetic 6-token cycle test.
  - Reconcile `#356`'s `>60%` claim in `docs/feature-matrix.md` (`MODEL-13`), `docs/design/21-p0-p1-training-and-quantization-upgrades.md` / `docs/design/13-code-model-moe.md`, and `docs/test-plan.md` if the real measured acceptance rate on the code eval set is `<= 60%`.

### Non-Goals

- Modifying MTP training loss, architecture, or Soft-MTP KL gradient recovery internals (out of scope per `#446`).
- Running paid cloud GPU pretraining or post-training jobs to produce a 685M/4.8B checkpoint; this change delivers the complete evaluation harnesses, schema bridges, local real-checkpoint measurements, and honest provenance tracking so full-scale checkpoints plug in without code changes.
- Adding live LSP dependencies into inference or the Rust harness (LSP remains strictly in Python RLVR).

## Capabilities

### New Capabilities

- `eval/poc-post-train-diagnostics`: Portable post-train diagnostic code evaluation orchestration (`recall`, `needle` up to 32k, `fim`, `external`), schema-safe `small_moe_run.py` acceptance gate bridging, and provenance-verified reporting into `results/poc_post_train_eval.json`.
- `eval/mtp-code-benchmark`: Portable MTP speculative-decoding acceptance-rate benchmark over checked-in code eval sets (`eval_sets/humaneval_ts`, `eval_sets/code_recall`) with greedy-equivalence verification, provenance-tracked JSON/Markdown reporting, and honest threshold gating against the 60% claim.

### Modified Capabilities

<!-- No existing OpenSpec capability requirements are broken or altered. -->

## Impact

- **New portable modules (must be registered in `tests/test_import_guard.py::PORTABLE_MODULES`)**:
  - `src/eval/poc_post_train_eval.py`
  - `src/eval/mtp_code_bench.py`
- **New CLI drivers**:
  - `scripts/eval_poc_post_train.py`
  - `scripts/eval_mtp_code_bench.py`
- **Modified code & tests**:
  - `src/train/small_moe_run.py` (`verify_recall_acceptance` schema alignment + strict fail-closed handling)
  - `tests/test_mtp.py` (rename synthetic cycle test and fix docstring)
  - `tests/test_import_guard.py` (register new portable modules)
  - `tests/test_small_moe_run.py`, `tests/test_eval_code_suite.py` (extend with new diagnostic bridge and MTP code benchmark tests)
- **Results & living documentation**:
  - `results/poc_post_train_eval.json`
  - `results/mtp_code_benchmark.json`
  - `docs/benchmarks.md`, `docs/feature-matrix.md` (`MODEL-13`), `docs/test-plan.md`, `docs/design/21-p0-p1-training-and-quantization-upgrades.md` (and `docs/design/13-code-model-moe.md` if applicable)
- **Affected GitHub issues**: `#426`, `#446` (and cross-references `#356`, `#221`, `#222`).

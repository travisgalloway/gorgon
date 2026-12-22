# eval/poc-post-train-diagnostics Specification

## Purpose

Orchestrates the post-train diagnostic code evaluation suite (cross-file recall, long-context needle up to 32k tokens, FIM, and external multi-file dependencies) and bridges nested suite summaries and MoE routing reports into fail-closed Small-MoE acceptance gating.

## Requirements

### Requirement: Post-Train Diagnostic Code Suite Execution
The diagnostic evaluation runner SHALL execute the cross-file symbol recall (`recall`), long-context needle retrieval (`needle`, supporting context lengths up to 32768 tokens), fill-in-the-middle (`fim`), and external multi-file dependency resolution (`external`) suites against a configured model checkpoint and tokenizer, persisting structured metrics and full provenance to a JSON report (`results/poc_post_train_eval.json`).

#### Scenario: All four diagnostic suites execute with full provenance
- **WHEN** the post-train diagnostic runner executes with a valid model config, checkpoint path, tokenizer, and `suites=recall,needle,fim,external`
- **THEN** the runner MUST record per-suite summary metrics, the exact reproducible CLI command, checkpoint path, config path, backend, tokenizer kind, seed, and needle context lengths in the output JSON

#### Scenario: Long-context needle grid accepts up to 32768 tokens
- **WHEN** the runner is configured with needle context lengths up to `32768` tokens (for example `512,1024,4096,16384,32768`)
- **THEN** the runner MUST validate and propagate the context-length grid to the needle evaluation suite without truncating or silently dropping requested lengths

#### Scenario: Invalid configuration fails fast before execution
- **WHEN** the runner is invoked with a non-positive context length, empty suite list, unknown suite name, or missing model config for a non-stub run
- **THEN** plan validation MUST raise a descriptive error before executing any evaluation suite

### Requirement: Small-MoE Acceptance Report Schema Bridge and Fail-Closed Gating
The acceptance gate SHALL bridge the diagnostic evaluation suite's nested recall output (`summaries.recall.overall` with `mrr`, `rank_top1_rate`, `ce`, and `token_accuracy`) and MoE routing specialization report into the Small-MoE acceptance report, enforcing `MRR > 0.15` (configurable `min_mrr`) and non-triggered routing kill-criterion while failing closed on missing metrics or stub-model runs.

#### Scenario: Trained checkpoint clearing recall and routing thresholds passes acceptance
- **WHEN** the acceptance gate evaluates a real trained checkpoint whose cross-file recall `mrr > 0.15` and whose routing specialization report clears the kill-criterion overlap threshold
- **THEN** the acceptance report MUST record `recall_check.passed == true`, `routing_check.passed == true`, `accepted == true`, and `provenance_kind == "trained_checkpoint"`

#### Scenario: Below-threshold recall MRR fails acceptance honestly
- **WHEN** the acceptance gate evaluates a checkpoint whose cross-file recall `mrr <= 0.15`
- **THEN** the acceptance report MUST record `recall_check.passed == false`, `accepted == false`, and include the exact measured `mrr` and threshold in the failure message

#### Scenario: Missing recall MRR or stub-model provenance fails closed
- **WHEN** the recall summary omits `mrr` (`None`) OR the evaluation provenance indicates a stub model (`kind == "stub"`)
- **THEN** the acceptance gate MUST NOT report `accepted == true` and MUST mark the result `BLIND` or `stub_offline` with `accepted == false`

### Requirement: Portable Seam Hygiene for Diagnostic Orchestration
All post-train diagnostic orchestration and acceptance-bridging modules above `src/model/interface.py` SHALL remain strictly portable without module-level imports of `mlx`, `torch`, or `bitsandbytes`, and MUST be registered in the fresh-subprocess import guard.

#### Scenario: Fresh-subprocess import guard passes
- **WHEN** the repository import guard test imports all registered portable modules in fresh Python subprocesses
- **THEN** every new diagnostic orchestration module MUST be listed in `PORTABLE_MODULES` and MUST import cleanly without loading `mlx`, `torch`, or `bitsandbytes`

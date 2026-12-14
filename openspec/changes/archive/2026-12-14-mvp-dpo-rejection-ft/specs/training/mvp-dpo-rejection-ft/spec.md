# training/mvp-dpo-rejection-ft Specification

## Purpose

Defines the clean-license verified trajectory preference pair builder, rejection-sampling fine-tuning (RFT) filter, and circular reasoning loop detector (`src/data/dpo_trajectories.py`), long-context `--seq-len`/`--rope-base` overrides on the single `scripts/dpo.py` driver, and the portable MVP DPO & rejection-FT orchestrator and statistical alignment verification gate (`src/train/mvp_dpo.py`, `scripts/mvp_dpo.py`) targeting `config/code-large-v2.yaml` for GitHub issue #435.

## ADDED Requirements

### Requirement: Circular Reasoning Loop Detection in Multi-Turn Agent Dialogues
`src/data/dpo_trajectories.py` (`detect_circular_reasoning_loop`, `LoopDetectionResult`, registered in `tests/test_import_guard.py::PORTABLE_MODULES`) SHALL deterministically detect circular reasoning loops in `<think>...</think>` blocks and multi-turn agent dialogues without importing any hardware backend or `src.lsp`.

#### Scenario: Repeated reasoning sentences, n-gram cycles, oscillating reconsideration, or duplicate tool calls are flagged as circular loops
- **WHEN** `detect_circular_reasoning_loop()` inspects a multi-turn response containing repeated identical reasoning sentences (`>= max_repeated_sentences`), repeated n-gram cycles (`>= max_repeat_count` occurrences of a `>= min_ngram_words`-word window), oscillating reconsideration patterns (repeated `"Wait, let me reconsider..."` / `"Actually, let me check again..."`), or identical repeated `<tool_call>` invocations (`>= max_repeated_tool_calls` identical `(name, arguments)` payloads)
- **THEN** it returns `LoopDetectionResult` with `has_loop == True`, non-empty machine-readable `reasons`, and accurate per-mechanism hit counts

#### Scenario: Concise multi-turn reasoning with distinct progressive steps passes with zero loop flags
- **WHEN** `detect_circular_reasoning_loop()` inspects a concise, progressive `<think>...</think>` trace and non-duplicate `<tool_call>` or final code answer
- **THEN** it returns `LoopDetectionResult` with `has_loop == False` and `reasons == ()`

### Requirement: Clean-License Verified Trajectory Quality Scoring, Rejection Filtering, and DPO Pair Construction
`src/data/dpo_trajectories.py` (`score_code_trajectory`, `filter_rejection_sampling_trajectories`, `build_dpo_preference_pairs`, `write_mvp_dpo_and_rft_datasets`) SHALL score code and reasoning trajectories for functional pass, syntactic cleanliness, typing quality, conciseness, and loop-freedom, and emit ChatML response-masked DPO and RFT datasets consumable directly by `scripts/dpo.py` and `scripts/sft.py`.

#### Scenario: Concise, syntactically clean, well-typed, loop-free passing trajectory outscores verbose, weakly-typed, or looping trajectories
- **WHEN** `score_code_trajectory()` scores a concise, syntactically valid, well-typed passing solution against (a) a verbose/redundant passing solution, (b) a weakly-typed/escape-hatch solution (`Any`, `as any`, `# type: ignore`, `@ts-ignore`), (c) a syntax-invalid solution, (d) a test-failing solution, or (e) a circular-reasoning-loop multi-turn trace
- **THEN** the concise, clean, well-typed, loop-free passing trajectory receives strictly higher `quality_score` than every degraded candidate

#### Scenario: Rejection sampling filter retains only verified clean concise traces and records rejection telemetry
- **WHEN** `filter_rejection_sampling_trajectories()` processes grouped candidate trajectories containing failing tests, circular loops, syntax errors, and verbose implementations alongside clean concise passing traces
- **THEN** only verified (`test_passed == True`), syntactically clean, loop-free, concise top-ranked trajectories are retained for RFT, and telemetry counts (`n_total`, `n_kept`, `n_rejected_failed_tests`, `n_rejected_loop`, `n_rejected_syntax`, `n_rejected_verbose_or_low_quality`) sum accurately

#### Scenario: Preference pair builder and dataset writer produce ChatML response-masked train/val JSONL compatible with `DPOLoader` and `SFTLoader`
- **WHEN** `build_dpo_preference_pairs()` and `write_mvp_dpo_and_rft_datasets()` build and serialize preference pairs and RFT records with `chat_template.response_spans` (preserving `CHAT_EOS = "<|im_end|>"`)
- **THEN** every pair carries clean-license provenance validated via `assert_dataset_allowed()`, over-length records are dropped rather than truncated, `dpo_out_dir/{train.jsonl,val.jsonl}` loads cleanly in `DPOLoader`, and `rft_out_dir/{train.jsonl,val.jsonl}` loads cleanly in `SFTLoader`

### Requirement: Single-Driver `scripts/dpo.py` Config Overrides Without Duplicate Trainers
`scripts/dpo.py` SHALL remain the single DPO driver and SHALL accept optional `--seq-len` and `--rope-base` overrides validated fail-fast via `apply_dpo_config_overrides()` before backend or weight initialization.

#### Scenario: Valid `--seq-len` and `--rope-base` overrides scale `MambaConfig` cleanly in `scripts/dpo.py`
- **WHEN** `scripts/dpo.py` is invoked with `--config config/code-large-v2.yaml --seq-len 32768 --rope-base 1000000.0`
- **THEN** `apply_dpo_config_overrides()` returns a `MambaConfig` with `seq_len=32768` and `rope_base=1000000.0` without mutating or duplicating YAML files

#### Scenario: Invalid `--seq-len` or `--rope-base` fails fast before loading weights
- **WHEN** `scripts/dpo.py` or `apply_dpo_config_overrides()` receives a non-positive, boolean, or non-finite `seq_len` or `rope_base`
- **THEN** it raises `ValueError` immediately before initializing hardware backends or reading `--init` weights

### Requirement: Portable MVP DPO & Rejection-FT Plan Validation and CLI Orchestration
`src/train/mvp_dpo.py` (registered in `tests/test_import_guard.py::PORTABLE_MODULES`) and `scripts/mvp_dpo.py` (with zero `from scripts.*` imports) SHALL validate `MVPDPOPlan` targeting `config/code-large-v2.yaml` and emit deterministic `scripts/sft.py` (RFT) and `scripts/dpo.py` (DPO) launch commands.

#### Scenario: Valid `MVPDPOPlan` emits reproducible RFT and DPO launch commands
- **WHEN** `MVPDPOPlan` is validated with `config/code-large-v2.yaml`, `beta > 0`, positive `base_lr`, `epochs`, `batch_size`, `grad_accum`, and `grad_clip`
- **THEN** `validate()` returns the effective `MambaConfig`, `build_dpo_command()` emits a deterministic `scripts/dpo.py` invocation, and `build_rft_command()` emits a deterministic `scripts/sft.py --corpus-form generic` invocation

#### Scenario: Invalid `MVPDPOPlan` hyperparameters fail fast
- **WHEN** `MVPDPOPlan` specifies `beta <= 0`, non-positive/non-finite `base_lr` or `grad_clip`, `epochs < 1`, `batch_size < 1`, `grad_accum < 1`, unsupported `backend`, missing `config_path`, or invalid `seq_len`/`rope_base`
- **THEN** `MVPDPOPlan.validate()` raises a descriptive `ValueError`

### Requirement: Statistical Verification Gate for Preference Win-Rate, Verbosity Reduction, 100% Test Pass Rate, and Zero Circular Loops
`src/train/mvp_dpo.py` (`evaluate_mvp_dpo_gate`) and `scripts/mvp_dpo.py verify` SHALL evaluate an unaligned baseline vs. a DPO/RFT aligned policy on a clean-license benchmark battery spanning executable code generation tasks (`>= 5` assertions each) and multi-turn agent dialogues.

#### Scenario: Aligned policy passes strict statistical verification gate
- **WHEN** `evaluate_mvp_dpo_gate()` compares an unaligned baseline (verbose/redundant passing code + circular reasoning loops in multi-turn dialogues) against an aligned policy (concise, syntactically clean, well-typed, 100% passing code + zero circular loops)
- **THEN** the report records `preference_win_rate > 0.5`, paired permutation `p_value < alpha`, finite 95% bootstrap CI, `aligned_mean_tokens < baseline_mean_tokens`, `aligned_mean_chars < baseline_mean_chars`, `verbosity_reduction_pct >= min_verbosity_reduction_pct`, `aligned_test_pass_rate == 1.0`, `aligned_circular_loop_count == 0`, `aligned_syntax_errors == 0`, and `passed == True`, and `scripts/mvp_dpo.py verify --strict` exits `0`

#### Scenario: Unimproved win-rate, verbosity regression, test failure, or circular reasoning loop fails strict verification
- **WHEN** the aligned policy fails to achieve a statistically significant preference win-rate (`p_value >= alpha` or `preference_win_rate <= 0.5`), OR fails to reduce verbosity (`aligned_mean_tokens >= baseline_mean_tokens` or `verbosity_reduction_pct < min_verbosity_reduction_pct`), OR drops below 100% test pass rate (`aligned_test_pass_rate < 1.0`), OR exhibits any circular reasoning loop (`aligned_circular_loop_count > 0`), OR emits any syntax error (`aligned_syntax_errors > 0`)
- **THEN** `evaluate_mvp_dpo_gate()` sets `passed == False` with explicit machine-readable `failure_reasons`, and `scripts/mvp_dpo.py verify --strict` exits `1`

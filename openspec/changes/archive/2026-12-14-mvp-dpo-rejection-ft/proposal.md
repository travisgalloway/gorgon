# Proposal: MVP Post-Train Direct Preference Optimization (DPO) and Rejection Fine-Tuning

- **Issue**: #435 (`[MVP Post-Train] Direct Preference Optimization (DPO) and rejection fine-tuning`)
- **Capability**: `training/mvp-dpo-rejection-ft`
- **Target Backbone**: `config/code-large-v2.yaml` (~4.84B total / ~1.14B active paired `[Mixer + MoE]` with Engram memory, initialized from the `#434` MVP RLVR checkpoint)

## Problem & Motivation

After MVP 32k SFT (`#433`) and MVP large-scale RLVR with mutation testing & execution rewards (`#434`), the policy achieves strong functional `pass@1` and clean compiler diagnostics, but two alignment failure modes remain in code generation and multi-turn agentic dialogues:
1. **Verbosity & Redundancy**: Passing code solutions often include redundant intermediate variables, boilerplate comments, weak/missing type annotations, or unnecessarily long implementations compared to concise idiomatic code.
2. **Circular Reasoning Loops**: In multi-turn agentic dialogues (`<think>...</think>` + `<tool_call>`/`<tool_response>`), unaligned policies can fall into repetitive reasoning loops (repeating identical thoughts, oscillating `"Wait, let me reconsider..."` clauses, or issuing identical `<tool_call>` invocations without making progress).

Issue `#435` closes the MVP post-training loop by applying **Rejection Sampling Fine-Tuning (RFT)** and **Direct Preference Optimization (DPO)** over verified, clean-license reasoning and code generation trajectories — reusing Gorgon's single existing `scripts/sft.py` and `scripts/dpo.py` drivers without duplicating trainers.

## Scope

1. **Circular Reasoning Loop Detector & Trajectory Quality Filter (`src/data/dpo_trajectories.py`)**:
   - Portable (above-the-seam, zero `mlx`/`torch`/`bitsandbytes`/`src.lsp` imports, registered in `tests/test_import_guard.py::PORTABLE_MODULES`).
   - `detect_circular_reasoning_loop()`: deterministic detection of repeated reasoning sentences, repeated n-gram cycles, oscillating reconsideration loops, and repeated identical `<tool_call>` invocations inside `<think>...</think>` and multi-turn agent dialogues.
   - `score_code_trajectory()`: scores candidate code & multi-turn reasoning trajectories on functional test pass, syntactic cleanliness (Python `ast.parse` + TS structural syntax check), typing cleanliness (presence of type annotations, absence of `Any`/`as any`/`@ts-ignore`/`# type: ignore`), conciseness/non-redundancy, and zero circular loops.
   - `filter_rejection_sampling_trajectories()`: filters verified passing, syntactically clean, well-typed, loop-free, concise trajectories for Rejection Sampling Fine-Tuning (RFT) with rejection telemetry.
   - `build_dpo_preference_pairs()`: pairs highest-ranked concise, syntactically clean, well-typed, loop-free passing traces (`chosen`) against verbose/redundant, weakly-typed, or circular-loop traces (`rejected`) with clean-license (`cc0`) provenance checked via `assert_dataset_allowed()`.
   - `write_mvp_dpo_and_rft_datasets()`: renders ChatML response-masked `train.jsonl` / `val.jsonl` using `src/data/chat_template.py::response_spans` (preserving the cross-cutting `CHAT_EOS = "<|im_end|>"` invariant) directly consumable by `scripts/dpo.py` (`DPOLoader`) and `scripts/sft.py --corpus-form generic` (`SFTLoader`).
2. **Single-Driver `scripts/dpo.py` Long-Context Overrides**:
   - Add optional `--seq-len` and `--rope-base` CLI overrides to `scripts/dpo.py` (mirroring `scripts/sft.py` and `scripts/rlvr.py`), validated fail-fast via `apply_dpo_config_overrides()` before backend or weight initialization.
   - Zero duplicate DPO or SFT trainers; zero duplicate YAML configs.
3. **Portable MVP DPO & Rejection-FT Orchestrator + Statistical Gate (`src/train/mvp_dpo.py`, `scripts/mvp_dpo.py`)**:
   - Registered in `tests/test_import_guard.py::PORTABLE_MODULES`; CLI has zero `from scripts.*` imports.
   - `MVPDPOPlan`: validates `config/code-large-v2.yaml` plans (`beta > 0`, positive LR/epochs/batch/grad-accum, optional `--seq-len`/`--rope-base`) and emits deterministic `scripts/sft.py` (RFT) and `scripts/dpo.py` (DPO) commands.
   - `DEFAULT_MVP_DPO_BENCHMARK`: clean-license (CC0, hand-authored) evaluation battery spanning Python & TypeScript code generation tasks (`>= 5` assertions each) and multi-turn agentic reasoning dialogues.
   - `evaluate_mvp_dpo_gate()`: compares an unaligned baseline policy against a DPO/RFT aligned policy and enforces all acceptance criteria:
     - Statistically significant preference win-rate over unaligned baseline (`preference_win_rate > 0.5`, paired permutation `p_value < alpha`, seeded 95% paired bootstrap CI).
     - Reduced generation verbosity (`aligned_mean_tokens < baseline_mean_tokens`, `aligned_mean_chars < baseline_mean_chars`, `verbosity_reduction_pct >= min_verbosity_reduction_pct`).
     - 100% test pass rate preserved (`aligned_test_pass_rate == 1.0`).
     - Zero circular reasoning loops in multi-turn agent dialogues (`aligned_circular_loop_count == 0`).
     - Zero residual syntax errors (`aligned_syntax_errors == 0`).
   - Hermetic `MvpDpoStubModel` with fault-injection modes (`unaligned_baseline`, `dpo_aligned`, `dpo_unimproved`, `dpo_verbose`, `dpo_broken_tests`, `dpo_circular_loop`) for fast offline CI verification.
4. **Tests & Living Documentation**:
   - Comprehensive unit, integration, fault-injection, CLI, and backend-guarded `scripts/dpo.py` E2E tests in `tests/test_mvp_dpo.py`.
   - Seam guard registration in `tests/test_import_guard.py`.
   - Same-commit updates to `docs/design/11-post-training.md`, `docs/feature-matrix.md` (`POST-10`), and `docs/test-plan.md` (`POST-10`).

## Non-Goals

- Executing live multi-GPU cloud DPO/RFT training runs on the 4.84B checkpoint (hardware-verified cloud runs are tracked separately and marked `‡` in `docs/feature-matrix.md`).
- Creating a new DPO or SFT trainer script, modifying `src/model/mlx_train_step.py` or `src/model/cuda_train_step.py` DPO math, or introducing new model YAML files.
- Importing `src/lsp/` into `src/data/`, `src/serve/`, or live inference paths (LSP remains strictly confined to Python RLVR).
- Using any commercial-distilled or non-clean-license preference data (strictly clean-license / CC0 / on-policy verified trajectories only).

# Tasks: POC Instruction & Code SFT with Dual-Mode Reasoning Gate (#424)

## 1. Dual-Mode SFT Corpus Builder & Single-Driver Registration

- [x] 1.1 Implement `src/data/dual_mode_sft.py` (portable, zero `torch`/`mlx` imports) with `validate_chatml_text()`, `validate_dual_mode_record()`, `handauthored_dual_mode_records()` (Python/TypeScript/Rust/Go FIM direct completions + multi-turn refactor/bugfix reasoning traces + direct codegen), `compose_dual_mode_sources()` (clean-license `assert_dataset_allowed()` gated), `build_dual_mode_sft()` (default M12 49,152-vocab tokenizer, `--byte-fallback`, default-on canary decontamination, `dual_mode.jsonl` + `dual_mode-manifest.json`), and CLI `__main__`.
- [x] 1.2 Register `"dual_mode": ("dual_mode.jsonl", "dual_mode-manifest.json")` in `src/data/sft_corpus.py::FORMS` and validate `dual_mode == True` plus positive `mode_counts["direct_fim"]` and `mode_counts["reasoning"]` in `resolve_sft_corpus()` so `scripts/sft.py --corpus-form dual_mode` works natively.
- [x] 1.3 Register `src.data.dual_mode_sft` in `tests/test_import_guard.py::PORTABLE_MODULES`.
- [x] 1.4 Add unit & integration tests in `tests/test_dual_mode_sft.py` and extend `tests/test_sft_corpus.py` covering: offline handauthored dual-mode build + manifest verification, strict ChatML & FIM response-masking alignment, rejection of leaked `<think>`/`</think>` in direct/FIM records, rejection of unbalanced/empty `<think>...</think>` in reasoning records, canary decontamination drops, and `resolve_sft_corpus(..., forms=["dual_mode"])` pass/fail on unbalanced manifests.
  - Verify: `.venv/bin/python -m pytest tests/test_dual_mode_sft.py tests/test_sft_corpus.py tests/test_import_guard.py`

## 2. AdaptiveReasoningGate Hardening & POC Small MoE SFT Orchestrator

- [x] 2.1 Harden `src/serve/generate.py::AdaptiveReasoningGate.filter_logits()` so direct / FIM mode masks both `think_token_ids` (`<think>`) and `think_close_ids` (`</think>`) to `-inf`.
- [x] 2.2 Extend `tests/test_adaptive_reasoning.py` to assert both `<think>` and `</think>` token IDs are masked to `-inf` in direct and FIM modes while reasoning mode still permits bounded `<think>...</think>` traces.
  - Verify: `.venv/bin/python -m pytest tests/test_adaptive_reasoning.py`
- [x] 2.3 Implement `src/train/poc_sft.py` (portable, zero `torch`/`mlx` imports) with `POCSFTPlan` (targeting `config/code-small-moe.yaml`, hyperparameter & `seq_len` validation, `build_sft_command()` emitting `scripts/sft.py --corpus-form dual_mode`), `PromptBatteryCase`, `DEFAULT_PROMPT_BATTERY` (FIM + complex multi-turn refactor/bugfix + direct codegen), and `evaluate_dual_mode_battery()` (enforcing 100% ChatML/dual-mode format compliance, zero FIM `<think>`/`</think>` leakage, 100% complex reasoning activation, and sub-second `<1000ms` FIM p95 latency).
- [x] 2.4 Register `src.train.poc_sft` in `tests/test_import_guard.py::PORTABLE_MODULES`.
- [x] 2.5 Implement thin CLI `scripts/poc_sft.py` with `plan`, `build-data`, and `verify` (`--strict`, `--stub-model`, `--json-out`, `--max-fim-latency-ms`, `--max-reasoning-tokens`) subcommands.

## 3. End-to-End Verification & Living Documentation

- [x] 3.1 Add `tests/test_poc_sft.py` covering:
  - `POCSFTPlan` validation (valid `config/code-small-moe.yaml` plan + `scripts/sft.py` command generation, invalid LR/batch/max_len rejection).
  - `evaluate_dual_mode_battery()` pass case (100% compliance, 0 FIM `<think>`/`</think>` leaks, 100% complex reasoning activation, sub-second FIM latency).
  - `evaluate_dual_mode_battery()` failure cases (FIM `<think>` leakage, malformed ChatML / unclosed `<think>`, and FIM latency exceeding `max_fim_latency_ms` budget).
  - CLI tests for `scripts/poc_sft.py plan`, `build-data --byte-fallback`, and `verify --stub-model --strict` (both exit `0` and non-zero failure exit).
  - End-to-end `scripts/sft.py --corpus-form dual_mode` real training step on toy-moe (`config/toy-moe.yaml`) when MLX or CUDA/CPU torch backend is available, verifying finite masked `val_loss`, portable `weights.safetensors` save, and Loss-Free Balancing compatibility.
  - Verify: `.venv/bin/python -m pytest tests/test_poc_sft.py tests/test_dual_mode_sft.py tests/test_adaptive_reasoning.py tests/test_sft_corpus.py tests/test_import_guard.py`
- [x] 3.2 Update living documentation in the same commit:
  - `docs/design/11-post-training.md`: document the `dual_mode` SFT form (`src/data/dual_mode_sft.py`), `scripts/sft.py --corpus-form dual_mode`, and `scripts/poc_sft.py` verification battery for #424.
  - `docs/feature-matrix.md`: add/update the POC dual-mode SFT row referencing `#424` and `#362`.
  - `docs/test-plan.md`: record `test_dual_mode_sft.py`, `test_poc_sft.py`, and updated `test_adaptive_reasoning.py` / `test_sft_corpus.py` coverage and edge cases.
- [x] 3.3 Run the full targeted verification suite and portable seam guard before finishing:
  - `.venv/bin/python -m pytest tests/test_import_guard.py tests/test_dual_mode_sft.py tests/test_poc_sft.py tests/test_adaptive_reasoning.py tests/test_sft_corpus.py tests/test_chat_eos_consistency.py -q -rs`

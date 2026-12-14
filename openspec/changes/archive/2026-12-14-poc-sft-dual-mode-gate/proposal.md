# Proposal

## Why

GitHub issue **#424** (`[POC Post-Train] Instruction & Code SFT fine-tuning with dual-mode reasoning gate`) requires applying multi-turn instruction and code SFT to the Small MoE checkpoint (`config/code-small-moe.yaml`, ~685M total params) while integrating the dual-mode reasoning gate (#362).

While the repository already has the single response-masked SFT driver (`scripts/sft.py`), Qwen ChatML renderer/masker (`src/data/chat_template.py`), separate instruct/reasoning/tool builders (`src/data/instruct_sft.py`, `src/data/reasoning_sft.py`, `src/data/tool_sft.py`), and the serving-time `AdaptiveReasoningGate` (`src/serve/generate.py`), four concrete gaps block an end-to-end, verifiable POC SFT pass on the Small MoE checkpoint:

1. **No unified dual-mode SFT corpus builder**: There is no clean-license builder that combines (a) direct-mode FIM inline completion examples (with response masking strictly on the middle completion and zero `<think>`/`</think>` tokens) and (b) multi-turn instruction refactoring, bugfixing, and code generation examples under strict ChatML (`<|im_start|>` / `<|im_end|>`) with `<think>...</think>` reasoning traces on complex prompts and direct answers on simple prompts, enforcing strict dual-mode formatting invariants at build time.
2. **`sft_corpus.py` / `scripts/sft.py` lack a `dual_mode` form**: `src/data/sft_corpus.py::FORMS` registers `instruct`, `reasoning`, and `tool`, but has no `dual_mode` form with dual-mode manifest validation (verifying `chat_eos == "<|im_end|>"`, `template == "qwen-chatml"`, and mode balance metadata).
3. **Incomplete direct-mode token suppression in `AdaptiveReasoningGate`**: `src/serve/generate.py::AdaptiveReasoningGate.filter_logits` masks `think_token_ids` (`<think>`) in direct/FIM mode, but does not mask `think_close_ids` (`</think>`), allowing stray close tags during FIM completions.
4. **No POC Small MoE SFT orchestrator or automated #424 acceptance battery**: There is no portable orchestrator (`src/train/poc_sft.py`, `scripts/poc_sft.py`) to plan/validate Small MoE SFT runs (`config/code-small-moe.yaml` + `scripts/sft.py`), verify 100% ChatML & dual-mode format compliance across a curated FIM + multi-turn refactor/bugfix/codegen test prompt battery, and enforce the sub-second FIM completion latency gate with reasoning enabled on complex prompts.

## What Changes

- **Dual-mode SFT corpus builder (`src/data/dual_mode_sft.py`)**:
  - Add a portable, above-the-seam builder that constructs clean-license dual-mode SFT records covering:
    - **Direct-mode FIM completions**: `<|fim_prefix|>...<|fim_suffix|>...<|fim_middle|>` prompts paired with direct middle completions (response-masked on completion + stop token, strictly zero `<think>`/`</think>` tokens).
    - **Multi-turn instruction refactoring, bugfixing, and code generation**: ChatML-formatted (`<|im_start|>` / `<|im_end|>`) conversations using `SYSTEM_PROMPT_REASONING` with balanced `<think>...</think>` chain-of-thought traces before the final answer/code on complex refactors/bugfixes, and `SYSTEM_PROMPT_DIRECT` without `<think>` tokens on direct codegen prompts.
  - Enforce strict ChatML schema & dual-mode training-time validation (`validate_chatml_record()` and `validate_dual_mode_record()`): every assistant turn terminates on `<|im_end|>`, `loss_mask == 0` on system/user/header tokens, `loss_mask == 1` only on assistant spans + `<|im_end|>`, zero `<think>`/`</think>` in direct/FIM targets, and balanced `<think>...</think>` followed by non-empty output in reasoning targets.
  - Provide deterministic offline checked-in handauthored fixtures (`handauthored_dual_mode_records()`) spanning Python, TypeScript, Rust, and Go refactoring, bugfixing, codegen, and FIM completions, plus clean-license HF source composition (`handauthored`, `code`, `architecture`, `opencodeinstruct`, `mot`, `openthoughts3` — all gated by `assert_dataset_allowed()` and default-on canary decontamination).
  - Write `shared/sft/cleaned/dual_mode/records.jsonl` and `shared/sft/tokenized/<tok>-<k>/dual_mode.jsonl` + `dual_mode-manifest.json` (defaulting to M12 49,152-vocab tokenizer with `--byte-fallback` for offline tests).
- **Single SFT driver integration (`src/data/sft_corpus.py`, `scripts/sft.py`)**:
  - Register `"dual_mode": ("dual_mode.jsonl", "dual_mode-manifest.json")` in `src/data/sft_corpus.py::FORMS` so `scripts/sft.py --corpus-form dual_mode` (and `auto` / multi-form mixing) trains seamlessly through the single SFT driver without introducing a separate trainer.
  - Enforce `validate_manifest()` (`chat_eos == "<|im_end|>"`, `template == "qwen-chatml"`) and validate `dual_mode` manifest fields (`mode_counts` with both `direct_fim` and `reasoning` > 0) when loading the `dual_mode` form.
- **Dual-mode reasoning gate hardening (`src/serve/generate.py`)**:
  - Update `AdaptiveReasoningGate.filter_logits()` so direct / FIM mode masks both `think_token_ids` (`<think>`) and `think_close_ids` (`</think>`) to `-inf`, preventing stray reasoning close tags during inline FIM completions.
- **POC Small MoE SFT orchestrator & acceptance battery (`src/train/poc_sft.py`, `scripts/poc_sft.py`)**:
  - Add a portable, above-the-seam orchestrator (`POCSFTPlan`, `plan`, `build-data`, `verify`, `run-smoke`) targeting `config/code-small-moe.yaml` (and supporting toy configs like `config/toy-moe.yaml` for fast hermetic E2E runs):
    - `plan`: validates Small MoE config compatibility, `--init` checkpoint path, ChatML `<|im_end|>` invariant, dual-mode dataset ratios, and emits the exact `scripts/sft.py --corpus-form dual_mode` launch command.
    - `build-data`: invokes `src.data.dual_mode_sft.build_dual_mode_sft` to materialize the clean-license dual-mode SFT corpus.
    - `verify`: runs the deterministic **Dual-Mode Prompt Battery** (`DEFAULT_PROMPT_BATTERY`, covering FIM completions, complex multi-turn refactors, bugfixes, and direct codegen) through `generate()` + `AdaptiveReasoningGate` (`mode="auto"`), checking:
      1. **100% ChatML & dual-mode format compliance** (`format_compliance_rate == 1.0`, zero malformed ChatML frames, zero `<think>`/`</think>` leakage in FIM completions, 100% balanced `<think>...</think>` + non-empty answer activation on complex refactor/bugfix prompts).
      2. **Sub-second FIM completion latency** (`fim_p95_latency_ms < max_fim_latency_ms`, default `1000.0 ms`, measured wall-clock across all FIM battery prompts) while reasoning remains enabled on complex prompts.
    - Emits a structured JSON verification report and exits non-zero under `--strict` if any acceptance criterion fails.

### Scope & Non-Goals

- **Affected GitHub Issue**: `#424` (`[POC Post-Train] Instruction & Code SFT fine-tuning with dual-mode reasoning gate`), integrating `#362` (adaptive dual-mode reasoning gate) and building on `#306` / `#101` (`scripts/sft.py` single driver) and `#422` (`config/code-small-moe.yaml`).
- **In Scope**: Clean-license dual-mode SFT corpus construction (FIM direct + multi-turn refactor/bugfix/codegen), `dual_mode` form registration in `sft_corpus.py` / `scripts/sft.py`, `AdaptiveReasoningGate` close-token suppression hardening, POC Small MoE SFT plan/orchestration CLI, and automated 100% format-compliance + sub-second FIM latency verification battery — all hermetically testable on local CPU/MLX without cloud GPU spend.
- **Non-Goals (explicitly out of scope)**:
  - RLVR / GRPO post-training passes (covered separately by `scripts/rlvr.py` / #103 / #460 / #488).
  - Live paid cloud GPU fine-tuning execution inside CI (all CI verification is hermetic using local toy-moe / deterministic mock models and offline handauthored fixtures).
  - Adding a second SFT trainer script (all SFT training MUST flow through `scripts/sft.py`).
  - Any live LSP calls during inference or inside the Rust harness (LSP remains strictly in Python RLVR).

## Capabilities

### New Capabilities

- `training/poc-sft-dual-mode-gate`: Small MoE POC SFT orchestration (`src/train/poc_sft.py`, `scripts/poc_sft.py`), `AdaptiveReasoningGate` close-token suppression in FIM/direct mode, and automated dual-mode prompt-battery verification enforcing 100% ChatML/dual-mode format compliance and sub-second FIM completion latency.

### Modified Capabilities

- `data/posttrain-corpus`: Add clean-license dual-mode SFT corpus builder (`src/data/dual_mode_sft.py`) combining direct-mode FIM completions and multi-turn instruction refactoring/bugfixing/codegen with strict ChatML and `<think>`/`</think>` masking validation, and register the `dual_mode` form in `src/data/sft_corpus.py` for `scripts/sft.py`.

## Impact

- **Portable modules added (MUST be registered in `tests/test_import_guard.py::PORTABLE_MODULES`)**:
  - `src/data/dual_mode_sft.py`
  - `src/train/poc_sft.py`
- **Modified modules & scripts**:
  - `src/data/sft_corpus.py` (register `dual_mode` form + manifest validation)
  - `src/serve/generate.py` (suppress `think_close_ids` alongside `think_token_ids` in direct/FIM mode)
  - `scripts/poc_sft.py` (new thin CLI orchestrator)
- **Tests & docs**:
  - Add `tests/test_dual_mode_sft.py` and `tests/test_poc_sft.py`; extend `tests/test_adaptive_reasoning.py`, `tests/test_sft_corpus.py`, `tests/test_import_guard.py`.
  - Update `docs/feature-matrix.md`, `docs/test-plan.md`, and `docs/design/11-post-training.md`.

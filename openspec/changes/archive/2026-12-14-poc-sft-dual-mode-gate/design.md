# Design: POC Instruction & Code SFT with Dual-Mode Reasoning Gate (#424)

## Overview

This design implements GitHub issue **#424** (`[POC Post-Train] Instruction & Code SFT fine-tuning with dual-mode reasoning gate`) as a clean vertical slice above Gorgon's single hardware seam (`src/model/interface.py`). All new data and orchestration modules are strictly portable (pure Python + `numpy` + stdlib; zero `torch`/`mlx` imports) and plug directly into the existing single SFT driver (`scripts/sft.py`) and serving-time `AdaptiveReasoningGate` (`src/serve/generate.py`, #362).

```mermaid
flowchart LR
    subgraph Data["1. Clean-License Dual-Mode SFT Data (Portable)"]
        S1["Handauthored & Clean HF Sources\n(Refactor, Bugfix, Codegen, FIM)"]
        S2["src/data/dual_mode_sft.py\nStrict ChatML + FIM Masking\n& Canary Decontamination"]
        S3["shared/sft/tokenized/<tok>-<k>/\ndual_mode.jsonl + dual_mode-manifest.json"]
        S1 --> S2 --> S3
    end

    subgraph Train["2. Single SFT Driver (Small MoE)"]
        T1["src/data/sft_corpus.py\nFORMS['dual_mode'] + Manifest Guard"]
        T2["scripts/sft.py --corpus-form dual_mode\nconfig/code-small-moe.yaml + --init"]
        T3["runs/poc_sft/weights.safetensors\n+ metrics.jsonl"]
        S3 --> T1 --> T2 --> T3
    end

    subgraph Verify["3. Dual-Mode Gate & Acceptance Battery"]
        V1["src/serve/generate.py\nAdaptiveReasoningGate (#362)\n(Suppresses <think> & </think> in FIM)"]
        V2["src/train/poc_sft.py & scripts/poc_sft.py\n100% ChatML/Dual-Mode Format Gate\n+ Sub-Second (<1000ms) FIM Latency Gate"]
        V3["dual_mode_sft_report.json\n(pass/fail verdict)"]
        T3 --> V1 --> V2 --> V3
    end
```

## Architecture & Module Contracts

### 1. Dual-Mode SFT Corpus Builder (`src/data/dual_mode_sft.py`)

**Hardware seam**: Strictly portable (registered in `tests/test_import_guard.py::PORTABLE_MODULES`).

**Record modes**:
- `"direct_fim"`: Inline FIM completion record.
  - Prompt: `<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>` (optionally wrapped in ChatML with `SYSTEM_PROMPT_DIRECT` or raw FIM sentinel prompt; for ChatML consistency with `SFTLoader` and serving, we render FIM records as raw FIM prompt + middle completion + `CHAT_EOS` `<|im_end|>` so `is_fim_prompt()` detects `<|fim_prefix|>` immediately, and `loss_mask` is `0` on the prefix/suffix/middle-header tokens and `1` strictly on the middle completion tokens + `<|im_end|>`).
  - Invariant: target completion MUST be non-empty and MUST NOT contain `<think>` or `</think>`.
- `"direct_chat"`: Direct single/multi-turn code generation without reasoning traces.
  - Rendered via `chat_template.render(messages, mode=MODE_DIRECT)` (injecting `SYSTEM_PROMPT_DIRECT` if no system turn exists).
  - Masked via `chat_template.response_spans(messages, tokenizer)` so `loss_mask == 1` only on assistant content + trailing `<|im_end|>`.
  - Invariant: assistant turns MUST NOT contain `<think>` or `</think>`.
- `"reasoning"`: Multi-turn instruction refactoring, bugfixing, and complex code generation.
  - Rendered via `chat_template.render(messages, mode=MODE_REASONING)` (injecting `SYSTEM_PROMPT_REASONING` if no system turn exists).
  - Every assistant turn that performs complex reasoning wraps its chain of thought in `<think>\n...\n</think>\n` followed by non-empty final answer/code (matching `reasoning_traces.py` / `chat_template.py`).
  - Masked via `chat_template.response_spans(messages, tokenizer)`.
  - Invariant: every `<think>` has a matching `</think>`, reasoning body is non-empty, final answer/code after `</think>` is non-empty, and no nested or reopened `<think>` appears in the same assistant turn.

**Validation helpers**:
- `validate_chatml_text(text: str) -> list[str]`: checks strict ChatML framing (`<|im_start|>role\n...<|im_end|>`, valid roles `system|user|assistant`, balanced `<|im_start|>`/`<|im_end|>` count, no unclosed turn, no stray role headers inside content). Returns list of violation strings (empty == 100% compliant).
- `validate_dual_mode_record(record: dict) -> None`: validates mode (`direct_fim`, `direct_chat`, `reasoning`), ChatML schema (for chat records) or FIM sentinel schema (`<|fim_prefix|>`, `<|fim_suffix|>`, `<|fim_middle|>` for `direct_fim`), and mode-specific `<think>`/`</think>` invariants. Raises `ValueError` on any violation.

**Clean-license sources & offline fixtures**:
- `handauthored_dual_mode_records() -> list[dict]`: checked-in CC0 records covering:
  - Python, TypeScript, Rust, and Go FIM completions (`direct_fim`)
  - Multi-turn refactoring & bugfixing traces (`reasoning`)
  - Direct code generation pairs (`direct_chat`)
- `compose_dual_mode_sources(sources: Sequence[str], *, max_per_source: int | None = None) -> Iterator[dict]`: composes clean-license sources (`handauthored`, `code`, `architecture`, `opencodeinstruct`, `mot`, `openthoughts3`), tagging mode explicitly and enforcing `assert_dataset_allowed()` via the underlying loaders.
- `build_dual_mode_sft(rows, out_root, *, tokenizer="m12", model_id=None, seq_len=2048, byte_fallback=False, max_seq_len=2048, decontaminator=None, enforce_canaries=True) -> dict`:
  - Applies default-on `default_canary_decontaminator()` when `enforce_canaries=True`.
  - Validates every record with `validate_dual_mode_record()`.
  - Tokenizes and response-masks each record, verifying `max(ids) < vocab_size` (for M12, `< 49152`), `len(input_ids) == len(target_ids) == len(loss_mask)`, and `sum(loss_mask) > 0`.
  - Writes:
    - `<out_root>/sft/cleaned/dual_mode/records.jsonl`
    - `<out_root>/sft/tokenized/<tok>-<k>/dual_mode.jsonl`
    - `<out_root>/sft/tokenized/<tok>-<k>/dual_mode-manifest.json` with:
      ```json
      {
        "form": "dual_mode",
        "dual_mode": true,
        "tokenizer": "m12",
        "model_id": null,
        "seq_len": 2048,
        "template": "qwen-chatml",
        "chat_eos": "<|im_end|>",
        "n_records": 24,
        "n_skipped": 0,
        "n_decontam_dropped": 0,
        "mode_counts": {"direct_fim": 8, "direct_chat": 4, "reasoning": 12}
      }
      ```

### 2. Single SFT Driver Form Registration (`src/data/sft_corpus.py`)

- Add `"dual_mode": ("dual_mode.jsonl", "dual_mode-manifest.json")` to `FORMS`.
- In `resolve_sft_corpus()`, when resolving `"dual_mode"`, after `validate_manifest(man_path, manifest)` passes, additionally verify:
  - `manifest.get("dual_mode") is True`
  - `mode_counts = manifest.get("mode_counts") or {}` has `int(mode_counts.get("direct_fim", 0)) > 0` and `int(mode_counts.get("reasoning", 0)) > 0`.
  - Raise a descriptive `ValueError` if either mode is missing or zero.
- Because `scripts/sft.py` reads `SFT_FORMS` dynamically from `src.data.sft_corpus`, `scripts/sft.py --corpus-form dual_mode` works immediately with zero driver duplication.

### 3. Dual-Mode Reasoning Gate Hardening (`src/serve/generate.py`)

- In `AdaptiveReasoningGate.filter_logits()`:
  ```python
  # Direct / FIM mode: strictly disallow reasoning tokens (<think> and </think>)
  if self.mode == "direct" or self.is_fim:
      for tid in self.think_token_ids | self.think_close_ids:
          if 0 <= tid < vocab_size:
              row[tid] = -np.inf
      return row
  ```
- Preserves exact existing behavior for `reasoning` mode (`max_reasoning_tokens` enforcement, forced `</think>` on limit, and forbidding `<think>` reopening after `reasoning_completed`).

### 4. POC Small MoE SFT Orchestrator & Verification Battery (`src/train/poc_sft.py`, `scripts/poc_sft.py`)

**Hardware seam**: `src/train/poc_sft.py` is strictly portable (registered in `tests/test_import_guard.py::PORTABLE_MODULES`). `scripts/poc_sft.py` is a thin CLI wrapper.

**`POCSFTPlan` dataclass & validation**:
- Defaults:
  - `config_path`: `config/code-small-moe.yaml`
  - `init_checkpoint`: `runs/small_moe_poc/weights.safetensors`
  - `data_dir`: `data/shared/sft/tokenized/m12-2k`
  - `out_dir`: `runs/poc_sft_dual_mode`
  - `corpus_forms`: `("dual_mode",)`
  - `epochs`: `2`, `batch_size`: `4`, `grad_accum`: `8`, `base_lr`: `2e-5`, `grad_clip`: `1.0`, `val_frac`: `0.05`, `seed`: `0`, `max_len`: `None` (defaults to `cfg.seq_len`)
  - `max_fim_latency_ms`: `1000.0`
  - `max_reasoning_tokens`: `256`
- `validate()` loads `MambaConfig` via `load_config(str(self.config_path))`, validates positive `epochs`/`batch_size`/`grad_accum`/`base_lr`/`grad_clip`, `0 < val_frac < 1`, `max_len <= cfg.seq_len` (when set), and non-empty `corpus_forms` with no `reasoning-packed`.
- `build_sft_command() -> list[str]`: returns the exact `[sys.executable, "scripts/sft.py", "--config", ..., "--data", ..., "--corpus-form", ..., "--init", ..., "--out", ...]` command list.

**`PromptBatteryCase` & `DEFAULT_PROMPT_BATTERY`**:
- Curated deterministic test battery covering:
  - **FIM inline completions** (`mode="direct_fim"`): Python, TypeScript, Rust, Go `<|fim_prefix|>...<|fim_suffix|>...<|fim_middle|>` prompts.
  - **Complex multi-turn refactors & bugfixes** (`mode="reasoning"`): multi-turn ChatML conversations requiring structured `<think>...</think>` reasoning traces followed by refactored/fixed code.
  - **Direct code generation** (`mode="direct_chat"`): concise ChatML direct completion prompts with `SYSTEM_PROMPT_DIRECT` expecting zero `<think>` tokens.

**`evaluate_dual_mode_battery(...) -> dict`**:
- Accepts a model (real `MambaModel` behind `SessionStore`, or a deterministic mock/stub model for hermetic unit tests), tokenizer (`encode`/`decode` + special token ID resolution for `<|fim_prefix|>`, `<think>`, `</think>`, `<|im_end|>`), optional custom `battery`, `max_new_tokens`, `max_reasoning_tokens`, `max_fim_latency_ms=1000.0`, and `temperature=0.0` (greedy deterministic default).
- For each case:
  - Encodes prompt (`is_fim_prompt()` / ChatML `render(..., add_generation_prompt=True)`).
  - Runs `generate()` with `AdaptiveReasoningGate` enabled (`adaptive_reasoning=True`, `mode="auto"` for FIM/reasoning, `"direct"` for `direct_chat`, `eos_id=im_end_id`), timing wall-clock latency via `time.perf_counter()`.
  - Checks:
    1. **ChatML compliance**: rendered prompt + completion + `<|im_end|>` passes `validate_chatml_text()` (for chat cases) or valid FIM completion with zero ChatML/prompt-echo framing (for FIM cases).
    2. **Mode gating compliance**:
       - `direct_fim` / `direct_chat`: zero `<think>` and zero `</think>` tokens in generated IDs and decoded text, non-empty completion.
       - `reasoning`: contains balanced `<think>...</think>` with non-empty reasoning body, does not reopen `<think>`, reasoning length `<= max_reasoning_tokens`, and non-empty answer/code after `</think>`.
    3. **FIM latency**: records per-FIM latency in ms; computes `fim_mean_latency_ms`, `fim_p95_latency_ms`, `fim_max_latency_ms`; requires `fim_p95_latency_ms < max_fim_latency_ms` (default `< 1000.0 ms`).
- Returns structured JSON-serializable report:
  - `n_cases`, `n_passed`, `format_compliance_rate`
  - `fim_cases`, `fim_think_leakage_count`, `fim_mean_latency_ms`, `fim_p95_latency_ms`, `fim_max_latency_ms`, `max_fim_latency_ms`, `fim_latency_passed`
  - `reasoning_cases`, `complex_reasoning_activation_rate`
  - `passed` (`format_compliance_rate == 1.0 and fim_think_leakage_count == 0 and complex_reasoning_activation_rate == 1.0 and fim_latency_passed`)
  - `cases`: per-case diagnostic records with `id`, `mode`, `passed`, `latency_ms`, `violations`.

**CLI (`scripts/poc_sft.py`) subcommands**:
- `plan`: validate `POCSFTPlan`, print summary + exact `scripts/sft.py` command (and optional `--json-out`).
- `build-data`: run `build_dual_mode_sft` (`--sources`, `--out-root`, `--tokenizer`, `--seq-len`, `--byte-fallback`).
- `verify`: run `evaluate_dual_mode_battery` (`--config`, `--weights`, `--backend`, `--stub-model`, `--byte-fallback`, `--max-fim-latency-ms`, `--max-reasoning-tokens`, `--json-out`, `--strict`). Exits `0` on pass, `1` on `--strict` verification failure.

## Edge Cases & Risks

1. **ByteTokenizer vs. M12/Qwen3 special tokens**: Under `ByteTokenizer`, `<think>` and `</think>` are multi-byte UTF-8 sequences rather than single token IDs. `validate_dual_mode_record()` and `evaluate_dual_mode_battery()` validate both token-ID level (when special IDs are single tokens) and decoded-text level (`"<think>" in text`, `"</think>" in text`) so both real tokenizers and offline `--byte-fallback` tests enforce the exact same contract.
2. **Over-length dropping vs. truncation**: Preserves the #306 invariant — over-length records are dropped and counted (`n_skipped`), never truncated, so assistant spans and `<|im_end|>` are never clipped.
3. **Hardware seam isolation**: Neither `src/data/dual_mode_sft.py` nor `src/train/poc_sft.py` may import `torch` or `mlx` at module level. `scripts/poc_sft.py verify` loads backends lazily inside the CLI handler only when `--stub-model` is not set.
4. **No duplicate SFT trainer**: All training runs execute `scripts/sft.py --corpus-form dual_mode`; `scripts/poc_sft.py` orchestrates planning, data preparation, and post-SFT battery verification.

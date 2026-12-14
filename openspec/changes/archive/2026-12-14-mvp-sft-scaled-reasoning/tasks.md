# Tasks: Scaled Multi-Turn Instruction & Repository Reasoning SFT (#433)

## 1. Single SFT Driver 32k Long-Context Overrides
- [x] 1.1 Add `--seq-len` and `--rope-base` optional CLI arguments and a validated `apply_sft_config_overrides()` helper to `scripts/sft.py` so `config/code-large-v2.yaml` can scale to `seq_len=32768` and `rope_base=1_000_000.0` without duplicating trainers or configs, failing fast on non-positive/non-finite values.
- [x] 1.2 Ensure `scripts/sft.py` defaults `max_len` to the overridden `cfg.seq_len` and passes the overridden `cfg.seq_len` to `SFTLoader` while preserving exact backward compatibility when `--seq-len` and `--rope-base` are omitted.

## 2. Dual-Mode Corpus Tool-Calling Validation & Clean-License Multi-File Repo Sources
- [x] 2.1 Add `validate_tool_calls_in_turn()` and `_extract_declared_tools()` to `src/data/dual_mode_sft.py`, enforcing balanced `<tool_call>...</tool_call>` tags, valid JSON object payloads (`name` + `arguments`), schema conformance against declared `<tools>` via `tool_sources.validate_call_against_tools()`, prohibition of `<tool_call>` inside `<think>...</think>`, and prohibition of live-LSP tool names (`tsserver`/`tsc`/`lsp`).
- [x] 2.2 Wire `validate_tool_calls_in_turn()` into `src/data/dual_mode_sft.py::validate_dual_mode_record()` whenever `<tools>` is declared or `<tool_call>`/`</tool_call>` appears in assistant turns.
- [x] 2.3 Add clean-license CC0 `mvp_repo_dual_mode_records()` (multi-file refactoring, test synthesis, architecture Q&A, and tool-calling dialogues across Python, TypeScript, Rust, and Go) and add `"mvp_repo"` and `"tool"` to `DUAL_MODE_SOURCES` in `src/data/dual_mode_sft.py`.

## 3. Portable MVP SFT Orchestrator & Verification Suite
- [x] 3.1 Create `src/train/mvp_sft.py` (strictly above the hardware seam — pure Python + numpy + stdlib; zero `mlx`/`torch`/`bitsandbytes`) implementing `MVPSFTPlan` targeting `config/code-large-v2.yaml` at 32k context (`seq_len=32768`, `rope_base=1_000_000.0`), `validate()`, `build_sft_command()`, and `to_dict()`.
- [x] 3.2 Implement `build_held_out_dialogue_battery(n_dialogues=1000, seed=42)` and `evaluate_chatml_and_tool_battery()` in `src/train/mvp_sft.py`, driving `src/serve/generate.py::generate()` with `AdaptiveReasoningGate` (#362) and enforcing `chatml_adherence_rate == 1.0`, `tool_schema_adherence_rate == 1.0`, `reasoning_activation_rate == 1.0`, and `direct_think_leakage_count == 0` across 1,000 held-out dialogues.
- [x] 3.3 Implement `build_multifile_context_probes()` and `evaluate_multifile_context_retention()` in `src/train/mvp_sft.py`, constructing deterministic multi-file repository windows up to `32,768` tokens (default tiers `4096, 8192, 16384, 32768`) with cross-file facts across begin/middle/end files and verifying `max_verified_context_tokens >= 32768`, `overall_retention_rate >= min_retention_rate`, and `chatml_adherence_rate == 1.0`.
- [x] 3.4 Implement deterministic `MVPSFTStubModel` in `src/train/mvp_sft.py` with fault-injection flags (`corrupt_chatml_every`, `corrupt_tool_schema`, `unclosed_think`, `leak_think_on_direct`, `context_retention_limit`) for hermetic offline testing.
- [x] 3.5 Create CLI `scripts/mvp_sft.py` with `plan`, `build-data`, and `verify` (`--strict`, `--stub-model`, `--byte-fallback`, `--n-dialogues 1000`, `--context-lengths 4096 8192 16384 32768`, `--json-out`, and real-checkpoint `--config`/`--weights` support).

## 4. Hardware Seam Registration & Tests
- [x] 4.1 Register `"src.train.mvp_sft"` in `tests/test_import_guard.py::PORTABLE_MODULES` and verify `tests/test_import_guard.py` passes cleanly.
- [x] 4.2 Extend `tests/test_dual_mode_sft.py` with unit tests for `validate_tool_calls_in_turn()` (valid calls, unknown tool, missing required arg, malformed JSON, unclosed tag, `<tool_call>` inside `<think>`, live-LSP tool rejection) and `mvp_repo` + `tool` 32k corpus building.
- [x] 4.3 Create `tests/test_mvp_sft.py` covering:
  - `MVPSFTPlan` validation (valid 32k `config/code-large-v2.yaml` plan, exact `scripts/sft.py` command emission, rejection of short context without override, `max_len > seq_len`, invalid LR/rope_base, packed corpus form).
  - Full 1,000-dialogue held-out battery (`evaluate_chatml_and_tool_battery` passing at 100% ChatML + 100% tool schema + 100% reasoning activation + 0 direct `<think>` leaks) and fault-injection failure tests (single ChatML corruption, tool schema error, unclosed `<think>`, direct `<think>` leak).
  - Multi-file 32k context retention probe (`evaluate_multifile_context_retention` passing up to `32,768` tokens and failing when `context_retention_limit=16384`).
  - CLI round-trip tests for `scripts/mvp_sft.py plan`, `build-data`, and `verify --stub-model --byte-fallback --strict` (both passing exit 0 and fault-injected exit 1).
  - Backend-gated (`pytest.mark.skipif` when neither MLX nor CUDA/torch is available) E2E test invoking `scripts/sft.py --seq-len ... --rope-base ... --corpus-form dual_mode` on `config/toy-moe.yaml` with `mvp_repo` + `handauthored` data.

## 5. Living Documentation Updates
- [x] 5.1 Document MVP 32k Scaled Multi-Turn Instruction & Repository Reasoning SFT (`#433`) in `docs/design/11-post-training.md`.
- [x] 5.2 Add the `#433` capability row to `docs/feature-matrix.md` (with `‡` note for live GPU cluster run) and corresponding test coverage row to `docs/test-plan.md`.

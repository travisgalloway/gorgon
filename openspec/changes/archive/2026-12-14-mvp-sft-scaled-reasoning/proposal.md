# Proposal: Scaled Multi-Turn Instruction & Repository Reasoning SFT (#433)

## Why

Following Phase 1 POC Small MoE dual-mode SFT (#424) and Phase 2 MVP 50B–70B multi-GPU pretraining & weight consolidation (#430–#432), Gorgon needs a full-scale post-training SFT pipeline targeting the MVP base checkpoint (`config/code-large-v2.yaml`, ~4.84B total / ~1.14B active paired `[Mixer + MoE]` backbone with Engram memory). Specifically:

1. `scripts/sft.py` currently inherits `cfg.seq_len` (`2048`) and `cfg.rope_base` (`10000.0`) directly from the YAML config, with no CLI override to scale SFT to the Stage 2 32k long-context regime (`--seq-len 32768 --rope-base 1000000.0`).
2. `src/data/dual_mode_sft.py` validates ChatML framing, FIM sentinels, and `<think>...</think>` traces, but does not yet enforce strict `<tool_call>` JSON/parameter schema validation against declared `<tools>` or provide clean-license multi-file repository reasoning, test synthesis, and architecture Q&A fixtures.
3. There is no MVP-scale SFT orchestrator or acceptance verification harness proving the two #433 release gates:
   - **100% ChatML adherence across 1,000 held-out evaluation dialogues** (plus 100% tool-calling schema adherence and dual-mode `<think>`/`</think>` gating).
   - **Robust multi-file context retention up to 32k tokens** (`32,768` tokens across beginning, middle, and end repository files).

## What Changes

1. **Extend single SFT driver (`scripts/sft.py`) for 32k long-context SFT** (zero duplicate trainers):
   - Add optional `--seq-len` and `--rope-base` overrides that validate positive finite values and update the loaded `MambaConfig` via `dataclasses.replace()`, defaulting `max_len` to the effective `cfg.seq_len`.
2. **Extend dual-mode corpus builder (`src/data/dual_mode_sft.py`)**:
   - Add `validate_tool_calls_in_turn()` enforcing balanced `<tool_call>...</tool_call>` tags, valid JSON object payloads (`name` + `arguments`), schema validation against declared `<tools>` via `tool_sources.validate_call_against_tools()`, prohibition of `<tool_call>` inside `<think>...</think>`, and prohibition of live-LSP tool calls (`tsserver`/`tsc`/`lsp` remain strictly in Python RLVR).
   - Wire tool-call validation into `validate_dual_mode_record()`.
   - Add clean-license CC0 `mvp_repo` source covering multi-file repository reasoning, code refactoring, test synthesis, architecture Q&A, and tool-calling dialogues, plus a `tool` source bridge to `src/data/tool_sources.py`.
3. **Add portable MVP SFT orchestrator & acceptance suite (`src/train/mvp_sft.py`, CLI `scripts/mvp_sft.py`)**:
   - `MVPSFTPlan`: validates MVP SFT plans targeting `config/code-large-v2.yaml` at 32k context (`seq_len=32768`, `rope_base=1_000_000.0`, `init_checkpoint=runs/mvp-pretrain/weights.safetensors`) and emits exact reproducible `scripts/sft.py` launch commands.
   - `build_held_out_dialogue_battery(n_dialogues=1000, seed=42)` & `evaluate_chatml_and_tool_battery()`: deterministic 1,000-dialogue held-out evaluation battery across refactoring, test synthesis, multi-file architecture Q&A, tool-calling/abstention, and direct/FIM modes under `AdaptiveReasoningGate` (#362), enforcing `chatml_adherence_rate == 1.0`, `tool_schema_adherence_rate == 1.0`, `reasoning_activation_rate == 1.0`, and `direct_think_leakage_count == 0`.
   - `build_multifile_context_probes()` & `evaluate_multifile_context_retention()`: multi-file repository context retention probes up to `32,768` tokens verifying cross-file symbol/fact recall across beginning, middle, and end positions.
   - `MVPSFTStubModel`: deterministic portable stub with fault-injection toggles (`corrupt_chatml_every`, `corrupt_tool_schema`, `unclosed_think`, `leak_think_on_direct`, `context_retention_limit`) for hermetic offline CI verification.
4. **Register portable seam & update living documentation**:
   - Add `src.train.mvp_sft` to `tests/test_import_guard.py::PORTABLE_MODULES`.
   - Add comprehensive unit, CLI, fault-injection, and backend-gated E2E tests in `tests/test_mvp_sft.py` and `tests/test_dual_mode_sft.py`.
   - Update `docs/design/11-post-training.md`, `docs/feature-matrix.md`, and `docs/test-plan.md`.

## Capabilities

### New Capabilities
- `training/mvp-sft-scaled-reasoning`: Full-scale MVP 32k-context multi-turn instruction, repository reasoning, dual-mode `<think>` gating, tool-calling schema enforcement, 1,000-dialogue ChatML adherence verification, and 32k multi-file context retention gating (#433).

### Modified Capabilities
- None (extends `scripts/sft.py` and `src/data/dual_mode_sft.py` with strictly backward-compatible flags and sources).

## Impact

- **Affected code**: `scripts/sft.py`, `src/data/dual_mode_sft.py`, `src/train/mvp_sft.py` (new), `scripts/mvp_sft.py` (new).
- **Affected tests**: `tests/test_import_guard.py`, `tests/test_dual_mode_sft.py`, `tests/test_mvp_sft.py` (new).
- **Affected docs**: `docs/design/11-post-training.md`, `docs/feature-matrix.md`, `docs/test-plan.md`.
- **Hard boundaries preserved**: Zero hardware imports above `src/model/interface.py`, zero duplicate SFT trainers, clean-license CC0/permissive data only, and zero live-LSP tool calls in inference/SFT tool schemas.

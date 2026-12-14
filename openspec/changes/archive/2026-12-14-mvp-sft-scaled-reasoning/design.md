# Design: Scaled Multi-Turn Instruction & Repository Reasoning SFT (#433)

## Context

Phase 3 (`#433`) scales Gorgon's dual-mode SFT pipeline from the Phase 1 Small MoE POC (`#424`, 2k context) to the MVP base checkpoint (`config/code-large-v2.yaml`, ~4.84B total / ~1.14B active paired `[Mixer + MoE]` with Engram) at 32k context (`seq_len=32768`, `rope_base=1_000_000.0`).

All orchestration, corpus validation, and verification logic must live strictly **above the hardware seam** (`src/model/interface.py`) with zero `mlx`, `torch`, or `bitsandbytes` imports, reuse the single SFT trainer (`scripts/sft.py`), and keep `src/lsp/` strictly confined to Python RLVR (never in live inference or tool-calling schemas).

## Architecture Overview

```mermaid
flowchart LR
    subgraph Data["Portable Corpus Pipeline (Above Seam)"]
        S1["mvp_repo + handauthored\n+ code + architecture\n+ mot + openthoughts3 + tool"] --> DM["src/data/dual_mode_sft.py\nChatML + <think> + <tool_call> schema gate"]
        DM --> ART["shared/sft/tokenized/<tok>-32k/\ndual_mode.jsonl + manifest"]
    end

    subgraph Driver["Single SFT Driver"]
        PLAN["src/train/mvp_sft.py\nMVPSFTPlan (32k, RoPE 1M)"] --> SFT["scripts/sft.py\n--seq-len 32768 --rope-base 1e6\n--corpus-form dual_mode"]
        ART --> SFT
        BASE["runs/mvp-pretrain/\nweights.safetensors"] --> SFT
        SFT --> CKPT["runs/mvp_sft_scaled_reasoning/\nweights.safetensors"]
    end

    subgraph Verify["Deterministic Acceptance Gate (scripts/mvp_sft.py verify)"]
        CKPT --> GATE["src/serve/generate.py\nAdaptiveReasoningGate (#362)"]
        GATE --> B1000["1,000-Dialogue Held-Out Battery\n100% ChatML + 100% Tool Schema\n+ Dual-Mode <think> Gating"]
        GATE --> C32K["Multi-File 32k Context Probes\n4k / 8k / 16k / 32k Cross-File Recall\n(Begin / Mid / End Positions)"]
    end
```

## Key Design Decisions

### 1. Extending `scripts/sft.py` In-Place (Zero Duplicate Trainers)
- Add `--seq-len` (`Optional[int]`, default `None`) and `--rope-base` (`Optional[float]`, default `None`) to `scripts/sft.py::_parse_args()`.
- Validate `--seq-len > 0` and finite `--rope-base > 0` via a portable helper (`apply_sft_config_overrides(cfg, seq_len=..., rope_base=...)`) using `dataclasses.replace()`, so `config/code-large-v2.yaml` (`seq_len=2048`, `rope_base=10000.0`) scales cleanly to Stage 2 32k long-context SFT without creating duplicate YAML files or a second SFT trainer.
- When `--max-len` is omitted, `max_len` automatically resolves to the overridden `cfg.seq_len` (`32768`), dropping (never truncating) over-length records.

### 2. Strict Tool-Calling Schema Validation in `src/data/dual_mode_sft.py`
- Add `validate_tool_calls_in_turn(content: str, tools: Sequence[dict]) -> List[str]`:
  - Checks balanced `<tool_call>` and `</tool_call>` counts and non-overlapping spans.
  - Rejects any `<tool_call>` appearing inside `<think>...</think>`.
  - Parses each `<tool_call>...</tool_call>` block with `json.loads()` and verifies it is a JSON object with non-empty string `"name"` and dict `"arguments"`.
  - Rejects live-LSP tool names (`tsserver`, `tsc`, `lsp_*`, `run_lsp`) to enforce the `AGENTS.md` hard boundary.
  - Validates each call against the declared `<tools>[...]</tools>` list using `tool_sources.validate_call_against_tools(call, list(tools))`.
- Extract declared tools from the system turn via a shared helper `_extract_declared_tools(messages)` (mirroring `tool_sft._row_tools`).
- Wire `validate_tool_calls_in_turn()` into `validate_dual_mode_record()` whenever `<tools>` is declared or `<tool_call>`/`</tool_call>` appears in an assistant turn.
- Add `mvp_repo_dual_mode_records()` (clean-license CC0 multi-file refactoring, test synthesis, architecture Q&A, and tool-calling dialogues) and add `"mvp_repo"` and `"tool"` to `DUAL_MODE_SOURCES`.

### 3. Portable MVP SFT Orchestrator & Verification Suite (`src/train/mvp_sft.py` + `scripts/mvp_sft.py`)
- **`MVPSFTPlan`**:
  - Defaults: `config_path=Path("config/code-large-v2.yaml")`, `init_checkpoint=Path("runs/mvp-pretrain/weights.safetensors")`, `data_dir=Path("data/shared/sft/tokenized/m12-32k")`, `out_dir=Path("runs/mvp_sft_scaled_reasoning")`, `corpus_forms=("dual_mode",)`, `seq_len=32768`, `rope_base=1_000_000.0`, `epochs=2`, `batch_size=2`, `grad_accum=16`, `base_lr=1.5e-5`, `grad_clip=1.0`, `val_frac=0.05`, `seed=42`, `max_reasoning_tokens=1024`, `max_fim_latency_ms=1000.0`, `allow_short_context=False`.
  - Validates `seq_len >= 32768` unless `allow_short_context=True` (for toy-model smoke tests), `rope_base > 0`, `max_len <= seq_len`, non-empty `corpus_forms` with no `PACKED_FORMS`, and emits exact `scripts/sft.py` commands.
- **1,000-Dialogue Held-Out Battery (`build_held_out_dialogue_battery`, `evaluate_chatml_and_tool_battery`)**:
  - Deterministically synthesizes `n_dialogues` (default `1000`) distinct held-out dialogues across 5 balanced categories (200 each at `n=1000`):
    1. `refactoring` (`reasoning`, multi-turn, Py/TS/Rust/Go)
    2. `test_synthesis` (`reasoning`, multi-turn, pytest/vitest/cargo/go test)
    3. `architecture_qa` (`reasoning`, multi-file architecture analysis)
    4. `tool_calling` (`reasoning` with `<tools>` schemas — mix of valid `<tool_call>`, multi-turn `<tool_response>` follow-up, and restraint/abstention)
    5. `direct_and_fim` (100 `direct_chat` + 100 `direct_fim` — enforces zero `<think>`/`</think>` leakage)
  - Drives `src/serve/generate.py::generate()` with `AdaptiveReasoningGate` enabled.
  - Enforces: `chatml_adherence_rate == 1.0`, `tool_schema_adherence_rate == 1.0`, `reasoning_activation_rate == 1.0`, `direct_think_leakage_count == 0`.
- **Multi-File 32k Context Retention Probe (`build_multifile_context_probes`, `evaluate_multifile_context_retention`)**:
  - Generates deterministic multi-file repositories (`# --- file: pkg/<mod>.py ---`) padded cleanly to exact token tiers `(4096, 8192, 16384, 32768)` using the active tokenizer (byte-fallback or real BPE), placing cross-file symbol/config facts across `begin` (~10%), `middle` (~50%), and `end` (~90%) files.
  - Asks a multi-file synthesis question requiring recall of the exact cross-file tokens/identifiers from both early and late files.
  - Verifies `max_verified_context_tokens >= 32768`, `overall_retention_rate >= min_retention_rate` (default `1.0`), and `chatml_adherence_rate == 1.0` + balanced `<think>...</think>`.
- **Hermetic Stub (`MVPSFTStubModel`)**:
  - Implements `SessionStore` protocol (`init_state`, `prefill(last_only=True)`, `step`, `clone_state`) in pure NumPy.
  - Extracts ground-truth cross-file facts from the prompt for 32k probes unless `len(prompt_ids) > context_retention_limit`, ensuring tests genuinely verify both passing 32k recall and failing context degradation.
  - Supports fault injection (`corrupt_chatml_every`, `corrupt_tool_schema`, `unclosed_think`, `leak_think_on_direct`, `context_retention_limit`).

## Risks / Trade-offs

- **CI runtime for 1,000 dialogues + 32k probes**: Running 1,000 full decode loops in Python could be slow if completions are verbose or `prefill()` allocates full `(1, 32768, V)` arrays. Mitigation: `generate()` uses `last_only=True` (so `prefill()` allocates only `(1, V)`), and `MVPSFTStubModel` emits concise, realistic, fully valid ChatML + `<think>` + code/tool replies (~60–100 bytes), keeping the full 1,000-dialogue + 32k-context test under ~3 seconds on CPU.
- **No-backend portable CI**: Real-model E2E tests in `tests/test_mvp_sft.py` (running `scripts/sft.py --seq-len ... --corpus-form dual_mode` on `config/toy-moe.yaml`) MUST use a backend availability skip guard (`pytest.mark.skipif(not _HAS_BACKEND, ...)`) so portable no-backend CI runs cleanly.
- **Live cloud GPU execution**: Full ~4.84B MVP SFT training on real 32k GPU clusters is flagged with `‡` in `docs/feature-matrix.md` and `docs/test-plan.md`, consistent with `#424` and `#430`–`#432`.

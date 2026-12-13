# Proposal

## Why

Gorgon's Stage 3 50B–70B pretraining budget currently relies on byte-offset PSM FIM, a two-stage corpus split without explicit RoPE base transition or linear-to-zero WSD decay, and single-checkpoint consolidation. Literature review (`docs/design/24-architecture-research-review.md`, GitHub issue `#490`) shows that Tree-sitter AST-FIM (arXiv:2506.00204), a 3-stage WSD curriculum with long-context repo mid-training (`10k -> 1M` RoPE base), and 2–3x OLMo-2 annealing checkpoint souping (arXiv:2501.00656) yield +5–7 pts on FIM benchmarks and substantially higher small-budget pretraining ROI ahead of cloud Stage 3 runs.

## What Changes

- **Tree-sitter AST-FIM (`src/data/ast_fim.py`, integrated into `src/data/shard.py` and `src/data/datatrove_pipeline.py`)**:
  - Add a portable, 100% deterministic AST-FIM transformer that mixes complete Tree-sitter AST-node masks (when a grammar such as TypeScript or Python is available) with UTF-8 / line-level structural fallback cuts at a configurable code-slice rate (`0.50` default).
  - Guarantee byte-identical macOS/Linux shard parity via seeded deterministic PRNG and zero sub-token or mid-codepoint cut corruption, emitting FIM provenance metadata in `manifest.json`.
- **3-Stage WSD Curriculum (`config/code-large-v2.yaml`, `src/train/curriculum.py`, `src/train/schedule.py`, `src/model/blocks.py`, `src/model/cuda_backend.py`, `src/model/mlx_backend.py`)**:
  - Add a declarative 3-stage WSD curriculum schema (`WSDStageSpec`, `WSDCurriculumConfig`) configured in `config/code-large-v2.yaml` as the single source of truth:
    - Stage 1 (75–80%): Stable core @ 4k–8k context, RoPE base `10_000`, AST-FIM on code.
    - Stage 2 (10–15%): Topologically sorted repo-level mid-training @ 8k–32k context, attention RoPE base `10_000 -> 1_000_000`.
    - Stage 3 (10%): Linear LR decay to `0.0` @ 32k–64k context on highest-purity code/textbooks/repo AST-FIM.
  - Extend `WSDSchedule` to support `decay_shape="linear"` with `min_lr_ratio=0.0` (preserving existing `sqrt`/`cosine` validation).
  - Add `rope_base: float = 10000.0` to `MambaConfig` and wire it through `_rope_cos_sin` in both `cuda_backend.py` and `mlx_backend.py` (defaulting to `10000.0` for full backward compatibility).
- **Portable Annealing Checkpoint Souping (`src/train/checkpoint_soup.py`, `scripts/soup_checkpoints.py`)**:
  - Add a pure numpy/safetensors weight-averaging utility above the hardware seam for 2–3x OLMo-2 annealing checkpoint souping (arXiv:2501.00656).
  - Support uniform and custom-weighted averaging accumulated in `fp32` with exact dtype preservation (including `bf16`/`fp16`/`fp32`), strict key/shape/finiteness validation, config sidecar compatibility checks, SHA-256 `soup_manifest.json` emission, optional finite val-loss / backend load verification, and a CLI entry point.
- **Portable Seam & Docs**:
  - Register `src.data.ast_fim` and `src.train.checkpoint_soup` in `tests/test_import_guard.py::PORTABLE_MODULES`.
  - Update `docs/feature-matrix.md` and `docs/test-plan.md` in the same commit.

### Explicit Scope & Non-Goals

- **In scope (`#490`)**: Deterministic Python AST-FIM module + packing pipeline integration, 3-stage WSD curriculum config + validation + `linear` decay to 0 + `rope_base` backend wiring, portable `safetensors` checkpoint souping utility + CLI, and unit/parity tests.
- **Non-goals**: Rewriting the native Swift `monica-tokenize` binary to link C tree-sitter grammars (the Python AST-FIM pre-transform produces clean FIM-formatted JSONL/text streams consumable by both `monica-tokenize` and Python `pack_sequences`), running live 50B-token cloud pretraining, or changing MoE routing/quantization/RLVR subsystems (`#462`, `#487`, `#488`, `#489`, `#491`).

## Capabilities

### New Capabilities
- `data/ast-fim-packing`: Deterministic Tree-sitter AST-FIM span masking with line-level structural fallback, UTF-8/character-boundary safety, and shard packing integration.
- `training/wsd-three-stage-curriculum`: Declarative 3-stage WSD pretraining curriculum in YAML config with fraction/context/RoPE validation, linear-to-zero decay scheduling, and configurable attention `rope_base`.
- `training/annealing-checkpoint-soup`: Portable `safetensors` checkpoint averaging above the hardware seam with fp32 accumulation, dtype preservation, strict validation, provenance manifest, and finite val-loss verification.

### Modified Capabilities
<!-- None: existing data/pretrain-and-anneal-corpus, training/weight-consolidation, and training/distributed-pretraining requirements remain backward-compatible. -->

## Impact

- **Affected GitHub issue**: `#490` (referencing `docs/design/24-architecture-research-review.md`).
- **Affected code**: `src/data/ast_fim.py` (new), `src/data/shard.py`, `src/data/datatrove_pipeline.py`, `src/train/curriculum.py`, `src/train/schedule.py`, `src/train/checkpoint_soup.py` (new), `scripts/soup_checkpoints.py` (new), `src/model/blocks.py`, `src/model/cuda_backend.py`, `src/model/mlx_backend.py`, `config/code-large-v2.yaml`, `tests/test_import_guard.py`.
- **Dependencies**: Reuses existing optional `tree-sitter` extra (`tree-sitter`, `tree-sitter-typescript`, `tree-sitter-python` in `pyproject.toml`) lazily inside functions, and core `numpy` + `safetensors` + `pyyaml`. Zero new required dependencies; portable seam remains intact.

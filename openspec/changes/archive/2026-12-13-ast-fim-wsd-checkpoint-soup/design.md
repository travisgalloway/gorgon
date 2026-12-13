# Design

## Context

See `proposal.md` for motivation and GitHub issue `#490` / `docs/design/24-architecture-research-review.md` for literature grounding.

Current codebase state:
- **FIM & shard packing**: `src/data/chat_template.py` defines canonical FIM sentinels (`<|fim_prefix|>`, `<|fim_suffix|>`, `<|fim_middle|>`, `<|fim_pad|>`). `src/data/shard.py` (`pack_sequences`, `pack_atomic`) packs tokenized streams into `.bin` / `.bounds` / `.domains` + `manifest.json` with SHA-256 digests. `src/data/datatrove_pipeline.py` (`run_tokenization_packing`, `generate_tokenization_manifest`) passes `fim_mode`, `fim_rate`, `fim_seed` to `monica-tokenize` or falls back to Python `pack_sequences`. `src/data/repo_graph.py` and `src/lsp/ts_boundaries.py` already demonstrate lazy optional `tree-sitter` imports (`pyproject.toml` `[tree-sitter]` extra: `tree-sitter>=0.23`, `tree-sitter-typescript>=0.23`, `tree-sitter-python>=0.23`) without violating `tests/test_import_guard.py`.
- **WSD curriculum & RoPE**: `src/train/curriculum.py` defines `Stage` / `LengthCurriculum` (`until_frac:seq_len[:batch_size]`). `src/train/schedule.py` defines `WSDSchedule` with `decay_shape in ("sqrt", "cosine")` and `min_lr_ratio > 0`. `src/model/blocks.py` (`MambaConfig`) has no `rope_base` or `wsd_curriculum` field; `_rope_cos_sin` in both `src/model/cuda_backend.py` and `src/model/mlx_backend.py` hardcodes `10000.0`.
- **Checkpoint consolidation**: `src/train/consolidate.py` (`resolve_source_weights`, `verify_backend_load`, `_check_finite_weights`) and `src/train/checkpoint.py` (`load_weights_dict`, `save_weights`, `load_config_sidecar`, `check_weight_keys`, `_atomic_write_text`) already provide portable safetensors I/O and atomic manifest writing above the hardware seam.

## Architecture Overview

```mermaid
flowchart LR
    subgraph Data["1. Tree-sitter AST-FIM (src/data/ast_fim.py)"]
        D1["Code Document + Lang"] --> D2{"PRNG < fim_rate (0.50)?"}
        D2 -- "No" --> D6["Pass-through"]
        D2 -- "Yes" --> D3{"tree-sitter grammar<br/>& PRNG < ast_node_rate?"}
        D3 -- "Yes" --> D4["Complete AST Node Cut<br/>(UTF-8 byte->char aligned)"]
        D3 -- "No / Fallback" --> D5["Structural Line-Level Cut<br/>(UTF-8 char aligned)"]
        D4 --> D7["PSM / SPM FIM Format<br/>+ manifest provenance"]
        D5 --> D7
    end

    subgraph Curriculum["2. 3-Stage WSD Curriculum (config/code-large-v2.yaml)"]
        C1["Stage 1: Stable Core<br/>75-80% | 4k-8k | RoPE 10k"] --> C2["Stage 2: Repo Mid-Train<br/>10-15% | 8k-32k | RoPE 1M"]
        C2 --> C3["Stage 3: Linear Anneal<br/>10% | 32k-64k | LR -> 0"]
    end

    subgraph Soup["3. Annealing Checkpoint Soup (src/train/checkpoint_soup.py)"]
        S1["2-3x Anneal Checkpoints<br/>(.safetensors / CheckpointStore)"] --> S2["Validate Keys, Shapes,<br/>Config & Finiteness"]
        S2 --> S3["fp32 Weighted Mean<br/>-> Original Dtype Cast"]
        S3 --> S4["weights.safetensors<br/>+ soup_manifest.json<br/>+ Optional Val-Loss Check"]
    end

    D7 --> C1
    C3 --> S1
```

## Goals / Non-Goals

**Goals:**
- Keep all new data and training modules (`src/data/ast_fim.py`, `src/train/checkpoint_soup.py`) strictly above the hardware seam (zero top-level `mlx`/`torch`/`bitsandbytes` imports, registered in `tests/test_import_guard.py::PORTABLE_MODULES`).
- Guarantee 100% deterministic, cross-platform (macOS/Linux) AST-FIM outputs via explicit `random.Random(seed)` / SHA-256 per-document seed derivation (never `hash()` which is randomized by `PYTHONHASHSEED`).
- Keep `config/code-large-v2.yaml` as the single source of truth for the 3-stage WSD curriculum while maintaining 100% backward compatibility for all existing `config/*.yaml` files and tests.
- Reuse `src/train/checkpoint.py` and `src/train/consolidate.py` helpers for checkpoint resolution, atomic writes, and optional backend verification.

**Non-Goals:**
- Modifying the Swift `monica-tokenize` binary or adding C tree-sitter bindings to Swift.
- Implementing live multi-node cloud orchestration for Stage 2/3 transitions (only config schema, validation, schedule, RoPE base wiring, and curriculum helpers).

## Decisions

### 1. Deterministic Tree-sitter AST-FIM (`src/data/ast_fim.py`)
- **Per-document determinism**: Derive each document's PRNG state from `hashlib.sha256(f"{seed}:{doc_index}".encode("utf-8")).digest()` seeded into `random.Random`, ensuring byte-identical decisions on macOS and Linux regardless of `PYTHONHASHSEED` or locale.
- **Lazy grammar registry**: Dynamically import `tree_sitter` and language grammars (`tree_sitter_typescript` for `ts`/`tsx`/`js`/`jsx`, `tree_sitter_python` for `py`/`python`) inside a cached factory function. Any missing grammar or parse error cleanly falls back to deterministic line-level structural cuts.
- **AST node selection (arXiv:2506.00204)**:
  - Collect all error-free (`not node.has_error and not node.is_missing`) named AST nodes whose byte span is within `[min_span_chars, max_span_ratio * len(source)]`, excluding trivial root/comment-only nodes.
  - Mix AST-node cuts with line-level structural cuts according to `ast_node_rate` (default `0.70` of FIM-selected code docs, configurable) so the model trains on both complete syntactic subtrees and arbitrary line/span completions.
  - Convert Tree-sitter UTF-8 byte offsets `[start_byte, end_byte]` strictly to Python `str` character indices via `len(utf8_bytes[:offset].decode("utf-8"))`, guaranteeing zero mid-codepoint splits and exact `prefix + middle + suffix == source`.
- **Packing integration**:
  - Add `apply_ast_fim_to_docs(...)` in `src/data/ast_fim.py` and wire optional `fim_mode="ast"` / `ast_node_rate` into `src/data/datatrove_pipeline.py::run_tokenization_packing` + `generate_tokenization_manifest` and `src/data/shard.py::pack_sequences` (`fim_metadata` optional manifest field).
  - When `fim_mode="ast"` in `run_tokenization_packing`, pre-transform code-tagged documents in Python via `apply_ast_fim_to_docs` (passing `--fim-mode off` to `monica-tokenize` if invoked so FIM is not applied twice) and record `fim_mode="ast"`, `fim_rate`, `ast_node_rate`, `fim_seed` in `manifest.json`.
- **Alternative considered**: Doing byte-level cuts directly on token IDs. Rejected because byte/token cuts split syntactic blocks and multi-byte UTF-8 BPE tokens, whereas pre-tokenization character-aligned AST cuts preserve both syntax and UTF-8 integrity.

### 2. 3-Stage WSD Curriculum & RoPE Base (`config/code-large-v2.yaml`, `src/train/curriculum.py`, `src/train/schedule.py`, `src/model/blocks.py`)
- **Single-source-of-truth YAML schema**:
  - Add optional `wsd_curriculum: Optional[dict] = None` and `rope_base: float = 10000.0` to `MambaConfig` in `src/model/blocks.py` (both validated in `MambaConfig.validate()`).
  - Configure `wsd_curriculum` in `config/code-large-v2.yaml` with 3 stages:
    - `stable_core`: `fraction: 0.78`, `seq_len: 8192`, `rope_base: 10000.0`, `lr_phase: "stable"`, `fim_mode: "ast"`, `fim_rate: 0.50`, `repo_dag_sorted: false`
    - `mid_train_long_ctx`: `fraction: 0.12`, `seq_len: 32768`, `rope_base: 1000000.0`, `lr_phase: "stable"`, `fim_mode: "ast"`, `fim_rate: 0.50`, `repo_dag_sorted: true`
    - `anneal_decay`: `fraction: 0.10`, `seq_len: 65536`, `rope_base: 1000000.0`, `lr_phase: "decay"`, `decay_shape: "linear"`, `min_lr_ratio: 0.0`, `fim_mode: "ast"`, `fim_rate: 0.50`, `repo_dag_sorted: true`
  - Add `WSDStageSpec`, `WSDCurriculumConfig`, `parse_wsd_curriculum(raw: dict)`, and `to_length_curriculum(...)` to `src/train/curriculum.py` to validate fractions sum to `1.0`, monotonic non-decreasing `seq_len` and `rope_base`, valid `lr_phase`/`decay_shape`, and bridge directly to existing `LengthCurriculum`.
- **Linear decay to 0 in `src/train/schedule.py`**:
  - Extend `WSDSchedule.decay_shape` to accept `"linear"` alongside `"sqrt"` and `"cosine"`, where `"linear"` uses `factor = 1.0 - progress`.
  - Allow `min_lr_ratio == 0.0` specifically when `decay_shape == "linear"` (while keeping `0 < min_lr_ratio <= 1` for `"sqrt"` and `"cosine"` so existing `tests/test_schedule.py::test_wsd_validation` continues passing unchanged).
  - Forward `getattr(cfg, "min_lr_ratio", 0.1)` in `make_schedule(cfg)` when `lr_schedule == "wsd"`.
- **Configurable `rope_base` across backends**:
  - Thread `base: float = 10000.0` into `_rope_cos_sin(positions, head_dim, base=10000.0)` in both `src/model/cuda_backend.py` and `src/model/mlx_backend.py`, reading `self.rope_base = float(config.rope_base)` in `HybridAttentionBlock`.
  - Default `10000.0` guarantees zero numerical diff for all existing configs and checkpoints.

### 3. Portable Annealing Checkpoint Souping (`src/train/checkpoint_soup.py`, `scripts/soup_checkpoints.py`)
- **Pure numpy/safetensors above the seam**:
  - Reuse `resolve_source_weights` from `src/train/consolidate.py` so each input can be a `.safetensors` file, a `CheckpointStore` directory, or a remote URI.
  - Validate `len(sources) >= 2`, identical tensor key sets, shapes, and dtypes across all checkpoints, finite values in every tensor, and config sidecar compatibility (all checkpoints match the resolved `MambaConfig` architecture fields).
  - Normalize weights (uniform `1/N` by default; explicit positive weights normalized to sum to `1.0` or validated to sum to `1.0` within `1e-6`).
  - Accumulate floating-point tensors in `np.float64` / `np.float32` (`acc = sum(w_i * arr_i.astype(np.float32))`) and cast back to original dtype (handling `bf16` safely via numpy/ml_dtypes or raw uint16 bf16 conversion if safetensors numpy loads bf16, or standard float16/float32). Note: `safetensors.numpy` does not natively support `bfloat16` without `ml_dtypes` or custom uint16 view, so implement a tiny pure-numpy fp32<->bf16 helper (shift 16 bits with round-to-nearest-even) if needed, or preserve whatever dtype `load_weights_dict` returns!
  - Atomic staged write to `<out_dir>/weights.safetensors`, `<out_dir>/weights.safetensors.config.json`, and `<out_dir>/soup_manifest.json` (recording source paths, weights, SHA-256 digests, tensor count, total params, and optional backend val-loss verification results).
- **Optional finite val-loss check**:
  - Support `verify_val_loss(weights_path, cfg, tokens, backend_name)` (lazily importing `src.model.backend.get_backend` and `src.eval.val_loss` inside the function only, preserving the import guard) to assert strict loading, finite logits, and finite cross-entropy validation loss on a provided token sequence.
- **CLI (`scripts/soup_checkpoints.py`)**:
  - Accepts `--sources ckpt1 ckpt2 [ckpt3 ...]`, `--weights w1 w2 ...` (optional), `--out <dir>`, `--config <yaml>` (optional), `--verify-backends auto|none|cuda|mlx`, and `--val-tokens <path>` (optional).

## Risks / Trade-offs

- **[Risk] Optional `tree-sitter` extra absent on minimal CPU hosts** → Mitigation: Lazy import inside `src/data/ast_fim.py` with deterministic line-level structural fallback; unit tests cover both the Tree-sitter AST path (when installed) and the forced-fallback path.
- **[Risk] Existing `tests/test_schedule.py` asserts `WSDSchedule(..., min_lr_ratio=0.0)` raises `ValueError`** → Mitigation: Permit `min_lr_ratio == 0.0` only when `decay_shape == "linear"`, preserving exact validation for default `sqrt`/`cosine`.
- **[Risk] Existing `MambaConfig` YAML tests or strict schema checks reject unknown keys** → Mitigation: Declare `rope_base: float = 10000.0` and `wsd_curriculum: Optional[dict] = None` directly on `MambaConfig` with defaults so all existing configs remain unchanged and valid.
- **[Risk] Double-applying FIM when `monica-tokenize` is present** → Mitigation: When `fim_mode="ast"`, Python pre-transforms code documents and passes `--fim-mode off` to `monica-tokenize` while recording `fim_mode="ast"` in the final `manifest.json`.

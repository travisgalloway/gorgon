# Proposal

## Why

Code and technical prose contain a high density of static, local patterns (keywords, standard-library signatures, import idioms, type annotations) that consume Mamba-2 recurrent capacity and MoE expert width in Gorgon's compact active-parameter budget (~232M dense / ~710M active MoE). Adding an optional **Engram conditional $N$-gram memory** module (`arXiv:2601.07372`, `docs/design/19-engram-conditional-memory.md`) offloads local static lookup to $O(1)$ sparse hashed $N$-gram embedding tables behind `use_engram: false`, improving code modeling quality and recall with < 0.2% active FLOPs and < 2% Apple Silicon decode overhead.

## What Changes

- **Config & Validation (`src/model/blocks.py`):** Add `use_engram: bool = False` and `engram_*` fields (`engram_layers`, `engram_orders`, `engram_n_heads`, `engram_head_dim`, `engram_table_size`, `engram_conv_width`, `engram_lr_scale`) to `MambaConfig`, with validation rules, exact `parameter_breakdown()` / `active_parameter_breakdown()` accounting, and `is_muon_param()` exclusion for `engram_tables`.
- **Portable Engram Hash Specification (`src/model/engram.py`):** Add a pure-NumPy/integer portable module (registered in `tests/test_import_guard.py::PORTABLE_MODULES`) implementing deterministic `uint64` multi-head prime hashing and boundary-safe `reset_mask` / `seg_ids` $N$-gram suffix extraction with zero `mlx`/`torch` imports.
- **MLX & CUDA Backends (`src/model/mlx_backend.py`, `src/model/cuda_backend.py`):** Implement `EngramBlock` (sparse table gather, `w_k`/`w_v` projections with zero-init residual identity at step 0, context-aware RMSNorm dot-product gating, optional boundary-safe causal depthwise Conv1D + SiLU fusion), wire Engram layers pre-block across `forward`, `forward_with_mtp`, `forward_hidden`, `forward_with_critics`, `prefill`, `step`, `init_state`, and `clone_state` using `engram_token_history` + `engram_conv_state`, and ensure `use_engram: false` is byte-identical.
- **Optimizer Routing & FSDP2 (`src/model/backend.py`, `src/model/cuda_train_step.py`, `src/model/cuda_distributed.py`):** Route `engram_tables` to AdamW with `weight_decay = 0.0` and `engram_lr_scale` (default `4.0`, 3x–5x base AdamW LR) while keeping `w_k`/`w_v` on Muon; shard `engram_blocks` under FSDP2 in `wrap_backbone`.
- **Conformance & Small-Rung Ablation (`tests/test_engram.py`, `tests/test_backend_parity.py`, `scripts/eval_engram_ablation.py`):** Add fp32 `forward == step`, `prefill == decode`, `doc_boundary`, `use_engram: false` byte-identical, optimizer routing, and MLX-vs-CUDA parity tests, plus a reproducible matched-budget small-rung ablation harness on `config/code-small-dense.yaml` measuring held-out code BPB, `src/eval/code_recall.py`, and Apple Silicon batch-1 decode tok/s.

### Scope & Non-Goals

- **In Scope:** Affected GitHub issue `#461`. Full implementation of `use_engram` across `blocks.py`, portable `engram.py`, MLX, CUDA, optimizer routing, FSDP2 wrapping, fp32 conformance tests, and small-rung `code-small-dense` ablation harness + local Apple Silicon verification.
- **Non-Goals:**
  - Changing any existing production YAML config's default (`use_engram` remains `false` everywhere until full-budget cloud ablation completes).
  - INT8 table quantization or CPU-RAM prefetching (future inference optimization).
  - Rust harness (`harness/`) or native Swift runtime Engram ports (tracked separately once validated).
  - Multi-billion-token GPU cloud training runs (local ablation runs on Apple Silicon MLX with matched small-rung budget).

## Capabilities

### New Capabilities
- `architecture/engram-conditional-memory`: Optional conditional $N$-gram memory (`use_engram`) with deterministic `uint64` multi-head prime hashing, boundary-safe `reset_mask`/`seg_ids` handling, context-aware RMSNorm gating, causal depthwise conv fusion, `ModelInterface` recurrent state (`engram_token_history`, `engram_conv_state`), dedicated AdamW/Muon optimizer routing, fp32 cross-backend parity, and small-rung ablation verification.

### Modified Capabilities
<!-- None -->

## Impact

- **Affected Modules:** `src/model/blocks.py`, `src/model/engram.py` (new), `src/model/mlx_backend.py`, `src/model/cuda_backend.py`, `src/model/backend.py`, `src/model/cuda_train_step.py`, `src/model/cuda_distributed.py`, `tests/test_import_guard.py`, `tests/test_backend_parity.py`, `tests/test_engram.py` (new), `scripts/eval_engram_ablation.py` (new).
- **Compatibility:** Strictly additive and gated behind `use_engram: false`; zero impact on existing checkpoints, configs, or parameter keys when disabled.
- **Affected GitHub Issues:** `#461`.

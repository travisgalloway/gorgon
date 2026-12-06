# Proposal

## Why

Mamba-2's scalar per-head exponential decay can saturate on multi-key associative overwriting and state-tracking over long (64k–256k) code contexts. **Option C** (`docs/design/22-gdn2-phase-hybrid.md`, GitHub `#464`) introduces a unified Phase-Rotated Trapezoidal **Gated DeltaNet-2 (GDN-2)** recurrent token mixer behind `recurrent_mixer: "gdn2"`, combining GDN-2's decoupled erase/write delta-rule associative memory with Mamba-3's RoPE phase rotation and optional 2-tap trapezoidal write discretization while keeping Gorgon at two token-mixer primitives (`GDN-2` + sparse `MLA`/MHA attention) and gating replacement of Mamba-2 on a matched-budget A/B ablation on `config/code-small-dense.yaml`.

## What Changes

- **Config Schema (`src/model/blocks.py`)**: Add `recurrent_mixer: str = "mamba2"` (`"mamba2"` | `"gdn2"`) and GDN-2 hyperparameters (`gdn_n_heads`, `gdn_head_dim`, `gdn_use_rope_phase`, `gdn_use_trapezoidal`, `gdn_conv_width`) to `MambaConfig`, with strict validation, exact `parameter_breakdown()` accounting, and zero-risk byte-identical behavior when `recurrent_mixer == "mamba2"`.
- **GDN-2 Recurrent Block on Both Backends (`src/model/mlx_backend.py`, `src/model/cuda_backend.py`)**: Implement `GDN2Block` behind `ModelInterface` (with `forward_seq`, `forward_prefill`, `step`, `reset_mask`, `seg_ids` packed-document isolation, `clone_state`, `init_state`, and portable `safetensors` round-trip). Includes:
  - Input projections (`q, k, v`, decay `alpha`, erase `b`, write `w`, output gate `g`, and optional trapezoidal blend `gamma`).
  - Boundary-safe short causal depthwise Conv1D (`gdn_conv_width`, default 4) + SiLU on `q, k, v`.
  - Per-head L2 normalization and optional RoPE phase rotation on `q, k` (position-tracked across `prefill` and `step`, resettable per batch element on `reset_mask` / `seg_ids`).
  - Optional 2-tap trapezoidal write blend $\bar{v}_t = (1 - \gamma_t) v_t + \gamma_t v_{t-1}$ (zeroing $v_{t-1}$ on reset/document boundary).
  - Decoupled erase/write GDN-2 recurrence with chunkwise parallel scan (`chunk_size` / default 64) in `forward_seq`/`forward_prefill` (plus optional `fla` GPU kernel dispatch on CUDA when available and compatible) and exact 1-step recurrence in `step`, followed by `RMSNorm(y_t) * SiLU(g_t)` and `out_proj` residual.
- **Session State Sizing (`src/serve/sessions.py`)**: Account for GDN-2 recurrent state size in `per_session_state_floats()` when `recurrent_mixer == "gdn2"`.
- **Conformance & Unit Tests**: Add comprehensive tests covering config validation, parameter breakdown accuracy, fp32 `forward == step`, `prefill == decode`, `reset_mask`, `seg_ids` document-boundary isolation, `clone_state` independence, MLX-vs-CUDA parity (when both backends are installed), and portable checkpoint round-trip.
- **Matched-Budget A/B Ablation & Benchmark Record (`scripts/eval_gdn2_ablation.py`, `docs/benchmarks.md`)**: Add a reproducible ablation script comparing `recurrent_mixer: "mamba2"` vs `"gdn2"` on `config/code-small-dense.yaml` across `src/eval/code_needle.py`, `src/eval/code_recall.py`, held-out TypeScript validation BPB, and Apple Silicon prefill/decode tok/s, and record the measured results and MVP backbone decision in `docs/benchmarks.md`.

### Scope & Non-Goals

- **In Scope (`#464`)**:
  - `recurrent_mixer: "gdn2"` config schema, validation, and parameter sizing.
  - Full `GDN2Block` implementation in both `src/model/mlx_backend.py` and `src/model/cuda_backend.py` (pure-PyTorch chunkwise reference + optional `fla` GPU kernel hook).
  - Conformance tests (`forward == step`, `prefill == decode`, `reset_mask`, `seg_ids`, `MLX == CUDA` parity) and portable safetensors serialization.
  - Reproducible matched-budget A/B ablation harness and recorded benchmark results + decision in `docs/benchmarks.md`.
- **Non-Goals**:
  - Replacing `"mamba2"` as the default `recurrent_mixer` in existing `config/*.yaml` files (all existing configs stay byte-identical).
  - Writing custom Metal shaders in `src/model/metal_kernels.py` or Swift engine (`swift/engine/`) ports for GDN-2 (deferred unless the ablation gate promotes GDN-2 over Mamba-2).
  - Implementing W4/KV8 GDN-2 quantization kernels or multi-node FSDP2/EP cloud training runs.

## Capabilities

### New Capabilities
- `architecture/gdn2-phase-hybrid`: Config-gated Phase-Rotated Trapezoidal Gated DeltaNet-2 (`recurrent_mixer: "gdn2"`) recurrent token mixer across MLX and CUDA backends with full `ModelInterface` numerical parity, document-boundary/reset isolation, and matched-budget ablation tooling.

### Modified Capabilities
- *(None — `recurrent_mixer` defaults to `"mamba2"`, leaving all existing architecture, training, and serving requirements unchanged.)*

## Impact

- **Affected GitHub Issues**: `#464`
- **Core Model & Seam**: `src/model/blocks.py`, `src/model/mlx_backend.py`, `src/model/cuda_backend.py`, `src/serve/sessions.py`
- **Tests**: `tests/test_gdn2.py`, `tests/test_import_guard.py` (verify zero backend leaks above the seam)
- **Ablation & Docs**: `scripts/eval_gdn2_ablation.py`, `docs/benchmarks.md`, `docs/feature-matrix.md`

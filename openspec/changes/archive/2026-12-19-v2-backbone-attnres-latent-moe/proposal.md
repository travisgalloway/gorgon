# Proposal

## Why

Before launching Gorgon v2's 50B–70B Stage 3 cloud pretraining run (`config/code-large-v2.yaml`), two high-leverage Tier 1 backbone upgrades from `docs/design/27-capacity-and-small-model-scaling.md` (§2.1, §2.3) require dual-backend implementation and empirical Stage 2 small-rung A/B gating: **Block Attention Residuals (`Block AttnRes`, #547)** for `~1.25×` training compute efficiency at `< 2%` decode overhead, and **Stable LatentMoE (`d → d/2`, `64 top-8`, #548)** for `2×` distinct routed experts and `2×` lower EP All-to-All traffic at invariant total/active routed budget. Implementing both behind default-off config flags with full MLX/CUDA fp32 parity and automated Stage 2 A/B gate scripts allows evidence-based promotion or rejection before freezing the Stage 3 backbone.

## What Changes

- **Block Attention Residuals (`#547`)**:
  - Add config-gated `use_block_attn_res: bool = False` (default off), `attn_res_block_size: int = 4`, and `attn_res_granularity: str = "layer"` (`"layer"` vs. `"sublayer"`) to `MambaConfig` in `src/model/blocks.py` with strict validation and exact `parameter_breakdown()` / `active_parameter_breakdown()` accounting.
  - Partition layers into `N` layer blocks (`attn_res_block_size` layers/block, `N+1` residual-bank entries including initial embedding output `h_0`), snapshot completed block outputs into an `O(N * d)` residual bank, and compute depth-wise softmax attention in fp32 using 1 learned pseudo-query vector `w_l ∈ R^d` per paired layer (`"layer"`) or per Mixer/MoE sublayer (`"sublayer"`) over RMSNormed bank keys, leaving Mamba-2 inner scan kernels and `dt_bias` inverse-softplus per-head init untouched.
  - Implement identical `forward`, `prefill`, and `step` paths in both `src/model/mlx_backend.py` and `src/model/cuda_backend.py`, verify fp32 parity (`forward == step`, `prefill == decode`, `doc_boundary`, `MLX == CUDA` at `~1e-4` rel) and backward/gradient parity, and route 1D `attn_res` weights to AdamW in `is_muon_param`.
  - Provide Stage 2 small-rung A/B ablation configs and a runnable benchmark/gate script (`scripts/eval_attnres_ablation.py`) comparing baseline PreNorm vs. paired-layer vs. sublayer Block AttnRes on val BPB, `src/eval/code_recall.py`, training step overhead (`< 4%` gate), and local decode overhead (`< 2%` gate), emitting a structured promote/reject report.
- **Stable LatentMoE (`#548`)**:
  - Add config-gated `moe_latent_dim: Optional[int] = None` (default disabled) to `MambaConfig` in `src/model/blocks.py` with validation and exact `parameter_breakdown()` / `active_parameter_breakdown()` accounting.
  - When `moe_latent_dim` is set, project routed hidden states `d_model -> l` (`latent_down`) before expert dispatch, run all routed SwiGLU experts in latent width `l` across dense, gather, SwitchGLU (`mx.gather_mm`), and EP All-to-All paths, apply `RMSNorm(l)` (`latent_norm`) to the aggregated latent output before `l -> d_model` up-projection (`latent_up`), keep `shared_experts` at full width `d_model`, and preserve ID Balancing (`#491`), sequence aux loss, and R3 routing replay on the full-width router.
  - Verify MLX and CUDA fp32 parity (`forward == step`, `prefill == decode`, `MLX == CUDA` at `~1e-4` rel), backward/gradient parity, and Muon/AdamW taxonomy (`latent_down`/`latent_up` to Muon; `latent_norm` to AdamW).
  - Provide Stage 2 small-rung A/B ablation configs and a runnable benchmark/gate script (`scripts/eval_latent_moe_ablation.py`) comparing `32 top-4` (full width) vs. `64 top-8` (`moe_latent_dim = d/2`) on val BPB, `src/eval/code_recall.py`, and Apple Silicon Metal `M=1` tok/s, emitting an explicit go/no-go report.

## Explicit Scope & Non-Goals

- **Affected GitHub issues**: `#547` (Block Attention Residuals), `#548` (Stable LatentMoE).
- **In scope**:
  - Portable config schema, validation, sizing/parameter accounting, and Muon parameter taxonomy (`src/model/blocks.py`).
  - Dual-backend MLX (`src/model/mlx_backend.py`) and CUDA/PyTorch (`src/model/cuda_backend.py`) forward, prefill, step, gradient checkpointing, and portable `safetensors` serialization.
  - Unit, conformance, and cross-backend fp32 forward/gradient parity tests (`tests/`).
  - Stage 2 small-rung A/B configs and benchmark/gate scripts (`config/`, `scripts/`), plus living documentation updates (`docs/feature-matrix.md`, `docs/test-plan.md`, `docs/benchmarks.md`).
- **Non-goals**:
  - Do **not** flip `use_block_attn_res: true` or set `moe_latent_dim` / `64 top-8` in `config/code-large-v2.yaml` in this change; production config promotion is gated on Stage 2 empirical A/B sign-off.
  - Do **not** modify Mamba-2 inner SSD scan kernels, `dt_bias` inverse-softplus per-head init, or `src/model/interface.py` method signatures.
  - Do **not** implement Rust `gorgon-serve` Candle inference support for Block AttnRes or LatentMoE in this phase (deferred until Stage 2 gate promotion).
  - Do **not** alter Engram scaling (`#549`) or Rho-1/ESLM selective token loss (`#550`), which belong to separate Phase 1/Stage 2 changes.

## Capabilities

### New Capabilities
- `architecture/block-attention-residuals`: Config-gated Block Attention Residuals (`use_block_attn_res`, `attn_res_block_size`, `attn_res_granularity`) across MLX and CUDA backends with fp32 forward/step/prefill/doc-boundary/gradient parity, portable serialization, and Stage 2 A/B gating (`#547`).
- `architecture/stable-latent-moe`: Config-gated Stable LatentMoE (`moe_latent_dim`) with `d -> l` down-projection, latent-width routed experts, post-aggregation `RMSNorm(l)` before `l -> d` up-projection, full-width shared experts, ID Balancing preservation, MLX/CUDA fp32 parity, and Stage 2 A/B gating (`#548`).

### Modified Capabilities
<!-- None: both capabilities are strictly config-gated and default-off, preserving byte-identical behavior for all existing configs. -->

## Impact

- **Portable core (above the seam)**: `src/model/blocks.py` (config fields, validation, parameter accounting, Muon taxonomy). No new backend imports above `src/model/interface.py` (`tests/test_import_guard.py` remains green).
- **Backends (below the seam)**: `src/model/mlx_backend.py` and `src/model/cuda_backend.py` (`BlockAttnRes` helper/bank integration in `MLXMambaModel`/`CUDAMambaModel`, `PairedBlock` delta paths, and `MoEBlock` latent projection/norm/dispatch).
- **Ablation configs & scripts**: New small-rung ablation configs under `config/` and runnable gate scripts `scripts/eval_attnres_ablation.py` and `scripts/eval_latent_moe_ablation.py`.
- **Tests & docs**: New/extended unit and cross-backend parity tests (`tests/test_block_attn_res.py`, `tests/test_latent_moe.py`, `tests/test_backend_parity.py`) and doc updates (`docs/feature-matrix.md`, `docs/test-plan.md`, `docs/benchmarks.md`).

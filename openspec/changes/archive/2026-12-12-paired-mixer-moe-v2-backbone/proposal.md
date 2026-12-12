# Proposal

## Why

Gorgon's current `config/code-large-a.yaml` (`d_model=768`, 56 sequential single-sublayer slots, 40 mixers vs. 16 MoE FFNs, `d_state=16`) was shaped solely to support 2B-token dense-to-MoE upcycling. 2025–2026 architecture research (`docs/design/24-architecture-research-review.md`) shows that (1) 2B → 50–70B sparse upcycling sits past the from-scratch crossover (arXiv:2502.03009), (2) production Mamba-2 hybrids (Granite 4.0 H-Tiny, Nemotron-H) use `d_state=128` and 1:1 paired `[Mixer + MoE]` blocks with a trailing FFN after attention rather than narrow 56-layer sequential stacks, and (3) SDPA Output Gating (NeurIPS 2025 Best Paper, arXiv:2505.06708) combined with QK-Norm eliminates attention sinks and massive activations in hybrid layers. This change implements the v2 paired `[Mixer + MoE]` backbone, GQA, QK-Norm, SDPA Output Gating, v2 configs, and the local small-rung A/B gate ahead of Stage 3 cloud pretraining (GitHub Issue #489).

## What Changes

- **Config-gated paired `[Mixer + MoE]` block mode (`block_mode: "sequential" | "paired"`)**:
  - Default `"sequential"` keeps all existing configs, parameter counts, and checkpoints byte-identical.
  - `"paired"` wraps every layer `i` as a `PairedBlock(mixer, moe)` where `mixer` is `AttentionBlock` (when `is_attention_layer(i)`), `GDN2Block` (when `recurrent_mixer == "gdn2"`), or `MambaBlock` (default), followed by a trailing `MoEBlock` on every layer (1:1 mixer:FFN ratio, including after the final attention layer).
- **Grouped-Query Attention (GQA), QK-Norm, and SDPA Output Gating in `AttentionBlock`**:
  - Add config-gated `n_kv_heads: Optional[int] = None` (defaults to `n_attn_heads_resolved` for backward-compatible MHA; when `< n_attn_heads_resolved`, enables GQA with `n_attn_heads_resolved % n_kv_heads == 0` and `(B, H_kv, T, Dh)` KV caches).
  - Add config-gated `attn_qk_norm: bool = False` applying per-head `RMSNorm(attn_head_dim)` (`q_norm`, `k_norm`) to `Q` and `K` before RoPE.
  - Add config-gated `attn_output_gate: bool = False` applying query-dependent SDPA Output Gating (`sigmoid(g_proj(x_n)) * SDPA(Q, K, V)`) before `o_proj`.
  - Implement all three across both MLX (`src/model/mlx_backend.py`) and CUDA/PyTorch (`src/model/cuda_backend.py`) with identical portable `safetensors` weight keys, fp32 `forward == step`, `prefill == decode`, `doc_boundary`, and cross-backend `MLX == CUDA` parity (`rtol=1e-4, atol=1e-5`).
  - Update `src/model/blocks.py` (`parameter_breakdown()`, `active_parameter_breakdown()`, `validate()`, `is_moe_layer()`, `n_moe_layers`), `src/model/sizing.py`, `src/serve/sessions.py` (GQA KV-cache sizing), and `src/model/cuda_muon.py` (`apply_qk_clip` for GQA and paired blocks), and verify `is_muon_param` taxonomy in `tests/test_muon_taxonomy.py` (1D `q_norm`/`k_norm` -> AdamW; 2D `g_proj` -> Muon; paired `mixer.in_proj`/`mixer.x_proj`/`moe.router` -> AdamW).
- **v2 Production & Small-Rung Ablation Configs**:
  - Add `config/code-large-v2.yaml` (`d_model=1536`, `28` paired layers, `d_state=128`, 6:1 Mamba-2 : Gated GQA (`16Q / 4KV`, QK-Norm + SDPA Output Gate), `32 top-4 + 1 shared` MoE with `moe_d_ff=1024`, `engram_layers=[2, 14]`, and `#487` Moonlight/MuonClip defaults).
  - Add matching small-rung ablation configs for local MLX/CPU A/B comparison: paired Mamba-2 (`d_state=128`, 6:1 Gated GQA), paired Phase-GDN-2 (3:1 Gated GQA), and Drop-Upcycled (`r=0.5`) sequential baseline.
- **Local Small-Rung A/B Benchmark Harness & Record**:
  - Add `scripts/eval_v2_backbone_ablation.py` to compare from-scratch paired Mamba-2 (`d_state=128`, 6:1 Gated GQA) vs. paired Phase-GDN-2 (3:1 Gated GQA) vs. Drop-Upcycled (`r=0.5`) sequential baseline on `src/eval/code_needle.py`, `src/eval/code_recall.py`, held-out TypeScript validation BPB, and Apple Silicon MLX decode tok/s.
  - Record measured local small-rung results and the frozen MVP backbone recommendation in `docs/benchmarks.md` (and cross-link in `docs/design/24-architecture-research-review.md`, `docs/feature-matrix.md`, `docs/test-plan.md`).

### Scope & Non-Goals

- **In Scope**:
  - GitHub Issue **#489** (`[Architecture / P0] Paired [Mixer + MoE] v2 backbone (d_model=1536, 28L, d_state=128, 32 top-4 MoE) + SDPA Output Gating & QK-Norm`).
  - MLX and CUDA/PyTorch backend parity, portable `safetensors` round-trip, Muon taxonomy & QK-clip compatibility, sizing/session KV-cache accounting, v2 & small-rung configs, local small-rung A/B script + recorded results, and living documentation updates.
- **Non-Goals**:
  - Modifying or removing existing sequential configs (`config/code-large-a.yaml`, `config/code-small-dense.yaml`, `config/code-small-moe.yaml`, `config/toy*.yaml`); all existing configs remain byte-identical.
  - Launching Stage 3 50B–70B cloud pretraining runs (cloud training is gated *after* #489's small-rung freeze and #490/#491).
  - AST-FIM / 3-stage WSD curriculum (#490), ID MoE load balancing (#491), W4+KV8 quantization rotations (#462), or Rust harness (`harness/`) changes.
  - Replacing `config/code-large-a.yaml` upcycling tooling (`src/train/upcycle.py` stays intact for sequential configs and the Drop-Upcycled A/B arm).

## Capabilities

### New Capabilities
- `architecture/paired-mixer-moe-backbone`: Config-gated paired `[Mixer + MoE]` block architecture, Grouped-Query Attention (GQA), per-head QK-Norm, and query-dependent SDPA Output Gating across MLX and CUDA backends with fp32 parity, v2 configs, and local small-rung A/B evaluation.

### Modified Capabilities
<!-- None: all new features are opt-in via config defaults, leaving existing sequential, GDN-2, Engram, and Muon specs backward-compatible. -->

## Impact

- **Core portable config & sizing**: `src/model/blocks.py`, `src/model/sizing.py`, `src/serve/sessions.py`
- **Hardware backends & optimizer**: `src/model/mlx_backend.py`, `src/model/cuda_backend.py`, `src/model/cuda_muon.py`
- **Configs & ablation script**: `config/code-large-v2.yaml`, small-rung ablation config(s) under `config/`, `scripts/eval_v2_backbone_ablation.py`
- **Tests**: `tests/test_backend_parity.py`, `tests/test_muon_taxonomy.py`, `tests/test_import_guard.py`, and targeted paired/GQA/QK-Norm/SDPA-gate unit & conformance tests
- **Documentation**: `docs/benchmarks.md`, `docs/design/24-architecture-research-review.md`, `docs/feature-matrix.md`, `docs/test-plan.md`

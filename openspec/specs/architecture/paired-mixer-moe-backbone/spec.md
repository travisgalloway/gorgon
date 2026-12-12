# paired-mixer-moe-backbone Specification

## Purpose

Provides a config-gated paired `[Mixer + MoE]` block architecture (`block_mode: "paired"`), Grouped-Query Attention (GQA), per-head QK-Norm, and query-dependent SDPA Output Gating across MLX and CUDA backends with fp32 parity, portable serialization, Muon/AdamW optimizer taxonomy, production v2 configs, and local small-rung A/B evaluation while preserving byte-identical sequential defaults.

## Requirements

### Requirement: Config-gated paired `[Mixer + MoE]` block mode and backward-compatible defaults
The model configuration MUST expose `block_mode` (default `"sequential"`, accepting `"sequential"` or `"paired"`), `n_kv_heads` (default `None`), `attn_qk_norm` (default `False`), and `attn_output_gate` (default `False`). Defaults MUST keep existing sequential configs byte-identical. When `block_mode: "paired"`, every layer MUST pair its mixer with a trailing MoE sublayer (1:1 mixer:FFN), validation MUST reject invalid settings, and `num_parameters()` MUST match realized weights.

#### Scenario: Existing sequential configs remain byte-identical
- **WHEN** a configuration omits `block_mode`, `n_kv_heads`, `attn_qk_norm`, and `attn_output_gate`
- **THEN** the model instantiates sequential single-sublayer blocks with standard MHA, `parameter_breakdown()` matches pre-change counts exactly, and `forward`, `prefill`, and `step` outputs are unchanged

#### Scenario: Invalid paired or GQA configuration is rejected
- **WHEN** a configuration sets an unknown `block_mode`, `block_mode: "paired"` with `n_experts < 1`, `n_kv_heads <= 0`, `n_kv_heads > n_attn_heads_resolved`, `n_attn_heads_resolved % n_kv_heads != 0`, non-boolean `attn_qk_norm` or `attn_output_gate`, or `n_kv_heads != n_attn_heads_resolved` alongside `use_mla: true`
- **THEN** configuration validation raises `ValueError` describing the violated constraint

#### Scenario: Parameter breakdown matches realized paired + gated GQA weights
- **WHEN** a model is instantiated with `block_mode: "paired"` (with Mamba-2 or GDN-2 recurrent mixers, GQA `n_kv_heads < n_attn_heads`, `attn_qk_norm: true`, and `attn_output_gate: true`)
- **THEN** `config.num_parameters()` equals the exact total element count of `_portable_state_dict()` and `kv_cache_elements_per_token(config)` reflects `n_kv_heads_resolved`

### Requirement: Grouped-Query Attention (GQA), per-head QK-Norm, and SDPA Output Gating
Hybrid attention layers MUST support Grouped-Query Attention (`n_kv_heads_resolved` key/value heads dividing `n_attn_heads_resolved` query heads, with `(B, H_kv, T, Dh)` KV caches), optional per-head `RMSNorm` applied to `Q` and `K` before RoPE (`attn_qk_norm: true`), and optional query-dependent SDPA Output Gating (`attn_output_gate: true`) multiplying the post-SDPA head outputs by `sigmoid(g_proj(x_n))` in fp32 before `o_proj`.

#### Scenario: Forward-step, prefill-decode, and document-boundary parity for paired gated GQA
- **WHEN** a paired `[Mixer + MoE]` model with GQA (`n_kv_heads < n_attn_heads`), `attn_qk_norm: true`, and `attn_output_gate: true` (for both Mamba-2 and GDN-2 recurrent mixers) runs `forward`, `forward(..., seg_ids)`, `prefill`, and token-by-token `step` in fp32
- **THEN** `forward` agrees with `step`, `prefill` agrees with `forward`, prefill-then-decode agrees with pure stepping, and packed multi-document `forward(packed, seg_ids)` matches standalone per-document `forward` within fp32 tolerance (`rtol=1e-4, atol=1e-5`)

#### Scenario: State cloning preserves snapshot independence for paired blocks
- **WHEN** a caller snapshots inference state with `clone_state(state)` on a `block_mode: "paired"` model and advances the live state with subsequent `step` calls
- **THEN** the cloned snapshot remains bit-identical to its capture point and produces identical logits when resumed

### Requirement: Cross-backend parity, portable serialization, and optimizer taxonomy
Both MLX and CUDA backends MUST implement paired blocks, GQA, QK-Norm, and SDPA Output Gating with identical portable `safetensors` keys and fp32 parity (`rtol=1e-4, atol=1e-5`). The Muon/AdamW partition MUST route 1D QK-Norm weights to AdamW and 2D SDPA gate weights (`g_proj`) to Muon while preserving paired exclusions (`in_proj`, `x_proj`, `dt_proj`, `router`), and MuonClip QK-clip MUST handle GQA and paired blocks safely.

#### Scenario: MLX and CUDA produce matching fp32 outputs for paired gated GQA models
- **WHEN** portable `safetensors` weights for a `block_mode: "paired"` model with GQA, QK-Norm, and SDPA Output Gating (and active MoE route biases) are loaded into both MLX and CUDA backends
- **THEN** `forward`, `forward(..., seg_ids)`, `prefill`, and `step` agree within fp32 tolerance (`rtol=1e-4, atol=1e-5`) and round-trip identically in both directions

#### Scenario: Muon taxonomy classifies paired QK-Norm and SDPA output gate weights accurately
- **WHEN** `is_muon_param(name, ndim)` is evaluated on flattened parameter names from a paired gated GQA model
- **THEN** 2D `g_proj.weight` routes to Muon, 1D `q_norm.weight` and `k_norm.weight` route to AdamW, and paired `mixer.in_proj.weight`, `mixer.x_proj.weight`, `mixer.dt_proj.weight`, and `moe.router.weight` route to AdamW

### Requirement: Production v2 backbone configuration and small-rung A/B gate
The repository MUST provide `config/code-large-v2.yaml` (`d_model=1536`, `28` paired layers, `d_state=128`, 6:1 Mamba-2 : Gated GQA `16Q/4KV`, `32 top-4 + 1 shared` MoE, `engram_layers=[2, 14]`, Moonlight/MuonClip defaults), matching small-rung ablation configs, and a local A/B harness comparing paired Mamba-2, paired Phase-GDN-2, and Drop-Upcycled (`r=0.5`) sequential baseline on `code_needle`, `code_recall`, val BPB, and MLX decode tok/s, recorded in `docs/benchmarks.md`.

#### Scenario: v2 production and small-rung configs load and validate cleanly
- **WHEN** `load_config` loads `config/code-large-v2.yaml` and the small-rung ablation configs
- **THEN** validation succeeds, `code-large-v2.yaml` reports ~1.0B–1.15B active / ~4.6B–4.9B total backbone parameters (excluding Engram), and `muon_rms_scale: true`, `muon_weight_decay: 0.1`, and `qk_clip_threshold: 100.0` are active

#### Scenario: Small-rung A/B harness emits structured comparison metrics and updates benchmark record
- **WHEN** the v2 backbone A/B harness compares paired Mamba-2, paired Phase-GDN-2, and Drop-Upcycled (`r=0.5`) sequential baseline
- **THEN** it outputs structured JSON metrics for `code_needle`, `code_recall`, held-out validation BPB, and Apple Silicon MLX decode tok/s, and `docs/benchmarks.md` records the measured results and winning MVP backbone choice

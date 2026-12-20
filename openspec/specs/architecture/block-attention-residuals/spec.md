## Purpose

Config-gated Block Attention Residuals (Block AttnRes) across MLX and CUDA backends with fp32 parity and Stage 2 small-rung A/B gating.

## Requirements

### Requirement: Config-gated Block Attention Residuals schema and backward-compatible defaults
`MambaConfig` MUST expose `use_block_attn_res` (bool, default `False`), `attn_res_block_size` (int, default `4`), and `attn_res_granularity` (`"layer"` or `"sublayer"`, default `"layer"`). When disabled, existing configs MUST stay byte-identical; when enabled, validation MUST reject invalid settings and `parameter_breakdown()` / `active_parameter_breakdown()` MUST match realized weights.

#### Scenario: Existing configs remain byte-identical when Block AttnRes is disabled
- **WHEN** a configuration omits `use_block_attn_res`, `attn_res_block_size`, and `attn_res_granularity` (or sets `use_block_attn_res: false`)
- **THEN** no Block AttnRes parameters are allocated, `parameter_breakdown()` and `active_parameter_breakdown()` are unchanged, and `forward`, `prefill`, and `step` outputs match pre-change behavior identically

#### Scenario: Invalid Block AttnRes configuration is rejected
- **WHEN** a configuration sets a non-boolean `use_block_attn_res`, `attn_res_block_size <= 0` or non-integer (including bool), an unknown `attn_res_granularity` outside `("layer", "sublayer")`, or `use_block_attn_res: true` with `attn_res_granularity: "sublayer"` when `block_mode != "paired"`
- **THEN** configuration validation raises `ValueError` describing the violated constraint

#### Scenario: Parameter breakdown matches realized Block AttnRes weights
- **WHEN** a model is instantiated with `use_block_attn_res: true` in either `"layer"` or `"sublayer"` granularity
- **THEN** `config.num_parameters()` equals the exact total element count of `_portable_state_dict()`, and `config.active_num_parameters()` includes all Block AttnRes query and RMSNorm parameters

### Requirement: O(N * d) residual bank and depth-wise softmax attention across forward, prefill, and step
When `use_block_attn_res` is `True`, the model MUST partition layers into `N` blocks of `attn_res_block_size` layers (`N + 1` bank slots including `h_0`), snapshot completed block outputs into an `O(N * d)` bank, and compute fp32 depth-wise softmax attention using 1 pseudo-query `w_l ∈ R^d` per layer or Mixer/MoE sublayer over RMSNormed bank keys plus the intra-block partial sum, without modifying Mamba-2 scan kernels or `dt_bias` init.

#### Scenario: Forward-step, prefill-decode, and document-boundary parity for Block AttnRes
- **WHEN** a model with `use_block_attn_res: true` (in both `"layer"` and `"sublayer"` granularities, with `block_mode: "paired"` and Mamba-2 + Gated GQA + MoE) runs `forward`, `forward(..., seg_ids)`, `prefill`, and token-by-token `step` in fp32
- **THEN** `forward` agrees with `step`, `prefill` agrees with `forward`, prefill-then-decode agrees with pure stepping, and packed multi-document `forward(packed, seg_ids)` matches standalone per-document `forward` within fp32 tolerance (`rtol=1e-4, atol=1e-5`)

#### Scenario: Zero-initialized pseudo-queries preserve stable initial depth mixing
- **WHEN** a Block AttnRes model is freshly initialized
- **THEN** every pseudo-query vector `w_l` starts at zero (producing uniform initial softmax weights over available bank entries), logits and backward gradients are finite with no NaN/Inf, and `dt_bias` initialization matches baseline bounds

### Requirement: Cross-backend parity, portable serialization, and optimizer taxonomy for Block AttnRes
Both MLX and CUDA backends MUST implement Block AttnRes with identical portable `safetensors` weight keys, fp32 forward parity (`rtol=1e-4, atol=1e-5`), and fp32 backward gradient parity (including under `grad_checkpoint: true`). All 1D Block AttnRes pseudo-query and key-RMSNorm parameters MUST route to AdamW (never Muon).

#### Scenario: MLX and CUDA agree in fp32 forward and backward with Block AttnRes
- **WHEN** portable `safetensors` weights for a `use_block_attn_res: true` model (both `"layer"` and `"sublayer"` granularities) are loaded into MLX and CUDA backends
- **THEN** `forward`, `forward(..., seg_ids)`, `prefill`, `step`, and parameter gradients agree within fp32 tolerance (`rtol=1e-4, atol=1e-5`) and weights round-trip identically in both directions

#### Scenario: Muon taxonomy routes all Block AttnRes parameters to AdamW
- **WHEN** `is_muon_param(name, ndim)` is evaluated on flattened parameter names from a `use_block_attn_res: true` model
- **THEN** every 1D Block AttnRes pseudo-query and RMSNorm parameter returns `False` (AdamW)

### Requirement: Stage 2 small-rung A/B gate for Block AttnRes without premature production flip
The repository MUST provide small-rung ablation configurations and an executable Stage 2 A/B gate script comparing baseline PreNorm vs. paired-layer Block AttnRes vs. sublayer Block AttnRes on held-out validation BPB, `src/eval/code_recall.py`, training step overhead (`< 4%` gate), and local decode overhead (`< 2%` gate), emitting a structured JSON promote/reject report. Production `config/code-large-v2.yaml` MUST NOT flip `use_block_attn_res: true` prior to Stage 2 gate approval.

#### Scenario: Small-rung A/B gate evaluates all three arms and emits promote/reject decision
- **WHEN** the Block AttnRes Stage 2 A/B gate script runs across baseline PreNorm, paired-layer Block AttnRes, and sublayer Block AttnRes
- **THEN** it reports structured JSON metrics for val BPB, `code_recall`, training step overhead percentage, local decode overhead percentage, and an explicit promote/reject verdict per candidate arm while leaving `config/code-large-v2.yaml` unchanged

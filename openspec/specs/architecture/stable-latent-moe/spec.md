## Purpose

Config-gated Stable LatentMoE with latent-width routed experts, aggregate-latent RMSNorm, full-width shared expert, and Stage 2 small-rung A/B gating across MLX and CUDA backends.

## Requirements

### Requirement: Config-gated Stable LatentMoE schema and backward-compatible defaults
`MambaConfig` MUST expose `moe_latent_dim` (optional positive int, default `None`). When `None`, MoE configs MUST remain byte-identical. When set, validation MUST reject invalid values (`<= 0`, `>= d_model`, bool, or non-MoE configs) and `parameter_breakdown()` / `active_parameter_breakdown()` MUST match realized latent-width routed experts, full-width shared experts, and `d <-> l` projections plus `RMSNorm(l)`.

#### Scenario: Existing MoE configs remain byte-identical when LatentMoE is disabled
- **WHEN** a configuration omits `moe_latent_dim` (or sets `moe_latent_dim: null`)
- **THEN** routed experts operate at full width `d_model`, no latent projection or latent norm weights are allocated, and `forward`, `prefill`, and `step` outputs match pre-change behavior identically

#### Scenario: Invalid LatentMoE configuration is rejected
- **WHEN** a configuration sets `moe_latent_dim` to a non-integer (including bool), `<= 0`, `>= d_model`, or sets `moe_latent_dim` on a model with `n_moe_layers == 0`
- **THEN** configuration validation raises `ValueError` describing the violated constraint

#### Scenario: Parameter breakdown matches realized Stable LatentMoE weights
- **WHEN** a model is instantiated with `moe_latent_dim` set (e.g., `d_model // 2` with `64` routed experts, `top_k=8`, and `n_shared_experts=1`)
- **THEN** `config.num_parameters()` equals the exact total element count of `_portable_state_dict()`, and `config.active_num_parameters()` counts `top_k` latent-width routed experts plus full-width shared experts and `d <-> l` projections

### Requirement: Stable LatentMoE forward, dispatch, and ID Balancing preservation
When `moe_latent_dim` is set, each MoE block MUST route on full-width `xn ∈ R^d` in fp32 (preserving ID Balancing `#491`, sequence aux loss, and R3 replay), project routed inputs `d -> l`, run routed experts in width `l` across dense, gather, SwitchGLU, and EP paths, apply `RMSNorm(l)` to aggregated routed output before `l -> d` up-projection, and keep `shared_experts` at full width `d_model`.

#### Scenario: Forward-step, prefill-decode, and dense-vs-gather parity for Stable LatentMoE
- **WHEN** a Stable LatentMoE model (`moe_latent_dim = d_model // 2`, with shared experts and active ID Balancing route biases) runs `forward`, `prefill`, and `step` across `moe_impl="dense"` and `moe_impl="gather"` in fp32
- **THEN** `forward` agrees with `step`, `prefill` agrees with `forward`, and `moe_impl="gather"` agrees with `moe_impl="dense"` within fp32 tolerance (`rtol=1e-4, atol=1e-5`)

#### Scenario: ID Balancing and routing diagnostics operate identically with LatentMoE
- **WHEN** `moe_balance_mode: "id"` and `moe_balance_rate > 0` are active on a Stable LatentMoE model during training steps
- **THEN** per-expert load counts, unbiased router entropy, sequence-wise aux loss, and route-bias updates function identically to full-width MoE without NaN/Inf gradients

### Requirement: Cross-backend parity, portable serialization, and optimizer taxonomy for Stable LatentMoE
Both MLX and CUDA backends MUST implement Stable LatentMoE with identical portable `safetensors` weight keys, fp32 forward parity (`rtol=1e-4, atol=1e-5`), and fp32 backward gradient parity. The Muon/AdamW partition MUST route 2D `latent_down.weight` and `latent_up.weight` to Muon and 1D `latent_norm.weight` to AdamW while keeping `router.weight` on AdamW.

#### Scenario: MLX and CUDA agree in fp32 forward and backward with Stable LatentMoE
- **WHEN** portable `safetensors` weights for a Stable LatentMoE model (including active route biases and shared experts) are loaded into MLX and CUDA backends
- **THEN** `forward`, `prefill`, `step`, and parameter gradients agree within fp32 tolerance (`rtol=1e-4, atol=1e-5`) and weights round-trip identically in both directions

#### Scenario: Muon taxonomy classifies LatentMoE projections and norm accurately
- **WHEN** `is_muon_param(name, ndim)` is evaluated on flattened parameter names from a Stable LatentMoE model
- **THEN** 2D `latent_down.weight`, `latent_up.weight`, and expert `gate`/`up`/`down` weights return `True` (Muon), while 1D `latent_norm.weight` and 2D `router.weight` return `False` (AdamW)

### Requirement: Stage 2 small-rung A/B gate for Stable LatentMoE without premature production flip
The repository MUST provide matched-budget small-rung ablation configurations and an executable Stage 2 A/B gate script comparing `32 top-4` (full width) vs. `64 top-8` (`moe_latent_dim = d_model // 2`) on held-out validation BPB, `src/eval/code_recall.py`, and Apple Silicon Metal `M=1` decode tok/s, emitting an explicit go/no-go report. Production `config/code-large-v2.yaml` MUST NOT switch to LatentMoE / `64 top-8` prior to Stage 2 gate approval.

#### Scenario: Small-rung A/B gate compares 32 top-4 vs 64 top-8 LatentMoE and emits go/no-go decision
- **WHEN** the Stable LatentMoE Stage 2 A/B gate script runs across the `32 top-4` full-width baseline and the `64 top-8` (`moe_latent_dim = d_model // 2`) candidate
- **THEN** it outputs structured JSON metrics for val BPB, `code_recall`, Apple Silicon Metal `M=1` tok/s (or CPU fallback when MLX is absent), and an explicit go/no-go decision while leaving `config/code-large-v2.yaml` unchanged

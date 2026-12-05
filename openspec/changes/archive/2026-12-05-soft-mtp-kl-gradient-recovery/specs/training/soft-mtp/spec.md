# soft-mtp Specification

## Purpose

Config-gated Soft-MTP KL gradient recovery for sequential Multi-Token Prediction (MTP) heads across pretraining and supervised fine-tuning (SFT), eliminating noisy hard-label residual gradients into the shared trunk without allocating additional vocabulary-sized logit matrices.

## ADDED Requirements

### Requirement: Soft-MTP Configuration and Validation
The model configuration SHALL expose a `mtp_soft_kl_weight` parameter defaulting to `0.0` (standard hard-target MTP) and validated to be a finite numeric value in `[0.0, 1.0]`.

#### Scenario: Default configuration preserves standard MTP
- **WHEN** a model configuration is constructed without specifying `mtp_soft_kl_weight`
- **THEN** `mtp_soft_kl_weight` defaults to `0.0`
- **AND** validation succeeds without error

#### Scenario: Valid Soft-MTP weight accepted
- **WHEN** `mtp_soft_kl_weight` is set to `1.0` or an intermediate value such as `0.5`
- **THEN** configuration construction and validation succeed

#### Scenario: Invalid Soft-MTP weight rejected
- **WHEN** `mtp_soft_kl_weight` is negative, greater than `1.0`, `NaN`, `inf`, or a boolean
- **THEN** configuration construction or validation raises `ValueError`

### Requirement: Zero-Overhead Straight-Through KL Gradient Recovery
When `mtp_depth > 0` and `mtp_soft_kl_weight > 0.0`, sequential MTP training SHALL recover the exact forward KL self-distillation gradient $\nabla_{h_k} \mathcal{D}_{\text{KL}}(\text{sg}(q_t) \parallel p_{k,t})$ (or its convex combination $(1-\alpha)\,\nabla_{h_k}\mathcal{L}_{\text{CE}} + \alpha\,\nabla_{h_k}\mathcal{D}_{\text{KL}}$ for $\alpha = \text{mtp\_soft\_kl\_weight}$) via straight-through hidden-state gradient routing prior to the single shared LM-head projection.

#### Scenario: Forward outputs are bit-identical regardless of Soft-MTP weight
- **WHEN** the same model weights and input token batch are evaluated with `mtp_soft_kl_weight = 0.0` versus `mtp_soft_kl_weight = 1.0`
- **THEN** both primary NTP logits and all depth-$k$ auxiliary MTP logits are identical in value
- **AND** no additional vocabulary-sized `(B, L, V)` or `(B, L-k, V)` logit tensors are allocated beyond the single NTP logits and one auxiliary logit tensor per active depth $k$

#### Scenario: Exact KL gradient recovery in pretraining
- **WHEN** a model with `mtp_depth >= 1` and `mtp_soft_kl_weight = 1.0` computes the pretraining MTP loss in fp32
- **THEN** the gradient arriving at each MTP head's parameters matches the gradient of explicit $\lambda_{\text{MTP}} \cdot \frac{1}{L-k} \sum_{t=k}^{L-1} \mathcal{D}_{\text{KL}}(\text{sg}(q_t) \parallel p_{k,t})$ within fp32 numerical tolerance (`~1e-4` relative)
- **AND** all gradients across trunk and MTP heads are finite without dynamic fp16 loss-scale collapse

#### Scenario: Masked SFT KL gradient recovery parity
- **WHEN** a model with `mtp_depth >= 1` and `mtp_soft_kl_weight = 1.0` computes the masked SFT MTP loss over response tokens in fp32
- **THEN** per-depth cancellation scales account for the response-token mask counts (`M_0 / M_k`)
- **AND** the gradient arriving at each MTP head's parameters matches the masked explicit KL self-distillation objective within fp32 numerical tolerance

### Requirement: Cross-Backend Parity and Backward Compatibility
Soft-MTP KL gradient recovery SHALL behave identically across CUDA/PyTorch and MLX backends and remain strictly non-breaking when `mtp_soft_kl_weight = 0.0`.

#### Scenario: CUDA and MLX Soft-MTP gradient parity
- **WHEN** identical weights, inputs, and targets with `mtp_depth >= 1` and `mtp_soft_kl_weight = 1.0` are differentiated on CUDA/PyTorch and MLX in fp32
- **THEN** the resulting losses and MTP head gradients agree within `~1e-4` relative tolerance

#### Scenario: Existing hard-target MTP parity preserved
- **WHEN** `mtp_soft_kl_weight = 0.0`
- **THEN** all existing MTP forward, step, training, and speculative decoding tests produce identical results with zero regression

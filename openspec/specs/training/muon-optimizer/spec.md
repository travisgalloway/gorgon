# muon-optimizer Specification

## Purpose

Provides BF16-safe Polar Express gradient orthogonalization, decoupled weight decay with shape-aware RMS update scaling, and optional MuonClip QK-clip stabilization for hybrid attention layers during CUDA/PyTorch training.

## Requirements

### Requirement: Polar Express BF16-safe orthogonalization
The matrix optimizer MUST orthogonalize 2D hidden weight updates using Polar Express minimax-optimal per-iteration polynomial coefficients so that orthogonalization accuracy in BF16 and FP32 improves over fixed 5-step Newton-Schulz while remaining deterministic across checkpoint resume.

#### Scenario: BF16 orthogonalization accuracy exceeds fixed 5-step Newton-Schulz
- **WHEN** a 2D gradient matrix in BF16 is orthogonalized using the configured Polar Express iteration schedule
- **THEN** the resulting update matrix has strictly lower orthogonality error (`||U^T U - I||_F` or `||U U^T - I||_F`) than fixed 5-step Newton-Schulz and contains only finite values

#### Scenario: Distributed tensor parity under FSDP2
- **WHEN** the optimizer updates a sharded 2D parameter tensor
- **THEN** the orthogonalized update matches the single-process full-tensor orthogonalization without per-iteration implicit collectives

### Requirement: Decoupled weight decay and RMS update-norm scaling
The matrix optimizer MUST apply decoupled weight decay directly to parameters and scale orthogonalized updates using shape-aware RMS norm scaling so update magnitudes remain consistent across heterogeneous 2D weight matrix aspect ratios.

#### Scenario: Heterogeneous 2D weight shapes receive consistent RMS update scale
- **WHEN** the optimizer steps on square, tall, and wide 2D hidden weight matrices with identical gradient norms and learning rate
- **THEN** each matrix update is scaled according to its dimensions so its root-mean-square update norm stays consistent across shapes

#### Scenario: Decoupled weight decay shrinks parameters independently of orthogonalized gradients
- **WHEN** a positive weight decay is configured and a 2D parameter has zero gradient
- **THEN** the parameter decays proportionally to the effective learning rate and weight decay without distorting the orthogonalization step

### Requirement: Optional MuonClip QK-clip attention logit stabilization
When a positive QK-clip threshold is configured, the training step MUST track maximum pre-softmax attention logits per attention head on hybrid attention layers and adaptively rescale query and key projection weights after the optimizer step whenever a head exceeds the threshold.

#### Scenario: Attention logits exceed the configured threshold
- **WHEN** a hybrid attention layer produces a head with maximum pre-softmax logit greater than the configured QK-clip threshold
- **THEN** after the optimizer step, the query and key projection weights for that head are rescaled by the square root of `threshold / max_logit` while non-exceeding heads remain unchanged

#### Scenario: QK-clip disabled or logits within threshold
- **WHEN** the QK-clip threshold is unset (`None`) or every attention head's maximum pre-softmax logit is at or below the threshold
- **THEN** query and key projection weights are not rescaled and training behavior matches the unclipped baseline

### Requirement: Mamba-2 input-projection exclusion in Muon parameter taxonomy
The hybrid Muon/AdamW parameter partition MUST exclude Mamba-2 `in_proj` and `x_proj` weight matrices from Muon (routing them to AdamW alongside embeddings, LM head, routers, `dt_proj`, sparse Engram tables, and all non-2D parameters), while routing Mamba-2 `out_proj`, hybrid attention projections, MoE routed and shared expert linear weights, and Engram `w_k`/`w_v` projections to Muon.

#### Scenario: Mamba-2 in_proj and x_proj route to AdamW while out_proj routes to Muon
- **WHEN** a hybrid Mamba-2 model's named parameters are partitioned between Muon and AdamW
- **THEN** 2D Mamba-2 `in_proj.weight` and `x_proj.weight` parameters (whether nested under `ssm.` or directly under the layer) are assigned to AdamW, while 2D `out_proj.weight` parameters are assigned to Muon

#### Scenario: Attention, MoE expert, and Engram projection matrices route to Muon
- **WHEN** a hybrid model containing attention, MoE, and Engram blocks is partitioned between Muon and AdamW
- **THEN** 2D attention projections (`qkv_proj`, `o_proj`, and MLA projections), routed and shared MoE expert weights (`gate`, `up`, `down`), and Engram `w_k`/`w_v` projections are assigned to Muon, while MoE `router.weight` and sparse `engram_tables` remain on AdamW

#### Scenario: Small-rung A/B validation confirms non-degradation of validation BPB
- **WHEN** a deterministic small-rung hybrid Mamba-2 training comparison is run under Muon with Moonlight RMS scaling
- **THEN** excluding Mamba-2 `in_proj` and `x_proj` from Muon achieves equal or lower validation BPB than routing `in_proj` and `x_proj` to Muon

### Requirement: Moonlight RMS scaling, decoupled weight decay, and QK-clip pretraining defaults
Production pretraining model configurations (`code-small-dense`, `code-small-moe`, and `code-large-a`) MUST explicitly enable Moonlight RMS update-norm scaling (`muon_rms_scale: true`), decoupled Muon weight decay (`muon_weight_decay: 0.1`), and MuonClip QK-clip stabilization (`qk_clip_threshold: 100.0`) so Muon runs share the base AdamW learning rate cleanly while preserving backward-compatible `MambaConfig` defaults and upcycle compatibility invariants.

#### Scenario: Pretraining configs load with Moonlight and QK-clip defaults enabled
- **WHEN** `code-small-dense`, `code-small-moe`, or `code-large-a` model configurations are loaded and validated
- **THEN** each configuration reports `muon_rms_scale == True`, `muon_weight_decay == 0.1`, and `qk_clip_threshold == 100.0`, and retains full upcycle compatibility across the configuration family

#### Scenario: Unspecified configs preserve backward-compatible defaults
- **WHEN** a model configuration omits `muon_rms_scale`, `muon_weight_decay`, and `qk_clip_threshold`
- **THEN** the configuration defaults remain `muon_rms_scale == False`, `muon_weight_decay == 0.0`, and `qk_clip_threshold is None`

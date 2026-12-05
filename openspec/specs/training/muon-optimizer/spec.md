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

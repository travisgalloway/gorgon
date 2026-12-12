## ADDED Requirements

### Requirement: FSDP2 loss and full-tensor gradient parity with single-rank execution
When a model backbone is sharded with FSDP2 across multiple data-parallel ranks (`dp_size > 1`), executing a forward and backward pass over an identical global batch (either replicated per rank or split across data-parallel ranks) MUST produce the same mean loss and the same materialized full-tensor parameter gradients for every trainable parameter (including final normalization weights) as an unsharded single-rank reference within fp32 numerical tolerance (`rtol=1e-4, atol=1e-5`).

#### Scenario: 2-rank FSDP2 matches 1-rank reference loss and gradients on a split global batch
- **WHEN** a 2-rank FSDP2 model and a 1-rank unsharded reference model start from identical fp32 weights and execute forward and backward on the same global batch (split evenly across the 2 ranks for FSDP2 and evaluated as one batch on the 1-rank reference)
- **THEN** the mean loss across the 2 FSDP2 ranks matches the 1-rank loss within fp32 tolerance
- **AND** every parameter's materialized full-tensor gradient (including final normalization weights) matches the 1-rank reference gradient within fp32 tolerance

### Requirement: Differentiable Expert-Parallel all-to-all dispatch and combine gradient parity
When a sparse MoE layer executes under Expert Parallelism (`ep_size > 1`), both the token dispatch all-to-all exchange and the expert output combine all-to-all exchange MUST propagate autograd gradients cleanly so that routed expert parameter gradients, router parameter gradients, and input activation gradients match a single-process dense MoE oracle within fp32 numerical tolerance (`rtol=1e-4, atol=1e-5`).

#### Scenario: 2-rank EP MoE backward gradients match dense MoE oracle on asymmetric per-rank inputs
- **WHEN** a 2-rank Expert-Parallel MoE block and a single-process dense MoE oracle share identical router and expert weights and execute forward and backward on a global batch partitioned asymmetrically across the 2 EP ranks
- **THEN** the forward outputs on each rank match the corresponding slice of the dense oracle output within fp32 tolerance
- **AND** each rank's local routed expert parameter gradients match the corresponding expert gradients in the dense oracle within fp32 tolerance
- **AND** the router parameter gradients summed across EP ranks match the dense oracle router gradient within fp32 tolerance
- **AND** each rank's input activation gradient matches the corresponding slice of the dense oracle input gradient within fp32 tolerance

### Requirement: Combined FSDP2, Expert Parallelism, and hybrid Muon/AdamW multi-step training parity
When FSDP2 data parallelism and Expert Parallelism are combined with the hybrid Muon/AdamW optimizer across multiple training steps, the per-step loss trajectory, global gradient norm clipping, and gathered portable weights MUST match a single-rank reference trained on the identical global batches and optimizer hyperparameters within fp32 numerical tolerance.

#### Scenario: Multi-step FSDP2 + EP + Muon/AdamW run matches single-rank reference
- **WHEN** a distributed MoE model runs multiple training steps with FSDP2 + Expert Parallelism and the hybrid Muon/AdamW optimizer (including gradient clipping) on a deterministic sequence of global batches
- **AND** a single-rank reference model with identical initial portable weights and optimizer hyperparameters runs the same sequence of global batches
- **THEN** every step's global loss matches the single-rank reference loss within fp32 tolerance
- **AND** after the final step, the gathered portable state dict matches the single-rank reference portable state dict across all backbone, router, and routed expert parameters within fp32 tolerance

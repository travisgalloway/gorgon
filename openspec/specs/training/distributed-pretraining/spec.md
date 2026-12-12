# distributed-pretraining Specification

## Purpose

Defines the multi-GPU distributed pretraining orchestration contract for FSDP2 and Expert Parallelism runs, including data-parallel shard partitioning, corpus manifest integrity verification, WSD decay scheduling with router-bias freezing, and exact dataloader state resumption.

## Requirements

### Requirement: Data-parallel rank sharding in packed data loading
When a packed token loader is configured with a data-parallel rank and world size (`dp_size > 1`), it MUST partition chunks across ranks deterministically so every rank consumes disjoint batches and the union across all ranks covers the shard without duplication.

#### Scenario: Disjoint batches across two data-parallel ranks
- **WHEN** two loaders open the same packed dataset with the same seed, `dp_size=2`, and `dp_rank=0` vs. `dp_rank=1`
- **THEN** the chunks yielded by rank 0 and rank 1 are strictly disjoint and their union equals the single-rank chunk set (up to drop-last remainder)

#### Scenario: Single-rank default remains unchanged
- **WHEN** a loader is constructed without specifying `dp_rank` or `dp_size` (defaults `dp_rank=0, dp_size=1`)
- **THEN** it yields the exact same chunk sequence as before

### Requirement: Sharded corpus and remote R2 bootstrap for distributed training
The distributed training entry point MUST accept both single-file (`train.bin`) and sharded corpus directories (`manifest.json` / `part-*.bin`), and when given a remote data URI (`--data-uri`) MUST synchronize shards to the local data directory on the primary rank before other ranks open the dataset.

#### Scenario: Opening a multi-shard corpus directory
- **WHEN** distributed training is invoked with `--data` pointing to a directory containing `manifest.json` and `part-*.bin` shards
- **THEN** the training loader opens the sharded token array without requiring a monolithic `train.bin` file

#### Scenario: Bootstrapping shards from a remote URI
- **WHEN** distributed training is invoked with `--data-uri` and the local `--data` directory is absent or empty
- **THEN** only the primary rank downloads the shard directory from the remote URI and all ranks wait at a barrier before opening the dataset

### Requirement: Pre-launch corpus manifest checksum verification
The data pipeline MUST support recording SHA-256 checksums for emitted shard files in `manifest.json` and verifying that every listed shard exists on disk with a matching byte size and SHA-256 digest before launching training.

#### Scenario: Valid sharded corpus passes verification
- **WHEN** manifest verification runs on a shard directory whose `.bin` and `.bounds` files match their recorded SHA-256 digests
- **THEN** verification succeeds and reports total verified shards and tokens

#### Scenario: Corrupted or missing shard fails verification
- **WHEN** any shard file listed in `manifest.json` is missing or its SHA-256 digest does not match the manifest
- **THEN** verification fails with a descriptive error naming the corrupted or missing shard

### Requirement: WSD schedule cosine decay and router-bias freeze
The WSD learning-rate schedule MUST support both `sqrt` (default) and `cosine` decay shapes over the configured trailing decay fraction, and the distributed training loop MUST support freezing MoE router load-balance bias updates once the schedule enters the `decay` phase.

#### Scenario: WSD cosine decay smoothly reaches floor
- **WHEN** a WSD schedule is configured with `decay_shape="cosine"` and `decay_frac=0.2`
- **THEN** the learning rate remains constant at `base_lr` during the stable plateau and follows a cosine curve down to `base_lr * min_lr_ratio` across the final 20% of steps

#### Scenario: Router bias freezes during WSD decay phase
- **WHEN** distributed training runs with `--lr-schedule wsd --freeze-router-bias-at-decay`
- **THEN** MoE balancer bias updates are applied during warmup and stable phases and frozen unchanged during the decay phase

### Requirement: Distributed training feature parity and exact dataloader resume
The distributed training entry point MUST support `--init` portable base weight initialization (ignored when resuming), `--curriculum` length curricula, `--decay-replay-ratio` / `--replay-data-dir`, and MUST persist and restore `data_state` alongside DCP and `CheckpointStore` checkpoints.

#### Scenario: Resuming distributed run restores step and dataloader state
- **WHEN** a distributed training run checkpoints and resumes from its resume directory
- **THEN** both the optimizer step and the dataloader stream state (`data_state`) are restored without repeating already-consumed batches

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

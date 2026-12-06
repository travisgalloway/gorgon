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

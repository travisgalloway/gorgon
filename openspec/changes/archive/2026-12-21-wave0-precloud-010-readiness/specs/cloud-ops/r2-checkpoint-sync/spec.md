# Spec Delta

## ADDED Requirements

### Requirement: Time-based periodic atomic R2 checkpoint cadence
The training and RLVR loops MUST support wall-clock periodic atomic R2 checkpoint synchronization defaulting to a 15–20 minute cadence alongside step-based checkpoint triggers so long-running spot steps bound maximum lost compute regardless of throughput changes.

#### Scenario: Wall-clock cadence triggers atomic R2 checkpoint before step interval
- **WHEN** elapsed wall-clock time since the last committed checkpoint reaches the configured 15–20 minute interval before the next step-based trigger
- **THEN** the training loop commits an active checkpoint slot with elastic shard cursor state and synchronizes it atomically to R2 with `LATEST` uploaded last

### Requirement: Immediate SIGTERM checkpoint and elastic cursor flush in pretraining and RLVR
Both the pretraining orchestration (`mvp_pretrain`) and RLVR orchestration (`mvp_rlvr`) MUST intercept `SIGTERM`, flush the active checkpoint slot and elastic shard/prompt cursor state to R2 immediately on spot preemption notice, and exit cleanly with zero unpersisted state.

#### Scenario: Spot preemption delivers SIGTERM during RLVR or pretraining
- **WHEN** `SIGTERM` is delivered to an active `mvp_pretrain` or `mvp_rlvr` run
- **THEN** the process finishes the active atomic unit, writes the checkpoint slot and elastic cursor state, drains the atomic R2 upload, and exits cleanly

### Requirement: Elastic GPU-count resume over ephemeral local NVMe cache
Distributed pretraining MUST stream shards from R2 into an ephemeral local NVMe cache (`/tmp/gorgon-cache`) without requiring region-locked network volumes, and MUST resume from an elastic shard cursor across GPU count changes (`8x <-> 4x` with adjusted `grad_accum`) with `0` duplicate tokens.

#### Scenario: Spot job restarts on 4 GPUs after checkpointing on 8 GPUs
- **WHEN** an 8-GPU pretraining run checkpoints its elastic shard cursor to R2 and resumes on a 4-GPU spot instance with doubled `grad_accum` using `/tmp/gorgon-cache`
- **THEN** the resumed run continues from the exact next unconsumed sample with zero duplicate tokens and zero skipped tokens

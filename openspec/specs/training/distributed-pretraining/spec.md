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

### Requirement: Bounded-cache direct R2 shard streaming for distributed pretraining
The distributed data pipeline MUST support streaming packed token shards directly from a remote fsspec/R2 URI (default `s3://gorgon-training/data/shards/`) by reading `manifest.json`, partitioning chunks deterministically across data-parallel ranks, prefetching upcoming shards into a bounded local cache, optionally verifying per-shard SHA-256 checksums, and evicting completed shards.

#### Scenario: Streaming multi-shard corpus across two data-parallel ranks with bounded cache
- **WHEN** two streaming loaders open a remote multi-shard corpus URI with `dp_size=2`, `dp_rank=0` vs. `dp_rank=1`, and `max_cache_shards=2`
- **THEN** both ranks yield strictly disjoint batches whose union matches local `PackedLoader` output for the same seed
- **AND** the number of simultaneously cached shard `.bin` files on disk never exceeds `max_cache_shards`

#### Scenario: Corrupted remote shard fails checksum verification on fetch
- **WHEN** a streaming loader with checksum verification enabled fetches a shard whose SHA-256 digest does not match `manifest.json`
- **THEN** the loader removes the corrupted temporary file and raises a descriptive `ValueError` naming the shard before yielding any tokens from it

#### Scenario: Distributed training entry point enables streaming via CLI flag
- **WHEN** `scripts/train_dist.py` is invoked with `--data-uri <remote-uri> --stream-r2-shards`
- **THEN** training reads packed shards through the bounded-cache streaming loader instead of downloading the entire corpus directory upfront

### Requirement: Global cluster throughput and live training BPB telemetry
The training loop and distributed entry point MUST scale reported `tokens_per_step`, `tokens_per_sec`, and cumulative `tokens` by `dp_size` so multi-GPU runs log accurate cluster-wide throughput, MUST emit `train_bpb` whenever the loader exposes corpus byte and token counts, and MUST surface throughput, BPB, and LFB violation metrics in stdout logs.

#### Scenario: Multi-DP-rank run logs global cluster tokens_per_sec and tokens
- **WHEN** the training loop runs with `dp_size=4`, `batch_size=2`, `seq_len=16`, and `grad_accum=2`
- **THEN** each logged step records `tokens_per_step == 256` (`2 * 16 * 2 * 4`), `tokens` advances by `256` per step, and `tokens_per_sec` reflects global cluster tokens per second

#### Scenario: Byte-aware loader emits exact train_bpb
- **WHEN** the training loader exposes positive `n_bytes` and `n_tokens` and a step records cross-entropy `loss` (in nats)
- **THEN** the logged payload includes `train_bpb == loss / (ln(2) * (n_bytes / n_tokens))`
- **AND** `JsonlLogger` echoes `tokens_per_sec`, `train_bpb`, `val_bpb` (when present), and `moe_max_vio` (when present) to stdout

### Requirement: MVP 50B–70B pretraining plan validation and launch command orchestration
The orchestration layer MUST validate an MVP pretraining plan covering a 50B–70B token budget on multi-GPU cloud hardware (A100-SXM4, H100-SXM, or A40) — enforcing FSDP2 + EP divisibility, hybrid Muon+AdamW bf16 configuration, and R2 shard URI settings — and emit deterministic `cloud_pod.py` provisioning and `torchrun scripts/train_dist.py` launch commands.

#### Scenario: Valid 50B–70B MVP plan generates provisioning and distributed launch commands
- **WHEN** a 60B-token MVP plan is built with `config/code-large-v2.yaml`, hardware template `4x-a100-sxm4`, `ep_size=4`, and `data_uri="s3://gorgon-training/data/shards/"`
- **THEN** plan validation succeeds and outputs global `tokens_per_step`, `total_steps`, estimated wall-clock hours, a `cloud_pod.py launch --template 4x-a100-sxm4 --gpu-count 4` command, and a `torchrun --standalone --nproc_per_node=4 scripts/train_dist.py ... --stream-r2-shards` command

#### Scenario: Invalid token budget or topology fails fast before launch
- **WHEN** an MVP plan specifies a token budget outside 50B–70B (unless explicitly overridden) or an `ep_size` that does not divide `world_size` or `cfg.n_experts`
- **THEN** plan validation raises a `ValueError` describing the violated constraint

### Requirement: Pretraining throughput, BPB trend, gradient norm, and LFB stability monitoring
The orchestration monitor MUST evaluate `metrics.jsonl` telemetry against MVP acceptance criteria — verifying sustained global throughput above the configured floor (default `250,000 tok/s`), a steady decreasing BPB trajectory, finite bounded gradient norms, and bounded Loss-Free Balancing load violations — and report structured pass/fail verdicts.

#### Scenario: Healthy MVP metrics pass all acceptance and stability checks
- **WHEN** the monitor evaluates a `metrics.jsonl` trace with sustained global `tokens_per_sec > 250_000`, steadily decreasing `train_bpb` / `val_bpb`, finite bounded `grad_norm`, and bounded `moe_max_vio` / `moe_first_layer_max_vio`
- **THEN** the monitor reports `passed == True` with zero violations and exits with code `0`

#### Scenario: Low throughput, diverging BPB, or LFB collapse fails monitoring
- **WHEN** the monitor evaluates a `metrics.jsonl` trace whose sustained throughput is below `250_000 tok/s`, whose BPB fails to decrease or becomes non-finite, or whose `grad_norm` or `moe_max_vio` exceeds configured stability ceilings
- **THEN** the monitor reports `passed == False` with machine-readable failure reasons naming each breached check and exits non-zero under `--strict`

### Requirement: Final 20% cosine WSD decay phase orchestration
The MVP pretraining orchestration layer MUST support generating deterministic resume-to-decay distributed training and post-decay consolidation commands enforcing the final 20% cosine WSD schedule (`lr_schedule="wsd"`, `decay_shape="cosine"`, `decay_frac=0.2`, `freeze_router_bias_at_decay=True`) over a validated 50B–70B token budget.

#### Scenario: Building decay-phase resume and post-decay consolidation commands
- **WHEN** a validated 60B-token MVP plan is used to generate decay-phase completion commands with a resume checkpoint directory or R2 checkpoint URI and a baseline output directory
- **THEN** the orchestrator emits a `torchrun ... scripts/train_dist.py` command configured with `--lr-schedule wsd --decay-frac 0.2 --decay-shape cosine --freeze-router-bias-at-decay` (and `--resume` / `--r2-ckpt-uri` when provided)
- **AND** emits a paired `scripts/consolidate_checkpoint.py` command pointing `--source` at the run's resume directory and `--metrics` at the run's `metrics.jsonl` with `--require-completion`

#### Scenario: Non-cosine or non-WSD decay plan fails fast
- **WHEN** decay-phase command generation is requested with `lr_schedule != "wsd"` or `decay_shape != "cosine"` or `decay_frac <= 0`
- **THEN** validation raises a `ValueError` naming the violated WSD cosine decay invariant

### Requirement: 50B–70B token budget and WSD cosine decay completion verification
The orchestration layer MUST provide a completion verification gate that evaluates `metrics.jsonl` to confirm the full 50B–70B token pretraining budget completed, the final 20% cosine WSD learning-rate decay reached its configured floor monotonically, and validation perplexity / BPB met configured target ceilings.

#### Scenario: Completed 60B-token WSD cosine decay trace passes completion verification
- **WHEN** completion verification evaluates a `metrics.jsonl` trace reaching `60,000,000,000` tokens where `lr` stays at `base_lr` during the stable plateau, decays monotonically across the trailing 20% window to `base_lr * min_lr_ratio`, and records finite `val_perplexity` / `val_bpb` below configured target ceilings with decay-phase improvement
- **THEN** verification returns `passed == True` with zero failures, reports `tokens_completed`, `final_lr`, `final_val_perplexity`, `final_val_bpb`, and `wsd_decay_verified == True`, and exits with code `0`

#### Scenario: Incomplete token budget, un-decayed LR, or missed perplexity target fails completion verification
- **WHEN** completion verification evaluates a trace whose final `tokens` is below the required 50B budget, whose `lr` never decayed to the cosine floor, or whose final `val_perplexity` / `val_bpb` exceeds the target ceiling or is non-finite
- **THEN** verification returns `passed == False` with machine-readable failure reasons identifying each unmet criterion and exits non-zero under `--strict`

### Requirement: Elastic shard-cursor persistence on the portable uint16 shard loader
The portable `uint16` shard loader MUST expose explicit, JSON-serializable elastic cursor state recording `(shard_idx, sample_offset, rng_state)` — alongside epoch and data-parallel topology metadata — and MUST restore that cursor state cleanly across spot pod restarts without duplicating or skipping samples and without importing `torch`, `mlx`, or `bitsandbytes` into `src/data/`.

#### Scenario: Mid-epoch spot restart restores exact shard_idx, sample_offset, and rng_state
- **WHEN** `R2ShardStreamLoader` iterates partway through a multi-shard `uint16` corpus, exports its cursor state (`shard_idx`, `sample_offset`, `rng_state`), closes, and a fresh loader instance on a new cache directory restores that cursor state
- **THEN** the remaining batches yielded by the restored loader are bit-identical to the remaining batches of an uninterrupted reference loader from the exact same point
- **AND** zero batches are duplicated or skipped across the restart boundary

#### Scenario: MicroBatchStream persists and validates shard cursor metadata across restarts
- **WHEN** `MicroBatchStream` wraps a shard loader exposing elastic cursor state and `state_dict()` is saved and restored into a fresh `MicroBatchStream` instance
- **THEN** `state_dict()` includes the loader's `shard_cursor` (`shard_idx`, `sample_offset`, `rng_state`)
- **AND** `load_state_dict()` restores the exact stream and shard cursor position, raising a descriptive `ValueError` if the cursor references an out-of-range shard or mismatched corpus fingerprint

#### Scenario: Portable seam remains free of hardware backend imports
- **WHEN** `tests/test_import_guard.py` imports all `src.data.*` and `src.train.*` portable modules in a fresh Python interpreter
- **THEN** zero forbidden hardware backend roots (`mlx`, `torch`, `bitsandbytes`) appear in `sys.modules`

### Requirement: Fused Linear Cross-Entropy with graceful reference fallback
The CUDA training backend MUST support optional Fused Linear Cross-Entropy (via `Liger-Kernel` or `Cut Cross-Entropy`) configured via `fused_cross_entropy`, computing loss and gradients directly from post-norm hidden states without materializing full `(B, L, V)` logits, and MUST fall back gracefully to the PyTorch reference cross-entropy when neither optional kernel package is installed while matching the reference within `<= 1e-4` relative tolerance in fp32.

#### Scenario: Fused linear cross-entropy parity with reference
- **WHEN** a CUDA training step runs with `fused_cross_entropy` enabled on a host with `liger-kernel` or `cut-cross-entropy` installed
- **THEN** the computed scalar loss and parameter gradients match the PyTorch reference cross-entropy within `<= 1e-4` relative tolerance in fp32

#### Scenario: Graceful fallback when optional fused CE package is absent
- **WHEN** `fused_cross_entropy` is enabled on a host without `liger-kernel` or `cut-cross-entropy` installed
- **THEN** the backend logs a single fallback notice and executes the standard PyTorch cross-entropy path without raising `ImportError`

### Requirement: Regional per-block torch.compile for fast spot JIT restarts
The CUDA backend MUST support a `torch_compile_regional` mode that compiles repeated layer blocks individually rather than the entire unrolled model graph, reducing spot-instance JIT cold-start recompilation latency while preserving fp32 numerical parity (`<= 1e-4` rel) with eager execution.

#### Scenario: Regional compile matches eager forward and backward
- **WHEN** a CUDA model is instantiated with `torch_compile_regional: true`
- **THEN** each layer block is compiled independently and forward logits and gradients match eager execution within `<= 1e-4` relative tolerance in fp32

### Requirement: Resident Expert-Parallel sharding without FSDP2 all-gather of sparse experts
When sharding a model over `dp_mesh` with Expert Parallelism active (`ep_size > 1`), sparse routed experts MUST remain resident on their owning EP ranks without FSDP2 wrapping or per-microbatch all-gather. Dense submodules (mixers, Engram, routers, shared experts, latent projections) MUST remain FSDP2-sharded over `dp_mesh`, and when `dp_size > 1` resident expert gradients MUST average across `dp_mesh` to preserve single-rank fp32 parity.

#### Scenario: Single-node EP=4 or EP=8 keeps routed experts resident with zero FSDP2 wrapping
- **WHEN** `wrap_backbone` is called on a `PairedBlock` or `MoEBlock` model with `ep_size > 1` (e.g., `EP=4` or `EP=8`) and default `resident_ep_experts=True`
- **THEN** none of the routed expert parameters under `MoEBlock.experts` are FSDP2 `DTensor`s or wrapped by `fully_shard`
- **AND** dense submodules (`mixer`, `router`, `shared_experts`, `embedding`, and `engram_blocks`) are FSDP2-wrapped over `dp_mesh`

#### Scenario: Combined DP=2 x EP=2 resident-EP training preserves single-rank fp32 parity
- **WHEN** a 4-rank distributed run (`dp_size=2, ep_size=2`) wraps the model with `wrap_backbone(..., resident_ep_experts=True)` and runs multiple steps with the hybrid Muon/AdamW optimizer on deterministic global batches
- **THEN** routed expert parameters remain resident (non-DTensor) on their owning EP ranks, their gradients are averaged across `dp_mesh`, and per-step global loss and final gathered portable weights match the 1-rank reference within fp32 tolerance (`rtol=1e-4, atol=1e-5`)

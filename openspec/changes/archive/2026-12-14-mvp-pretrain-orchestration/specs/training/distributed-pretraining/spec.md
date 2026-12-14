## ADDED Requirements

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

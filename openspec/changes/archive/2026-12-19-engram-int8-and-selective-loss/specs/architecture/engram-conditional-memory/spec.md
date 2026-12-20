## ADDED Requirements

### Requirement: Scaled prime Engram table sizing (~20% sparse share) with preserved SplitMix64 parity
Engram configuration, sizing, and both MLX and CUDA backends MUST support scaled prime table sizes including `engram_table_size: 1048573` (`~1.07B` inactive table parameters across `engram_layers: [2, 14]`, `~20%` of the sparse budget) while preserving exact `uint64` SplitMix64 (`0x474F52474F4E5F45`) hashing parity across Python, MLX, and CUDA. Production `config/code-large-v2.yaml` MUST remain at baseline `engram_table_size: 262139` until the Stage 2 A/B gate passes.

#### Scenario: SplitMix64 uint64 hashing matches across Python, MLX, and CUDA at table_size=1048573
- **WHEN** token sequences and document boundaries are hashed with `engram_table_size=1048573` across the portable NumPy reference, MLX backend, and CUDA backend
- **THEN** all three produce bit-identical table indices in `[0, 1048572]` for every `(batch, position, order, head)`

#### Scenario: Parameter breakdown accurately reports ~1.07B inactive Engram parameters at table_size=1048573
- **WHEN** `MambaConfig` is configured with `code-large-v2` dimensions and `engram_table_size=1048573`
- **THEN** `parameter_breakdown()["engram"]` accounts for `1,073,738,752` table parameters (`~1.074B` table / `~1.077B` total Engram) while active parameters per token remain unchanged

### Requirement: INT8 quantized Engram table export, loading, and mmap-friendly host-RAM lookup
The portable checkpoint and quantization pipeline MUST support per-row symmetric INT8 quantization (`int8` codes + per-row scales) for Engram tables with explicit sidecar metadata (`~1.07 GB` at `1,048,573`, `1.0 KB/token` INT8 read vs `2.0 KB/token` BF16). Portable `mmap`-friendly row lookup MUST gather and dequantize requested rows on demand, and MLX/CUDA loaders MUST load INT8 Engram checkpoints cleanly.

#### Scenario: INT8 Engram export shrinks table footprint by ~2x vs BF16 and ~4x vs FP32
- **WHEN** an Engram checkpoint is quantized with INT8 Engram table export enabled
- **THEN** each `engram_tables.{t}.weight` is stored as `int8` with paired per-row scale tensor, the sidecar records the INT8 Engram quant schema, total Engram table bytes shrink to `~1 byte/param` plus per-row scales, and round-trip dequantization achieves `< 1%` relative RMS error

#### Scenario: Host-RAM mmap lookup gathers exact dequantized rows on demand
- **WHEN** an INT8 Engram table file is opened via the portable `mmap`-friendly table reader and queried with deterministic `uint64` hash indices
- **THEN** it gathers only the requested `len(orders) * n_heads` rows per token, dequantizes them identically to full-table dequantization within `1e-6`, and matches the `gorgon-serve` INT8 prefetch contract

#### Scenario: MLX and CUDA backends load INT8 Engram checkpoints with fp32 parity
- **WHEN** an INT8-quantized Engram checkpoint is loaded into both MLX and CUDA backends
- **THEN** both backends load without key-mismatch errors and produce matching `forward`, `prefill`, and `step` logits within fp32 tolerance (`rtol=1e-4, atol=1e-5`)

### Requirement: Stage 2 Engram sparse-share scaling (6% -> ~20%) A/B gate
A reproducible Stage 2 A/B gate script MUST compare baseline `6%` vs scaled `~20%` Engram sparse share (plus INT8 vs unquantized Engram table serving) on held-out code validation BPB, `src/eval/code_recall.py`, and local decode latency overhead (target `< 2–3%`), emitting an explicit promote/reject JSON verdict without modifying `config/code-large-v2.yaml`.

#### Scenario: Stage 2 Engram scaling gate reports BPB, code recall, INT8 delta, and decode latency
- **WHEN** the Stage 2 Engram scaling A/B gate script runs comparing `6%` vs `~20%` Engram sparse share and INT8 table serving
- **THEN** it outputs structured JSON with held-out val BPB delta, `code_recall.py` MRR/top-1 delta, INT8 vs FP32 BPB delta, local decode latency overhead percentage, and an explicit promote/reject decision

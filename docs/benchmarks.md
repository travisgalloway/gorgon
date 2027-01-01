# Benchmark results ledger

The results record for the two bench harnesses (#170): `gorgon-bench` (Swift/mlx-swift,
`swift/engine/`) and `scripts/bench_context.py` / `scripts/bench_train_step.py --mode decode`
(Python/MLX). See `docs/design/14-inference-engine.md`'s "#170 — the benchmark harness" section
for the design rationale.

**Read the provenance column before trusting any number here.** CI runners are shared,
virtualized, noisy hardware — useful for "did it run, do the two paths agree, is the shape
right," useless as the local-hardware win CLAUDE.md's POC success criterion asks for. Only a row
tagged **developer Apple Silicon** is a claim about real hardware performance.

## How to reproduce each row

```bash
# Swift engine (requires Xcode's Metal toolchain — default.metallib — not just Command Line
# Tools; see the host-constraint note below):
cd swift/engine
swift run gorgon-bench --weights Fixtures/toy/weights.safetensors --mode all
swift run gorgon-bench --config Benchmarks/configs/poc.config.json --mode all --json bench.json
swift run gorgon-bench --config Benchmarks/configs/poc.config.json --quantize 8 --mode decode
swift run gorgon-bench --weights Fixtures/toy/weights.safetensors --mode spec --gamma 4
swift run gorgon-bench --self-test   # deterministic, hardware-independent — runs anywhere

# Python / MLX (runs on Apple Silicon with the project venv; no Xcode needed):
.venv/bin/python scripts/bench_context.py --config config/poc-small.yaml --arms ssm \
    --lengths 512,1024 --decode-tokens 64 --prefill-mode both --json out.json
.venv/bin/python scripts/bench_train_step.py --config config/poc-small.yaml --mode decode
```

## Swift engine (`gorgon-bench`)

| Mode | Metric | Value | Machine | Provenance |
|---|---|---|---|---|
| prefill | sequential | 332.62 ms | GitHub-hosted `macos-latest` runner | **CI runner** (run [31777284815](https://github.com/travisgalloway/gorgon/actions/runs/31777284815), `Fixtures/toy`, `prompt_len=128 iterations=5`) |
| prefill | parallel-scan | 6.01 ms | GitHub-hosted `macos-latest` runner | **CI runner** (same run) |
| prefill | speedup | 55.30x | GitHub-hosted `macos-latest` runner | **CI runner** (same run; argmax agreement `186 == 186`) |
| prefill | poc-scale (`Benchmarks/configs/poc.config.json`) | — | — | **not yet measured** — needs a developer Mac with Xcode installed (see host constraint below); command: `swift run gorgon-bench --config Benchmarks/configs/poc.config.json --mode prefill` |
| decode | poc-scale, fp vs `--quantize 8`/`--quantize 4` | — | — | **not yet measured** — same constraint; command: `swift run gorgon-bench --config Benchmarks/configs/poc.config.json --mode decode [--quantize 8]` |
| memory | poc-scale peak/analytic | — | — | **not yet measured** — same constraint; command: `swift run gorgon-bench --config Benchmarks/configs/poc.config.json --mode memory` |
| spec (#172) | speculative vs plain greedy tok/s, speedup, accept rate | — | GitHub-hosted `macos-latest` runner | **CI runner, informational** — emitted per run by `swift-engine`'s `gorgon-bench --mode spec` step (`Fixtures/toy`, `--gamma 4`) into the `gorgon-bench-records` artifact (`gorgon-bench-toy-spec.json`); no figure is promoted into this table, because a hosted-runner timing is not a hardware claim. **What that step DOES gate is correctness, not speed:** speculative output byte-identical to plain greedy (`Bench.spec` exits non-zero naming the first differing index) |
| spec (#172) | speculative decode on developer Apple Silicon | — | — | **no local Apple-Silicon measurement exists, and none can be taken on this host** — see the host constraint below: `SpecDecodeLoop.swift` evaluates `MLXArray`s, so `swift run gorgon-bench --mode spec` fails here with `Failed to load the default metallib`. A real number needs a developer Mac with Xcode installed; command: `swift run gorgon-bench --weights Fixtures/toy/weights.safetensors --mode spec --gamma 4` |

The 55.30x row is #169's AC3, carried forward unchanged: `gorgon-bench`'s prefill mode calls the
same `Bench.prefill` `gorgon-generate --bench-prefill` calls, so this figure stays the comparable
baseline as the harness grows rather than being orphaned.

### Host constraint (why the "not yet measured" rows exist)

This harness was built and reviewed on a Mac with Command Line Tools only, no Xcode.
`GORGON_ENGINE_CPU=1 swift run gorgon-bench ...` (and `gorgon-parity`/`gorgon-generate` before
it) fails with `MLX error: Failed to load the default metallib` — `default.metallib` is an
Xcode-only build product (see `.github/workflows/ci.yml`'s `swift-engine` job, which works around
it with `xcodebuild`). This is a pre-existing, documented constraint, not specific to #170.
`swift build` (plain SwiftPM) DOES succeed for all three executables including `gorgon-bench`,
and `gorgon-bench --self-test` (no MLX array ops — pure Swift arithmetic and Codable) passes on
this box. Every genuinely local Swift-engine timing/memory number therefore needs a developer
machine with Xcode installed to run `swift run gorgon-bench ...` and fill in the rows above.

## Python / MLX (`scripts/bench_context.py`, `scripts/bench_train_step.py --mode decode`)

Machine: **MacBookPro18,3 (Apple M1 Pro, 32 GB unified memory), macOS 26.5.2** — the same
developer machine CLAUDE.md's `~99 s/step` poc training baseline was measured on. Python MLX has
no metallib constraint (`scripts/smoke_test.py` passes on the MLX backend on this box), so these
are real **developer Apple Silicon** numbers.

| Config | Scale | Metric | Value | Provenance |
|---|---|---|---|---|
| `config/toy.yaml` | ~1M (smoke) | prefill speedup (`--prefill-mode both`, length 8/16) | 4.21x / 7.95x | **developer Apple Silicon** (M1 Pro) — smoke-scale only, not a representative figure |
| `config/poc-small.yaml` | ~97M | sequential prefill | 116.3 tok/s | **developer Apple Silicon** (M1 Pro), `--arms ssm --lengths 512 --decode-tokens 32 --prefill-mode both` |
| `config/poc-small.yaml` | ~97M | parallel-scan prefill | 4,630.7 tok/s | **developer Apple Silicon** (M1 Pro), same run |
| `config/poc-small.yaml` | ~97M | prefill speedup | 39.81x | **developer Apple Silicon** (M1 Pro), same run |
| `config/poc-small.yaml` | ~97M | decode (batch-1 `model.step` loop, length 512) | 134.5 tok/s | **developer Apple Silicon** (M1 Pro), same run |
| `config/poc-small.yaml` | ~97M | peak memory (prefill+decode, length 512) | 0.812 GB | **developer Apple Silicon** (M1 Pro), same run |
| `config/poc-small.yaml` | ~97M | decode, exact M7 protocol (32 warmup, 256 measured, batch 1) | 127.5 tok/s | **developer Apple Silicon** (M1 Pro), `scripts/bench_train_step.py --mode decode` — directly comparable to the cited 94.7 tok/s poc-scale (`config/poc.yaml`, ~127M today, possibly ~205M as measured — see next row) M7 record; poc-small is ~97M, smaller, hence faster |
| `config/poc.yaml` | ~127M | decode, exact M7 protocol | 94.7 tok/s | **developer Apple Silicon** (M1 Pro) — the pre-#170 M7 record cited in `docs/design/14-inference-engine.md`; not re-measured in this run, and predates the poc/poc-qwen split, so the measured config may have carried the larger Qwen vocab (~205M) |
| `config/poc-small.yaml` | ~97M | context-length sweep, `attn` arm / crossover point | crossover at L=1024 (sequential decode 150.5 vs 110.0 tok/s; parallel prefill 7,982.8 vs 2,041.1 tok/s at L=2048, 3.9x speedup) | **developer Apple Silicon** (M1 Pro), `scripts/bench_context.py --config config/poc-small.yaml --arms ssm,attn --lengths 512,1024,2048 --decode-tokens 64` |

### Context-length scaling: Mamba-2 vs same-size transformer baseline (#104)

Context-length scaling and sustained decode throughput on developer Apple Silicon (Apple M1 Pro, 32 GB unified memory), comparing Mamba-2 architectures against equivalent-sized transformer baselines (`attn_every=1`).

#### Pure Mamba-2 vs transformer (`config/poc-small.yaml`, ~97M)

Measured via `scripts/bench_context.py --config config/poc-small.yaml --arms ssm,attn --lengths 512,1024,2048 --decode-tokens 64 --prefill-mode both`:

| Arm | Context Length | Sequential Prefill (tok/s) | Parallel Prefill (tok/s) | Decode (tok/s) | Peak Memory (GB) | Recurrent State (MB) |
|---|---|---|---|---|---|---|
| `ssm` | 512 | 147.6 | 3,879.7 | 142.5 | 0.760 | 0.891 |
| `ssm` | 1024 | 149.1 | 10,343.1 | 153.0 | 1.016 | 0.891 |
| `ssm` | 2048 | 149.2 | 7,982.8 | 153.8 | 1.551 | 0.891 |
| `attn` | 512 | 160.5 | 12,969.5 | 148.9 | 0.991 | 48.000 |
| `attn` | 1024 | 147.6 | 9,111.7 | 126.3 | 2.123 | 96.000 |
| `attn` | 2048 | 86.6 | 2,041.1 | 45.3 | 1.984 | 192.000 |

Observations and crossover point:
- **Recurrent state scaling**: The SSM state remains constant at 0.891 MB across all context lengths. The transformer key-value cache expands linearly from 48.0 MB at length 512 to 192.0 MB at length 2048 (215 times larger than the SSM state).
- **Throughput crossover**: At context length 512, the transformer achieves competitive decode throughput (148.9 tok/s vs 142.5 tok/s). By context length 1024, transformer decode throughput degrades 15% (126.3 tok/s vs 153.0 tok/s). By context length 2048, transformer decode throughput drops to 45.3 tok/s (a 70% decrease, making Mamba-2 3.4 times faster), while parallel prefill throughput drops to 2,041.1 tok/s (making Mamba-2 3.9 times faster).

#### Mamba-2 hybrid MoE/dense vs transformer (`config/code-small-dense.yaml`, ~232M)

Measured via `scripts/bench_context.py --config config/code-small-dense.yaml --arms ssm,attn --lengths 512,1024,2048 --decode-tokens 32 --prefill-mode parallel`:

| Arm | Context Length | Parallel Prefill (tok/s) | Decode (tok/s) | Peak Memory (GB) | Recurrent State (MB) |
|---|---|---|---|---|---|
| `ssm` (hybrid) | 512 | 3,348.9 | 74.0 | 1.496 | 24.674 |
| `ssm` (hybrid) | 1024 | 3,442.7 | 71.1 | 2.198 | 45.674 |
| `ssm` (hybrid) | 2048 | 2,962.9 | 65.5 | 3.330 | 87.674 |
| `attn` (transformer) | 512 | 4,002.8 | 57.4 | 1.524 | 168.000 |
| `attn` (transformer) | 1024 | 2,784.2 | 43.0 | 3.104 | 336.000 |
| `attn` (transformer) | 2048 | 1,677.1 | 35.8 | 3.395 | 672.000 |

Observations and crossover point:
- **Recurrent state scaling**: The hybrid architecture restricts attention to 12.5% of layers (`attn_every: 8`). At length 2048, hybrid state occupies 87.67 MB, compared to 672.00 MB for the full transformer baseline (a 7.67-fold reduction).
- **Throughput crossover**: Sustained decode throughput on the hybrid model stays above 65 tok/s across 2048 tokens. The transformer baseline falls from 57.4 tok/s at length 512 to 35.8 tok/s at length 2048 (making the hybrid model 1.83 times faster). In parallel prefill, the hybrid model maintains 2,962.9 tok/s at length 2048 versus 1,677.1 tok/s for the transformer (a 1.77-fold throughput lead).

### Fused Metal kernel A/B gate (`src/model/metal_kernels.py`, #171 / #443)

Measured on **developer Apple Silicon** (Apple M1 Pro, 32 GB unified memory, MLX `0.32.2`, macOS `27.2.1`) comparing `GORGON_DISABLE_METAL_FAST=0` (fused Metal kernels enabled) against `GORGON_DISABLE_METAL_FAST=1` (standard MLX scan):

| Config | Protocol / Length | Mode | Prefill (tok/s) | Decode (tok/s) | Peak Memory (GB) | Delta (Decode / Peak RAM) | Provenance |
|---|---|---|---|---|---|---|---|
| `config/poc-small.yaml` | `bench_context` L=512 | Fused Metal ON | 2,359.5 | 162.7 | 0.758 | **+12.9% decode / -5.5% RAM** | **developer Apple Silicon** (M1 Pro, MLX 0.32.2) |
| `config/poc-small.yaml` | `bench_context` L=512 | Standard MLX | 4,169.7 | 144.1 | 0.802 | baseline | **developer Apple Silicon** (M1 Pro, MLX 0.32.2) |
| `config/poc-small.yaml` | `bench_context` L=1024 | Fused Metal ON | 8,828.5 | 155.5 | 1.014 | **+18.8% decode / -12.4% RAM** | **developer Apple Silicon** (M1 Pro, MLX 0.32.2) |
| `config/poc-small.yaml` | `bench_context` L=1024 | Standard MLX | 13,392.2 | 130.9 | 1.158 | baseline | **developer Apple Silicon** (M1 Pro, MLX 0.32.2) |
| `config/poc-small.yaml` | M7 decode (fp16, 256 tok) | Fused Metal ON / OFF | — | 121.3 / 125.6 | — | -3.4% (noise) | **developer Apple Silicon** (M1 Pro, MLX 0.32.2) |
| `config/code-small-dense.yaml` | `bench_context` L=512 | Fused Metal ON | 2,251.5 | 75.0 | 1.496 | **+8.9% decode / -4.2% RAM** | **developer Apple Silicon** (M1 Pro, MLX 0.32.2) |
| `config/code-small-dense.yaml` | `bench_context` L=512 | Standard MLX | 3,835.0 | 68.9 | 1.562 | baseline | **developer Apple Silicon** (M1 Pro, MLX 0.32.2) |
| `config/code-small-dense.yaml` | `bench_context` L=1024 | Fused Metal ON | 3,586.2 | 72.1 | 2.198 | **+9.7% decode / -4.5% RAM** | **developer Apple Silicon** (M1 Pro, MLX 0.32.2) |
| `config/code-small-dense.yaml` | `bench_context` L=1024 | Standard MLX | 3,784.1 | 65.7 | 2.302 | baseline | **developer Apple Silicon** (M1 Pro, MLX 0.32.2) |
| `config/code-small-dense.yaml` | M7 decode (fp32, 256 tok) | Fused Metal ON / OFF | — | 77.5 / 68.6 | — | **+13.0% decode** | **developer Apple Silicon** (M1 Pro, MLX 0.32.2) |

**Decision (#443): RETAIN `src/model/metal_kernels.py`.**
- The fused decode kernels (`fused_conv_step` + `fused_ssm_recurrence`) deliver a consistent **+8.9% to +18.8% decode throughput gain** and **4.2%–12.4% lower peak memory** across both `poc-small.yaml` and `code-small-dense.yaml`, exceeding the `≥ 5%` retention threshold with fp32 `~1e-4` parity.
- Note: the fused chunked prefill kernel (`fused_chunked_ssd_scan`) is currently slower than MLX's native matmul-based einsums on M1 Pro at `L <= 1024` (and includes first-call Metal JIT overhead at `L = 512`), whereas decode and peak memory are clear wins. `GORGON_DISABLE_METAL_FAST=1` remains available for A/B regression checks.

### Phase-Rotated Trapezoidal GDN-2 (Option C) vs Mamba-2 A/B gate (`#464`)

Measured on **developer Apple Silicon** (Apple M1 Pro, 32 GB unified memory, MLX `0.32.2`) via `.venv/bin/python scripts/eval_gdn2_ablation.py --mode all` (`docs/design/22-gdn2-phase-hybrid.md` §5).

#### Apple Silicon throughput & state footprint (`config/code-small-dense.yaml`, `bf16`, 56 layers)

`mamba2` (`232.1M` params, fused Metal decode enabled) vs `gdn2` (`209.9M` params, `gdn_n_heads=12`, `gdn_head_dim=64`, `gdn_use_rope_phase=true`, `gdn_use_trapezoidal=true`, unfused pure-MLX scan):

| Context Length | Mamba-2 Prefill (tok/s) | GDN-2 Prefill (tok/s) | Mamba-2 Decode (tok/s) | GDN-2 Decode (tok/s) | GDN-2 / Mamba-2 Decode | Mamba-2 State (MB) | GDN-2 State (MB) | Provenance |
|---|---|---|---|---|---|---|---|---|
| 512 | 3,289.6 | 2,454.0 | 49.46 | 41.02 | 82.93% | 16.734 | 17.654 | **developer Apple Silicon** (M1 Pro, MLX 0.32.2) |
| 1024 | 3,126.0 | 2,629.8 | 49.94 | 40.11 | 80.32% | 27.234 | 28.154 | **developer Apple Silicon** (M1 Pro, MLX 0.32.2) |
| 2048 | 2,912.5 | 2,506.0 | 46.63 | 38.09 | 81.69% | 48.234 | 49.154 | **developer Apple Silicon** (M1 Pro, MLX 0.32.2) |

#### Matched-budget training & recall ablation (`config/toy-hybrid.yaml`, 50 steps, `seq_len=256`, offline TypeScript corpus)

| Arm | Params | Val BPB (held-out TS) | `code_recall` Top-1 | `code_recall` MRR | `code_recall` Tok Acc | `code_needle` Tok Acc | `code_needle` Exact |
|---|---|---|---|---|---|---|---|
| `mamba2` | 109,232 | **2.1976** | 0.6667 | 0.8333 | 0.7778 | 0.0417 | 0.0000 |
| `gdn2` | 93,000 | 2.4973 (+0.2997) | **1.0000** | **1.0000** (+0.1667) | **0.9333** | 0.0069 | 0.0000 |

**Decision (#464): FREEZE MVP ON MAMBA-2 (`recurrent_mixer: "mamba2"` remains default); RETAIN `recurrent_mixer: "gdn2"` as a verified Option C research backbone.**
- **Why Mamba-2 stays the MVP default:** Unfused pure-MLX GDN-2 achieves **81.69%** of fused-Metal Mamba-2 decode throughput at `L=2048` (below the `≥ 85%` local decode speed floor in `docs/design/22-gdn2-phase-hybrid.md` §5) and trails on small-budget held-out BPB (`+0.2997`).
- **Why GDN-2 is retained:** GDN-2 passes all fp32 conformance gates (`forward == step`, `prefill == decode`, `reset_mask`, `seg_ids`, portable `safetensors` round-trip), keeps constant $O(1)$ recurrent state footprint (+0.92 MB over Mamba-2 across 33 layers), and demonstrates a clear associative-recall gain (`code_recall` MRR `1.000` vs `0.833`). Re-evaluating GDN-2 for post-MVP promotion requires a fused Metal decode kernel and a full-scale CUDA GPU training run on real packed TypeScript shards at 8k–64k context.

### Paired `[Mixer + MoE]` v2 backbone small-rung A/B gate (`#489`)

Measured on **developer Apple Silicon** (MLX backend, `fp32`) via `.venv/bin/python scripts/eval_v2_backbone_ablation.py --backend mlx --steps 45 --seq-len 128 --prompt-len 512 --decode-tokens 24 --trials 2 --seed 7`, comparing three matched-budget (~9.1M–9.5M total, ~4.1M–4.7M active) arms on the offline TypeScript corpus (`val_bpb`, `src/eval/code_recall.py`, `src/eval/code_needle.py`) and batch-1 decode / parallel prefill throughput at `L=512`:

| Arm | Config | Total / Active Params | Val BPB (held-out TS) | `code_recall` Top-1 / MRR / Tok Acc | `code_needle` Tok Acc / CE (nats) | Prefill (tok/s) | Decode (tok/s) | State+KV (MB) | Provenance |
|---|---|---|---|---|---|---|---|---|---|
| `paired_mamba2` (6:1 Gated GQA, `d_state=128`) | `config/ablations/ablation-v2-paired-mamba2.yaml` | 9.12M / 4.48M | 5.0579 (+0.2892) | 0.0000 / 0.3889 / 0.0667 | 0.0069 / **7.1707** | 9,164.16 | 174.38 (0.90x) | 1.401 | **developer Apple Silicon** (MLX) |
| `paired_gdn2` (3:1 Gated GQA, Phase-GDN-2) | `config/ablations/ablation-v2-paired-gdn2.yaml` | 9.45M / 4.14M | **4.1594** (**-0.6093**) | **0.3333 / 0.5278 / 0.3556** | **0.0208** / 7.9248 | 19,671.76 | 97.42 (0.50x) | **0.685** | **developer Apple Silicon** (MLX) |
| `seq_upcycle` (7:1 MHA, `d_state=16`, Drop-Upcycle `r=0.5`) | `config/ablations/ablation-v2-seq-upcycle.yaml` | 9.15M / 4.73M | 4.7687 (baseline) | 0.0000 / 0.2778 / 0.0667 | **0.0208** / 7.3151 | **28,433.89** | **193.08** (1.00x) | 1.945 | **developer Apple Silicon** (MLX) |

**Decision (#489): FREEZE STAGE 3 MVP BACKBONE ON `config/code-large-v2.yaml` (Paired `[Mamba-2 (d_state=128) + MoE]` with 6:1 Gated GQA `16Q/4KV`, QK-Norm, SDPA Output Gating, `32 top-4 + 1 shared` MoE, Engram `[2, 14]`; 4.84B total / 1.14B active backbone excl. Engram).**
- **Local decode throughput & state gate:** `paired_mamba2` sustains **174.38 tok/s** (90.3% of the sequential baseline, clearing the `>= 85%` Apple Silicon decode floor and running **1.79x faster** than unfused `paired_gdn2`'s 97.42 tok/s) while reducing session state+KV footprint by **28.0%** (`1.401 MB` vs `1.945 MB`), and pairs directly with production `mamba-ssm`/`causal-conv1d` CUDA kernels for Stage 3 cloud pretraining.
- **Quality & recall findings:** Both paired Gated-GQA arms outperform the Drop-Upcycled sequential baseline on `code_recall` MRR (`0.3889` and `0.5278` vs `0.2778`), and `paired_mamba2` achieves the lowest `code_needle` cross-entropy (`7.1707` vs `7.3151` nats). `paired_gdn2` leads substantially on small-rung held-out TS val BPB (`4.1594`, `-0.6093` vs sequential) and symbol recall (`MRR 0.5278`, `top-1 0.3333`), keeping `recurrent_mixer: "gdn2"` as the top `0.5.0` (`#605`) candidate once a fused Metal/Triton GDN-2 decode kernel closes its 0.50x decode gap (`#464`).

### Stage 2 small-rung Block AttnRes & Stable LatentMoE A/B gates (`#547`, `#548`)

Measured on **developer Apple Silicon** (MLX backend, `fp32`, `steps=15`, `seq_len=128`, `prompt_len=128`, `decode_tokens=16`, `seed=7`) on the synthetic TypeScript corpus. Production `config/code-large-v2.yaml` remains **untouched** (`use_block_attn_res: false`, `moe_latent_dim: null`, `32 top-4`) pending Stage 2 A/B gate sign-off on GPU/M1 Pro full small-rung.

#### Block Attention Residuals (`scripts/eval_attnres_ablation.py`, `#547`)

Reproduce via `.venv/bin/python scripts/eval_attnres_ablation.py --backend mlx --steps 15 --seq-len 128 --prompt-len 128 --decode-tokens 16 --seed 7` (add `--out <path.json>` to persist the promote/reject report):

| Arm | Config | Total / Active Params | Val BPB (held-out TS) | `code_recall` Top-1 / MRR | Train Step (ms / overhead) | Decode `M=1` (tok/s / overhead) | Gate Verdict |
|---|---|---|---|---|---|---|---|
| `baseline` (PreNorm) | `config/ablations/ablation-v2-attnres-baseline.yaml` | 9.96M / 4.65M | 4.9677 | 0.5000 / 0.6250 | 66.659 (baseline) | 263.67 (baseline) | baseline |
| `layer` (`block_size=4`) | `config/ablations/ablation-v2-attnres-layer.yaml` | 9.96M / 4.65M | 4.9927 (+0.0250) | 0.5000 / **0.6667** | 71.014 (+6.53%) | 231.73 (+13.84%) | `reject` (toy rung) |
| `sublayer` (`block_size=4`) | `config/ablations/ablation-v2-attnres-sublayer.yaml` | 9.96M / 4.66M | **4.3468** (**-0.6209**) | 0.0000 / 0.5000 | 74.554 (+11.84%) | 193.27 (+36.54%) | `reject` (toy rung) |

*Note:* On the 15-step `d_model=192` toy rung, `sublayer` Block AttnRes improves val BPB by `-0.6209`, while per-read Python/Metal dispatch latency dominates wall-clock overhead (`< 4%` train / `< 2%` decode gates). Full Stage 2 A/B gate evaluation on GPU/M1 Pro full small-rung (`d_model >= 1024`) is required before deciding whether to flip `config/code-large-v2.yaml`.

#### Stable LatentMoE (`scripts/eval_latent_moe_ablation.py`, `#548`)

Reproduce via `.venv/bin/python scripts/eval_latent_moe_ablation.py --backend mlx --steps 15 --seq-len 128 --prompt-len 128 --decode-tokens 16 --seed 7` (add `--out <path.json>` to persist the go/no-go report):

| Arm | Config | Experts / Active (`l`) | Total / Active Params | Val BPB (held-out TS) | `code_recall` Top-1 / MRR | Decode `M=1` (Metal MLX tok/s) | Gate Decision |
|---|---|---|---|---|---|---|---|
| `baseline_32top4` | `config/ablations/ablation-v2-latent-moe-baseline.yaml` | 32 top-4 (`d=192`) | 10.77M / 2.52M | **3.1346** | **0.5000 / 0.7500** | **460.26** | baseline |
| `latent_64top8` | `config/ablations/ablation-v2-latent-moe-64top8.yaml` | 64 top-8 (`l=96`) | 10.95M / 2.69M | 4.2559 (+1.1213) | 0.0000 / 0.3750 | 303.65 (0.66x) | `no_go` (toy rung) |

*Note:* `config/code-large-v2.yaml` remains unchanged (`32 top-4`, `moe_latent_dim: null`) until Stage 2 A/B gate sign-off on GPU/M1 Pro full small-rung (including EP All-to-All on CUDA) clears the go/no-go gate.

### Stage 2 small-rung Selective Token Loss & Scaled INT8 Engram A/B gates (`#549`, `#550`)

Measured on **developer Apple Silicon** (MLX backend, `fp32`) on the offline TypeScript corpus. Production `config/code-large-v2.yaml` remains **untouched** (`engram_table_size: 262139`, selective token loss disabled by default) pending Stage 2 GPU/M1 Pro full small-rung A/B sign-off.

#### Selective Token Loss (`scripts/eval_selective_loss_gate.py`, `#549`)

Reproduce via `.venv/bin/python scripts/eval_selective_loss_gate.py --backend mlx --steps 30 --seq-len 128 --batch-size 2 --keep-ratio 0.6 --warmup-steps 3 --ema-decay 0.9 --seed 0` (add `--out <path.json>` to persist the promote/reject report):

- **10-step MLX smoke run (`--steps 10`, paired `[Mamba-2 + MoE]` with ID Balancing, `config/ablations/ablation-v2-attnres-baseline.yaml`):** Both `eslm` (online reference-free EMA excess loss) and `rho1` (reference-scored excess loss) passed stability checks (`all_finite=true`, `grad_norm_ratio=1.0`), returning `reject:keep_off` on 10-step smoke BPB. Full-budget Stage 2 runs on GPU (with Muon + ID Balancing) / M1 Pro small-rung are required before enabling selective token loss in Stage 3.

#### Scaled Engram (`6% -> ~20%`) & INT8 Table Serving (`scripts/eval_engram_scale_ablation.py`, `#550`)

Reproduce via `.venv/bin/python scripts/eval_engram_scale_ablation.py --backend mlx --steps 30 --trials 5 --decode-tokens 32 --seed 0` (add `--out <path.json>` to persist the promote/reject report). The `engram_20pct_int8` arm exports per-row symmetric INT8 Engram tables via `scripts/quantize_checkpoint.py --engram-int8-only` (or `--engram-int8` alongside affine weight quantization) and serves them directly via `load_weights(..., keep_engram_int8=True)`.

- **15-step MLX smoke run (`--steps 15 --trials 3`, `config/ablations/ablation-v2-engram-{6pct,20pct}.yaml`):**
  - **`v2` scale accounting (`engram_table_size=1,048,573`):** `1,073,738,752` Engram table params (`1.14 GB` INT8 + `float16` scales; `1,024 B/token` INT8 weights + `64 B/token` scales across `2 × 16 × 32`), unchanged active params, and `config/code-large-v2.yaml` verified unchanged at `262,139`.
  - **INT8 compression & fidelity (`engram_20pct_int8` vs. `engram_20pct`):** `3.765×` compression vs. FP32 (`1.882×` vs. BF16), `rel_rms = 0.0052` (`< 1%`), held-out val BPB relative delta `7.5e-5` (`0.0075% << 2%` gate).
  - **15-step smoke verdict:** `reject:keep_6pct_baseline` (`engram_20pct` improved `code_recall` MRR `0.3889 -> 0.5833` at `+1.55%` FP32 decode delta, while 15-step val BPB delta was `+0.0473` and Python-loop MLX INT8 gather added `+13.5%` decode overhead). Full-budget Stage 2 GPU/M1 Pro small-rung A/B runs (and Stage 6 fused Rust/Candle INT8 row gather) are required before updating `config/code-large-v2.yaml`.

### Option C GDN-2 vs. Mamba-2 state-tracking, $1\times \to 16\times$ state-norm & scalar stability audit (`#484`)

Measured on **developer Apple Silicon** (MLX backend, `fp32`) via `.venv/bin/python scripts/eval_state_tracking.py --mode all --include-gdn2-no-rope --steps 300 --batch-size 32 --eval-batch-size 128 --train-seq-len 16 --eval-multiples 1,2,4 --norm-multiples 1,2,4,8,16 --d-model 64 --n-layers 2 --gdn-head-dim 16 --chunk-size 16 --lr 3e-3 --seed 0`:

#### 1. Synthetic state-tracking probes (`L_train = 16`, evaluated at `1x`, `2x`, `4x`)

| Variant | Task | `1x` (`L=16`) Tok / Final / Exact | `2x` (`L=32`) Tok / Final / Exact | `4x` (`L=64`) Tok / Final / Exact | Chance |
|---|---|---|---|---|---|
| `mamba2` | `parity` ($\mathbb{Z}_2$) | 0.738 / 0.617 / 0.031 | 0.620 / 0.625 / 0.000 | 0.554 / 0.578 / 0.000 | 0.500 |
| `gdn2` | `parity` ($\mathbb{Z}_2$) | **1.000 / 1.000 / 1.000** | **1.000 / 1.000 / 1.000** | **0.993 / 0.945 / 0.930** | 0.500 |
| `gdn2_no_rope` | `parity` ($\mathbb{Z}_2$) | **1.000 / 1.000 / 1.000** | **1.000 / 1.000 / 1.000** | **0.999 / 1.000 / 0.969** | 0.500 |
| `mamba2` | `mod_arith` ($\mathbb{Z}_5$) | 0.706 / 0.359 / 0.086 | 0.469 / 0.219 / 0.008 | 0.338 / 0.203 / 0.000 | 0.200 |
| `gdn2` | `mod_arith` ($\mathbb{Z}_5$) | 0.351 / 0.156 / 0.000 | 0.267 / 0.180 / 0.000 | 0.249 / 0.297 / 0.000 | 0.200 |
| `gdn2_no_rope` | `mod_arith` ($\mathbb{Z}_5$) | 0.332 / 0.148 / 0.000 | 0.284 / 0.172 / 0.000 | 0.237 / 0.141 / 0.000 | 0.200 |
| `mamba2` | `s5` ($S_5$, 120 elems) | 0.071 / 0.000 / 0.000 | 0.040 / 0.000 / 0.000 | 0.025 / 0.008 / 0.000 | 0.008 |
| `gdn2` | `s5` ($S_5$, 120 elems) | 0.066 / 0.008 / 0.000 | 0.037 / 0.016 / 0.000 | 0.024 / 0.008 / 0.000 | 0.008 |
| `gdn2_no_rope` | `s5` ($S_5$, 120 elems) | 0.066 / 0.016 / 0.000 | 0.038 / 0.023 / 0.000 | 0.025 / 0.000 / 0.000 | 0.008 |

- **Takeaway:** On Parity ($\mathbb{Z}_2$), `gdn2` and `gdn2_no_rope` achieve **100% exact-sequence accuracy** at `1x` and `2x` and retain **99.3%–99.9% token accuracy (93.0%–96.9% exact sequence)** at `4x` (`L=64`), whereas scalar-decay `mamba2` plateaus at `73.8%` token / `3.1%` exact at `1x` and collapses toward chance (`55.4%` token / `0.0%` exact) at `4x`. Higher-order group composition (`mod_arith`, `s5`) has not yet converged within the 300-step 2-layer tiny-proxy budget and can be swept at larger `--steps`/`--n-layers` via `scripts/eval_state_tracking.py`.

#### 2. Long-context recurrent state-norm audit (`1x -> 16x`, `L = 16 -> 256`, `prefill` and `step`)

| Variant | `1x` `max \|\|S\|\|_F` | `4x` `max \|\|S\|\|_F` | `16x` `max \|\|S\|\|_F` | Max growth ratio | `prefill == step` | Status |
|---|---|---|---|---|---|---|
| `mamba2` | 0.0978 | 0.1023 | 0.1017 | 1.38x | Exact (4 dp) | **PASS** |
| `gdn2` | 3.1083 | 3.2301 | 3.4305 | 1.18x | Exact (4 dp) | **PASS** |
| `gdn2_no_rope` | 3.1125 | 3.2407 | 3.4220 | 1.15x | Exact (4 dp) | **PASS** |

#### 3. Scalar nonlinear numerical stability audit (`src/conformance/scalar_stability.py`, fp64 reference)

| Nonlinearity | Max ULP | Max rel err | Status | Key finding |
|---|---|---|---|---|
| `inv_softplus` (`dt_bias`) | 55 (at `dt = ln 2`) | `4.61e-06` | **PASS** | Naive `log(exp(dt)-1)` overflows/underflows on `24/4096` points; `dt + log(-expm1(-dt))` finite everywhere (round-trip rel err `9.23e-07`) |
| `gdn2_l2_norm` (`_safe_l2_norm`) | 3 | `1.74e-07` | **PASS** | At `\|x\| = 1e20`, naive `x/sqrt(sum(x^2)+eps)` overflows `x^2` (`norm_err = 1.00`); hardened `_safe_l2_norm` stays finite (`norm_err = 6.63e-08`), exact `0 -> 0`, and bit-identical for `max(\|x\|) <= 1.0` |
| `rmsnorm` | 2 | `1.61e-07` | **PASS** | fp32 safe `<= 1e4`; at `\|x\| = 300`, raw fp16 overflows (`x^2 > 65504`) while fp32-upcast `RMSNorm` stays finite (`rel_err = 4.85e-04`) |

## CUDA FLA Triton Kernels vs. `mamba-ssm` vs. Pure PyTorch (`#531`)

Comparison ledger for `flash-linear-attention` (`fla`) Triton kernels wired behind `src/model/cuda_backend.py` (`pip install -e ".[dev,data,cuda-fla]"`). Use `GORGON_DISABLE_FLA=1` (also accepts `true`/`yes`, case-insensitive) to toggle FLA off on the same CUDA host for apples-to-apples A/B timing.

Reproducible CUDA host benchmark command (run on an NVIDIA GPU host with `cuda-fla` and optionally `cuda-fast` installed):

```bash
# 1) Verify real-FLA fp32 conformance (chunkwise prefill, recurrent decode, cu_seqlens varlen)
.venv/bin/python -m pytest tests/test_cuda_fla.py tests/test_cuda_parity.py -rs

# 2) Measure GDN-2 & Mamba-2 prefill/decode throughput + peak VRAM (FLA vs. disabled)
for mode in 0 1; do
  GORGON_DISABLE_FLA=$mode .venv/bin/python -c "
import time, torch
from src.model.blocks import load_config
from src.model.cuda_backend import CUDAMambaModel, fla_status, fast_path_status
print('GORGON_DISABLE_FLA=', '$mode', 'fla=', fla_status(), 'fast=', fast_path_status())
cfg = load_config('config/code-small-dense.yaml')
cfg.recurrent_mixer = 'gdn2'
m = CUDAMambaModel(cfg, device='cuda').eval()
x = torch.randint(0, cfg.vocab_size, (2, 2048), device='cuda')
torch.cuda.reset_peak_memory_stats()
with torch.no_grad():
    for _ in range(3): m.forward(x)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10): m.forward(x)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / 10
print(f'prefill tok/s={x.numel()/dt:,.0f}, peak_vram_mb={torch.cuda.max_memory_allocated()/1e6:,.1f}')
"
done
```

| Mixer | Kernel Path | Env / Extra | Prefill tok/s (`B=2, L=2048`) | Decode tok/s (`B=1`) | Peak VRAM (MB) | Provenance |
|---|---|---|---|---|---|---|
| `gdn2` (Option C) | FLA Triton (`chunk_gated_delta_rule` + `fused_recurrent_gated_delta_rule`, `cu_seqlens`) | `.[cuda-fla]` (default active) | *Pending CUDA host measurement* | *Pending CUDA host measurement* | *Pending CUDA host measurement* | Hardware-pending — hermetic CPU conformance verified in `tests/test_cuda_fla.py`; awaiting NVIDIA CUDA host run (`#531`) |
| `gdn2` (Option C) | Pure PyTorch WY chunkwise scan / 1-step recurrence | `GORGON_DISABLE_FLA=1` | *Pending CUDA host measurement* | *Pending CUDA host measurement* | *Pending CUDA host measurement* | Hardware-pending — baseline control on same CUDA host |
| `mamba2` | FLA Triton Mamba-2 (when exported) | `.[cuda-fla]` | *Pending CUDA host measurement* | *Pending CUDA host measurement* | *Pending CUDA host measurement* | Hardware-pending — optional path ahead of `mamba-ssm` |
| `mamba2` | `mamba-ssm` (`mamba_chunk_scan_combined`) + `causal-conv1d` | `.[cuda-fast]`, `GORGON_DISABLE_FLA=1` | *Pending CUDA host measurement* | *Pending CUDA host measurement* | *Pending CUDA host measurement* | Hardware-pending — existing `#40` CUDA fast path |
| `mamba2` | Pure PyTorch SSD chunked scan | `.[cuda]`, `GORGON_DISABLE_FLA=1` | *Pending CUDA host measurement* | *Pending CUDA host measurement* | *Pending CUDA host measurement* | Hardware-pending — reference fallback |

## Scale MoE pretraining runs (M12: #222 small MoE, #223 Large A)

Training throughput targets and cloud execution modeling for the scale MoE milestones.

| Run | Architecture | Scale (Total / Active) | Target Hardware | Projected Throughput | Provenance |
|---|---|---|---|---|---|
| MHM-P4 (#222) | `config/code-small-moe.yaml` | 685M / 345M | 1x NVIDIA A40 (48GB) | ~300,000 tok/s | **RunPod cloud profile** (`scripts/run_small_moe.py --cloud-spec`), single-card baseline |
| MHM-P5 (#223) | `config/code-large-a.yaml` | 3.88B / 710M | 4x NVIDIA A100-SXM4 (80GB) | ~900,000 tok/s | **RunPod cloud profile** (`scripts/run_large_moe.py --cloud-spec`), FSDP2 + EP=4 cluster |
| MHM-P5 (#223) | `config/code-large-a.yaml` | 3.88B / 710M | 4x NVIDIA H100-SXM5 (80GB) | ~2,000,000 tok/s | **RunPod cloud profile** (`scripts/run_large_moe.py --cloud-spec`), Hopper NVLink cluster |

## Python / MLX Fused GDN-2 Metal Kernel & `SwitchGLU` MoE Decode (#535)

Measured batch-1 decode (`16` warmup steps + `64` timed `model.step` + `mx.eval` steps, `fp32`) comparing `GORGON_DISABLE_MLX_FAST_KERNELS=1` (baseline OFF: unfused `_moe_gather` with `np.bincount` host sync + 4-pass pure-MLX GDN-2 recurrence) vs. `GORGON_DISABLE_MLX_FAST_KERNELS=0` (fast kernels ON: zero-host-sync `mx.gather_mm` `SwitchGLU` + fused `fused_conv_step` / `fused_gdn2_recurrence` Metal kernels):

| Config | Params | Fast Kernels OFF (tok/s · ms/tok · peak MiB) | Fast Kernels ON (tok/s · ms/tok · peak MiB) | Speedup | Machine & Provenance |
|---|---|---|---|---|---|
| `config/code-small-moe.yaml` (`fp32`) | 685.15M | 37.54 tok/s · 26.64 ms · 2629.4 MiB | **54.29 tok/s** · 18.42 ms · 2722.0 MiB | **1.45x (+44.6%)** | **developer Apple Silicon** (`MacBookPro18,3`, Apple M1 Pro, 32 GB, macOS 27.2.1, Python 3.12.13, MLX 0.32.5) |
| `config/ablations/ablation-v2-paired-gdn2.yaml` (`fp32`) | 9.45M | 112.19 tok/s · 8.91 ms · 37.0 MiB | **130.44 tok/s** · 7.67 ms · 39.4 MiB | **1.16x (+16.3%)** | **developer Apple Silicon** (same host; 0.67x of `paired-mamba2` ON vs. 0.50x prior to #535) |
| `config/ablations/ablation-v2-paired-mamba2.yaml` (`fp32`) | 9.12M | 154.80 tok/s · 6.46 ms · 37.7 MiB | **193.86 tok/s** · 5.16 ms · 38.3 MiB | **1.25x (+25.2%)** | **developer Apple Silicon** (same host) |

*Memory profile & quantized fallback*: When expert weights match compute dtype (`fp32`), `SwitchGLU` stacks each layer's experts once on first inference, rebinds `e.{gate,up,down}.weight` to zero-copy slices `W[i]`, and passes transposed views `W.swapaxes(-1, -2)` to `mx.gather_mm` — adding only ~93 MiB transient packing peak (and ~0.4 MiB steady-state active memory) on `code-small-moe` instead of duplicating the ~1.72 GiB expert weights (**-1.63 GiB** peak vs. naive copy). Under mixed precision (`bf16`/`fp16`), `fp32` master weights remain untouched and only the cast `SwitchGLU` cache is allocated for inference. Quantized MoE experts (`nn.QuantizedLinear`) automatically fall back to the standard quantized gather path.

## CUDA MoE, SM90 FP8, Fused-CE & Wave 2 Go/No-Go Gate (#532)

Empirically gates Gorgon `0.1.0` (`config/gorgon-0.1.0.yaml`: 28 paired `[Mamba-2 + MoE]` blocks, `32 top-4 + 1 shared` experts, `d_model=1536`, `moe_d_ff=1024`, `vocab_size=49152`) before committing Stage 3 pretraining cloud budget.

### How to reproduce

```bash
# Deterministic CPU smoke & dense-oracle parity check (runs on macOS / CI without GPUs):
.venv/bin/python scripts/bench_cuda_moe_fp8.py --mode all --device cpu --smoke

# Live Wave 2 Go/No-Go gate on a CUDA host (Spot 4x/8x H100 SXM or A100-SXM4, resident EP=4):
torchrun --standalone --nproc_per_node=4 scripts/bench_cuda_moe_fp8.py \
    --config config/gorgon-0.1.0.yaml \
    --mode all --device cuda --ep-size 4 --seq-lens 8192 65536 \
    --json runs/wave2_h100.json --strict-gates

# One-command Spot H100 SXM SkyPilot benchmark job (dry-run with `--dryrun`):
sky jobs launch -n gorgon-wave2-bench deploy/skypilot/gorgon-cuda-moe-fp8-bench.yaml
```

- **Optional SM90 FP8 extra (`pyproject.toml`):** `pip install -e ".[dev,data,cuda-torchao]"` installs PyTorch-native `torchao>=0.8` (`float8_training` rowwise/tensorwise recipes) without perturbing `cuda-fp8` (Transformer Engine) or CPU/MLX installs.
- **CLI flags, exit codes & JSON output (`scripts/bench_cuda_moe_fp8.py`):** Supports `--mode {moe,fp8,ce,ep,compile,stability,all}`, `--device {auto,cuda,cpu}`, `--smoke`, `--ep-size`, `--seq-lens`, `--warmup`, `--iters`, `--stability-steps`, `--seed`, `--json <path>`, and `--strict-gates`. `--json` emits strictly RFC 8259 compliant JSON (`allow_nan=False`, sanitizing non-finite floats to `"NaN"`/`"Infinity"`/`"-Infinity"`). Default exit code is `0` on `go` or `hardware_pending` and `1` on `no_go`; `--strict-gates` exits `0` only when every gate evaluates to `PASS` (`verdict == "go"`), exiting `1` on `no_go` or `hardware_pending`.

### Target hardware profiles (`scripts/cloud_pod.py`, `deploy/skypilot/`)

| Profile | GPU / VRAM | Indicative Rate | Role |
|---|---|---|---|
| `4x-h100-sxm` / `8x-h100-sxm` (SkyPilot `use_spot: true`) | 4x / 8x NVIDIA H100 80GB HBM3 SXM | `~$0.00248/TFLOP-hr` (Spot) | Primary Stage 3 pretraining & Wave 2 Go/No-Go gate (`EP=4`/`EP=8`, resident routed experts) |
| `4x-a100-sxm4` / `8x-a100-sxm4` | 4x / 8x NVIDIA A100-SXM4 80GB | RunPod Secure / Spot | BF16 baseline & pre-Hopper comparison |
| `l40s` (`scripts/cloud_pod.py`) | 1x NVIDIA L40S 48GB | `~$0.71–$0.79/hr` | Stage 4 SFT, DPO, and evaluation runs |

### Wave 2 Go/No-Go gate ledger (`src/train/cuda_bench_gates.py`)

| Gate | Threshold | Observed | Provenance / Status |
|---|---|---|---|
| BF16 MFU | `>= 38.0%` (target `38–45%`) | *Hardware-pending* | *Hardware-pending* — awaiting live H100/A100 run |
| SM90 FP8 Speedup (`torchao` vs BF16 / TE) | `>= 1.35x` | *Hardware-pending* | *Hardware-pending* — requires NVIDIA Hopper (SM90+) |
| Peak HBM @ `8k` context | `< 72.0 GB` / 80GB H100 | *Hardware-pending* | *Hardware-pending* — awaiting live H100 run |
| Peak HBM @ `64k` context | `< 72.0 GB` / 80GB H100 | *Hardware-pending* | *Hardware-pending* — awaiting live H100 run |
| Numerical Stability | `0` NaN/Inf over `50` steps | *Hardware-pending* (CPU smoke: `0` NaN/Inf over `3` steps) | Local CPU smoke verified (`scripts/bench_cuda_moe_fp8.py --mode all --device cpu --smoke`); 50-step CUDA run pending |
| Regional `torch.compile` Cold Start | `< 90.0s` to step 1 | *Hardware-pending* | *Hardware-pending* — awaiting live H100 run |

**Locally CPU-verified (non-GPU) checks:**
- MoE grouped-gather forward+backward fp32 parity against `MoEBlock._moe_dense` oracle (`rtol=1e-4, atol=1e-5`).
- Resident Expert-Parallel sharding (`wrap_backbone(..., resident_ep_experts=True)`): verified in `tests/test_cuda_distributed.py` (`test_v7b`, `test_v7c`) that sparse routed `MoEBlock.experts` remain plain resident tensors (zero FSDP2 wrapping / zero per-microbatch all-gather) while dense `mixer`/`router`/`shared_experts` stay FSDP2-sharded with exact `DP=2 x EP=2` multi-step fp32 parity.
- Fused linear cross-entropy PyTorch fallback + `Soft-MTP` (`mtp_depth=1`) forward+backward finiteness and graceful `unavailable` reporting when optional CUDA packages (`sonic-moe`, `torchao`, `transformer_engine`, `liger-kernel`, `cut-cross-entropy`) are absent.

### POC Post-Train Diagnostic Code Suite (`scripts/eval_poc_post_train.py`, #426)

Bridges `scripts/eval_code_suite.py` (`recall`, `needle` up to `32768` tokens, `fim`, `external`) and MoE routing specialization reports into `src/train/small_moe_run.py::verify_small_moe_acceptance()` with fail-closed gating (`BLIND` on missing MRR or mismatched recall/routing model provenance, `STUB_ONLY` on stub-model runs, `UNTRAINED_INIT` on random initializations). Recorded artifact: `results/poc_post_train_eval.json`.

| Metric / Gate | Observed | Threshold / Target | Provenance / Status |
|---|---|---|---|
| Cross-file symbol recall (`recall.overall.mrr`) | `0.4000` (`rank_top1_rate=0.0`, `ce=22.857`, `n=5`) | `MRR > 0.15` | **PASSED** (`results/poc_code_suite.json`: MLX, `config/code-small-dense.yaml`, `runs/tier1-poc/weights.safetensors`, byte tokenizer) |
| Long-context needle (`needle.overall.ce`) | `18.678` (`token_accuracy=0.0167`, `ctx=512,1024`, `n=5`) | Tracked across `512..32768` | Local diagnostic slice (`results/poc_code_suite.json`); 32k grid awaits 685M GPU checkpoint |
| MoE routing specialization (`math\|typescript` overlap) | `BLIND` (standalone `results/routing_specialization_poc.json` = `0.9211`, `kill_triggered=true`) | `< 0.90` on matching checkpoint | **BLIND** — provenance mismatch: recall artifact is `code-small-dense.yaml` while routing report is 685M `code-small-moe.yaml` |
| Combined Small-MoE acceptance gate (`accepted`) | `false` (`gate_status=BLIND`) | Both recall & routing pass on matching 685M checkpoint | `hardware_pending=true` (`artifacts_verified_on_disk=false`) — full 685M post-trained Small-MoE (`config/code-small-moe.yaml`) checkpoint not checked into local disk |

Reproducible commands:
```bash
# Local reproducible gate over checked-in real-checkpoint diagnostic + routing artifacts:
.venv/bin/python scripts/eval_poc_post_train.py \
    --suite-results results/poc_code_suite.json \
    --routing-report results/routing_specialization_poc.json \
    --output results/poc_post_train_eval.json

# Full 32k-context GPU command once a 685M post-trained Small-MoE checkpoint is available:
.venv/bin/python scripts/eval_poc_post_train.py \
    --config config/code-small-moe.yaml \
    --checkpoint runs/poc_post_train/weights.safetensors \
    --backend cuda --tokenizer-json artifacts/tokenizer.json \
    --suites recall,needle,fim,external \
    --context-lens 512,1024,4096,16384,32768 \
    --routing-report results/routing_specialization_poc.json \
    --output results/poc_post_train_eval.json --strict
```

### MTP Code-Completion Speculative Acceptance Benchmark (`scripts/eval_mtp_code_bench.py`, #446 / #356)

Measures native Multi-Token Prediction (`src/serve/spec_decode.py::spec_decode(..., use_mtp=True)`) draft acceptance over checked-in code-completion prompts (`eval_sets/humaneval_ts/humaneval_ts.jsonl`) with exact unspeculated greedy token-equivalence verification. Recorded artifact: `results/mtp_code_benchmark.json`.

| Eval Set | Prompts | Accepted / Drafted | Aggregate Accept Rate | Mean Prompt Accept Rate | Greedy Verified | Throughput | Meets `>60%` Claim (`#356`) | Provenance |
|---|---|---|---|---|---|---|---|---|
| `eval_sets/humaneval_ts/humaneval_ts.jsonl` | 20 (`max_new=32`, `gamma=1`) | `139 / 492` | **28.25%** | 28.86% | `true` (100% exact) | `523.9 tok/s` (`1.30 tok/round`) | **`false`** (`claim_eligible=false`, `28.25% <= 60%`) | **in-memory local training smoke run** (`provenance_kind=local_trained_in_memory_smoke`, Apple Silicon MLX, `108,520` params, `d_model=64`, `n_layers=2`, `mtp_depth=1`, `mtp_soft_kl_weight=1.0`, 120 steps on clean-license `eval_sets/code_recall/fixture_repo.jsonl` [`sha256: bdf6c95e...`], byte tokenizer, `seed=42`) |

**Claim reconciliation (`#356` / `#446`):** Issue `#356`'s `>60%` MTP acceptance claim was previously backed only by a synthetic 6-token repeating cycle test (now renamed `test_spec_decode_native_mtp_synthetic_cycle` in `tests/test_mtp.py`). On real TypeScript prompts from `eval_sets/humaneval_ts/humaneval_ts.jsonl`, the deterministic in-memory local training smoke run achieves **28.25%** (`claim_eligible=false`, no binary weights committed to git) with exact greedy equivalence. The `>60%` real-code acceptance claim remains **unverified** pending a full-scale MTP checkpoint trained with Soft-MTP KL gradient recovery (`mtp_soft_kl_weight=1.0`).

Reproducible command:
```bash
.venv/bin/python scripts/eval_mtp_code_bench.py \
    --backend mlx --byte-tokenizer --eval-set humaneval_ts --limit 20 \
    --train-local-steps 120 --mtp-depth 1 --mtp-soft-kl-weight 1.0 \
    --max-new 32 --gamma 1 --seed 42 --verify-greedy \
    --output results/mtp_code_benchmark.json
```

### Stage 6 On-Policy Soft-MTP Self-Distillation & `gorgon-serve` Cascade Gate (`scripts/train_mtp_draft.py`, #595)

Distills `Soft-MTP` draft heads (`mtp_blocks.*`) strictly on-policy over self-generated clean-license completions (`code`, `<think>`, `repo_edit`, `tool_call`) with a frozen trunk (`freeze_trunk=True, detach_trunk=True`, zero trunk or `moe_route_bias.*` drift), supporting both detached attachment onto `mtp_depth: 0` trunks (`0.1.0`) and pretrain-initialized continuation (`0.5.0` `#605`).

| Configuration | Rollout Tokens | Steps / Loss (`init -> final`) | Trunk Invariance | Eval (`humaneval_ts` / `gorgon-serve`) | Lossless Parity | Provenance |
|---|---|---|---|---|---|---|
| Local synthetic paired-MoE (`d_model=64`, `n_layers=2`, `n_experts=4`, `mtp_depth=0 -> 1`, `mtp_soft_kl_weight=1.0`, MLX fp32) | `512` (in-process, `on_policy=true`) | `40` steps (`8.3632 -> 4.4730`, `mean_grad_norm=0.4494`) | `verified=true` (`56/56` trunk tensors bit-identical) | `10` prompts (`max_new=16`, `gamma=1`): `tau=2.0`, `161.3 tok/s` | Greedy `true`, Sampled (`T=0.8`) `true` | Local Apple Silicon MLX smoke (`scripts/train_mtp_draft.py` + `scripts/eval_mtp_code_bench.py --verify-sampled`); synthetic weights only |
| `gorgon-serve` Rust/Candle `SuffixDecoding -> Soft-MTP` + `ReplaySSM` (`mtp_depth=2`, paired MoE + Engram + GQA, fp32) | n/a (unit/integration gate) | n/a | n/a | `stage6_cascade_lossless_greedy_and_sampled_with_source_counters` + `stage6_replay_ssm_mtp_fp32_parity_within_1e4` (`cargo test -p gorgon-serve`) | `<= 1e-4` rel fp32 `ReplaySSM` parity; 100% exact greedy & sampled (`T=0.8`) cascade equivalence with per-source `suffix_*`/`mtp_*` counters | Local Rust/Candle verification (`harness/crates/gorgon-serve/src/speculative.rs`) |
| Live `0.1.0` 30B Stage 4 post-RLVR weights (`config/gorgon-0.1.0.yaml`, `50M–150M` on-policy tokens) | *Hardware-pending* (`#574`) | *Hardware-pending* | *Hardware-pending* | *Hardware-pending* (live `τ` & `SuffixDecoding -> Soft-MTP` tok/s speedup await Stage 4 `0.1.0` weights) | *Hardware-pending* | Cloud GPU execution blocked on `#574` Stage 4 post-RLVR weights |

Reproducible Stage 6 distillation + verification command:
```bash
.venv/bin/python scripts/train_mtp_draft.py \
    --mode all --config config/gorgon-0.1.0.yaml \
    --checkpoint <stage4_post_rlvr.safetensors> \
    --mtp-depth 1 --mtp-soft-kl-weight 1.0 \
    --rollout-server http://127.0.0.1:8080 \
    --target-tokens 100000000 --steps 2000 \
    --output runs/mtp_stage6/gorgon-0.1.0-mtp.safetensors
```

### Gorgon `0.1.0-base` Pretraining Validation Gate (`#573` / `#426` / `#665`)

Measured on **`1× NVIDIA H100 80GB HBM3`** (RunPod Secure Cloud, `torch 2.6.0+cu124`, `bf16` inference, non-preemptible pod `ukqvzif0srtay4`, terminated immediately post-eval to `$0/hr`) against the frozen `30B`-token WSD checkpoints published on Cloudflare R2 (`s3://gorgon-training/checkpoints/`). Raw JSON artifacts are saved under `results/0.1.0-base-validation/`; full hardware, R2 lineage, corpus, incident, and `$0/hr` teardown details are recorded in [`docs/training-runs/2026-12-30-0.1.0-stage3-pretrain.md`](training-runs/2026-12-30-0.1.0-stage3-pretrain.md).

#### 0. Stage 3 Pretraining Progression & Trackio Curve Ledger (`0.1.0-stage1-run1` → `0.1.0-stable-27B` → `0.1.0-base`)

| Stage / Checkpoint | Steps (Cum. Tokens) | Context / RoPE | Host & Throughput | Held-Out `val_bpb` / `val_loss` / `PPL` | Wall Time / Est. Cost | Step-Level Trackio (`train_loss`, `grad_norm`, `moe_max_vio`) |
|---|---:|---|---|---:|---:|---|
| **Stage 1 (`0.1.0-stage1-run1`)** | `44,631` (`23.40B`) | `8k` / `10k` | Shadeform `8× H200` (`~245k–248k tok/s` to step `15,212`) → Vast.ai `mach=150663` `8× A100` (`~89k–94k tok/s`); `137.9k tok/s` net | `0.6754` / `1.6183` / `5.04` | `47.15 hr` / `$532.75` | *Not uploaded to R2* (`s3://gorgon-training/checkpoints/0.1.0-stage1-run1/`) |
| **Stage 2 (`0.1.0-stable-27B`)** | `6,866` (`27.00B`) | `32k` / `1M` | `8× H200 SXM5` (`189.7k tok/s` net) | `0.6761` / `1.6199` / `5.05` | `5.27 hr` / `$170.00` | *Not uploaded to R2* (`s3://gorgon-training/checkpoints/0.1.0-stable-27B/`) |
| **Stage 3 (`0.1.0-base`)** | `5,722` (`30.00B`) | `64k` / `1M` | `8× H200 SXM5` (`125.7k tok/s` net) | **`0.5272` / `1.2633` / `3.54`** (`-22.0%` BPB) | `6.63 hr` / `$213.80` | *Not uploaded to R2* (`s3://gorgon-training/checkpoints/0.1.0-base/`) |

*Trackio Provenance Note:* Read-only inspection of `s3://gorgon-training/checkpoints/{0.1.0-stage1-run1,0.1.0-stable-27B,0.1.0-base}/` and `s3://gorgon-training/runs/` confirmed that step-level `metrics.jsonl` and `trackio_metrics.{sqlite,parquet}` snapshots were not uploaded to R2 during `#573` (only `heartbeat.json`, `dcp_meta.json`, `commit_manifest.json`, `data_cursor.json`, `weights.safetensors`, and DCP shards exist on R2). All figures above are verified directly from `results/0.1.0-base-validation/*.json`, R2 `heartbeat.json`/`dcp_meta.json`, and `docs/infrastructure.md` with zero interpolated step-level values.

#### 1. Held-Out 12-Domain Val BPB (`s3://gorgon-training/data/val/`, `5,330,944` tokens / `18,427,458` bytes)

Evaluated with `scripts/eval_code_suite.py --suites domain-bpb --seq-len 2048 --batch-size 4 --max-batches 64 --seed 0` (`rope_base=10,000.0` for Stage 1; `rope_base=1,000,000.0` for Stage 2 `0.1.0-stable-27B` and Stage 3 `0.1.0-base`):

| Domain | `0.1.0-stage1-run1` (`23.4B`, `8k`) BPB | `0.1.0-stable-27B` (`27.0B`, `32k`, pre-decay) BPB | `0.1.0-base` (`30.0B`, `64k`, post-anneal) BPB | `0.1.0-base` CE / PPL | Δ BPB (`stable-27B → base`) |
|---|---:|---:|---:|---:|---:|
| `dolci-instruct-sft` | 0.7721 | 0.7784 | **0.5849** | 1.4464 / 4.25 | -0.1935 |
| `finemath-4plus` | 0.7363 | 0.7394 | **0.6756** | 1.5708 / 4.81 | -0.0638 |
| `finewiki-anneal` | 0.8783 | 0.8788 | **0.8076** | 2.0159 / 7.51 | -0.0712 |
| `official-docs-anneal` | 0.4935 | 0.4905 | 0.5149 | 1.2109 / 3.36 | +0.0244 |
| `opc-annealing` | 0.3427 | 0.3432 | **0.1653** | 0.3947 / 1.48 | -0.1779 |
| `opencodeinstruct` | 0.3080 | 0.3042 | **0.1750** | 0.4248 / 1.53 | -0.1292 |
| `openr1-math-220k` | 0.6957 | 0.6944 | **0.3451** | 0.6745 / 1.96 | -0.3493 |
| `openthoughts3` | 0.9578 | 0.9561 | **0.5599** | 1.1819 / 3.26 | -0.3962 |
| `skillmd-138k` | 0.7796 | 0.7859 | **0.5685** | 1.3899 / 4.01 | -0.2174 |
| `smoltalk2-qwen` | 0.6920 | 0.6989 | **0.5221** | 1.4559 / 4.29 | -0.1768 |
| `stack-edu-anneal` | 0.3835 | 0.3796 | **0.3443** | 0.7498 / 2.12 | -0.0353 |
| `web` | 0.8003 | 0.7958 | **0.7568** | 2.2461 / 9.45 | -0.0390 |
| **Overall (byte-weighted)** | **0.6754** (`PPL 5.04`) | **0.6761** (`PPL 5.05`) | **0.5272** (`PPL 3.54`) | **1.2633 / 3.54** | **-0.1489 (-22.0%)** |

- **Observation:** During Stage 2 (`32k`, `rope_base: 10k → 1M` mid-training at constant LR), code/web domains improved (`stack-edu-anneal`, `opencodeinstruct`, `official-docs-anneal`, `web`) while short-context `2048`-token overall BPB stayed flat (`0.6754 → 0.6761`). Stage 3 WSD linear annealing (`27B → 30B` at `64k`) delivered a decisive **`-0.1489 BPB` (`-22.0%`)** drop across 11 of 12 domains (`overall BPB = 0.5272`, `PPL = 3.54`).

#### 2. Long-Context Code Needle Retrieval (`8k → 32k → 64k`, `src/eval/code_needle.py`) & `#426` Diagnostics

Evaluated on `0.1.0-base` (`commit-00005722-1`, `rope_base=1,000,000.0`, `batch_size=1`, `torch.inference_mode()`, `peak_vram=47.35 GB`, `17.5s` wall time):

| Context Length | `d=0.00` Exact / CE | `d=0.25` Exact / CE | `d=0.50` Exact / CE | `d=0.75` Exact / CE | `d=1.00` Exact / CE | Row Exact Match |
|---|---:|---:|---:|---:|---:|---:|
| **8,192 (`8k`)** | `100%` / `0.1551` | `100%` / `0.1473` | `100%` / `0.0952` | `100%` / `0.0777` | `100%` / `0.1030` | **5 / 5 (100.0%)** |
| **32,768 (`32k`)** | `100%` / `0.0949` | `100%` / `0.1876` | `100%` / `0.1534` | `100%` / `0.1808` | `100%` / `0.0786` | **5 / 5 (100.0%)** |
| **65,536 (`64k`)** | `100%` / `0.1977` | `100%` / `0.1303` | `100%` / `0.1012` | `100%` / `0.1071` | `100%` / `0.1175` | **5 / 5 (100.0%)** |
| **Overall (`15` inst, `134` tok)** | — | — | — | — | — | **15 / 15 (100.0% exact, 100.0% tok acc, CE 0.1278, PPL 1.14)** |

- **Additional `#426` suites on `0.1.0-base` (`results/0.1.0-base-validation/needle_0.1.0_base.json`):**
  - `recall` (`16` instances, `46` tok): **`top1 = 87.50%`**, **`MRR = 0.9375`**, `tok_acc = 63.04%`, `CE = 4.2561`.
  - `fim` (`28` examples, `675` tok): **`tok_acc = 79.85%`**, `CE = 1.1315`, `PPL = 3.10`, `exact = 3.57%`.

#### 3. MTP Acceptance (`scripts/eval_mtp_code_bench.py`, `#446`)

- **Result: `N/A` on `0.1.0-base` (`mtp_depth: 0`).** As locked in `config/gorgon-0.1.0.yaml` and documented in `#573` Task 4, `0.1.0-base` is trained with `mtp_depth: 0` (`weights.safetensors.config.json` confirmed `mtp_depth: 0`). Running `scripts/eval_mtp_code_bench.py` against `0.1.0-base` exited cleanly with `MTP code benchmark requires mtp_depth >= 1, got mtp_depth=0 ... Refusing to fall back to prompt-lookup drafting.` The `>= 40%` MTP acceptance gate applies after Stage 6 on-policy Soft-MTP draft-head distillation (`#595`).

#### Gate Decision (`#573`)

- **PASS:** `0.1.0-base` (`commit-00005722-1`) achieves **`0.5272` overall held-out BPB** (`-22.0%` vs `0.1.0-stable-27B`), **`100.0%` (`15/15`) exact needle retrieval across `8k → 32k → 64k`**, strong cross-file `recall` (`MRR = 0.9375`) and `fim` (`79.85%` tok acc), and zero idle cloud GPUs remain (`$0/hr`). Cleared for Stage 4 post-training (`#574`).

### Gorgon `0.1.0` Stage 4 Post-Training Results (`#574`)

Executed sequentially on **`1× NVIDIA H100 NVL 94GB` (192 vCPUs)** (RunPod Community Cloud, pod `pnedcyekdq54w9` @ `$2.59/hr`, `torch 2.6.0+cu124`, terminated immediately post-eval to **`$0/hr`**) strictly preserving the order invariant (`4.1 SFT → 4.2 pre-RLVR DPO → 4.3 3-tier RLVR`, zero post-RLVR DPO). Raw eval JSON artifacts are saved under `results/0.1.0-post-train-validation/`.

#### 1. Stage 4 Training Progression & R2 Checkpoint Lineage

| Stage | Driver & Hardware | Corpus / Task Scope | Key Metrics | Verified R2 Artifact |
|---|---|---|---|---|
| **4.1 SFT** | `scripts/sft.py` (`2` epochs, `614` steps, `seq_len=8192`, `rope_base=1e6`, `lr=2e-5`) | `10,373` clean-license records (`delta_569` + `dual_mode` + `openthoughts3`; `9,855` train / `518` val) | `val_loss`: `1.2448 → 0.9490` (monotonic); `val_ppl`: **`3.472 → 2.5832` (`-25.6%`)**; `0` QK-clip triggers; `moe_router_entropy = 2.689` | `s3://gorgon-training/checkpoints/0.1.0-sft/` (`19.0 GiB`) |
| **4.2 Pre-RLVR DPO** | `scripts/dpo.py` (`200` steps, `beta=0.1`, `lr=5e-6`, `bf16` frozen ref, `seq_len=4096`) | `10,013` clean-license pairs (`delta_569` + `mvp_verified`; `9,511` train / `502` val) | `val_loss`: `0.6854 → 0.6388` (step 100) / `0.6692` (step 150); `reward_margin`: **`+0.0193 → +0.1739`** (step 100) / `+0.1262` (step 150); `reward_accuracy`: `63.3%` peak; `moe_max_vio` down to `0.980` | `s3://gorgon-training/checkpoints/0.1.0-dpo/` (`19.0 GiB`) |
| **4.3 RLVR Tier 1 (`ts_lsp`)** | `scripts/rlvr.py` (`30` steps, `G=4`, GSPO+R3+DAPO+Dr.GRPO+GRESO+AR3PO, `gorgon-serve` CUDA offload `#608`, 16 CPU workers `#533`) | `363` TS-LSP problems (`tier1_lsp_lint/ts_lsp`) | `mean_reward`: `-0.750 → -0.350`; `frac_hacked`: `29.4% → 25.0%`; **`router_agree = 99.7%`**; **`train_rollout_kl = 0.0133`** (`< 0.05`); **`oracle_wall_frac = 0.8%`** (`< 10%`, `0` timeouts) | Chained into Tier 2 |
| **4.3 RLVR Tier 2 (`mutation-exec-lsp`)** | `scripts/rlvr.py` (`20` steps, `G=4`, `gorgon-serve` CUDA offload `#608`, 16 CPU workers `#533`) | `812` execution + mutation tasks (`verifiable_code` + `mvp_coding_train`) | **`router_agree = 99.7%`**; `frac_hacked = 2.2%`; `frac_degenerate = 0.0%`; `0` hallucinated imports; `oracle_wall_frac = 10.9%` | Chained into Tier 3 |
| **4.3 RLVR Tier 3 (`azr_sdpo.py`)** | `scripts/azr_sdpo.py` (`15` steps, `G=4`, GSPO+R3+TIS+reverse-KL SDPO, 16 CPU workers) | Zero-external-data AZR self-play + on-policy SDPO/GKD | `entropy_collapsed = false`; strict proposer validation skipped invalid proposals without policy degradation | **`s3://gorgon-training/checkpoints/0.1.0/`** (`19.0 GiB` + `manifest.json`) |

#### 2. Post-Training Evaluation Gates (`0.1.0`, `results/0.1.0-post-train-validation/`)

| Gate / Suite | Artifact | `0.1.0-base` Baseline | `0.1.0` Post-Trained | Notes |
|---|---|---:|---:|---|
| **Cross-file `recall`** (`16` inst, `46` tok) | `eval_poc_post_train.json` | `MRR = 0.9375`, `top1 = 87.5%`, `CE = 4.2561` | **`MRR = 0.9375`**, **`top1 = 87.5%`**, **`CE = 3.8279`** (`-0.428` nats) | Recall gate **PASSED** (`0.9375 > 0.15`) |
| **Fill-in-the-Middle `fim`** (`28` ex, `675` tok) | `eval_poc_post_train.json` | `tok_acc = 79.85%`, `exact = 3.57%` | **`tok_acc = 80.30%`** (`+0.45 pts`), `exact = 3.57%`, `CE = 1.1651` | Improved over base |
| **Code `needle`** (`1k → 32k`, `24` inst, `194` tok) | `eval_poc_post_train.json` | `100%` (`8k–64k`, `15` inst) | **`95.36%` tok acc**, `66.7%` exact (`100%` at `d=1.00` across `1k/4k/16k/32k`), `CE = 0.2371`, `PPL = 1.27` | Retained long-context retrieval |
| **BFCL Function-Calling** (`BFCL_FIXTURE`, `n=3`) | `eval_bfcl.json` | — | **`schema_valid_rate = 100.0%` (`3/3`)**, **`abstention = 100.0%`**, `overall = 33.3%` | Clean JSON tool formatting & safe abstention |
| **HumanEval-TS LSP + Execution** (`limit=20`) | `eval_lsp_humaneval.json` | — | **`pass@1 = 25.0%` (`5 / 20`)**, `diagnostic_clean_rate = 0.0%` | Real MultiPL-E TS execution via `src/lsp/execute.py` |

- **Teardown & Cost Hygiene:** Pod `pnedcyekdq54w9` terminated cleanly after eval artifact download; verified `Active pods (0)` on RunPod and `Active shadeform instances (0)` on Shadeform (**`$0/hr`**). Follow-on RLVR rollout/weight-sync throughput optimizations tracked in `#645` and Top-20 language LSP/compiler oracles tracked in `#638`–`#644`.

### Gorgon `0.1.0` Stage 6 Quantization, Candle `gorgon-serve` Profiling & Release Gate (`#438`, `#437`, `#436`, `#428`, `#575`)

Executed on **`1× NVIDIA H100 NVL 94GB`** (RunPod pod `e6ibeyckcjsplm`, terminated immediately post-upload to **`$0/hr`**, est. cost `~$3.35`) and **developer Apple Silicon** (`Apple M1 Pro`, `32 GB` unified RAM, `macOS 27.2.1`). Raw artifacts are saved under `results/0.1.0-stage6-quantization/`, `results/candle_throughput.json`, `results/mvp_benchmark_report.json`, and `results/harness_benchmark.jsonl` (full run log in `docs/training-runs/2026-12-30-0.1.0-stage6-quantization.md`).

#### 1. W4A16 + KV8 (`smooth_klt`) + INT8 Engram Quantization & Accuracy Parity (`#438`, `#436`)

| Suite / Metric | BF16 `0.1.0` (`19.028 GiB`) | W4A16+KV8+INT8 Engram (`3.137 GiB`, `6.07×`) | Delta / Gate |
|---|---:|---:|---|
| **12-Domain Held-Out Val BPB** (`3.11M` tok) | `0.5244` (`PPL 3.54`) | **`0.5308`** (`PPL 3.59`) | **`+1.21%` (PASSED `<= 2.0%`)** |
| **`code_needle.py` `32k`** (`d=0.0,0.5,1.0`) | `100.0%` exact (`CE 0.2925`) | **`100.0%` exact (`CE 0.2162`)** | Exact parity (`3/3`) |
| **`code_needle.py` `64k`** (`d=0.0,0.5,1.0`) | `95.83%` tok (`66.7%` exact) | **`91.67%` tok** (`100%` exact at `d=1.00`) | Retained long-context recall |
| **Cross-file `recall`** (`16` inst) | `MRR = 0.9375`, `top1 = 87.5%` | **`MRR = 0.9375`**, **`top1 = 87.5%`** | Zero degradation |
| **Fill-in-the-Middle `fim`** (`28` ex) | `tok_acc = 80.30%` | **`tok_acc = 80.59%`**, `CE = 1.1280` | `+0.29 pts` |
| **External Suite** (`33` inst: RepoBench, CrossCodeEval, Real-FIM, SAFIM, McEval, LiveCodeBench) | — | **`tok_acc = 72.55%`**, `CE = 1.6129` (`PPL 5.02`) | Verified on quantized `0.1.0` |

#### 2. Candle `gorgon-serve` Local Profiling (`#437`, `#575`)

| Platform | Load Time | Peak Memory | Decode (`16` tok) | Prefix-Cache Hit (`8` tok) | Wire Protocols (OpenAI / Anthropic / GenAI `v1beta`) | Provenance |
|---|---:|---:|---:|---:|---|---|
| **Apple M1 Pro (Metal, 32 GB — baseline `f32` packed)** | `17.64s` | **`2.98 GiB` RSS** | `0.221 tok/s` (`72.55s`) | `0.365 tok/s` (`21.90s`, **`1.65×`**) | All HTTP `200` (zero Python dep) | **developer Apple Silicon** (`results/candle_throughput.json`) |
| **Apple M1 Pro (Metal, 32 GB — sparse `top_k=4` MoE + `f16` materialized, Candle)** | `23.59s` | **`671.8 MiB` host RSS** (+Metal GPU buffers) | **`2.78 tok/s`** (`32 tok`, `11.51s`, **`12.6×`**) | **`3.14 tok/s`** (`17 tok`, `5.41s`, **`14.2×`**) | All HTTP `200` (zero Python dep) | **developer Apple Silicon** (`results/candle_throughput.json`, `#578`/`#645`) |
| **Apple M1 Pro (Metal, 32 GB — `--engine burn`, CubeCL `0.10` W4A16/W8A16 + GPU MoE/Mamba-2/GQA/BlockAttnRes/Engram, 1 host sync/tok)** | **`18.11s`** (incl. JIT warmup) | **`~3.2 GiB` GPU packed** (zero materialization) | **`36.77 tok/s`** (`128 tok`, `3.48s`, **`166×`**) | **`39.17 tok/s`** (`256 tok`, `6.54s`, **`177×`** vs baseline / **`12.5×`** vs Candle F16) | All HTTP `200` + live `gorgon run --serve-url` (`18.24s`/turn) | **developer Apple Silicon** (`results/burn_throughput.json`, `gorgon-serve-burn-cubecl-engine`) |
| **NVIDIA H100 NVL (CUDA, 94 GB — baseline `f32` packed)** | `27.53s` | **`1.78 GiB` VRAM** | `0.122 tok/s` (`130.67s`) | `0.224 tok/s` (`35.77s`, **`1.83×`**) | All HTTP `200` (zero Python dep) | RunPod H100 NVL (`results/candle_throughput.json`) |

- **Throughput Note:** Both backends verify functional parity, `< 3.0 GiB` unified/GPU footprint, multi-protocol HTTP/SSE serving, and turn-boundary prefix caching with zero Python runtime dependency. Baseline throughput is currently bounded by single-threaded CPU dequantization in `LinearLayer::AffineQuant::forward` and dense 32-expert evaluation in `MoEBlock::dispatch_on_device`; sparse `top_k=4` dispatch and fused GPU W4A16/BF16 kernels to reach `>= 80–120 tok/s` (and `>= 250 tok/s` stretch) are tracked in `#645` and `#578`.

#### 3. Live Multi-Turn Rust `gorgon` Harness E2E Benchmark (`0.1.0`, `#663`)

Executed with compiled release binaries (`gorgon-serve --engine burn --bundle runs/releases/0.1.0` + `gorgon benchmark --stage all --serve-url http://127.0.0.1:18080 --model gorgon-0.1.0 --max-turns 12 --turn-timeout-secs 120 --run-timeout-secs 300`) against the frozen `0.1.0` W4A16+KV8+INT8 Engram bundle (`3.137 GiB`). Replaces the legacy `240s` `stall_timeout` record in `results/harness_benchmark.jsonl` (Windows live GPU execution skipped per scope).

| Platform | Hardware / Provenance | POC Checks (`5` invariants) | MVP Tasks Completed (Zero Timeouts) | Total Tokens (Prompt / Compl) | Per-Task Wall Time (`swe` / `humaneval` / `refactor`) | Total Wall Time | Artifacts |
|---|---|---:|---:|---:|---:|---:|---|
| **macOS (Metal)** | **developer Apple Silicon** (`Apple M1 Pro`, `32 GB` unified RAM, `burn-metal`) | **`5 / 5` PASS** | `3 / 3` completed (`0 / 3` `pass@1`, `0` timeouts) | `3,193` (`3,127` / `66`) | `10.71s` / `11.08s` / `10.96s` | **`32.77s`** | `results/harness_benchmark_macos_metal.json`, `results/harness_benchmark.jsonl` |
| **Linux (CUDA)** | RunPod `1× NVIDIA A100-SXM4-80GB` (`pod tj7hvgpl29l7nn`, `burn-cuda`, terminated to **`$0/hr`**, `Active pods (0)`) | **`5 / 5` PASS** | `3 / 3` completed (`0 / 3` `pass@1`, `0` timeouts) | `3,193` (`3,127` / `66`) | `4.95s` / `4.72s` / `4.43s` | **`14.10s`** (`2.32×` faster) | `results/harness_benchmark_linux_cuda.json`, `results/harness_benchmark_linux_cuda.jsonl` |

- **Cross-backend parity & findings:** Apple M1 Pro Metal and NVIDIA A100-SXM4 CUDA produced identical per-task prompt/completion token counts (`1045/12`, `1044/37`, `1038/17`) with zero timeouts and `5/5` POC invariant passes (`anti_spin_circuit_breaker`, `staged_context_compaction`, `read_before_write_safety_gate`, `capability_adaptive_planning`, `zero_live_lsp_boundary`). On `0.1.0` weights, the model terminated after 1 turn without emitting `<tool_call>` edits (`0/3` MVP `pass@1`), establishing the honest `0.1.0` baseline targeted by `0.3.0` Round-2 post-training (`#602`, `#589`–`#592`). Compiling `--features cuda` on Linux also surfaced and fixed 26 private `burn::backend::cuda::CudaRuntime` import errors in `harness/crates/gorgon-serve/src/engine/burn_engine/model.rs` (switched to `cubecl::cuda::CudaRuntime`).
- **Teardown proof:** RunPod pod `tj7hvgpl29l7nn` terminated immediately on script exit (`status: TERMINATED`, `cloud_pod.py list` confirmed `Active pods (0)`, **`$0/hr`**).

#### 4. Rust `gorgon` `S*` Test-Time Scaling (`--tts-candidates 1` vs `4`) on `0.1.0` Weights (`#666`)

Executed locally on **developer Apple Silicon** (`Apple M1 Pro`, `32 GB` unified RAM, `$0` GPU cost) via `gorgon-serve --bundle runs/releases/0.1.0 --engine burn --device metal` and `gorgon benchmark --stage mvp --serve-url http://127.0.0.1:18081 --model gorgon-0.1.0 --tts-candidates {1,4} --tts-debug-rounds 0 --tts-timeout-secs 240 --stream-idle-timeout-secs 120 --turn-timeout-secs 180 --run-timeout-secs 300`:

| Arm | Candidates Executed | `pass@1` | Total Tokens (Prompt / Compl) | Token Cost Ratio | Per-Task Wall Time (`swe` / `humaneval` / `refactor`) | Total Wall Time | Latency Ratio | Artifact |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Single-Shot (`N=1`)** | `3 / 3` (`0` timeouts) | `0 / 3` (`0.0%`) | `3,193` (`3,127` / `66`) | `1.00×` | `10.66s` / `11.08s` / `10.65s` | **`32.39s`** | `1.00×` | `results/tts_s_star_010_n1.json` |
| **`S*` Parallel (`N=4`)** | `12 / 12` (`4/4` per task, `0` timeouts) | `0 / 3` (`0.0%`, `+0.0 pts`) | `14,104` (`13,672` / `432`) | **`4.42×`** | `46.72s` / `50.44s` / `48.47s` | **`145.64s`** | **`4.50×`** | `results/tts_s_star_010_n4.json` |

- **Findings:** All `12/12` `S*` parallel candidates completed cleanly with `prefix_reused: true`, `critic_fallback_used: true`, and zero timeouts once `--stream-idle-timeout-secs 120` was supplied (the default `30s` SSE idle cap times out queued candidates when 4 concurrent `~1,140`-token prefills serialize on a single Metal GPU). Both `N=1` and `N=4` scored `0/3` `pass@1` on frozen `0.1.0` weights because `0.1.0` did not emit `<tool_call>` file edits in these prompts, establishing the `0.1.0` `S*` latency/token baseline (`4.42×` tokens, `4.50×` wall time on single-GPU Metal) ahead of `0.3.0` Round-2 post-training (`#602`, `#592`).

### Code-Graph `explore` Tool PoC A/B Benchmark (`#597`)

Deterministic 3-task multi-file codebase refactoring comparison (`cross_file_caller_fix`, `config_propagation_fix`, `handler_validation_fix`) plus a missing-binary fallback resilience run, executed via:

```bash
(cd harness && cargo test -p gorgon-agent --test explore_tool_poc -- --nocapture)
```

| Arm | Total Turns (3 tasks) | Estimated Prompt Tokens (`estimate_tokens`) | First-Pass Hashline Edit Success | Explore Fallback Rate | Rewind Count | Provenance |
|---|---:|---:|---:|---:|---:|---|
| **`glob` + `grep` + `read` baseline** (`ExploreMode::Disabled`) | `15` (`5.0` / task) | `19,684` | `3 / 3` (`100.0%`) | `n/a` | `0` | Deterministic `gorgon-agent` PoC (`explore_tool_poc.rs`) |
| **`explore` + Hashline stamping** (`ExploreMode::Auto` on indexed repo) | **`9`** (`3.0` / task, **`-40.0%`**) | **`12,553`** (**`-36.2%`**) | **`3 / 3`** (`100.0%`) | **`0 / 3`** (`0.0%`) | `0` | Deterministic `gorgon-agent` PoC (`explore_tool_poc.rs`) |
| **`explore` graceful fallback** (missing binary -> `read` + `edit`) | `4` (single resilience task) | — | `1 / 1` (`100.0%`) | `1 / 1` (`fallback: true`, `is_error: false`) | `0` | Deterministic `gorgon-agent` PoC (`explore_tool_poc.rs`) |

**Decision (`#597` `0.2.0` Backend Go/No-Go):** **GO** on the backend-agnostic `explore` tool contract (`-40.0%` turns, `-36.2%` prompt tokens, `100%` 1-turn `explore -> edit` Hashline success). For `0.2.0` default shipping distribution, **recommend an embedded Rust `tree-sitter-tags` + `scip` crate behind `ExploreBackend`** (zero external daemon/CLI setup, single-binary 3-OS portability) while retaining `SpannerCgExploreAdapter` as an opt-in backend for SpannerCG-onboarded workspaces (`docs/design/04-agent-harness.md` §3).

## Which numbers came from where — summary

- **CI runner (GitHub-hosted `macos-latest`, `xcodebuild`)**: the Swift-engine prefill row
  (55.30x, run 31777284815) and, going forward, every `swift-engine` CI run's `gorgon-bench
  --mode all` / `--mode decode` / `--mode spec` JSON artifact (uploaded per-run, not yet promoted into this
  table — informational only, no timing threshold gates CI).
- **Developer Apple Silicon (MacBookPro18,3 / Apple M1 Pro / 32 GB / macOS 26.5.2)**: every
  Python/MLX row above. These are the only rows in this document that can honestly be called a
  "local-hardware win" per CLAUDE.md's POC success criterion.
- **Not yet measured**: every poc-scale Swift-engine row (prefill/decode/memory, fp and
  quantized), blocked on a developer machine with Xcode installed running `swift run
  gorgon-bench --config Benchmarks/configs/poc.config.json ...`.
- **RunPod cloud profiles**: Scale MoE pretraining rows (#222, #223) represent analytical throughput models calibrated against datacenter GPU specifications. They are not local measurements.

`gorgon-bench --baseline Benchmarks/baselines.json [--tolerance 0.15] [--strict]` is how a future
run flags a regression against a captured baseline (matching on machine id — architecture, hw
model, memory size, and device; a different machine, including any developer Mac, reads
`SKIPPED` for that comparison, never a false-green `OK`, until its own baseline row is added).

**`Benchmarks/baselines.json`'s checked-in row is a hand-authored placeholder, not a captured
measurement** — its `machine` fields (`hwModel: "github-actions-macos-latest"`, `cpuCores: 0`,
`architecture: "unknown (...)"`, `memorySizeBytes: 0`) are stand-ins and will not equal what
`gorgon-bench` actually records via `sysctl hw.model` / core count / `GPU.deviceInfo()` on the
real GitHub-hosted runner. Until this row is replaced with a real `gorgon-bench` JSON record
captured on that runner, every `--baseline` comparison against it reads `SKIPPED` (never a false
`OK` — see `Bench.compareToBaseline`), so `--baseline`/`--strict` do not yet gate CI on a real
regression threshold; they only exercise the comparison machinery end-to-end.

# cuda-moe-fp8-benchmarking Specification

## Purpose

Defines the reproducible CUDA MoE, Hopper SM90 FP8, fused linear cross-entropy, Soft-MTP, resident-EP sharding, and Wave 2 Go/No-Go numeric gate benchmarking contract for Gorgon `0.1.0` pretraining on Spot H100 SXM and L40S hardware.

## Requirements

### Requirement: Fine-grained MoE kernel microbenchmarking with dense-oracle parity
The benchmark suite MUST microbenchmark sparse MoE dispatch and SwiGLU expert GEMMs at Gorgon `0.1.0` dimensions (`32 top-4 + 1 shared`, `d_model=1536`, `moe_d_ff=1024`) across grouped-gather, `torch._grouped_mm`, and `Dao-AILab/sonic-moe`, verifying forward/backward fp32 parity against the dense oracle (`rtol=1e-4, atol=1e-5`) and emitting `unavailable` records when optional CUDA kernels or hardware are absent.

#### Scenario: Running MoE microbenchmark in deterministic CPU smoke mode
- **WHEN** the benchmark CLI is invoked with `--mode moe --device cpu --smoke` on a host without `sonic-moe` or a CUDA GPU
- **THEN** the suite runs the grouped-gather arm (and `torch._grouped_mm` if supported on CPU by the installed PyTorch build, otherwise marks it `unavailable` with a clear reason), verifies forward and backward parity against the dense MoE oracle within fp32 tolerance, marks `sonic_moe` as `unavailable` with install guidance, and exits with code `0`

#### Scenario: Comparing grouped-gather, grouped_mm, and SonicMoE on CUDA hardware
- **WHEN** the benchmark CLI runs `--mode moe --device cuda` on an NVIDIA A100 or H100 host with `torch._grouped_mm` and `sonic-moe` available
- **THEN** each arm executes warmup and timed forward+backward iterations at the configured MoE dimensions, records latency (ms/iter), effective TFLOP/s, peak GPU memory (GB), and finite-gradient checks, and reports speedup relative to the grouped-gather baseline

### Requirement: Hopper SM90 FP8 dense projection and grouped-GEMM backward evaluation
The benchmark suite MUST evaluate `torchao` (`float8_training` rowwise and tensorwise scaling recipes) on dense linear projections against BF16 and optional Transformer Engine (`cuda-fp8`), and MUST include an explicit SM90 FP8 grouped-GEMM backward maturity probe comparing FP8 MoE expert backward execution against BF16 MoE experts.

#### Scenario: Optional FP8 packages absent or non-Hopper device
- **WHEN** the benchmark CLI runs `--mode fp8` on a CPU host or a pre-Hopper GPU (`sm < 90`) or without `torchao` / `transformer_engine` installed
- **THEN** each unavailable FP8 arm is recorded with `status: "unavailable"` and a machine-readable reason (`missing_package` or `requires_sm90`), the BF16 dense/MoE baseline still executes cleanly, and no unhandled `ImportError` or CUDA arch crash occurs

#### Scenario: Hopper SM90 FP8 dense and grouped-GEMM backward probe
- **WHEN** the benchmark CLI runs `--mode fp8 --device cuda` on an SM90+ GPU with `torchao` installed
- **THEN** the suite measures BF16 vs. `torchao` rowwise and tensorwise FP8 dense projection throughput and speedup, probes SM90 FP8 grouped-GEMM forward and backward execution (recording `supported: true/false` and finite-grad status), and reports whether SM90 FP8 meets the `>= 1.35x` speedup gate

### Requirement: Fused linear cross-entropy throughput and VRAM benchmarking with Soft-MTP compatibility
The benchmark suite MUST benchmark `Liger-Kernel` and `Cut Cross-Entropy` fused linear cross-entropy against PyTorch reference cross-entropy at the configured hidden size and vocabulary size (`vocab_size=49152`), reporting step latency, peak VRAM delta, and fp32 loss/gradient parity (`<= 1e-4` rel), and MUST verify compatibility when `Soft-MTP` auxiliary heads (`mtp_depth > 0`) are enabled.

#### Scenario: CPU smoke verification of fused cross-entropy fallback and Soft-MTP compatibility
- **WHEN** the benchmark CLI runs `--mode ce --device cpu --smoke` on a host without `liger-kernel` or `cut-cross-entropy` installed
- **THEN** the reference cross-entropy arm and Soft-MTP compatibility check pass with finite loss and gradients, the optional fused CE arms report `status: "unavailable"`, and the JSON report preserves all schema fields

#### Scenario: CUDA fused linear cross-entropy VRAM and throughput comparison
- **WHEN** the benchmark CLI runs `--mode ce --device cuda` with `liger-kernel` or `cut-cross-entropy` installed
- **THEN** the suite records forward+backward latency and peak allocated VRAM (GB) for both reference and fused linear cross-entropy (with and without `Soft-MTP` auxiliary heads), verifying fp32 loss/gradient parity within `<= 1e-4` rel

### Requirement: Wave 2 Go/No-Go numeric gate evaluation and provenance-honest reporting
A portable gate evaluator (zero `torch`/`mlx`/`bitsandbytes` imports) MUST evaluate Wave 2 gates — BF16 MFU `>= 38%` (target `38%–45%`), SM90 FP8 speedup `>= 1.35x`, peak HBM `< 72 GB` per 80GB H100 at `8k` and `64k`, `0` NaN/Inf over 50 steps, and regional `torch.compile` cold start `< 90s` — returning `pass`, `fail`, or `hardware_pending` without fabricating GPU measurements.

#### Scenario: All Wave 2 Go/No-Go numeric gates pass on H100 measurements
- **WHEN** the gate evaluator receives a completed H100 benchmark payload with `bf16_mfu_pct=42.5`, `sm90_fp8_speedup=1.42`, `peak_hbm_8k_gb=54.2`, `peak_hbm_64k_gb=68.9`, `stability_steps=50`, `nan_inf_count=0`, and `regional_compile_cold_start_s=64.0`
- **THEN** every gate evaluates to `pass`, the overall verdict is `go`, and the CLI exits with code `0`

#### Scenario: Missing GPU measurements report hardware_pending instead of false pass
- **WHEN** the gate evaluator receives a CPU smoke payload where CUDA-only metrics (`bf16_mfu_pct`, `sm90_fp8_speedup`, `peak_hbm_8k_gb`, `peak_hbm_64k_gb`, `regional_compile_cold_start_s`) are `null`
- **THEN** each missing GPU gate evaluates to `hardware_pending`, the overall verdict is `hardware_pending` (never `go`), and local CPU parity/stability checks are reported separately

#### Scenario: Breached HBM ceiling, MFU floor, NaN/Inf event, or compile latency fails the gate
- **WHEN** any measured Wave 2 metric breaches its threshold (`bf16_mfu_pct < 38.0`, `sm90_fp8_speedup < 1.35`, `peak_hbm_8k_gb >= 72.0`, `peak_hbm_64k_gb >= 72.0`, `nan_inf_count > 0`, or `regional_compile_cold_start_s >= 90.0`)
- **THEN** the breached gate evaluates to `fail` with the observed value and threshold, the overall verdict is `no_go`, and `--strict-gates` exits non-zero

### Requirement: Spot H100 SXM and L40S hardware target profiles and cloud benchmark launcher
Cloud provisioning templates and SkyPilot recipes MUST include an `l40s` GPU profile (`NVIDIA L40S`, 48GB VRAM) for SFT/DPO/evals alongside Spot H100 SXM (`4x-h100-sxm`, `8x-h100-sxm`) for Stage 3 pretraining, and MUST provide a declarative SkyPilot benchmark job recipe that invokes `scripts/bench_cuda_moe_fp8.py` with structured JSON output.

#### Scenario: Validating L40S cloud template and SkyPilot benchmark recipe
- **WHEN** cloud templates are inspected and the SkyPilot benchmark YAML is parsed
- **THEN** `l40s` is present with 48GB NVIDIA L40S configuration for SFT/DPO/evals, and `deploy/skypilot/gorgon-cuda-moe-fp8-bench.yaml` targets Spot H100 SXM (`use_spot: true`) and runs `scripts/bench_cuda_moe_fp8.py` with no hardcoded credentials

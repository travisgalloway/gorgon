# w4-kv8-outlier-rotations Specification

## Purpose

Suppresses channel-wise activation and weight outliers offline via MambaQuant Smooth-Fused + KLT-Enhanced rotations or Quamba2 channel sorting (explicitly forbidding plain Hadamard on Mamba-2), pairs them with expert-balanced MoE calibration and a W4+KV8 mixed-precision policy, and enforces BPB and 32k–128k long-context state-drift conformance gates with zero runtime rotation overhead.

## Requirements

### Requirement: Plain Hadamard rotations are explicitly forbidden on Mamba-2
The offline quantization rotation pipeline MUST reject plain QuaRot-style Hadamard rotation requests on Mamba-2 models with a `ValueError` explaining that plain Hadamard degrades Mamba-2 due to parallel-scan variance heterogeneity (MambaQuant, arXiv:2501.13484).

#### Scenario: Rejecting plain Hadamard rotation method
- **WHEN** a caller requests offline quantization rotation with method `"hadamard"`, `"quarot"`, `"walsh_hadamard"`, or `"plain_hadamard"` on a Mamba-2 or hybrid Mamba-2 checkpoint
- **THEN** the pipeline raises `ValueError` before modifying any weights and cites the Mamba-2 parallel-scan variance heterogeneity prohibition

#### Scenario: Rejecting unknown rotation methods
- **WHEN** a caller passes an unsupported rotation method name outside the allowed set (`"none"`, `"smooth_klt"`, `"quamba2"`)
- **THEN** the pipeline raises `ValueError` listing the supported methods

### Requirement: Offline KLT-Enhanced Smooth-Fused and Quamba2 transforms preserve exact FP32 invariance with zero runtime overhead
Offline outlier suppression MUST support both MambaQuant Smooth-Fused + KLT-Enhanced rotations (`"smooth_klt"`) and Quamba2 channel sorting + compute-invariance rearrangement (`"quamba2"`) folded entirely into existing checkpoint weights and adjacent norms, preserving FP32 model outputs before quantization within numerical tolerance and adding zero runtime rotation operations or extra parameters.

#### Scenario: Smooth-Fused and KLT offline folding preserves FP32 forward equivalence
- **WHEN** offline `"smooth_klt"` transformation is applied to a dense or MoE hybrid Mamba-2 state dict using calibration statistics and loaded into an unmodified model without quantization
- **THEN** the transformed checkpoint has identical parameter keys and shapes to the original checkpoint and produces FP32 logits matching the untransformed model within `rtol=1e-4, atol=1e-4`

#### Scenario: Quamba2 channel sorting and compute-invariance rearrangement preserves FP32 forward equivalence
- **WHEN** offline `"quamba2"` intra-head and MoE intermediate channel sorting is applied to a dense or MoE hybrid Mamba-2 state dict and loaded into an unmodified model without quantization
- **THEN** the rearranged checkpoint has identical parameter keys and shapes to the original checkpoint and produces FP32 logits matching the untransformed model within `rtol=1e-4, atol=1e-4`

#### Scenario: Offline outlier suppression reduces W4 quantization error on heavy-tailed weights
- **WHEN** a Mamba-2 or MoE state dict containing channel-wise activation and weight outliers is transformed by `"smooth_klt"` or `"quamba2"` prior to W4 group-64 quantization
- **THEN** the resulting W4 quantized weights achieve strictly lower reconstruction error or logit KL drift than naive unrotated W4 quantization on the same checkpoint

### Requirement: Expert-balanced calibration sampling prevents rare MoE expert clipping
MoE calibration sampling MUST ensure that every routed expert receives a bounded minimum share of calibration activation samples (or deterministic fallback coverage when an expert is unrouted in raw batches) so rare or domain-specialized experts do not suffer outlier clipping under W4 quantization.

#### Scenario: Skewed routing distribution is balanced across experts
- **WHEN** calibration tokens exhibit highly skewed expert routing where rare experts receive fewer tokens than the configured minimum quota per expert
- **THEN** the expert-balanced calibration sampler upsamples or selects routed tokens per expert up to the configured per-expert quota so every active expert contributes balanced activation statistics

#### Scenario: Zero-traffic expert falls back cleanly without NaN or division by zero
- **WHEN** a routed expert receives zero tokens across all calibration batches
- **THEN** the calibration statistics for that expert fall back safely to finite weight-derived or identity scaling factors without producing NaN, Inf, or zero scales

### Requirement: W4+KV8 mixed-precision policy protects sensitive SSM and routing parameters
W4+KV8 checkpoint quantization MUST assign 4-bit group-wise affine quantization (`group_size=64`) to `in_proj`, `out_proj`, attention projections, and MoE expert linears, assign 8-bit quantization to `B`/`C` (`x_proj`), the tied embedding/LM head, and the attention KV cache (`KV8`), and keep `dt` (`dt_proj`, `dt_bias`), `A_log`, `D`, `conv1d`, `router`, norms, and recurrent state `h` in FP16/FP32.

#### Scenario: W4+KV8 target bit-width assignment on a hybrid MoE Mamba-2 state dict
- **WHEN** W4+KV8 quantization targets are computed for a hybrid Mamba-2 + Attention + MoE state dict (both sequential and paired block modes)
- **THEN** `in_proj`, `out_proj`, `experts.*.gate/up/down`, and `shared_experts.*.gate/up/down` are assigned 4-bit quantization, `embedding` and `x_proj` are assigned 8-bit quantization, and `dt_proj`, `A_log`, `D`, `conv`, `router`, and `norm` tensors are excluded from quantization and remain FP16/FP32

#### Scenario: Optional KV8 attention cache quantization preserves forward-prefill-step parity
- **WHEN** a hybrid model is configured with `kv_cache_bits=8` on MLX or CUDA
- **THEN** attention layers apply per-token per-head symmetric INT8 quantization to K and V consistently across `forward`, `prefill`, and `step`, while `kv_cache_bits=None` remains byte-identical to unquantized attention

### Requirement: Conformance BPB degradation and 32k-128k long-context state-drift gates verify W4+KV8 quality
Quantization conformance MUST verify both that W4+KV8 relative BPB degradation stays within `<= 2%` of the FP16 reference and that long-context `code_needle` evaluation across 32k–128k contexts exhibits bounded recurrent state drift and finite retrieval metrics vs FP16 with zero runtime rotation overhead.

#### Scenario: BPB degradation gate accepts <= 2% relative degradation and rejects > 2%
- **WHEN** `check_bpb_degradation` evaluates a quantized model's BPB against its FP16 reference BPB
- **THEN** it returns `ok=True` with exact `rel_bpb_delta` when `(q_bpb - fp_bpb) / fp_bpb <= 0.02`, and returns `ok=False` without raising when relative degradation exceeds `0.02` or inputs are non-finite or non-positive

#### Scenario: Long-context code_needle state-drift gate verifies bounded drift over 32k-128k contexts
- **WHEN** `code_needle` state-drift evaluation compares a W4+KV8 model against its FP16 reference across the configured long-context ladder (defaulting to 32k–128k in production and supporting scaled-down context ladders in unit tests)
- **THEN** it reports per-bucket retrieval metrics alongside per-layer recurrent state relative Frobenius drift `||S_q - S_fp||_F / max(||S_fp||_F, eps)`, asserting finiteness and bounded drift within the configured ceiling

#### Scenario: Portable seam hygiene is preserved for all new quantization modules
- **WHEN** the portable import guard runs in a fresh Python interpreter without `mlx`, `torch`, or `bitsandbytes`
- **THEN** all quantization rotation, conformance, and long-context evaluation modules import cleanly with zero hardware backend modules loaded

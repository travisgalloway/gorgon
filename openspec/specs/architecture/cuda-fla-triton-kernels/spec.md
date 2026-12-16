# cuda-fla-triton-kernels Specification

## Purpose

Defines Gorgon's optional `flash-linear-attention` (`fla`) Triton kernel integration behind `src/model/cuda_backend.py` for Gated DeltaNet (`chunk_gated_delta_rule`, `fused_recurrent_gated_delta_rule`) and Mamba-2, including lazy runtime auto-detection, varlen `cu_seqlens` document-boundary isolation, numerical fallback guards, and documentation contracts.

## Requirements

### Requirement: Optional FLA dependency extra and lazy runtime auto-detection
The CUDA backend MUST support `flash-linear-attention` (`fla`) Triton kernels via an optional `cuda-fla` package extra and lazy runtime auto-detection that degrades gracefully to existing `mamba-ssm` or pure-PyTorch paths when FLA is absent, disabled via `GORGON_DISABLE_FLA=1`, or executing on CPU tensors.

#### Scenario: Graceful fallback when FLA is not installed or running on CPU
- **WHEN** the CUDA backend executes `GDN2Block` or `SelectiveSSM` on CPU tensors or in an environment without `flash-linear-attention` installed
- **THEN** no import error or runtime exception is raised, lazy capability probes return unavailable, and execution falls back to `mamba-ssm` (if present on CUDA) or pure PyTorch with identical outputs

#### Scenario: Explicit FLA kill-switch disables FLA dispatch
- **WHEN** `GORGON_DISABLE_FLA=1` is set in the environment even when FLA kernels are installed on a CUDA host
- **THEN** FLA capability probes report FLA disabled and both GDN-2 and Mamba-2 bypass FLA kernels in favor of the fallback path

#### Scenario: Lazy probing preserves existing fast-path status contract
- **WHEN** a caller invokes `fast_path_status()` or `fla_status()`
- **THEN** `fast_path_status()` continues to return the 2-tuple `(mamba_ssm_ok, causal_conv1d_ok)` without breaking existing callers, and `fla_status()` reports per-kernel FLA availability without eagerly importing `fla` at module import time

### Requirement: Varlen `cu_seqlens` document-boundary isolation for FLA kernels
Packed multi-document sequences with `seg_ids` MUST be converted into contiguous `cu_seqlens` segment boundaries for FLA's varlen (`IS_VARLEN`) kernel path so recurrent state never bleeds across packed document boundaries (including arbitrary mid-chunk boundaries and multi-batch inputs).

#### Scenario: Multi-batch and mid-chunk `seg_ids` convert to exact `cu_seqlens`
- **WHEN** a `(B, L)` `seg_ids` tensor containing chunk-aligned or arbitrary mid-chunk document boundaries across `B >= 1` batch rows is converted to `cu_seqlens`
- **THEN** `cu_seqlens` starts at `0`, ends at `B * L`, is strictly increasing, and places a boundary at every batch row transition and every adjacent `seg_ids[b, t] != seg_ids[b, t - 1]` transition

#### Scenario: FLA varlen GDN-2 forward matches standalone per-document forwards
- **WHEN** multiple documents are packed into a sequence with `seg_ids` and evaluated through the FLA GDN-2 chunkwise scan path
- **THEN** each document's output logits match its standalone single-document forward within fp32 tolerance (`rtol=1e-4, atol=1e-5`)

### Requirement: Fused GDN-2 chunkwise prefill and recurrent decode parity with FLA
When FLA is active on CUDA and all erase gates satisfy the numerical stability guard (`b >= 1e-2`), GDN-2 MUST dispatch sequence scans to `chunk_gated_delta_rule` and single-step decode to `fused_recurrent_gated_delta_rule` while maintaining fp32 conformance (`forward == step`, `prefill == decode`, `doc_boundary`, and `CUDA == MLX` within `rtol=1e-4, atol=1e-5`). When any `b < 1e-2`, GDN-2 MUST fall back to the exact pure-PyTorch path to avoid division instability.

#### Scenario: FLA chunkwise and recurrent GDN-2 agree with pure-PyTorch reference in fp32
- **WHEN** a `recurrent_mixer: "gdn2"` model (including `gdn_use_rope_phase=True` and `gdn_use_trapezoidal=True`) runs `forward`, `prefill`, and `step` with FLA enabled vs. disabled in fp32
- **THEN** `forward == step`, `prefill == decode`, and `FLA == pure-PyTorch` agree within `rtol=1e-4, atol=1e-5`, and `step(..., reset_mask=...)` zeros state identically to the reference path

#### Scenario: Small erase gate triggers exact pure-PyTorch fallback
- **WHEN** an input batch produces any erase gate `b < 1e-2`
- **THEN** GDN-2 bypasses the `w / b` FLA rescaling path and executes the exact pure-PyTorch WY scan or step update with zero NaNs or Inf values

### Requirement: Optional FLA Mamba-2 dispatch with `mamba-ssm` and pure-PyTorch fallback
When FLA exposes a compatible Mamba-2 chunk scan kernel and FLA is active on CUDA, `SelectiveSSM.parallel` MAY dispatch to the FLA Mamba-2 kernel with `cu_seqlens` support for `seg_ids`; otherwise it MUST preserve the existing `mamba-ssm` -> pure-PyTorch fallback chain with fp32 `~1e-4` parity.

#### Scenario: Mamba-2 fallback chain remains intact when FLA Mamba-2 op is unavailable
- **WHEN** FLA is absent, disabled, or does not export a compatible Mamba-2 kernel
- **THEN** `SelectiveSSM.parallel` dispatches to `mamba_chunk_scan_combined` (if `mamba-ssm` is installed on CUDA) or pure PyTorch, matching MLX and stepped recurrence within `rtol=1e-4, atol=1e-5`

### Requirement: Option C phase-rotation factoring analysis and CUDA benchmark ledger
The repository documentation MUST record the Option C Phase-Rotated GDN-2 spike conclusion in both `docs/design/25-training-and-serving-frameworks-audit.md` and `docs/design/22-gdn2-phase-hybrid.md`, and `docs/benchmarks.md` MUST provide a reproducible CUDA FLA vs. `mamba-ssm` vs. pure-PyTorch throughput and memory comparison table with explicit hardware provenance.

#### Scenario: Option C spike outcome is documented in both design records
- **WHEN** a reader inspects `docs/design/25-training-and-serving-frameworks-audit.md` and `docs/design/22-gdn2-phase-hybrid.md`
- **THEN** both documents record that Option C RoPE phase rotation and trapezoidal write discretization factor cleanly as pre-scan real-valued transforms around FLA's real-valued Gated DeltaNet kernels without requiring a custom Triton kernel fork

#### Scenario: Benchmark ledger records CUDA FLA comparison with honest provenance
- **WHEN** a reader inspects `docs/benchmarks.md`
- **THEN** a CUDA FLA vs. `mamba-ssm` vs. pure-PyTorch comparison table and reproducible command are present, with measured CUDA numbers or an explicit hardware-pending provenance note if executed on a non-CUDA host

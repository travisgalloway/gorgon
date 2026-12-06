# gdn2-phase-hybrid Specification

## Purpose

Provides an optional, config-gated Phase-Rotated Trapezoidal Gated DeltaNet-2 (`recurrent_mixer: "gdn2"`) recurrent token mixer across MLX and CUDA backends, combining decoupled erase/write delta-rule associative memory with RoPE phase rotation and optional 2-tap trapezoidal write discretization while preserving `ModelInterface` parity contracts, single-seam isolation, and byte-identical Mamba-2 behavior by default.

## Requirements

### Requirement: Config-gated GDN-2 schema and byte-identical Mamba-2 default
The model configuration MUST expose `recurrent_mixer` (default `"mamba2"`, accepting `"mamba2"` or `"gdn2"`), `gdn_n_heads`, `gdn_head_dim`, `gdn_use_rope_phase`, `gdn_use_trapezoidal`, and `gdn_conv_width`. When `recurrent_mixer` is `"mamba2"`, existing configs MUST remain byte-identical. When `"gdn2"`, validation MUST reject invalid head counts, head dimensions, conv widths, or boolean toggles, and `num_parameters()` MUST match realized weights.

#### Scenario: Default Mamba-2 configuration remains byte-identical
- **WHEN** a model configuration omits `recurrent_mixer` or sets `recurrent_mixer: "mamba2"`
- **THEN** the model instantiates standard Mamba-2 blocks, `parameter_breakdown()` matches pre-change counts exactly, and `forward`, `prefill`, and `step` remain unchanged

#### Scenario: Invalid GDN-2 configuration is rejected
- **WHEN** `recurrent_mixer: "gdn2"` is configured with an unknown mixer name, `gdn_head_dim: 0`, odd `gdn_head_dim` with `gdn_use_rope_phase: true`, or `gdn_conv_width: 0`
- **THEN** configuration validation raises `ValueError` describing the violated constraint

#### Scenario: Parameter breakdown matches realized GDN-2 weights
- **WHEN** a model is instantiated with `recurrent_mixer: "gdn2"` (with or without `gdn_use_trapezoidal`, attention, or MoE layers)
- **THEN** `config.num_parameters()` equals the exact total element count of `_portable_state_dict()`

### Requirement: Phase-rotated trapezoidal decoupled erase-write GDN-2 recurrence
Each GDN-2 layer MUST project normalized inputs to `(q, k, v)`, decay `alpha`, erase `b`, write `w`, output gate `g`, and optional trapezoidal blend `gamma`; apply causal depthwise Conv1D + SiLU on `(q, k, v)`; L2-normalize and optionally RoPE-rotate `q, k`; optionally apply 2-tap trapezoidal write blending on `v`; update per-head matrix state $S_t \in \mathbb{R}^{d_k \times d_v}$ with decoupled erase/write gates; and project `RMSNorm(y_t) * SiLU(g_t)` to the residual stream.

#### Scenario: Forward-step and prefill-decode fp32 parity for GDN-2
- **WHEN** a `recurrent_mixer: "gdn2"` model (testing both `gdn_use_rope_phase` and `gdn_use_trapezoidal` combinations, and both single-chunk and multi-chunk sequences) runs `forward`, `prefill`, and token-by-token `step` in fp32
- **THEN** `forward` agrees with `step`, `prefill` agrees with `forward`, `prefill` state matches stepped state element-wise, and prefill-then-decode matches pure stepping within fp32 tolerance (`rtol=1e-4, atol=1e-5`)

#### Scenario: State cloning preserves snapshot independence
- **WHEN** a caller snapshots GDN-2 inference state with `clone_state(state)` and advances the live state with subsequent `step` calls
- **THEN** the cloned snapshot remains bit-identical to its capture point and produces identical logits when resumed

### Requirement: Document-boundary and per-batch reset isolation
GDN-2 layers MUST isolate packed documents in `forward(token_batch, seg_ids)` and support per-batch-element state reset in `step(token, state, reset_mask=...)`, zeroing recurrent matrix state $S_t$, causal conv window, trapezoidal previous-value buffer, and per-sequence RoPE phase offset on every document boundary or active reset mask entry.

#### Scenario: Packed multi-document forward matches standalone documents
- **WHEN** multiple documents are packed into a single sequence with `seg_ids` and evaluated via `forward(packed, seg_ids)`
- **THEN** each document's output logits match its standalone `forward(doc)` within fp32 tolerance (`rtol=1e-4, atol=1e-5`)

#### Scenario: Step reset_mask matches fresh initial state
- **WHEN** `step` is called with `reset_mask[b] = True` after consuming prior tokens for batch element `b`
- **THEN** subsequent outputs for batch element `b` match stepping from `init_state` within fp32 tolerance (`rtol=1e-4, atol=1e-5`), while unmasked batch elements retain their prior state

### Requirement: Cross-backend parity and portable weight serialization
Both MLX and CUDA backends MUST implement `recurrent_mixer: "gdn2"` behind `ModelInterface` with identical portable `safetensors` weight keys and layouts, passing fp32 MLX-vs-CUDA parity (`rtol=1e-4, atol=1e-5`) across `forward`, `forward(..., seg_ids)`, `prefill`, and `step`, while keeping all portable modules above `src/model/interface.py` free of backend imports.

#### Scenario: MLX and CUDA produce matching fp32 outputs from shared portable weights
- **WHEN** portable `safetensors` weights for a `recurrent_mixer: "gdn2"` model are loaded into both MLX and CUDA backends
- **THEN** `forward`, `forward(..., seg_ids)`, `prefill`, and `step` agree within fp32 tolerance (`rtol=1e-4, atol=1e-5`) and round-trip identically in both directions

### Requirement: Matched-budget code-small-dense A/B ablation and benchmark record
A reproducible ablation harness MUST compare `recurrent_mixer: "mamba2"` vs `"gdn2"` on `config/code-small-dense.yaml`, reporting `src/eval/code_needle.py` retrieval accuracy, `src/eval/code_recall.py` recall metrics, held-out TypeScript validation BPB, and Apple Silicon prefill/decode throughput, with measured results and the MVP backbone recommendation recorded in `docs/benchmarks.md`.

#### Scenario: Ablation harness emits structured A/B comparison metrics
- **WHEN** the GDN-2 ablation harness is executed comparing `mamba2` vs `gdn2`
- **THEN** it outputs structured JSON and summary metrics for `code_needle`, `code_recall`, held-out validation BPB, and Apple Silicon throughput, and `docs/benchmarks.md` records the measured comparison and backbone decision

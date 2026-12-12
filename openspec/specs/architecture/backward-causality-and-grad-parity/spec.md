# Backward Causality And Grad Parity Specification

## Purpose

Enforces backward-pass numerical conformance across Gorgon's core neural blocks and hardware backends, guaranteeing strict causal Jacobian isolation, packed-sequence cross-document gradient isolation, per-parameter `grad_checkpoint` exactness, and fp32 CUDA-to-MLX parameter gradient parity behind a portable conformance harness.

## Requirements

### Requirement: Portable gradient conformance harness
A portable conformance module above the hardware seam MUST verify Jacobian causality, cross-document gradient isolation, and per-parameter gradient agreement using numpy arrays only, without importing any hardware backend library.

#### Scenario: Seam guard passes with portable gradient conformance module
- **WHEN** the portable seam import guard executes in a fresh Python interpreter
- **THEN** importing the gradient conformance module leaves `mlx`, `torch`, and `bitsandbytes` absent from `sys.modules`

#### Scenario: Anti-vacuity rejects zeroed or mismatched gradient graphs
- **WHEN** the harness evaluates an all-zero gradient array or two gradient dictionaries with differing parameter key sets
- **THEN** the harness fails the check and reports the violation rather than passing vacuously

### Requirement: Backward Jacobian causality across core blocks
For any scalar loss computed solely from logits at sequence position $t$, the input-embedding gradient $\partial L_t / \partial X$ MUST be identically zero at all future positions $> t$ and non-zero on causal positions $\le t$, with both `grad_checkpoint=False` and `grad_checkpoint=True`, across Mamba-2 SSD, Option C GDN-2, MLA, Engram, and MoE blocks on both CUDA and MLX backends.

#### Scenario: Future positions receive zero gradient on single-document sequences
- **WHEN** a loss is evaluated at probe position $t$ on a sequence of length $L$ across Mamba-2 SSD, GDN-2, MLA, Engram (with active residual projection), or MoE (interleaved or paired) on either CUDA or MLX
- **THEN** $\|\partial L_t / \partial X_{>t}\|_\infty = 0$ and $\|\partial L_t / \partial X_{\le t}\|_\infty > 0$ hold for both `grad_checkpoint=False` and `grad_checkpoint=True`

### Requirement: Cross-document backward gradient isolation under packed seg_ids
For packed multi-document sequences carrying `seg_ids`, a scalar loss computed solely over tokens belonging to document $A$ MUST produce identically zero input-embedding gradient on all tokens belonging to any other document $B \neq A$ and non-zero gradient on document $A$, with both `grad_checkpoint=False` and `grad_checkpoint=True`, across Mamba-2 SSD, Option C GDN-2, MLA, Engram, and MoE blocks on both CUDA and MLX backends.

#### Scenario: Packed document loss does not leak gradients across document boundaries
- **WHEN** multiple documents are packed into one sequence with `seg_ids` and a loss is differentiated solely over document $A$ across Mamba-2 SSD, GDN-2, MLA, Engram, or MoE on either CUDA or MLX
- **THEN** $\|\partial L_{\text{doc } A} / \partial X_{\text{doc } B}\|_\infty = 0$ for every $B \neq A$ and $\|\partial L_{\text{doc } A} / \partial X_{\text{doc } A}\|_\infty > 0$ hold for both `grad_checkpoint=False` and `grad_checkpoint=True`

### Requirement: Per-parameter gradient checkpointing exactness
Enabling `grad_checkpoint=True` MUST produce per-parameter gradients matching `grad_checkpoint=False` for every trainable parameter (not only scalar loss) in fp32 within conformance tolerance (`rtol=1e-4, atol=1e-5`) across Mamba-2 SSD, Option C GDN-2, MLA, Engram, and MoE blocks on both CUDA and MLX backends.

#### Scenario: Checkpointed and uncheckpointed parameter gradients agree elementwise
- **WHEN** identical weights and input batches (including packed `seg_ids`) are differentiated with `grad_checkpoint=True` and `grad_checkpoint=False` on CUDA or MLX in fp32
- **THEN** every trainable parameter's gradient tensor matches across both runs within `rtol=1e-4, atol=1e-5` with identical parameter keys and all finite values

### Requirement: Cross-backend CUDA and MLX backward gradient parity
Given identical portable `safetensors` weights and identical fp32 inputs, CUDA (CPU torch) and MLX MUST produce matching per-parameter gradients for every trainable parameter (accounting for canonical depthwise conv weight layout) within fp32 conformance tolerance (`rtol=1e-4, atol=1e-5`), enforced without skip markers when `MONICA_REQUIRE_BOTH_BACKENDS=1`.

#### Scenario: Core backbone parameter gradients agree between CUDA and MLX
- **WHEN** identical portable weights are loaded into CUDA and MLX models for Mamba-2 SSD, Hybrid+MLA, MoE, Engram, Paired GDN-2 + Gated GQA + MoE, and packed `seg_ids` with `grad_checkpoint=True`, and the same fp32 cross-entropy loss is differentiated
- **THEN** all trainable parameter gradients agree elementwise within `rtol=1e-4, atol=1e-5` after aligning depthwise conv weight axes, and the tests execute without skip markers under `MONICA_REQUIRE_BOTH_BACKENDS=1`

#### Scenario: Apple Silicon Metal fast-path toggle preserves backward gradient parity
- **WHEN** MLX training backward runs on Apple Silicon with Metal fast kernels enabled versus disabled via `MONICA_DISABLE_METAL_FAST`
- **THEN** per-parameter gradients agree within fp32 conformance tolerance (`rtol=1e-4, atol=1e-5`), and `SelectiveSSM.parallel` backward gradients match CUDA when torch is installed

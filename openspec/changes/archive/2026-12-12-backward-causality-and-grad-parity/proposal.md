# Proposal

## Why

Gorgon's existing Stage 1 conformance suite (`src/conformance/`, `tests/test_backend_parity.py`, `tests/test_doc_boundary_parity.py`) verifies **forward** numerical parity (`forward == step`, `prefill == decode`, packed `seg_ids` forward isolation, and MLX↔CUDA forward logits), but leaves the **backward pass** unguarded against silent future-token gradient leakage, cross-document gradient bleed under packed `seg_ids`, `grad_checkpoint=True` vs. `False` per-parameter gradient drift, and CUDA↔MLX backward gradient divergence. Closing these backward verification gaps (GitHub issue `#481`, `docs/design/23-model-verification-strategy.md` §3 Stage 1 & §4 Priority 1) is required before freezing the backbone and scaling up cloud pretraining runs.

## What Changes

- **New portable gradient conformance module (`src/conformance/grad_parity.py`)**: Add a numpy-only, backend-agnostic conformance harness (registered in `tests/test_import_guard.py::PORTABLE_MODULES`) providing:
  - `check_jacobian_causality`: verifies $\|\partial L_t / \partial X_{>t}\|_\infty = 0$ (zero future-token gradient leak) with anti-vacuity checks confirming non-zero causal gradients on $\le t$.
  - `check_cross_doc_grad_isolation`: verifies $\|\partial L_{\text{doc } A} / \partial X_{\text{doc } B}\|_\infty = 0$ across packed `seg_ids` document boundaries with anti-vacuity checks confirming non-zero within-document gradients.
  - `compare_param_grads`: verifies 1:1 parameter key set equality, shape alignment, finiteness, non-vacuity, and elementwise fp32 `np.allclose` parity (`rtol=1e-4, atol=1e-5`) across two gradient dictionaries.
- **Backward causality, cross-document isolation, and `grad_checkpoint` `p.grad` test suite (`tests/test_backward_causality.py`)**:
  - Jacobian backward causality and packed-`seg_ids` cross-document backward isolation across all 5 core architectural blocks — Mamba-2 SSD, Option C Phase-Rotated Trapezoidal GDN-2, MLA, Engram (with active `w_v` / `conv.bias`), and MoE (both interleaved and `block_mode="paired"`) — with both `grad_checkpoint=False` and `grad_checkpoint=True`, on both CUDA (CPU torch) and MLX.
  - Per-parameter `p.grad` exactness comparing `grad_checkpoint=True` vs. `grad_checkpoint=False` across every parameter (not just scalar loss) on both CUDA (CPU torch) and MLX.
- **Cross-backend CUDA↔MLX backward gradient parity (`tests/test_backend_parity.py`)**:
  - Extend `tests/test_backend_parity.py` and its `CROSS_BACKEND_TESTS` gate contract with fp32 CUDA↔MLX per-parameter `p.grad` parity tests covering Mamba-2 SSD, Hybrid+MLA, MoE, Engram, Paired GDN-2 + Gated GQA + MoE, and packed `seg_ids` with `grad_checkpoint=True`, plus a torch-self backward parity check for Linux `cuda-cpu`.
- **Apple Silicon Metal backward guard (`tests/test_metal_kernels.py`)**:
  - Add Apple Silicon tests verifying that `MONICA_DISABLE_METAL_FAST` does not alter MLX training backward `p.grad` and verifying `SelectiveSSM.parallel` backward `p.grad` agreement between MLX and CUDA (when torch is available).
- **Living documentation updates**:
  - Add `CONF-6` to `docs/feature-matrix.md` and `docs/test-plan.md`, and update `CONF-2` to record backward gradient parity coverage.

### Scope & Non-Goals

- **Affected GitHub issue**: `#481` (design reference: `docs/design/23-model-verification-strategy.md` §3 Stage 1 & §4 Priority 1).
- **In scope**: fp32 backward Jacobian causality, packed-`seg_ids` cross-doc backward isolation, per-parameter `grad_checkpoint` exactness, CUDA↔MLX fp32 backward `p.grad` parity across Mamba-2 SSD / GDN-2 / MLA / Engram / MoE / paired blocks, Apple Silicon Metal backward guard, portable seam guard registration, and living docs updates.
- **Non-goals**:
  - Multi-rank FSDP2 / EP distributed backward parity (tracked separately in `#480`).
  - Hypothesis fuzzing, `jaxtyping`/`beartype` annotations, or Python↔Swift tolerance schema work (tracked separately in `#482`).
  - Step-0 init health checks, $\mu$P/Wortsman sweeps, or mechanistic state-tracking synthetics (tracked in `#483`, `#484`).
  - Adding custom Metal VJP backward kernels to `src/model/metal_kernels.py` (training backward uses MLX generic ops; this change verifies that boundary and guards against regressions).
  - Low-precision (`bf16`/`fp16`) backward parity bands (conformance comparisons are fp32 at `rtol=1e-4, atol=1e-5`).

## Capabilities

### New Capabilities
- `architecture/backward-causality-and-grad-parity`: Portable backward conformance verification enforcing strict causal Jacobian isolation ($\|\partial L_t / \partial X_{>t}\| = 0$), packed-sequence cross-document gradient isolation ($\|\partial L_{\text{doc } A} / \partial X_{\text{doc } B}\| = 0$), per-parameter `grad_checkpoint` gradient exactness, and fp32 CUDA↔MLX backward `p.grad` parity across all core backbone mixers, attention, Engram, and MoE blocks.

### Modified Capabilities
<!-- None: existing forward conformance specs remain unchanged. -->

## Impact

- **Portable conformance layer**: Adds `src/conformance/grad_parity.py` (numpy-only) and registers it in `tests/test_import_guard.py::PORTABLE_MODULES`.
- **Test suites**: Adds `tests/test_backward_causality.py`; extends `tests/test_backend_parity.py` (including `CROSS_BACKEND_TESTS` enforced under `MONICA_REQUIRE_BOTH_BACKENDS=1`) and `tests/test_metal_kernels.py`.
- **Model backends**: No breaking API changes to `src/model/interface.py`, `src/model/cuda_backend.py`, or `src/model/mlx_backend.py` are expected unless a genuine backward causality, `seg_ids` gradient isolation, `grad_checkpoint`, or CUDA↔MLX gradient bug is uncovered and fixed during test execution.
- **Docs**: Updates `docs/feature-matrix.md` and `docs/test-plan.md`.

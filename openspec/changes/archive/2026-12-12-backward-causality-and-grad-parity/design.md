# Design

## Context

See [proposal.md](proposal.md) for motivation and scope (`#481`, `docs/design/23-model-verification-strategy.md` §3 Stage 1 & §4 Priority 1).

Both `CUDAMambaModel` (`src/model/cuda_backend.py`) and `MLXMambaModel` (`src/model/mlx_backend.py`) share:
- Identical parameter naming across `CUDAMambaModel.named_parameters()` and `tree_flatten(MLXMambaModel.parameters())`, with exactly one layout difference already canonicalized by `_portable_state_dict()`: depthwise `*.conv.weight` is `(out, 1, k)` in PyTorch vs. `(out, k, 1)` in MLX (`transpose(1, 2)` aligns them).
- Identical internal post-embedding entrypoints (`_run_layers(ids, h, seg)` followed by `_head(norm_f(h))`), allowing continuous input-embedding differentiation $\partial L / \partial h$ without altering `ModelInterface.forward`.
- Active `grad_checkpoint` wrapping (`torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` in `cuda_backend.py` and `mx.checkpoint` closures in `mlx_backend.py`) for both `layers` and `engram_blocks`.
- Inference-only fused Metal kernels in `src/model/metal_kernels.py` (`use_fused = return_state and is_metal_fast_available()` in `SelectiveSSM.parallel`), while training backward runs MLX generic autodiff ops.

## Goals / Non-Goals

**Goals:**
- Provide a single portable, numpy-only conformance module (`src/conformance/grad_parity.py`) enforcing Jacobian causality, packed-`seg_ids` cross-document gradient isolation, and per-parameter `p.grad` parity with explicit anti-vacuity checks.
- Cover all 5 core architectural families (Mamba-2 SSD, Option C GDN-2, MLA, Engram, MoE/paired) under both `grad_checkpoint=False` and `grad_checkpoint=True` across CUDA (CPU torch) and MLX in fp32.
- Integrate CUDA↔MLX backward parity directly into `tests/test_backend_parity.py::CROSS_BACKEND_TESTS` so `MONICA_REQUIRE_BOTH_BACKENDS=1` enforces it without silent skipping.

**Non-Goals:**
- Distributed FSDP2/EP backward parity (`#480`), Hypothesis/jaxtyping (`#482`), or Metal VJP kernel authoring.
- Modifying `ModelInterface` public signatures unless a genuine backend defect requires a targeted internal fix.

## Architecture & Data Flow

```mermaid
flowchart TB
    subgraph Portable["Portable Conformance Seam (numpy-only, no torch/mlx)"]
        GP["src/conformance/grad_parity.py<br/>check_jacobian_causality<br/>check_cross_doc_grad_isolation<br/>compare_param_grads"]
        IG["tests/test_import_guard.py<br/>PORTABLE_MODULES"]
        GP -. "verified by" .-> IG
    end

    subgraph Backends["Backend Adapters (in tests/)"]
        CA["CUDA / CPU Torch Adapter<br/>grad w.r.t. h via autograd.grad<br/>p.grad + .conv.weight.transpose(1,2)"]
        MA["MLX Adapter<br/>mx.grad w.r.t. h<br/>mx.value_and_grad + tree_flatten"]
    end

    subgraph Suites["Verification Suites"]
        T1["tests/test_backward_causality.py<br/>Causality + Cross-Doc + grad_checkpoint<br/>(Mamba-2, GDN-2, MLA, Engram, MoE/Paired)"]
        T2["tests/test_backend_parity.py<br/>CROSS_BACKEND_TESTS<br/>CUDA <-> MLX fp32 p.grad parity"]
        T3["tests/test_metal_kernels.py<br/>Apple Silicon Metal toggle + SSM grad guard"]
    end

    CA --> GP
    MA --> GP
    T1 --> CA & MA
    T2 --> CA & MA
    T3 --> MA & CA
```

## Decisions

### 1. Portable `src/conformance/grad_parity.py` with callback/array interface
- **Decision**: Place all assertion and reporting logic in `src/conformance/grad_parity.py` using only `numpy` and standard library types, taking precomputed numpy arrays or callables returning numpy arrays (matching `src/conformance/backend_parity.py`), and register `"src.conformance.grad_parity"` in `tests/test_import_guard.py::PORTABLE_MODULES`.
- **Rationale**: Preserves the single hardware seam invariant (no `torch`/`mlx` imports above `src/model/interface.py`) and lets both Linux `cuda-cpu` and macOS `parity-macos` reuse identical diagnostics and anti-vacuity checks.
- **Alternatives considered**: Putting assertions directly inside `tests/` (duplicates reporting logic and skips reusable conformance API); importing `torch`/`mlx` lazily inside `src/conformance/` (violates `test_import_guard.py`).

### 2. Continuous input-embedding differentiation via `_run_layers` + `_head(norm_f(.))`
- **Decision**: Compute $\partial L_t / \partial h$ and $\partial L_{\text{doc } A} / \partial h$ with respect to the post-embedding hidden state $h \in \mathbb{R}^{B \times L \times d_{\text{model}}}$ fed into `model._run_layers(ids, h, seg)` and `model._head(model.norm_f(.))`.
- **Rationale**: Token IDs are discrete integers; differentiating with respect to $h = \text{embedding}(\text{ids})$ measures the exact Jacobian through every layer (Mamba-2 SSD, GDN-2, MLA, Engram conv/gate, MoE router/experts) and `grad_checkpoint` boundary without changing `ModelInterface.forward`. For Engram (`use_engram=True`), `ids` and `seg` remain passed to `_run_layers` for hash index lookup while `w_v.weight` and `conv.bias` are perturbed non-zero (mirroring `test_backend_parity_engram`) so Engram's residual branch carries live gradients.
- **Alternatives considered**: Adding a new `forward_from_embeddings` method to `ModelInterface` (unnecessary public API surface expansion when both backends already share `_run_layers` and `_head`).

### 3. Exact zero tolerance for causality/isolation vs. fp32 conformance tolerance for `p.grad` parity
- **Decision**:
  - Assert `max_leak == 0.0` (exact `atol=0.0`) for $\|\partial L_t / \partial X_{>t}\|_\infty$ and $\|\partial L_{\text{doc } A} / \partial X_{\text{doc } B}\|_\infty$, paired with anti-vacuity `max_causal > 0.0` / `max_in_doc > 0.0`.
  - Assert `rtol=1e-4, atol=1e-5` (from `src/conformance/tolerances.py::PARITY_TOLERANCES["fp32"]`) for `grad_checkpoint=True` vs. `False` `p.grad` exactness and CUDA↔MLX `p.grad` parity.
- **Rationale**: Causal masks and `seg_ids` resets multiply future / cross-doc paths by exact zero; any non-zero gradient is a genuine leak. Recomputed checkpoint activations and cross-backend GEMM/scan reduction orders differ only by fp32 floating-point accumulation rounding, which is bounded by the standard `1e-4 / 1e-5` fp32 conformance contract.

### 4. Canonicalizing parameter gradients across CUDA and MLX
- **Decision**: Extract CUDA gradients from `model.named_parameters()` (replacing `None` with `np.zeros_like` only if an unrouted MoE expert received zero tokens, while verifying non-zero grads on active params) and transpose `*.conv.weight` gradients with `.transpose(1, 2)` to match MLX `(out, k, 1)` layout. Extract MLX gradients via `tree_flatten(grads)` from `nn.value_and_grad(model, loss_fn)`.
- **Rationale**: Mirrors `_portable_state_dict()` 1:1 so every parameter key matches across all configs (`toy.yaml`, `toy-hybrid.yaml`, `toy-moe.yaml`, MLA, Engram, and `block_mode="paired"` with `recurrent_mixer="gdn2"`).

### 5. Apple Silicon Metal backward guard in `tests/test_metal_kernels.py`
- **Decision**: Test that toggling `MONICA_DISABLE_METAL_FAST` leaves MLX training backward `p.grad` invariant within fp32 tolerance, and compare `SelectiveSSM.parallel` backward `p.grad` against CUDA/torch (skipping only the torch half if torch is absent).
- **Rationale**: `SelectiveSSM.parallel` intentionally disables `fused_chunked_ssd_scan` during training (`return_state=False`) because `mx.fast.metal_kernel` has no VJP. This test guards that boundary today and will automatically verify gradient correctness if a Metal VJP is ever added.

## Risks / Trade-offs

- **[Risk] Uncovering a genuine backward causality or `seg_ids` gradient leak in an existing block (e.g., Engram conv, GDN-2 trapezoidal lag, or `grad_checkpoint` with `seg_ids`)** → Mitigation: Any real leak discovered when running the new tests is fixed directly in `src/model/cuda_backend.py` / `src/model/mlx_backend.py` in the same branch, keeping forward parity green.
- **[Risk] MoE near-tie router selection causing different top-k routing between CUDA and MLX in fp32** → Mitigation: Use fixed seeds and small toy configs (matching `tests/test_backend_parity.py`'s existing MoE tests) and verify forward logits agree before comparing backward `p.grad`; if a seed lands on a router tie, choose a seed with clear routing margin (standard `route_margin_min("fp32")` practice).
- **[Risk] Wall-clock budget on `parity-macos` CI job (`test_ci_macos_budget.py`)** → Mitigation: Keep backward parity configs at compact toy dimensions (`d_model=64`, `n_layers=2..4`, `B=2`, `L=16..24`, `chunk_size=8`) so the entire new test suite completes in a few seconds on CPU/Apple Silicon.

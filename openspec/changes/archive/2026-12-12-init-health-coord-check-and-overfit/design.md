# Design

## Context

See `proposal.md` for motivation and scope (`#483`, `docs/design/23-model-verification-strategy.md` §3 Stage 2).

Key existing repository constraints shaping this design:
- **Single hardware seam**: Portable code in `src/conformance/` must never import `mlx`, `torch`, or `bitsandbytes`, and every portable module must be registered in `tests/test_import_guard.py::PORTABLE_MODULES`.
- **Existing backend instrumentation**:
  - `CUDAMambaModel` (`src/model/cuda_backend.py`) already implements `attention_blocks()`, `set_qk_clip_tracking(flag)`, `pop_attention_max_logits()`, `set_moe_load_counting(flag)`, and `pop_moe_routing_stats()`.
  - `MLXMambaModel` (`src/model/mlx_backend.py`) already implements `set_moe_load_counting(flag)` and `pop_moe_routing_stats()`, but does not yet expose `attention_blocks()`, `set_qk_clip_tracking(flag)`, or `pop_attention_max_logits()`.
  - `src/model/backend.py::get_backend(name)` provides a portable factory for `model_cls`, `make_optimizer`, `make_train_step`, `seed`, and `to_numpy`.
- **CI workflow contracts**: `.github/workflows/ci.yml` runs `portable`, `smoke-linux`, and `cuda-cpu` on every PR (`ubuntu-latest`). `tests/test_workflow_triggers.py` pins the job set and trigger matrix; `tests/test_ci_macos_budget.py` parses `cuda-cpu`'s pytest path arguments. Appending `tests/test_init_health.py` to `cuda-cpu`'s pytest command keeps all workflow contracts green without adding jobs or slowing macOS PR paths.

## Architecture Overview

```mermaid
flowchart TD
    subgraph Portable["Above the Seam (NumPy + stdlib only)"]
        IH["src/conformance/init_health.py<br/>check_step0_loss / check_activation_rms /<br/>check_step0_grads / check_moe_router_entropy /<br/>check_dt_bias_timescales /<br/>compute_grad_spike_score / compute_moe_load_cv /<br/>format_*_table"]
        CC["scripts/coord_check.py<br/>CLI + run_width_sweep + run_lr_sweep"]
        CC --> IH
        CC --> BF["src/model/backend.py::get_backend"]
    end

    subgraph Backends["Below the Seam"]
        CUDA["src/model/cuda_backend.py<br/>PyTorch forward hooks +<br/>existing set_qk_clip_tracking / pop_attention_max_logits"]
        MLX["src/model/mlx_backend.py<br/>layer-by-layer RMS helper +<br/>opt-in set_qk_clip_tracking / pop_attention_max_logits"]
    end

    BF --> CUDA
    BF --> MLX

    subgraph Tests["CI Verification (tests/test_init_health.py)"]
        T1["Portable Harness Self-Tests<br/>(ci.yml: portable)"]
        T2["Step-0 Health + CUDA dt_bias +<br/>Overfit-One-Batch + Coord-Check<br/>(ci.yml: cuda-cpu & macOS MLX)"]
    end

    T1 --> IH
    T2 --> IH
    T2 --> CC
    T2 --> CUDA
    T2 --> MLX
```

## Goals / Non-Goals

**Goals:**
- Provide reusable, backend-agnostic Stage 2 health & stability primitives in `src/conformance/init_health.py`.
- Keep all normal training and inference hot paths zero-overhead when diagnostic tracking is disabled.
- Make `scripts/coord_check.py` run cleanly on both CPU/GPU PyTorch (`--backend cuda`) and Apple Silicon MLX (`--backend mlx` / `--backend auto`), scaling width configs safely without tripping `MambaConfig.validate()` head-divisibility errors.
- Keep `tests/test_init_health.py` fast (< 15s total on CPU torch) while exercising every active architecture toggle (`mamba2`, `gdn2`, `use_mla`, `moe_every`, `use_engram`, `mtp_depth > 0`).

**Non-Goals:**
- Changing `ModelInterface` abstract methods in `src/model/interface.py` (all diagnostic hooks are opt-in helpers outside the required inference contract).
- Changing learning rates, optimizer defaults, or general model weight-initialization recipes (with the sole exception of the `CUDAMambaModel.embedding.weight` init parity bug uncovered by Stage 2 step-0 verification; see Decision 7).

## Decisions

### 1. Portable Conformance Module (`src/conformance/init_health.py`)
- **Decision**: Put all threshold checks, telemetry math, and table formatters in `src/conformance/init_health.py` using pure NumPy + stdlib, mirroring `src/conformance/grad_parity.py`.
- **Rationale**: Keeps verification logic single-sourced across tests and `scripts/coord_check.py`, allows fast zero-backend unit testing in `ci.yml`'s `portable` job, and satisfies `tests/test_import_guard.py`.
- **API surface**:
  - `check_step0_loss(loss, vocab_size, *, rtol=0.25, atol=0.5, context="") -> dict`: checks finiteness and `|loss - ln(V)| <= max(atol, rtol * ln(V))`.
  - `check_activation_rms(layer_rms, *, min_rms=1e-3, max_rms=1e2, context="") -> dict`: rejects empty mapping (anti-vacuity), non-finite values, or RMS outside `[min_rms, max_rms]`.
  - `check_step0_grads(grads, *, min_nonzero_fraction=0.5, context="") -> dict`: rejects empty dict, non-finite grads, zero global norm, or fewer than `min_nonzero_fraction` parameters with non-zero gradients.
  - `check_moe_router_entropy(entropies, n_experts, *, min_ratio=0.75, context="") -> dict`: rejects empty list, `n_experts < 2`, non-finite values, or entropy `< min_ratio * ln(E)` or `> ln(E) + 1e-4`.
  - `check_dt_bias_timescales(bias, *, n_heads, dt_min, dt_max, dt_init_floor, context="") -> dict`: verifies shape `(n_heads,)`, `softplus(bias)` positivity and bounds `[max(dt_init_floor, dt_min), dt_max]` (within `1e-4`), and `inv_softplus(softplus(bias))` reconstruction `< 1e-4`.
  - `compute_grad_spike_score(grad_norms) -> float`: returns `inf` if any entry is non-finite, `0.0` if no positive finite entries, else `max(finite) / median(positive_finite)` (OLMo 2 spike ratio).
  - `compute_moe_load_cv(loads) -> Optional[float]`: computes `max_layer(std(c) / mean(c))` across MoE layers with positive total load; returns `None` if `loads` is empty or all layers have zero load (BLIND rule).
  - `format_width_sweep_table(rows) -> str` and `format_lr_sweep_table(rows) -> str`: fixed-width Markdown/ASCII tables.
- **Alternative considered**: Embedding checks directly in `tests/test_init_health.py` and duplicating telemetry math in `scripts/coord_check.py`. Rejected because it violates DRY and leaves threshold logic untested on the `portable` job.

### 2. Per-Module Activation RMS Collection Across Backends
- **Decision**: Implement a backend-dispatched helper in `scripts/coord_check.py` (also imported by `tests/test_init_health.py`):
  - For PyTorch (`CUDAMambaModel`): attach temporary `register_forward_hook` callbacks on `model.embedding`, each `model.layers[i]`, `model.norm_f`, run a forward pass under `torch.no_grad()`, record `sqrt(mean(x.float()^2))` for each output tensor plus final `logits`, and remove all hooks in a `finally` block.
  - For MLX (`MLXMambaModel`): run an explicit no-grad layer trace stepping `h = model.embedding(ids)`, applying any Engram block at layer `i` + `layer(h)` for `i, layer in enumerate(model.layers)`, `h = model.norm_f(h)`, and `logits = model._head(h)`, recording `sqrt(mean(x.astype(float32)^2))` at each stage.
- **Rationale**: Zero changes to `ModelInterface` or forward hot paths; works identically for `MambaBlock`, `GDN2Block`, `AttentionBlock`, `MoEBlock`, and `PairedBlock`.

### 3. Opt-In MLX Attention Max-Logit Tracking (`src/model/mlx_backend.py`)
- **Decision**: Mirror `CUDAMambaModel`'s `set_qk_clip_tracking(flag)` and `pop_attention_max_logits()` on `MLXMambaModel` and `AttentionBlock` (`_track_qk_max: bool = False`, `_qk_max_logits: Optional[Array] = None`). Inside `AttentionBlock._forward_seq_mla` and `AttentionBlock.forward_seq`, when `self._track_qk_max` is `True`, record `mx.max(mx.stop_gradient(scores), axis=(0, 2, 3))` (accumulating via `mx.maximum` across micro-batches).
- **Rationale**: `AttentionBlock` in `mlx_backend.py` already materializes masked `scores` in fp32, so recording `max` when `_track_qk_max=True` is ~15 lines with zero cost when disabled (`False` by default) and gives `scripts/coord_check.py` full parity for $S_{\max}^h$ on Apple Silicon.

### 4. Width Scaling Helper in `scripts/coord_check.py`
- **Decision**: Provide `scale_config_width(cfg: MambaConfig, width: int) -> MambaConfig` that copies `cfg` with `d_model=width`, and adjusts dependent head dimensions only when needed to maintain `MambaConfig.validate()` invariants:
  - `head_dim`: largest power-of-two `<= cfg.head_dim` that divides `width * cfg.expand`.
  - `n_attn_heads` / `n_kv_heads`: when attention is enabled, adjust `n_attn_heads` (if `width % n_attn_heads != 0` or `n_attn_heads is None`) to a divisor of `width` preserving `n_kv_heads` divisibility; adjust `mla_latent_dim` / `mla_rope_dim` if MLA is enabled and `mla_rope_dim` exceeds `attn_head_dim`.
  - `gdn_head_dim` / `gdn_n_heads`: when `recurrent_mixer == "gdn2"`, ensure `gdn_head_dim` is even and divides `width` (or `gdn_n_heads * gdn_head_dim == width`).
  - Call `scaled.validate()` before returning.
- **Rationale**: Allows `--widths 32,64,128` to work out of the box against `config/toy.yaml`, `config/toy-hybrid.yaml`, `config/toy-moe.yaml`, and custom configs without manual YAML editing.

### 5. Fast Overfit-One-Batch Gate Configuration Matrix
- **Decision**: Use a compact deterministic toy geometry (`d_model=32, n_layers=2, d_state=8, expand=2, head_dim=16, vocab_size=64, seq_len=16, batch_size=2, precision="fp32"`) with AdamW (`lr=1e-2`, `grad_clip=1.0`, `steps=30`) across all 6 toggle variants:
  1. `mamba2`: baseline `recurrent_mixer="mamba2"`
  2. `gdn2`: `recurrent_mixer="gdn2", gdn_head_dim=16, gdn_n_heads=2`
  3. `use_mla`: `attn_every=2, n_attn_heads=2, use_mla=True, mla_latent_dim=16, mla_rope_dim=8`
  4. `moe_every`: `moe_every=2, n_experts=4, top_k=2`
  5. `use_engram`: `use_engram=True, engram_layers=[0], engram_orders=[2, 3], engram_n_heads=2, engram_head_dim=8, engram_table_size=127`
  6. `mtp_depth > 0`: `mtp_depth=2, mtp_loss_weight=0.3`
- **Rationale**: Each toggle executes in < 1s on CPU torch and MLX, exercises the real `make_train_step` closure (including `forward_with_mtp` for `mtp_depth > 0` and Engram LR scaling in `make_optimizer`), and reliably drops loss well below `0.5 * loss_0`.

### 6. CI Integration
- **Decision**:
  - Register `"src.conformance.init_health"` in `tests/test_import_guard.py::PORTABLE_MODULES`.
  - Append `tests/test_init_health.py` to the `cuda-cpu` job's `pytest` command in `.github/workflows/ci.yml`:
    `pytest -q -rs tests/test_cuda_*.py tests/test_backend_parity.py tests/test_backward_causality.py tests/test_init_health.py`
  - Portable tests in `tests/test_init_health.py` also run automatically in `ci.yml`'s `portable` job (where `HAVE_TORCH` and `HAVE_MLX` are `False`, cleanly skipping backend-parametrized tests while running all portable harness self-tests).
  - MLX-parametrized tests run automatically on macOS (`full-macos` in `scheduled-parity.yml` and local Apple Silicon dev runs).

### 7. `CUDAMambaModel.embedding.weight` Init Parity Fix (`src/model/cuda_backend.py`)
- **Decision**: Initialize `CUDAMambaModel.embedding.weight` with `N(0, 1/sqrt(d_model))` (`nn.init.normal_(self.embedding.weight, mean=0.0, std=1.0 / math.sqrt(config.d_model))`), matching MLX `nn.Embedding`'s default initialization.
- **Rationale**: Stage 2 step-0 loss verification immediately surfaced a real initialization bug on PyTorch/CUDA: PyTorch's default `nn.Embedding` `N(0, 1)` init blew up tied-embedding logits by `O(d_model)` at step 0 (`loss_0 >> ln(V)`), whereas MLX `nn.Embedding` uses `N(0, 1/sqrt(d_model))`. Aligning CUDA to `N(0, 1/sqrt(d_model))` restores step-0 loss health (`loss_0 ≈ ln(V)`) and cross-backend init parity without affecting checkpoint loading or optimizer defaults.

## Risks / Trade-offs

- **[Risk] Overfit-one-batch flakiness at tiny scale for sparse MoE or Engram** → Mitigation: Use fixed seeds (`seed=0`), deterministic non-degenerate token batches, fp32 precision, and a clear convergence margin (`final_loss < 0.5 * step0_loss`, finite throughout).
- **[Risk] `MambaConfig` validation mismatch when sweeping arbitrary widths in `scripts/coord_check.py`** → Mitigation: Centralize `scale_config_width()` with explicit `scaled.validate()` and test it across `toy.yaml`, `toy-hybrid.yaml`, `toy-moe.yaml`, and GDN-2/MLA variants.
- **[Risk] High-LR sweep producing NaN/Inf on extreme LRs (intentional in Wortsman sweep)** → Mitigation: Catch non-finite loss/grad-norm cleanly per LR trial, record `diverged=True` and `grad_spike_score=inf`, and continue remaining LRs so the sweep table always completes.
- **[Risk] `cuda-cpu` CI runtime growth** → Mitigation: Keep toy geometries tiny (`d_model=32..64, seq_len=16..32, steps=5..30`) so the entire `tests/test_init_health.py` file completes in well under 15 seconds on CPU torch.

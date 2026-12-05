# Design

## Context

See [proposal.md](proposal.md) for motivation and affected GitHub issues (`#457`, `#458`, `#459`).

Gorgon enforces a strict single hardware seam (`src/model/interface.py` + `tests/test_import_guard.py::PORTABLE_MODULES`):
- Portable modules (`src/model/blocks.py`, `src/train/moe_balance.py`, `src/train/upcycle.py`, `scripts/upcycle.py`) MUST NEVER import `torch` or `mlx`.
- CUDA/PyTorch-specific modules (`src/model/cuda_muon.py`, `src/model/cuda_backend.py`, `src/model/cuda_train_step.py`, `src/model/backend.py`) live below the seam and handle PyTorch tensors, FSDP2 `DTensor`s, and hybrid attention layers.

All three upgrades must preserve backward compatibility when their new config/CLI flags are at their defaults (`qk_clip_threshold=None`, `muon_weight_decay=0.0`, `muon_rms_scale=False`, `moe_balance_mode="sign"`, `drop_reinit_frac=0.0`) so existing configs, checkpoints, and smoke/parity tests remain green.

## Goals / Non-Goals

**Goals:**
- Upgrade `src/model/cuda_muon.py` to Polar Express BF16-safe polynomial orthogonalization, decoupled weight decay, shape-invariant RMS update-norm scaling, and optional MuonClip `QK-clip` on hybrid attention layers (`#457`).
- Guarantee global-batch MoE expert load aggregation + distributed reduction before bias updates, and add `"quantile"` and `"pid"` modes to `src/train/moe_balance.py` and `MambaConfig` (`#458`).
- Add deterministic per-expert Drop-Upcycling (`--drop-reinit-frac`) to `src/train/upcycle.py` and `scripts/upcycle.py` while preserving shared experts and byte-identical `0.0` behavior (`#459`).

**Non-Goals:**
- Implementing Muon/MuonClip on MLX (`src/model/mlx_backend.py`).
- Modifying `is_muon_param` classification rules or adding auxiliary MoE load-balancing losses to the training objective.
- Implementing P0.1 (GSPO/DAPO) or P1 upgrades (Engram, Quamba2/MambaQuant, Soft-MTP).

## Architecture Overview

```mermaid
flowchart TB
    subgraph Portable["Portable Layer (Zero torch/mlx imports)"]
        CFG["src/model/blocks.py<br/>MambaConfig flags + validate()"]
        BAL["src/train/moe_balance.py<br/>MoEBalancer (sign | quantile | pid)<br/>accumulate() + flush_and_update()"]
        UPC["src/train/upcycle.py + scripts/upcycle.py<br/>upcycle_dense_to_moe(drop_reinit_frac)"]
    end

    subgraph CUDA["CUDA / PyTorch Backend (Below Seam)"]
        MUON["src/model/cuda_muon.py<br/>_polar_express() + Muon(wd, rms_scale)<br/>apply_qk_clip()"]
        ATTN["src/model/cuda_backend.py<br/>AttentionBlock max-logit tracking<br/>pop_attention_max_logits()"]
        STEP["src/model/cuda_train_step.py<br/>_accumulate_and_step()"]
        FACT["src/model/backend.py + scripts/train_dist.py<br/>Optimizer factory wiring"]
    end

    CFG --> FACT
    CFG --> BAL
    CFG --> UPC
    FACT --> MUON
    STEP --> MUON
    STEP --> ATTN
    STEP -->|"global-batch loads<br/>(+ load_reduce all_reduce)"| BAL
    BAL -->|"updated router biases"| STEP
```

## Decisions

### Decision 1: Polar Express Coefficients & Decoupled Weight Decay / RMS Scaling (`#457`)
- **Files:** `src/model/cuda_muon.py`, `src/model/blocks.py`, `src/model/backend.py`, `scripts/train_dist.py`
- **Config flags on `MambaConfig`:**
  - `muon_weight_decay: float = 0.0` (validated `>= 0.0`)
  - `muon_rms_scale: bool = False` (when `True`, applies Moonlight RMS scaling `0.2 * sqrt(max(m, n))`; when `False`, preserves existing `sqrt(max(1.0, m / n))` so existing `test_cuda_muon.py` assertions remain unchanged)
  - `qk_clip_threshold: Optional[float] = None` (validated `> 0.0` when not `None`)
- **Orthogonalization:** Replace the fixed quintic coefficients `(3.4445, -4.7750, 2.0315)` in `_newton_schulz5` with the Polar Express (`arXiv:2505.16932`) minimax-optimal per-iteration `(a_t, b_t, c_t)` schedule (precomputed with BF16 safety cushion `1.01` so spectral radius stays bounded under low-precision rounding). Expose `_polar_express(G, steps=5)` as the primary function and keep `_newton_schulz5` delegating to `_polar_express` (plus `_newton_schulz5_fixed` for direct BF16 accuracy comparison tests). Computation runs in `fp32` (matching the existing bit-exact resume contract) and casts back to `G.dtype`; BF16 input/output accuracy is tested explicitly.
- **Decoupled weight decay:** Inside `Muon.step()`, apply `p.mul_(1.0 - eff_lr * weight_decay)` before `p.add_(update, alpha=-eff_lr * scale)` whenever `weight_decay > 0.0`. Works identically on `DTensor`s without extra collectives.
- **Alternative considered:** Switching `muon_rms_scale` to `True` unconditionally. Rejected because existing `test_cuda_muon.py::test_effective_lr_is_group_lr_times_lr_scale` pins `max(1.0, m / n) ** 0.5`; making `muon_rms_scale` an explicit config flag preserves backward compatibility while enabling Moonlight scaling for new configs.

### Decision 2: Opt-in Attention Max-Logit Tracking & MuonClip `QK-clip` (`#457`)
- **Files:** `src/model/cuda_backend.py`, `src/model/cuda_muon.py`, `src/model/cuda_train_step.py`
- **Mechanism:**
  1. `AttentionBlock` adds an opt-in `_track_qk_max: bool = False` attribute and `_qk_max_logits: Optional[torch.Tensor]` buffer (shape `(H,)`). `CUDAMambaModel.set_qk_clip_tracking(enabled: bool)` toggles it on all attention blocks (enabled automatically when `config.qk_clip_threshold is not None` during training, disabled by default for zero inference overhead).
  2. During `AttentionBlock.forward_seq`, when `_track_qk_max` is `True` and `self.training`, compute per-head max pre-softmax causal logit under `torch.no_grad()` and update `_qk_max_logits = torch.maximum(_qk_max_logits, head_max)` across micro-batches.
  3. After `optimizer.step()` in `cuda_train_step._accumulate_and_step()`, if `qk_clip_threshold` is set, call `model.pop_attention_max_logits()`. If `torch.distributed.is_initialized()`, `all_reduce(..., op=ReduceOp.MAX)` across ranks so all ranks apply identical clipping factors.
  4. `apply_qk_clip(model, max_logits_per_layer, threshold)` iterates over hybrid `AttentionBlock` layers; for any head `h` with `s_max > threshold`, sets `gamma = threshold / s_max` and rescales under `torch.no_grad()`:
     - Standard MHA (`qkv_proj`): Q slice `[h*Dh:(h+1)*Dh]` and K slice `[H*Dh + h*Dh : H*Dh + (h+1)*Dh]` each by `sqrt(gamma)`.
     - MLA (`use_mla=True`): `q_proj` slice `[h*Dh:(h+1)*Dh]` and `w_uk` slice `[h*Dh:(h+1)*Dh]` by `sqrt(gamma)`, and `q_rope_proj` slice `[h*dr:(h+1)*dr]` by `gamma` (leaving shared `w_kr` untouched so non-exceeding heads are unaffected).
- **Alternative considered:** Computing QK norms statically from weight spectral norms. Rejected because MuonClip (`arXiv:2507.20534`) specifically relies on actual data-dependent max pre-softmax logits per head to avoid over-clipping well-behaved heads.

### Decision 3: Global-Batch Accumulation + Quantile & PID MoE Balancing (`#458`)
- **Files:** `src/model/blocks.py`, `src/train/moe_balance.py`, `src/model/cuda_train_step.py`, `src/model/mlx_train_step.py`
- **Config flags on `MambaConfig`:**
  - `moe_balance_mode: str = "sign"` (validated in `("sign", "quantile", "pid")`)
  - `moe_balance_ki: float = 0.1` (validated `>= 0.0`, used when `moe_balance_mode == "pid"`)
  - `moe_balance_kd: float = 0.05` (validated `>= 0.0`, used when `moe_balance_mode == "pid"`)
- **Global-batch flow:**
  ```mermaid
  sequenceDiagram
      participant Loop as _accumulate_and_step
      participant Model as Model MoE Layers
      participant Dist as load_reduce (all_reduce)
      participant Bal as MoEBalancer

      loop Each micro-batch in global batch
          Loop->>Model: forward() + backward()
          Note over Model: Accumulates per-expert token counts
      end
      Loop->>Model: pop_moe_routing_stats()
      Model-->>Loop: micro-batch-summed local loads
      opt Distributed FSDP2/EP
          Loop->>Dist: load_reduce(loads)
          Dist-->>Loop: global-batch summed loads
      end
      Loop->>Bal: update(loads) [sign | quantile | pid]
      Bal-->>Loop: updated biases()
      Loop->>Model: set_moe_biases(biases)
  ```
- **Portable accumulator API:** Add `MoEBalancer.accumulate(micro_loads)` and `MoEBalancer.flush_and_update(load_reduce=None)` so both backend-accumulated loops (`cuda_train_step.py`, `mlx_train_step.py`) and portable callers/tests that pass micro-batch counts explicitly can accumulate across a global batch before applying a single bias update.
- **Mode math (pure Python, zero backend imports):**
  - `"sign"`: `layer_bias[i] += rate * sign(mean - load_i)` (exact existing code path).
  - `"quantile"`: Given `total = sum(layer_loads) > 0`, compute normalized fractions `f_i = load_i / total`, target uniform fraction `target = 1.0 / E`, and sorted empirical quantile rank `q_i` of `f_i`. Compute exact quantile margin `delta_i = target - f_i` scaled by `E` (clamped to `[-1.0, 1.0]`) so bias adjustment is smooth and proportional to quantile deficit rather than discontinuous `±1` chattering.
  - `"pid"`: Compute normalized error `e_i = (mean - load_i) / mean` (when `mean > 0`). Update integral `I_i = clamp(I_i + e_i, -10.0, 10.0)` (anti-windup) and derivative `D_i = e_i - prev_e_i`. Update `layer_bias[i] += rate * (e_i + ki * I_i + kd * D_i)` and store `prev_e_i = e_i`. Persist `integral` and `prev_error` in `state_dict()` / `load_state_dict()` with defensive zero-initialization if absent in legacy checkpoints.

### Decision 4: Deterministic Drop-Upcycling Partial FFN Re-Initialization (`#459`)
- **Files:** `src/train/upcycle.py`, `scripts/upcycle.py`
- **Parameters & CLI:**
  - `upcycle_dense_to_moe(..., drop_reinit_frac: float = 0.0)`
  - `upcycle_manifest(..., drop_reinit_frac: float = 0.0)`
  - `scripts/upcycle.py --drop-reinit-frac <float>` (default `0.0`)
- **Mechanism:**
  - Validate `0.0 <= drop_reinit_frac <= 1.0` (raise `UpcycleError` on invalid value, checked before loading weights in `scripts/upcycle.py`).
  - When `drop_reinit_frac == 0.0`: skip the drop-reinit block completely so zero extra RNG draws occur and output tensors are byte-identical to pre-#459 upcycling.
  - When `drop_reinit_frac > 0.0`: for each MoE layer `i` and routed expert `j in 0..n_experts-1`, create an isolated `np.random.default_rng(np.random.SeedSequence([seed, i, j]))`. Sample `k = max(1, int(round(drop_reinit_frac * d_ff)))` distinct neuron indices from `0..d_ff-1` (without replacement). Re-initialize:
    - `experts.{j}.gate.weight[idx, :]` ~ `U(-1/sqrt(d_model), +1/sqrt(d_model))` (in source dtype)
    - `experts.{j}.up.weight[idx, :]` ~ `U(-1/sqrt(d_model), +1/sqrt(d_model))`
    - `experts.{j}.down.weight[:, idx]` ~ `U(-1/sqrt(d_ff), +1/sqrt(d_ff))`
  - Shared experts (`shared_experts.*`) are never modified by `drop_reinit_frac`.

## Risks / Trade-offs

- **[Risk] `QK-clip` logit tracking materializes an `(B, H, L, L)` matrix during training when enabled** → Mitigation: Tracking is strictly opt-in (`qk_clip_threshold is not None`), runs under `torch.no_grad()`, and only computes per-head max logits (can be chunked along sequence dim `L` for long contexts so peak memory stays bounded).
- **[Risk] Polar Express coefficients change Muon step trajectories relative to fixed NS-5** → Mitigation: All existing `test_cuda_muon.py` tests check singular-value band and exact resume consistency against the active orthogonalizer; bit-exact resume is preserved by keeping the iteration deterministic in `fp32`.
- **[Risk] PID integral windup during prolonged domain-skewed batches** → Mitigation: Clamp the per-expert integral accumulator (`[-10.0, 10.0]`) and normalize error by `mean` so updates remain bounded regardless of batch size.
- **[Risk] Portable import seam violation** → Mitigation: Keep all `MambaConfig`, `MoEBalancer`, and `upcycle_dense_to_moe` changes pure Python/NumPy and verify with `tests/test_import_guard.py`.

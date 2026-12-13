# Design

## Context

See `proposal.md` for motivation and scope (`#491`, `docs/design/24-architecture-research-review.md`, `docs/design/21-p0-p1-training-and-quantization-upgrades.md`).

Today, Gorgon enforces a single hardware seam (`src/model/interface.py`):
- `src/train/moe_balance.py` and `src/train/loop.py` are strictly portable Python modules (enforced by `tests/test_import_guard.py::PORTABLE_MODULES`) that never import `mlx`, `torch`, or `bitsandbytes`.
- `src/model/blocks.py` (`MambaConfig`) is the single source of truth for model/balancing config flags (`moe_balance_rate`, `moe_balance_mode`, `moe_balance_ki`, `moe_balance_kd`).
- Both `CUDAMambaModel` (`src/model/cuda_backend.py`) and `MLXMambaModel` (`src/model/mlx_backend.py`) compute FP32 router logits (`probs = softmax(logits)`), apply `route_bias` strictly to top-$k$ selection (never to gate weights), accumulate per-expert token counts across all micro-batches in a global step, and drain them once per optimizer step via `pop_moe_routing_stats()` inside `cuda_train_step.py` / `mlx_train_step.py`.

## Goals / Non-Goals

**Goals:**
- Add `"id"` mode (ID Balancing, arXiv:2609.39137) to `MoEBalancer` with magnitude-aware Integral + conditional Derivative updates and zero equilibrium chatter.
- Add token-progress-driven linear `gamma -> 0.0` bias-rate annealing over the final `moe_balance_anneal_frac` (3.5–5%) of training tokens.
- Add optional DeepSeek-V3 sequence-wise complementary balance loss (`moe_seq_aux_loss_alpha`, default `0.0`, recommended `1e-4`) across portable reference, CUDA, and MLX training paths, compatible with `grad_checkpoint=True`.
- Preserve 100% backward compatibility when new flags are left at their defaults (`moe_balance_mode="sign"`, `moe_balance_anneal_frac=0.0`, `moe_seq_aux_loss_alpha=0.0`).

**Non-Goals:**
- Changing or removing `"sign"`, `"quantile"`, or `"pid"` behavior.
- Altering inference-time routing (`step` / `forward_prefill`), portable weight keys (`moe_route_bias.*`), or Rust harness code.

## Architecture & Data Flow

```mermaid
flowchart TD
    CFG["MambaConfig (src/model/blocks.py)<br/>moe_balance_mode: sign|quantile|pid|id<br/>moe_balance_anneal_frac: 0.0 (rec 0.04)<br/>moe_seq_aux_loss_alpha: 0.0 (rec 1e-4)"]
    LOOP["src/train/loop.py<br/>progress = tokens_seen / total_tokens<br/>balancer.set_progress(progress)"]
    BAL["MoEBalancer (src/train/moe_balance.py)<br/>Portable (no torch/mlx)<br/>annealed_balance_rate() + ID mode + sequence_aux_loss()"]

    CFG --> BAL
    LOOP -->|"effective gamma"| BAL

    subgraph BACKEND["Backend Step (cuda_train_step.py / mlx_train_step.py)"]
        FWD["MoEBlock._moe (cuda_backend.py / mlx_backend.py)<br/>FP32 logits -> probs = softmax(logits)<br/>sel = logits + route_bias -> topk_ids"]
        AUX["If alpha > 0 & k < E:<br/>L_seq = alpha * sum_i(stop_grad(f_i) * P_i)<br/>Returned via forward_with_aux (checkpoint-safe)"]
        LOSS["Total Loss = CE (+ MTP) + mean_layers(L_seq)"]
        POP["pop_moe_routing_stats() -> global-batch loads<br/>(+ load_reduce under FSDP2/EP)"]
        FWD --> AUX --> LOSS
        FWD --> POP
    end

    POP -->|"global loads"| BAL
    BAL -->|"set_moe_biases()"| FWD
```

## Decisions

### Decision 1: ID Balancing Update Law (`src/train/moe_balance.py`)
For each MoE layer with global-batch per-expert loads $c_i$ ($i = 0, \dots, E-1$), total load $T = \sum_j c_j > 0$, and mean load $\bar{c} = T / E$:
- **Magnitude-aware normalized load error (scale-invariant):**
  $$e_i^{(t)} = \text{clip}\!\left(\frac{\bar{c} - c_i}{\bar{c}},\, -1.0,\, 1.0\right)$$
  Because `bias` is itself an accumulator ($b_i^{(t)} = b_i^{(t-1)} + \Delta b_i^{(t)}$), integrating $\gamma_{\text{eff}} \cdot e_i^{(t)}$ provides magnitude-aware Integral control whose step smoothly vanishes as $c_i \to \bar{c}$ (eliminating the $\pm \gamma$ limit-cycle chatter of `"sign"` mode) and omits any oscillatory Proportional jump.
- **Conditional Derivative term ($D$):**
  Track per-layer `prev_error` and a boolean `_has_prev[layer_idx]` (so step 0 never triggers a spurious derivative kick):
  - If `_has_prev[layer_idx]` is `True` and $e_i^{(t)} \cdot e_i^{(t-1)} > 0$ (same-sign trajectory, **no zero-crossing**):
    - $\Delta e_i^{(t)} = e_i^{(t)} - e_i^{(t-1)}$
    - $\text{raw}_i = e_i^{(t)} + k_d \cdot \Delta e_i^{(t)}$
    - Clamp against sign-reversal brake overshoot: if $\text{raw}_i \cdot e_i^{(t)} < 0$, set $\text{raw}_i = 0.0$.
  - Otherwise (first step or zero-crossing $e_i^{(t)} \cdot e_i^{(t-1)} \le 0$):
    - $\text{raw}_i = e_i^{(t)}$ (derivative suppressed so discrete top-$k$ boundary crossings never amplify oscillation).
  - Update: $b_i^{(t)} = b_i^{(t-1)} + \gamma_{\text{eff}} \cdot \text{raw}_i$, then store $e_i^{(t)}$ in `prev_error`.
- **Alternatives considered:**
  - *Unconditional PID (`"pid"`):* Adds an explicit `err` proportional kick alongside a double-integrated `_integral` buffer and differentiates across zero-crossings, which can overshoot discrete top-$k$ routing thresholds. Kept intact for backward compatibility while `"id"` provides the oscillation-free upgrade.
  - *Unclipped $( \bar{c} - c_i ) / \bar{c}$:* When $E = 32$ and one expert takes all tokens, error reaches $-31$, risking huge single-step negative bias spikes; clipping $e_i \in [-1, 1]$ keeps updates bounded by $O(\gamma_{\text{eff}})$ regardless of $E$.

### Decision 2: Late-Stage `gamma -> 0.0` Bias-Rate Annealing (`src/train/moe_balance.py`, `src/train/loop.py`, `src/model/blocks.py`)
- Add config field `moe_balance_anneal_frac: float = 0.0` to `MambaConfig` (validated `0.0 <= moe_balance_anneal_frac <= 1.0`).
- Add portable helper `annealed_balance_rate(base_rate: float, progress: float, anneal_frac: float = 0.04) -> float`:
  - If `anneal_frac <= 0.0`: return `base_rate`.
  - `start = 1.0 - anneal_frac`.
  - If `progress <= start`: return `base_rate`.
  - If `progress >= 1.0`: return `0.0`.
  - Otherwise: linear decay `base_rate * ((1.0 - progress) / anneal_frac)`.
- On `MoEBalancer`: store `self.base_rate = float(rate)`, `self.rate = float(rate)`, `self.anneal_frac = float(anneal_frac)`, and add `set_progress(progress: float) -> float` updating `self.rate`. When `self.rate <= 0.0` or `self.frozen`, `update()` is a no-op.
- In `src/train/loop.py`: compute `total_tokens = curriculum.tokens_before(cfg.total_steps)` once before the loop; each step call `balancer.set_progress(tokens_seen / total_tokens)` (falling back to `step / max(cfg.total_steps, 1)` if `total_tokens <= 0`). Orthogonal to `freeze_router_bias_at_decay`.

### Decision 3: Checkpoint-Safe Sequence-Wise Balance Loss (`alpha = 1e-4`)
- Formula (DeepSeek-V3, arXiv:2412.19437, §2.1.2): for sequence tensor of unbiased routing probs $p \in \mathbb{R}^{B \times T \times E}$ and binary top-$k$ selection mask $m \in \{0, 1\}^{B \times T \times E}$:
  $$f_i = \frac{E}{k \cdot T} \sum_{t=1}^{T} m_{b,t,i} \quad (\text{detached}), \qquad P_i = \frac{1}{T} \sum_{t=1}^{T} p_{b,t,i} \quad (\text{differentiable}), \qquad \mathcal{L}_{\text{Bal}} = \alpha \cdot \frac{1}{B} \sum_{b=1}^{B} \sum_{i=1}^{E} f_{b,i} P_{b,i}$$
  Averaged across all MoE layers so loss magnitude stays invariant to `n_moe_layers`.
- **Portable reference:** `sequence_aux_loss(probs, topk_mask, alpha=1e-4) -> float` in `src/train/moe_balance.py` (pure Python, no backend imports).
- **Config flag:** `moe_seq_aux_loss_alpha: float = 0.0` in `MambaConfig` (validated `>= 0.0`, rejected if `bool` or negative).
- **Gradient-checkpointing safety in `src/model/cuda_backend.py` & `src/model/mlx_backend.py`:**
  - Storing a differentiable tensor as a side-effect attribute inside `torch.utils.checkpoint` or `mx.checkpoint` loses gradients across the checkpoint boundary.
  - Instead, add `forward_with_aux(x, seg_ids=None) -> tuple[Array, Array]` on `MoEBlock` and `PairedBlock`.
  - In `_run_layers` / `_layer_forward`: when `self.config.moe_seq_aux_loss_alpha > 0.0`, route MoE/Paired layers through `forward_with_aux` (including through `_checkpoint(..., use_reentrant=False)` / `mx.checkpoint`, which both natively differentiate 2-tuple tensor outputs), average the returned per-layer scalar losses into `self._last_seq_aux_loss`, and expose `pop_moe_seq_aux_loss() -> Optional[Array]` on both `CUDAMambaModel` and `MLXMambaModel` (returning the tensor and resetting to `None`).
  - In `cuda_train_step.py` (`make_train_step`, `make_sft_train_step`) and `mlx_train_step.py` (`make_train_step`, `make_sft_train_step`): when `moe_seq_aux_loss_alpha > 0.0`, pop `aux = model.pop_moe_seq_aux_loss()` inside the loss function and add `aux` to the primary loss (and record `moe_seq_aux_loss` in step metrics when active).
  - When `moe_seq_aux_loss_alpha == 0.0`: `_run_layers` takes the exact existing single-output path with zero overhead.

### Decision 4: File Touch List & Config Hygiene
- `src/train/moe_balance.py` — `"id"` mode, `annealed_balance_rate`, `MoEBalancer.set_progress`, `sequence_aux_loss`, `balancer_for_config` wiring.
- `src/model/blocks.py` — `moe_balance_mode` (`"id"`), `moe_balance_anneal_frac: float = 0.0`, `moe_seq_aux_loss_alpha: float = 0.0`, validation & citation fix.
- `src/train/loop.py` — per-step `balancer.set_progress(progress)` call.
- `src/model/cuda_backend.py` & `src/model/cuda_train_step.py` — `forward_with_aux`, `pop_moe_seq_aux_loss`, and loss integration in `make_train_step` / `make_sft_train_step`.
- `src/model/mlx_backend.py` & `src/model/mlx_train_step.py` — matching MLX `forward_with_aux`, `pop_moe_seq_aux_loss`, and loss integration.
- `config/code-large-v2.yaml` — keep existing tests green; check whether any test pins `code-large-v2.yaml` defaults before modifying, or explicitly set `moe_balance_mode: id`, `moe_balance_anneal_frac: 0.04`, `moe_seq_aux_loss_alpha: 0.0001` and update any config expectation test if appropriate.
- `tests/test_moe_balance.py`, `tests/test_cuda_moe_balance.py`, `tests/test_moe_balance_mlx.py` — comprehensive unit and backend tests.
- `docs/feature-matrix.md`, `docs/test-plan.md` — record `#491` status and test coverage.

## Risks / Trade-offs

- **Risk:** `grad_checkpoint=True` + `fp8_experts=True` (`te.checkpoint`) with 2-tuple return from `forward_with_aux` → **Mitigation:** `te.checkpoint` supports tuple outputs, and we explicitly test `grad_checkpoint=True` with `moe_seq_aux_loss_alpha=1e-4` on CPU-torch and MLX to verify finite non-zero router gradients.
- **Risk:** Stale `_last_seq_aux_loss` retained after `eval` forward calls when `alpha > 0` → **Mitigation:** In `cuda_backend.py`, only compute/store `_last_seq_aux_loss` when `torch.is_grad_enabled()` (or overwrite each forward and clear in `pop_moe_seq_aux_loss()`); in `mlx_backend.py`, only compute during `forward()` (not `step()` / `forward_prefill()`) and clear on `pop_moe_seq_aux_loss()`.
- **Risk:** Breaking existing `"sign"` / `"quantile"` / `"pid"` or `toy-moe.yaml` byte-identity tests → **Mitigation:** All new features default to OFF (`mode="sign"`, `anneal_frac=0.0`, `alpha=0.0`) so existing paths are untouched.

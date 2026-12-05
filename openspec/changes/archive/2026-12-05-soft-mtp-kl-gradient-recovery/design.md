# Design

## Context

See `proposal.md` for motivation (#463, `docs/design/21-p0-p1-training-and-quantization-upgrades.md` P1.3).

Currently, sequential MTP (#356) is implemented across:
- `src/model/blocks.py`: `MambaConfig` (`mtp_depth`, `mtp_loss_weight`) and portable `MTPBlock`.
- `src/model/interface.py`: `ModelInterface.forward_with_mtp(token_batch, seg_ids=None)`.
- `src/model/cuda_backend.py` & `src/model/mlx_backend.py`: `MTPBlock` and `forward_with_mtp`.
- `src/model/cuda_train_step.py` & `src/model/mlx_train_step.py`: `make_train_step` (pretraining CE) and `make_sft_train_step` (masked SFT CE).

In both backends, `forward_with_mtp` computes `h_trunk = self.norm_f(h)`, projects `logits = self._head(h_trunk)` using the shared unembedding matrix $W$, and then runs each sequential `MTPBlock` $k \in \{1, \dots, K\}$ to produce `(mtp_logit, next_h)` where `mtp_logit = _f32(next_h) @ W.T` predicts `targets[:, k:]` (aligned with `h_trunk[:, k:]`).

## Architecture & Gradient Flow

```mermaid
flowchart TD
    IN["token_batch (B, L)"] --> TRUNK["Trunk Layers + norm_f"]
    TRUNK --> H0["h_trunk (B, L, d)"]
    H0 --> MTP["Sequential MTPBlocks k=1..K"]
    MTP --> HK["next_h_k (B, L-k, d)"]
    MTP --> AUX["aux_logits_k = _f32(next_h_k) @ W.T"]
    HK --> STE["Soft-MTP STE Shift (fp32)<br/>pad_left(c_k * (sg(next_h_k) - next_h_k), k)"]
    H0 --> ADD["h_ntp = _f32(h_trunk) + sum_k shift_k"]
    STE --> ADD
    ADD --> HEAD["_head(h_ntp) -> logits (B, L, V)"]
    HEAD --> LNTP["L_NTP(logits, targets)"]
    AUX --> LMTP["lambda_MTP * sum_k L_CE(aux_logits_k, targets[:, k:])"]
```

## Goals / Non-Goals

**Goals:**
- Recover exact forward KL self-distillation gradients $\nabla_{h_k} \mathcal{D}_{\text{KL}}(\text{sg}(q_t) \parallel p_{k,t})$ (or convex combination with hard CE via `mtp_soft_kl_weight` $\alpha \in [0, 1]$) with zero extra `(B, L, V)` logit matrices.
- Preserve exact forward outputs (bit-identical logits) and zero overhead when `mtp_soft_kl_weight = 0.0`.
- Support both pretraining (`make_train_step`) and masked SFT (`make_sft_train_step`) on both CUDA/PyTorch and MLX backends.
- Keep portable Python above `src/model/interface.py` free of `torch`/`mlx` imports.

**Non-Goals:**
- Changing `MTPBlock` architecture, parameter count, or inference `step_mtp`.
- Running checkpoint-level speculative acceptance benchmarks (#446).

## Decisions

### Decision 1: Config Flag `mtp_soft_kl_weight: float = 0.0` in `MambaConfig`
- **Choice:** Add a single scalar `mtp_soft_kl_weight: float = 0.0` validated to be a finite float in `[0.0, 1.0]` in `src/model/blocks.py` (`__post_init__` and `validate()`).
- **Rationale:** Matches existing `mtp_loss_weight` naming, defaults to `0.0` (100% backward-compatible), supports pure Soft-MTP (`1.0`) as well as hard/KL interpolation (`0.0 < alpha < 1.0`) for ablations.
- **Alternative considered:** Boolean `use_soft_mtp: bool = False`. Rejected because a continuous weight in `[0, 1]` subsumes the boolean (`0.0` vs `1.0`) while also supporting partial KL recovery without a second flag.

### Decision 2: Exact Per-Depth Cancellation Scale `c_k`
- **Choice:** Because NTP and MTP-$k$ cross-entropies are averaged over different token counts ($L$ vs $L-k$ in pretraining; $M_0 = \max(\sum m, 1)$ vs $M_k = \max(\sum_{t \ge k} m_t, 1)$ in SFT) and MTP is weighted by $\lambda = \text{mtp\_loss\_weight}$, the exact straight-through scale for depth $k$ is:
  - Pretraining: $c_k = \alpha \cdot \lambda \cdot \frac{L}{L - k}$
  - Masked SFT: $c_k = \alpha \cdot \lambda \cdot \frac{M_0}{M_k}$
- **Proof:** At position $t \ge k$ (with $m_t = 1$ in SFT):
  $$\frac{\partial \mathcal{L}}{\partial h_k^{(t)}} = \frac{\lambda}{M_k} W^\top (p_{k,t} - e_{y_t}) - c_k \frac{1}{M_0} W^\top (q_t - e_{y_t}) = \frac{\lambda}{M_k} W^\top \Big((1-\alpha)(p_{k,t} - e_{y_t}) + \alpha(p_{k,t} - q_t)\Big)$$
  When $\alpha = 1.0$, the one-hot label residual $e_{y_t}$ cancels exactly. At masked-out positions ($m_t = 0$), both terms are identically zero.
- **Alternative considered:** Fixed $c_k = 1.0$ without denominator/lambda compensation. Rejected because $\lambda \neq 1.0$ (default `0.3`) and $L \neq L-k$ would cause over- or under-cancellation and leak residual noise.

### Decision 3: Out-of-Place fp32 Shift in `forward_with_mtp` + Optional `soft_kl_scales`
- **Choice:** Run sequential `MTPBlock`s first on `h_trunk`, collecting `next_h_k`. When Soft-MTP is active (`soft_kl_scales` passed or `config.mtp_soft_kl_weight > 0`), accumulate out-of-place left-padded fp32 shifts `pad_left(c_k * (sg(_f32(next_h_k)) - _f32(next_h_k)), k)` onto `_f32(h_trunk)` to form `h_ntp`, then compute `logits = self._head(h_ntp)`.
- **Interface:** Extend `ModelInterface.forward_with_mtp(self, token_batch, seg_ids=None, *, soft_kl_scales=None)` in `src/model/interface.py`, `src/model/cuda_backend.py`, and `src/model/mlx_backend.py`.
  - When `soft_kl_scales is None` and `config.mtp_soft_kl_weight > 0`, `forward_with_mtp` defaults to pretraining scales `c_k = alpha * lambda * (L / (L - k))`.
  - In `make_sft_train_step` (`src/model/cuda_train_step.py`, `src/model/mlx_train_step.py`), compute `soft_kl_scales` from the numpy `mask` (`alpha * lambda * (M_0 / M_k)`) and pass `soft_kl_scales=soft_kl_scales`.
- **Rationale:** Out-of-place padding avoids PyTorch autograd in-place version errors, works identically in MLX, runs in fp32 matching `_head`'s cast, and allocates only `(B, L, d_model)` — zero extra vocab-sized `(B, L, V)` matrices.

## Risks / Trade-offs

- **Shared `W` gradient still sees hard CE from MTP:** Because `sg(h_k) - h_k == 0` in the forward pass, the straight-through trick cancels the noisy residual on `dL/dh_k` (protecting the MTP blocks and the trunk layers) while `dL/dW` remains standard CE. This matches the Soft-MTP paper's exact formulation and preserves compatibility with fused cross-entropy kernels.
- **SFT edge case when `M_k == 0`:** When all response tokens lie in positions `< k`, `m_k` is all zeros, so both NTP (at $t \ge k$) and MTP-$k$ gradients are `0`; clamping `M_k = max(sum(m_k), 1.0)` prevents division by zero while keeping gradients exact (`0`).

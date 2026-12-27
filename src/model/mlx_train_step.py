"""MLX training primitive (Apple Silicon, below the seam — may import mlx).

Provides the backend-specific `train_step` that `train.loop.train` injects, plus
optimizer-state (de)serialization for within-backend exact resume. The portable
loop never imports this; it receives `make_train_step(...)`'s closure as a callable
matching `TrainStepFn = (model, micro_batches, lr) -> {loss, grad_norm, ...}`.
"""

from __future__ import annotations

from typing import Callable, Optional

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

from ..train.grpo import (
    DEFAULT_GSPO_EPS_HIGH,
    DEFAULT_GSPO_EPS_LOW,
    DEFAULT_SAPO_TAU_NEG,
    DEFAULT_SAPO_TAU_POS,
    DEFAULT_TIS_CAP,
    _validate_tis_cap,
    router_agreement_stats,
    tis_stats,
    train_rollout_kl_stats,
)
from ..train.moe_balance import moe_routing_metrics
from ..train.sdpo import validate_sdpo_params


def _global_grad_norm(grads) -> mx.array:
    leaves = [v for _, v in tree_flatten(grads)]
    sq = mx.sum(mx.stack([mx.sum(g * g) for g in leaves]))
    return mx.sqrt(sq)


def _accumulate_and_step(model, optimizer, loss_and_grad, micro_batches, lr,
                         grad_clip, scaler, balancer=None) -> dict:
    """Shared accumulate -> (unscale) -> clip -> optimizer-step tail.

    `loss_and_grad(model, micro_batch) -> (loss, grads)` is the only objective-specific
    piece; everything below (grad accumulation/averaging, fp16 unscale + overflow-skip,
    clipping, the optimizer update, and the returned metrics dict) is identical for
    pretraining, SFT, and DPO, so they all funnel through here. Grads are averaged over
    the micro-batches so an effective batch can exceed what fits in memory (one
    micro-batch is live at a time).

    `balancer` (a `MoEBalancer`, #213) is the Loss-Free-Balancing policy: on a successful
    (non-skipped) step it reads this step's per-expert load counts off the model
    (`pop_moe_load`), nudges the bias OUTSIDE the gradient (`update` — no aux loss ever
    touches the objective above), and pushes the new biases back into the model's MoE
    blocks (`set_moe_biases`) for the next forward. `None` (dense/hybrid models, or MoE
    without balancing) is a no-op — the default, so every non-MoE-balanced train step is
    unaffected.
    """
    n = len(micro_batches)
    acc_grads = None
    acc_loss = mx.zeros(())
    for mb in micro_batches:
        loss, grads = loss_and_grad(model, mb)
        acc_grads = grads if acc_grads is None else _add(acc_grads, grads)
        acc_loss = acc_loss + loss
        if n > 1:
            mx.eval(acc_grads, acc_loss)
    grads = _unscale(acc_grads, 1.0 / n)
    loss = acc_loss / n

    if scaler:
        inv = 1.0 / scaler.scale
        grads = _unscale(grads, inv)
        loss = loss * inv
        norm = _global_grad_norm(grads)
        overflow = not bool(mx.isfinite(norm).item())
        scaler.update(overflow)
        if overflow:                                       # drop the step
            mx.eval(model.parameters())
            return {"loss": float(loss), "grad_norm": float("nan"),
                    "loss_scale": scaler.scale, "skipped": True}
    else:
        norm = _global_grad_norm(grads)

    if grad_clip:
        factor = mx.minimum(1.0, grad_clip / (norm + 1e-6))
        grads = _unscale(grads, factor)
    lr_scales = getattr(optimizer, "_lr_scales", None)
    if lr_scales is not None and hasattr(optimizer, "optimizers"):
        for sub_opt, scale in zip(optimizer.optimizers, lr_scales):
            sub_opt.learning_rate = lr * scale
    else:
        optimizer.learning_rate = lr
    optimizer.update(model, grads)
    mx.eval(model.parameters(), optimizer.state, loss)
    out = {"loss": float(loss), "grad_norm": float(norm)}
    if scaler:
        out["loss_scale"] = scaler.scale
        out["skipped"] = False
    # --- MoE routing diagnostics + Loss-Free-Balancing (#213/#217) ------------
    # ONE pop per step, shared: `pop_moe_routing_stats` drains the load counters too, so
    # calling `pop_moe_load()` here as well would zero them and hand the balancer nothing.
    # Placed at the VERY END, after the fp16 overflow early-return above, so a skipped
    # step does NOT pop the counters (intentional — do not "fix" with a `finally`).
    # NOT gated on `balancer is not None`: diagnostics must work with
    # `moe_balance_rate: null`, which is every config in the tree (#217).
    pop = getattr(model, "pop_moe_routing_stats", None)
    if pop is not None:
        stats = pop()
        if stats:
            loads = [s["load"] for s in stats]
            if balancer is not None:
                balancer.update(loads)
                model.set_moe_biases(balancer.biases())
            out.update(moe_routing_metrics(stats))
    return out


def make_train_step(model, optimizer, *, grad_clip: float = 1.0,
                    scaler=None, balancer=None, freeze_trunk: bool = False,
                    mtp_ce_weight: Optional[float] = None) -> Callable:
    """Build a `train_step(model, micro_batches, lr) -> dict` (pretraining CE).

    `micro_batches` is a list of `(inputs, targets)` or optional 3-tuples
    `(inputs, targets, loss_weights)` for selective token loss (#549). The 2-tuple
    path is unchanged and byte-identical. `scaler` (a `DynamicLossScaler`,
    fp16 path) scales the loss before backprop and unscales grads after; on a non-finite
    gradient the optimizer step is SKIPPED and the scale is backed off (see
    `_accumulate_and_step`). Pass None for fp32 (toy/smoke). `balancer` (a `MoEBalancer`,
    #213) is the Loss-Free-Balancing policy; None (the default) for dense/hybrid models
    and for MoE configs with `moe_balance_rate` unset.
    `freeze_trunk=True` (#595) freezes all non-`mtp_blocks.*` parameters, detaches the
    trunk in `forward_with_mtp`, and disables MoE balancer/aux updates.
    `mtp_ce_weight` (#595), when non-None, adds an explicit CE weight alongside the
    Soft-MTP KL weight (`alpha * mtp_loss_weight * KL + mtp_ce_weight * CE`).
    """
    if mtp_ce_weight is not None and float(mtp_ce_weight) < 0.0:
        raise ValueError(f"mtp_ce_weight must be >= 0.0, got {mtp_ce_weight}")
    if freeze_trunk:
        if getattr(model.config, "mtp_depth", 0) < 1 or len(getattr(model, "mtp_blocks", ())) == 0:
            raise ValueError(
                "freeze_trunk=True requires a model with mtp_depth >= 1 and active mtp_blocks"
            )
        model.freeze(recurse=True)
        for blk in model.mtp_blocks:
            blk.unfreeze(recurse=True)
    step_seq_aux: list[mx.array] = []

    def _weighted_ce(logits_flat: mx.array, targets_flat: mx.array, weights_arr: mx.array) -> mx.array:
        ce_tok = nn.losses.cross_entropy(
            logits_flat.astype(mx.float32), targets_flat, reduction="none"
        )
        w = weights_arr.reshape(-1).astype(mx.float32)
        wsum = w.sum()
        denom = mx.maximum(wsum, 1e-8)
        return mx.where(wsum > 0.0, (ce_tok * w).sum() / denom, 0.0 * ce_tok.sum())

    def loss_fn(model, inputs, targets, loss_weights=None):
        if getattr(model.config, "mtp_depth", 0) > 0:
            logits, aux_logits = model.forward_with_mtp(inputs, detach_trunk=freeze_trunk)
            V = logits.shape[-1]
            t = mx.array(targets).reshape(-1).astype(mx.int32)
            if loss_weights is None:
                ce_next = nn.losses.cross_entropy(logits.reshape(-1, V).astype(mx.float32),
                                                 t, reduction="mean")
            else:
                w_all = mx.array(loss_weights).astype(mx.float32)
                ce_next = _weighted_ce(logits.reshape(-1, V), t, w_all)
            mtp_loss = mx.zeros(())
            targets_arr = mx.array(targets)
            for k, aux_logit in enumerate(aux_logits, start=1):
                t_k = targets_arr[:, k:].reshape(-1).astype(mx.int32)
                if loss_weights is None:
                    ce_k = nn.losses.cross_entropy(aux_logit.reshape(-1, V).astype(mx.float32),
                                                  t_k, reduction="mean")
                else:
                    ce_k = _weighted_ce(aux_logit.reshape(-1, V), t_k, w_all[:, k:])
                mtp_loss = mtp_loss + ce_k
            alpha = float(getattr(model.config, "mtp_soft_kl_weight", 0.0))
            lam = float(model.config.mtp_loss_weight)
            mtp_aux_scale = (alpha * lam + float(mtp_ce_weight)) if mtp_ce_weight is not None else lam
            ce = ce_next + mtp_aux_scale * mtp_loss
        else:
            logits = model.forward(inputs)                      # (B, L, V)
            V = logits.shape[-1]
            t = mx.array(targets).reshape(-1).astype(mx.int32)
            if loss_weights is None:
                ce = nn.losses.cross_entropy(logits.reshape(-1, V).astype(mx.float32),
                                             t, reduction="mean")
            else:
                ce = _weighted_ce(logits.reshape(-1, V), t, mx.array(loss_weights))
        if not freeze_trunk and float(getattr(model.config, "moe_seq_aux_loss_alpha", 0.0)) > 0.0:
            pop_aux = getattr(model, "pop_moe_seq_aux_loss", None)
            aux = pop_aux() if pop_aux is not None else None
            if aux is not None:
                step_seq_aux.append(mx.stop_gradient(aux))
                ce = ce + aux
        return ce * scaler.scale if scaler else ce

    value_and_grad = nn.value_and_grad(model, loss_fn)

    def loss_and_grad(model, mb):
        if len(mb) == 2:
            inputs, targets = mb
            return value_and_grad(model, inputs, targets, None)
        inputs, targets, loss_weights = mb
        return value_and_grad(model, inputs, targets, loss_weights)

    def train_step(model, micro_batches, lr: float) -> dict:
        step_seq_aux.clear()
        try:
            out = _accumulate_and_step(model, optimizer, loss_and_grad, micro_batches,
                                       lr, grad_clip, scaler,
                                       None if freeze_trunk else balancer)
            if step_seq_aux and not out.get("skipped", False):
                mx.eval(*step_seq_aux)
                out["moe_seq_aux_loss"] = sum(float(a) for a in step_seq_aux) / len(step_seq_aux)
            return out
        finally:
            step_seq_aux.clear()
            pop_aux = getattr(model, "pop_moe_seq_aux_loss", None)
            if pop_aux is not None:
                pop_aux()

    return train_step


def make_sft_train_step(model, optimizer, *, grad_clip: float = 1.0,
                        scaler=None, balancer=None, freeze_trunk: bool = False,
                        mtp_ce_weight: Optional[float] = None) -> Callable:
    """Build an SFT `train_step(model, micro_batches, lr) -> dict` (masked CE).

    `micro_batches` is a list of `(inputs, targets, mask)` (the `SFTLoader` 3-tuple). The
    loss is the per-token cross-entropy averaged over the *response* tokens only:
    `sum(mask * CE) / sum(mask)`, so prompt/padding positions (mask 0) never contribute.
    Accumulation, fp16 scaling/overflow-skip, clipping, and the optimizer step are shared
    with pretraining via `_accumulate_and_step`. `balancer` (#213) as in `make_train_step`.
    `freeze_trunk=True` (#595) freezes all non-`mtp_blocks.*` parameters, detaches the
    trunk in `forward_with_mtp`, and disables MoE balancer/aux updates.
    `mtp_ce_weight` (#595), when non-None, adds an explicit CE weight alongside the
    Soft-MTP KL weight (`alpha * mtp_loss_weight * KL + mtp_ce_weight * CE`).
    """
    if mtp_ce_weight is not None and float(mtp_ce_weight) < 0.0:
        raise ValueError(f"mtp_ce_weight must be >= 0.0, got {mtp_ce_weight}")
    if freeze_trunk:
        if getattr(model.config, "mtp_depth", 0) < 1 or len(getattr(model, "mtp_blocks", ())) == 0:
            raise ValueError(
                "freeze_trunk=True requires a model with mtp_depth >= 1 and active mtp_blocks"
            )
        model.freeze(recurse=True)
        for blk in model.mtp_blocks:
            blk.unfreeze(recurse=True)
    step_seq_aux: list[mx.array] = []

    def loss_fn(model, inputs, targets, mask):
        if getattr(model.config, "mtp_depth", 0) > 0:
            alpha = float(getattr(model.config, "mtp_soft_kl_weight", 0.0))
            lam = float(model.config.mtp_loss_weight)
            soft_kl_scales = None
            if alpha > 0.0:
                mask_np = np.asarray(mask, dtype=np.float32)
                m0 = max(float(mask_np.sum()), 1.0)
                K = int(model.config.mtp_depth)
                L = mask_np.shape[1]
                soft_kl_scales = [
                    alpha * lam * (m0 / m_k) if (m_k := float(mask_np[:, k:].sum())) > 0.0 else 0.0
                    for k in range(1, K + 1)
                    if L > k
                ]
            logits, aux_logits = model.forward_with_mtp(
                inputs, soft_kl_scales=soft_kl_scales, detach_trunk=freeze_trunk
            )
            V = logits.shape[-1]
            t = mx.array(targets).reshape(-1).astype(mx.int32)
            ce = nn.losses.cross_entropy(logits.reshape(-1, V).astype(mx.float32),
                                         t, reduction="none")
            m = mx.array(mask).reshape(-1).astype(mx.float32)
            loss_next = (ce * m).sum() / mx.maximum(m.sum(), 1.0)

            mtp_loss = mx.zeros(())
            targets_arr = mx.array(targets)
            mask_arr = mx.array(mask)
            for k, aux_logit in enumerate(aux_logits, start=1):
                t_k = targets_arr[:, k:].reshape(-1).astype(mx.int32)
                m_k = mask_arr[:, k:].reshape(-1).astype(mx.float32)
                ce_k = nn.losses.cross_entropy(aux_logit.reshape(-1, V).astype(mx.float32),
                                              t_k, reduction="none")
                loss_k = (ce_k * m_k).sum() / mx.maximum(m_k.sum(), 1.0)
                mtp_loss = mtp_loss + loss_k
            mtp_aux_scale = (alpha * lam + float(mtp_ce_weight)) if mtp_ce_weight is not None else lam
            loss = loss_next + mtp_aux_scale * mtp_loss
        else:
            logits = model.forward(inputs)                      # (B, L, V)
            V = logits.shape[-1]
            t = mx.array(targets).reshape(-1).astype(mx.int32)
            ce = nn.losses.cross_entropy(logits.reshape(-1, V).astype(mx.float32),
                                         t, reduction="none")    # (B*L,)
            m = mx.array(mask).reshape(-1).astype(mx.float32)
            loss = (ce * m).sum() / mx.maximum(m.sum(), 1.0)     # response-token mean
        if not freeze_trunk and float(getattr(model.config, "moe_seq_aux_loss_alpha", 0.0)) > 0.0:
            pop_aux = getattr(model, "pop_moe_seq_aux_loss", None)
            aux = pop_aux() if pop_aux is not None else None
            if aux is not None:
                step_seq_aux.append(mx.stop_gradient(aux))
                loss = loss + aux
        return loss * scaler.scale if scaler else loss

    value_and_grad = nn.value_and_grad(model, loss_fn)

    def loss_and_grad(model, mb):
        inputs, targets, mask = mb
        return value_and_grad(model, inputs, targets, mask)

    def train_step(model, micro_batches, lr: float) -> dict:
        step_seq_aux.clear()
        try:
            out = _accumulate_and_step(model, optimizer, loss_and_grad, micro_batches,
                                       lr, grad_clip, scaler,
                                       None if freeze_trunk else balancer)
            if step_seq_aux and not out.get("skipped", False):
                mx.eval(*step_seq_aux)
                out["moe_seq_aux_loss"] = sum(float(a) for a in step_seq_aux) / len(step_seq_aux)
            return out
        finally:
            step_seq_aux.clear()
            pop_aux = getattr(model, "pop_moe_seq_aux_loss", None)
            if pop_aux is not None:
                pop_aux()

    return train_step


def _masked_seq_logprob(model, inputs, targets, mask) -> mx.array:
    """Per-sequence SUMMED log-prob of `targets` over masked (response) positions. (B,).

    NOTE: this is the raw sum, not the length-normalized mean. The DPO margin is then
    proportional to response length, so chosen/rejected pairs of very different lengths
    bias the objective toward the shorter response. This matches the original DPO paper
    (sum); it is correct when chosen and rejected have comparable lengths. If you train on
    length-imbalanced pairs, switch to `/ mx.maximum(m.sum(-1), 1.0)` here AND in
    `cuda_train_step._masked_seq_logprob` to keep the two backends in parity.
    """
    logits = model.forward(inputs).astype(mx.float32)        # (B, L, V)
    t = mx.array(targets).astype(mx.int32)
    chosen_logits = mx.take_along_axis(logits, t[..., None], axis=-1)[..., 0]   # (B, L)
    lse = mx.logsumexp(logits, axis=-1)                                         # (B, L)
    chosen = chosen_logits - lse                                                # (B, L)
    m = mx.array(mask).astype(mx.float32)
    return (chosen * m).sum(axis=-1)                         # (B,)


def make_contrastive_sft_train_step(model, optimizer, *, margin: float = 1.0,
                                    aux_weight: float = 0.5, grad_clip: float = 1.0,
                                    scaler=None, balancer=None) -> Callable:
    """Build an SFT `train_step(model, micro_batches, lr) -> dict` with auxiliary contrastive margin loss.

    `micro_batches` is a list of 6-tuples `(pos_in, pos_tgt, pos_mask, neg_in, neg_tgt, neg_mask)`
    or 3-tuples `(inputs, targets, mask)`.
    The positive loss is response-token masked cross-entropy.
    The auxiliary loss is max(0, margin - (lp_pos - lp_neg)).mean() using `_masked_seq_logprob`.
    Total loss = sft_loss + aux_weight * margin_loss.
    When `aux_weight == 0.0`, the margin loss contributes zero gradient (M4 null arm).
    """
    def loss_fn(model, *mb):
        if len(mb) == 3:
            inputs, targets, mask = mb
            logits = model.forward(inputs)
            V = logits.shape[-1]
            t = mx.array(targets).reshape(-1).astype(mx.int32)
            ce = nn.losses.cross_entropy(logits.reshape(-1, V).astype(mx.float32),
                                         t, reduction="none")
            m = mx.array(mask).reshape(-1).astype(mx.float32)
            loss = (ce * m).sum() / mx.maximum(m.sum(), 1.0)
            return loss * scaler.scale if scaler else loss

        pos_in, pos_tgt, pos_mask, neg_in, neg_tgt, neg_mask = mb
        logits = model.forward(pos_in)
        V = logits.shape[-1]
        t = mx.array(pos_tgt).reshape(-1).astype(mx.int32)
        ce = nn.losses.cross_entropy(logits.reshape(-1, V).astype(mx.float32),
                                     t, reduction="none")
        m = mx.array(pos_mask).reshape(-1).astype(mx.float32)
        sft_loss = (ce * m).sum() / mx.maximum(m.sum(), 1.0)

        if aux_weight > 0.0:
            lp_pos = _masked_seq_logprob(model, pos_in, pos_tgt, pos_mask)
            lp_neg = _masked_seq_logprob(model, neg_in, neg_tgt, neg_mask)
            diff = lp_pos - lp_neg
            m_loss = mx.mean(mx.maximum(0.0, margin - diff))
            total_loss = sft_loss + aux_weight * m_loss
        else:
            total_loss = sft_loss

        return total_loss * scaler.scale if scaler else total_loss

    value_and_grad = nn.value_and_grad(model, loss_fn)

    def loss_and_grad(model, mb):
        return value_and_grad(model, *mb)

    def train_step(model, micro_batches, lr: float) -> dict:
        return _accumulate_and_step(model, optimizer, loss_and_grad, micro_batches,
                                    lr, grad_clip, scaler, balancer)

    return train_step


def _log_sigmoid(x: mx.array) -> mx.array:
    """Stable log(sigmoid(x)) = -softplus(-x)."""
    return -mx.logaddexp(mx.zeros_like(x), -x)


def make_dpo_train_step(policy_model, ref_model, optimizer, *, beta: float = 0.1,
                        grad_clip: float = 1.0, scaler=None, balancer=None) -> Callable:
    """Build a DPO `train_step(model, micro_batches, lr) -> dict`.

    `micro_batches` is a list of the `DPOLoader` 6-tuple `(c_in, c_tgt, c_mask, r_in,
    r_tgt, r_mask)`. The loss is `-mean(log sigmoid(beta * (pi_logratio - ref_logratio)))`
    where `pi_logratio = logpθ(chosen) - logpθ(rejected)` and `ref_logratio` is the same
    under the frozen reference. Gradients flow through `policy_model` only: the optimizer
    updates the policy, and the reference forward is wrapped in `mx.stop_gradient` (and
    `ref_model` is a distinct object never handed to the optimizer), so the reference
    stays frozen. Accumulation / fp16 scaling / clipping are shared via
    `_accumulate_and_step`. `balancer` (#213) as in `make_train_step`.
    """
    def loss_fn(policy, c_in, c_tgt, c_mask, r_in, r_tgt, r_mask):
        lp_c = _masked_seq_logprob(policy, c_in, c_tgt, c_mask)
        lp_r = _masked_seq_logprob(policy, r_in, r_tgt, r_mask)
        lr_c = mx.stop_gradient(_masked_seq_logprob(ref_model, c_in, c_tgt, c_mask))
        lr_r = mx.stop_gradient(_masked_seq_logprob(ref_model, r_in, r_tgt, r_mask))
        margin = beta * ((lp_c - lr_c) - (lp_r - lr_r))     # (B,)
        loss = -mx.mean(_log_sigmoid(margin))
        return loss * scaler.scale if scaler else loss

    value_and_grad = nn.value_and_grad(policy_model, loss_fn)

    def loss_and_grad(model, mb):
        return value_and_grad(model, *mb)

    def train_step(model, micro_batches, lr: float) -> dict:
        return _accumulate_and_step(model, optimizer, loss_and_grad, micro_batches,
                                    lr, grad_clip, scaler, balancer)

    return train_step


def make_grpo_train_step(model, optimizer, *, grad_clip: float = 1.0,
                         scaler=None, balancer=None,
                         beta: float = 0.0, kl_estimator: str = "schulman",
                         use_gspo: bool = False,
                         eps_low: float = DEFAULT_GSPO_EPS_LOW,
                         eps_high: float = DEFAULT_GSPO_EPS_HIGH,
                         use_sapo: bool = False,
                         sapo_tau_pos: float = DEFAULT_SAPO_TAU_POS,
                         sapo_tau_neg: float = DEFAULT_SAPO_TAU_NEG,
                         use_tis: bool = False,
                         tis_cap: float = DEFAULT_TIS_CAP,
                         track_router_drift: bool = False) -> Callable:
    """Build a GRPO / GSPO / SAPO `train_step(model, micro_batches, lr) -> dict`.

    `micro_batches` is a list of `(inputs, targets, mask, advantages)` (optionally
    5-tuples with `ref_logp`, 6-tuples `(..., ref_logp, old_logp)` for off-policy
    GSPO/SAPO/TIS where `ref_logp` may be `None`, 7-tuples `(..., replay_routing)` for
    Rollout Routing Replay (R3, #488), or 8-tuples `(..., replay_routing, rollout_routing)`
    to measure rollout-vs-train router agreement even when R3 replay is off (#533)).
    - When `use_gspo=False` and `use_sapo=False` (default): vanilla GRPO loss
      `-mean(advantage * logp) + beta * mean(kl)`.
    - When `use_gspo=True` (#460/#488): GSPO sequence-level length-normalized geometric mean
      importance ratio `s_i = exp((logp_i - old_logp_i) / max(|y_i|, 1))` with tight asymmetric
      `clip-higher` bounds `[1 - eps_low, 1 + eps_high]` (default `3e-4 / 4e-4`).
    - When `use_sapo=True` (#488): SAPO smooth asymmetric soft-gated objective
      `f(s_i; tau_i) = (4 / tau_i) * sigmoid(tau_i * (s_i - 1))` (mutually exclusive with
      `use_gspo`).
    - When `use_tis=True` (#533): multiplies per-sequence policy-gradient terms by detached
      Truncated Importance Sampling weights `w_i = min(mx.stop_gradient(s_i), tis_cap)`.
    - When `track_router_drift=True` (#533): records live training-pass MoE top-k expert
      indices (even when R3 replay overrides dispatch) and reports `router_agreement_*`.
    Accumulation / fp16 scaling / clipping are shared via `_accumulate_and_step`.
    `balancer` (#213) as in `make_train_step`.
    """
    if use_gspo and use_sapo:
        raise ValueError("use_gspo and use_sapo are mutually exclusive")
    if use_gspo:
        if not (np.isfinite(eps_low) and 0.0 <= eps_low < 1.0):
            raise ValueError(f"eps_low must be finite and in [0.0, 1.0); got {eps_low}")
        if not (np.isfinite(eps_high) and eps_high >= 0.0):
            raise ValueError(f"eps_high must be finite and >= 0.0; got {eps_high}")
    if use_sapo:
        if not (np.isfinite(sapo_tau_pos) and sapo_tau_pos > 0.0):
            raise ValueError(f"sapo_tau_pos must be finite and > 0.0; got {sapo_tau_pos}")
        if not (np.isfinite(sapo_tau_neg) and sapo_tau_neg > 0.0):
            raise ValueError(f"sapo_tau_neg must be finite and > 0.0; got {sapo_tau_neg}")
    if use_tis:
        _validate_tis_cap(tis_cap)

    step_train_lps: list[mx.array] = []
    step_rollout_lps: list[np.ndarray] = []
    step_tis_train_lps: list[mx.array] = []
    step_tis_old_lps: list[Optional[np.ndarray]] = []
    step_tis_seq_lens: list[np.ndarray] = []
    step_router_pairs: list[tuple] = []

    def loss_fn(model, inputs, targets, mask, advantages, *extra):
        logp = _masked_seq_logprob(model, inputs, targets, mask)     # (B,)
        adv = mx.array(advantages).astype(mx.float32).reshape(-1)    # (B,)
        has_old_logp = len(extra) > 1 and extra[1] is not None
        if has_old_logp:
            step_train_lps.append(mx.stop_gradient(logp))
            step_rollout_lps.append(np.asarray(extra[1], dtype=np.float64).reshape(-1))
        tis_w = None
        if use_gspo or use_sapo or use_tis:
            m = mx.array(mask).astype(mx.float32)
            seq_lens = mx.maximum(m.sum(axis=-1), 1.0)
            if has_old_logp:
                old_lp = mx.array(extra[1]).astype(mx.float32).reshape(-1)
            else:
                old_lp = mx.stop_gradient(logp)
            log_ratio = mx.clip((logp - old_lp) / seq_lens, -20.0, 20.0)
            ratio = mx.exp(log_ratio)
            if use_tis:
                tis_w = mx.minimum(mx.stop_gradient(ratio), float(tis_cap))
                step_tis_train_lps.append(mx.stop_gradient(logp))
                step_tis_old_lps.append(
                    np.asarray(extra[1], dtype=np.float64).reshape(-1) if has_old_logp else None
                )
                step_tis_seq_lens.append(
                    np.maximum(np.asarray(mask, dtype=np.float64).sum(axis=-1), 1.0).reshape(-1)
                )
        if use_gspo:
            clipped = mx.clip(ratio, 1.0 - eps_low, 1.0 + eps_high)
            surr = mx.minimum(ratio * adv, clipped * adv)
            loss = -mx.mean(tis_w * surr) if tis_w is not None else -mx.mean(surr)
        elif use_sapo:
            tau = mx.where(adv > 0.0, float(sapo_tau_pos), float(sapo_tau_neg))
            u = mx.clip(tau * (ratio - 1.0), -60.0, 60.0)
            gate = (4.0 / tau) * mx.sigmoid(u)
            surr = gate * adv
            loss = -mx.mean(tis_w * surr) if tis_w is not None else -mx.mean(surr)
        else:
            pg_term = adv * logp
            loss = -mx.mean(tis_w * pg_term) if tis_w is not None else -mx.mean(pg_term)
        if beta > 0.0 and len(extra) > 0 and extra[0] is not None:
            ref_lp = mx.array(extra[0]).astype(mx.float32).reshape(-1)
            diff = ref_lp - logp
            if kl_estimator == "schulman":
                kl = mx.exp(mx.clip(diff, -50.0, 50.0)) - diff - 1.0
            else:
                kl = -diff
            loss = loss + beta * mx.mean(kl)
        return loss * scaler.scale if scaler else loss

    value_and_grad = nn.value_and_grad(model, loss_fn)

    def loss_and_grad(model, mb):
        replay = mb[6] if len(mb) > 6 else None
        rollout_ref = (
            replay
            if replay is not None
            else (mb[7] if (len(mb) > 7 and mb[7] is not None) else None)
        )
        set_replay = getattr(model, "set_moe_replay_routing", None)
        set_record = getattr(model, "set_moe_routing_record", None)
        pop_record = getattr(model, "pop_moe_recorded_routing", None)
        should_record = bool(
            track_router_drift
            and rollout_ref is not None
            and set_record is not None
            and pop_record is not None
        )
        if replay is not None and set_replay is not None:
            set_replay(replay)
        if should_record:
            pop_record()
            set_record(True)
        try:
            return value_and_grad(model, *mb[:6])
        finally:
            if should_record:
                set_record(False)
                live_recorded = pop_record()
                live_layers = [recs[0] for recs in live_recorded if recs]
                if len(live_layers) == len(rollout_ref) and live_layers:
                    step_router_pairs.append((rollout_ref, live_layers, np.asarray(mb[2])))
            if set_replay is not None:
                set_replay(None)

    def train_step(model, micro_batches, lr: float) -> dict:
        step_train_lps.clear()
        step_rollout_lps.clear()
        step_tis_train_lps.clear()
        step_tis_old_lps.clear()
        step_tis_seq_lens.clear()
        step_router_pairs.clear()
        try:
            out = _accumulate_and_step(
                model, optimizer, loss_and_grad, micro_batches,
                lr, grad_clip, scaler, balancer,
            )
            if step_train_lps:
                mx.eval(*step_train_lps)
                train_all = np.concatenate(
                    [np.asarray(lp, dtype=np.float64).reshape(-1) for lp in step_train_lps]
                )
                rollout_all = np.concatenate(step_rollout_lps)
                kl_metrics = train_rollout_kl_stats(
                    train_all, rollout_all, estimator=kl_estimator
                )
                out["train_rollout_kl"] = kl_metrics["train_rollout_kl_mean"]
                out.update(kl_metrics)
            if use_tis and step_tis_train_lps:
                mx.eval(*step_tis_train_lps)
                tis_train_list = [
                    np.asarray(lp, dtype=np.float64).reshape(-1) for lp in step_tis_train_lps
                ]
                tis_old_list = [
                    (old if old is not None else tr)
                    for tr, old in zip(tis_train_list, step_tis_old_lps)
                ]
                out.update(
                    tis_stats(
                        np.concatenate(tis_train_list),
                        np.concatenate(tis_old_list),
                        np.concatenate(step_tis_seq_lens),
                        tis_cap=tis_cap,
                    )
                )
            if step_router_pairs:
                if len(step_router_pairs) == 1:
                    r_ref, t_live, m_arr = step_router_pairs[0]
                    out.update(router_agreement_stats(r_ref, t_live, mask=m_arr))
                else:
                    per_mb = [
                        router_agreement_stats(r_ref, t_live, mask=m_arr)
                        for r_ref, t_live, m_arr in step_router_pairs
                    ]
                    total_toks = sum(s["router_n_tokens"] for s in per_mb)
                    if total_toks > 0:
                        n_layers = len(per_mb[0]["router_agreement_per_layer"])
                        per_layer = [
                            float(
                                sum(
                                    s["router_agreement_per_layer"][li] * s["router_n_tokens"]
                                    for s in per_mb
                                )
                                / total_toks
                            )
                            for li in range(n_layers)
                        ]
                        out.update({
                            "router_agreement_pct": float(np.mean(per_layer)) if per_layer else 100.0,
                            "router_exact_match_pct": float(
                                sum(s["router_exact_match_pct"] * s["router_n_tokens"] for s in per_mb)
                                / total_toks
                            ),
                            "router_agreement_per_layer": per_layer,
                            "router_n_tokens": int(total_toks),
                        })
                    else:
                        out.update(per_mb[0])
            return out
        finally:
            step_train_lps.clear()
            step_rollout_lps.clear()
            step_tis_train_lps.clear()
            step_tis_old_lps.clear()
            step_tis_seq_lens.clear()
            step_router_pairs.clear()

    return train_step


def make_sdpo_train_step(student_model, teacher_model, optimizer, *,
                         grad_clip: float = 1.0, scaler=None, balancer=None,
                         kl_mode: str = "reverse_kl",
                         temperature: float = 1.0,
                         jsd_beta: float = 0.5,
                         ce_weight: float = 0.0) -> Callable:
    """Build an on-policy SDPO / GKD `train_step(model, micro_batches, lr) -> dict` (#551).

    Distills token-level distributions strictly from a frozen Gorgon self-teacher
    (`teacher_model`, e.g. frozen post-SFT or EMA snapshot) into `student_model` over
    masked response tokens `(inputs, targets, mask)`. Supports `reverse_kl`, `forward_kl`,
    and `jsd`, plus optional masked CE anchor (`ce_weight`). Gradients and `balancer`
    strictly target `student_model`; `teacher_model` is wrapped in `mx.stop_gradient`.
    """
    validate_sdpo_params(
        kl_mode=kl_mode,
        temperature=temperature,
        jsd_beta=jsd_beta,
        ce_weight=ce_weight,
    )
    if student_model is teacher_model:
        raise ValueError(
            "student_model and teacher_model must be distinct instances so the frozen "
            "self-teacher parameters are never mutated by student optimizer steps"
        )
    inv_t = 1.0 / float(temperature)
    t_sq = float(temperature) ** 2
    beta = float(jsd_beta)
    one_minus_beta = 1.0 - beta
    log_beta = float(np.log(beta))
    log_one_minus_beta = float(np.log(one_minus_beta))

    def loss_fn(student, inputs, targets, mask):
        s_logits = student.forward(inputs).astype(mx.float32)                 # (B, L, V)
        t_logits = mx.stop_gradient(teacher_model.forward(inputs).astype(mx.float32))
        log_p_s = nn.log_softmax(s_logits * inv_t, axis=-1)
        log_p_t = nn.log_softmax(t_logits * inv_t, axis=-1)
        p_s = mx.exp(log_p_s)
        p_t = mx.exp(log_p_t)

        if kl_mode == "reverse_kl":
            tok_div = mx.sum(p_s * (log_p_s - log_p_t), axis=-1)
        elif kl_mode == "forward_kl":
            tok_div = mx.sum(p_t * (log_p_t - log_p_s), axis=-1)
        else:
            log_mix = mx.logaddexp(log_beta + log_p_t, log_one_minus_beta + log_p_s)
            kl_t_m = mx.sum(p_t * (log_p_t - log_mix), axis=-1)
            kl_s_m = mx.sum(p_s * (log_p_s - log_mix), axis=-1)
            tok_div = beta * kl_t_m + one_minus_beta * kl_s_m

        m = mx.array(mask).astype(mx.float32)
        denom = mx.maximum(m.sum(), 1.0)
        loss = t_sq * ((tok_div * m).sum() / denom)

        if ce_weight > 0.0:
            V = s_logits.shape[-1]
            t = mx.array(targets).reshape(-1).astype(mx.int32)
            ce = nn.losses.cross_entropy(s_logits.reshape(-1, V), t, reduction="none")
            ce_loss = (ce * m.reshape(-1)).sum() / denom
            loss = loss + float(ce_weight) * ce_loss

        return loss * scaler.scale if scaler else loss

    value_and_grad = nn.value_and_grad(student_model, loss_fn)

    def loss_and_grad(model, mb):
        inputs, targets, mask = mb
        return value_and_grad(model, inputs, targets, mask)

    def train_step(model, micro_batches, lr: float) -> dict:
        return _accumulate_and_step(student_model, optimizer, loss_and_grad, micro_batches,
                                    lr, grad_clip, scaler, balancer)

    return train_step


def _unscale(grads, factor):
    from mlx.utils import tree_map
    return tree_map(lambda g: g * factor, grads)


def _add(a, b):
    from mlx.utils import tree_map
    return tree_map(lambda x, y: x + y, a, b)


# --- optimizer-state (de)serialization for within-backend resume ------------
def _st_path(path: str) -> str:
    path = str(path)
    return path if path.endswith(".safetensors") else path + ".safetensors"


def save_optimizer(optimizer, path: str) -> None:
    flat = {k: v for k, v in tree_flatten(optimizer.state) if isinstance(v, mx.array)}
    mx.save_safetensors(_st_path(path), flat)


def load_optimizer(optimizer, path: str) -> None:
    flat = mx.load(_st_path(path))
    optimizer.state = tree_unflatten(list(flat.items()))
    mx.eval(optimizer.state)

"""CUDA / PyTorch train_step: grad accumulation + dynamic fp16 loss scaling.

The PyTorch counterpart of `mlx_train_step.py`, below the seam (imports torch). Provides
the backend-specific `train_step` that `train.loop.train` injects, plus optimizer-state
(de)serialization for within-backend exact resume. The portable loop never imports this;
it receives `make_train_step(...)`'s closure as a callable matching
`TrainStepFn = (model, micro_batches, lr) -> {loss, grad_norm, ...}`.

fp16 loss scaling reuses the PORTABLE policy in `src/train/loss_scale.py` (the same
`DynamicLossScaler` the MLX backend uses) rather than `torch.cuda.amp.GradScaler`, so the
fp16 skip/backoff behavior is identical across backends. The backend does only the
inf/nan grad check and skips overflowing steps.
"""

from __future__ import annotations

import contextlib
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F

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


def _ep_routed_expert_params(model) -> list:
    """Return local routed expert parameters across all MoE blocks on `model` (#480)."""
    moe_blocks = getattr(model, "moe_blocks", None)
    if moe_blocks is None:
        return []
    out = []
    for block in moe_blocks():
        experts = getattr(block, "experts", None)
        if experts is not None:
            out.extend(experts.parameters())
    return out


def _global_grad_norm(params, *, ep_group=None, ep_param_ids=None) -> torch.Tensor:
    """Compute the global L2 gradient norm across `params` (#480).

    DTensor-safe and collective-efficient: sums local squared norms per sharded
    `DeviceMesh` locally first (distinguishing `Shard` vs `Replicate` placements) and
    issues a single `all_reduce(SUM)` per sharded mesh instead of per-parameter
    `.full_tensor()` collectives.
    EP-aware: when `ep_group` has size > 1 and `ep_param_ids` identifies local routed
    expert parameters, all-reduces their squared norms (`SUM`) once across `ep_group` so
    gradient clipping matches the single-rank reference.
    """
    leaves = [(p, p.grad) for p in params if p.grad is not None]
    if not leaves:
        return torch.tensor(0.0)
    use_ep = (
        ep_group is not None
        and bool(ep_param_ids)
        and torch.distributed.is_available()
        and torch.distributed.is_initialized()
        and torch.distributed.get_world_size(ep_group) > 1
    )
    from torch.distributed.tensor import DTensor, Replicate, Shard

    local_non_ep_tensors: list[torch.Tensor] = []
    local_ep_tensors: list[torch.Tensor] = []
    local_non_ep_scalars: list[torch.Tensor] = []
    local_ep_scalars: list[torch.Tensor] = []
    # Map id(process_group) -> (process_group, sharded_non_ep_tensors, sharded_ep_tensors)
    sharded_by_pg: dict[int, tuple] = {}

    for p, g in leaves:
        is_ep = use_ep and id(p) in ep_param_ids
        if isinstance(g, DTensor):
            mesh = g.device_mesh
            placements = g.placements
            if mesh.ndim == 1 and isinstance(placements[0], Shard):
                loc = g.to_local().detach()
                if mesh.size() > 1:
                    pg = mesh.get_group()
                    bucket = sharded_by_pg.get(id(pg))
                    if bucket is None:
                        bucket = (pg, [], [])
                        sharded_by_pg[id(pg)] = bucket
                    bucket[2 if is_ep else 1].append(loc)
                elif is_ep:
                    local_ep_tensors.append(loc)
                else:
                    local_non_ep_tensors.append(loc)
            elif all(isinstance(pl, Replicate) for pl in placements):
                loc = g.to_local().detach()
                if is_ep:
                    local_ep_tensors.append(loc)
                else:
                    local_non_ep_tensors.append(loc)
            else:
                # Fallback for multi-dim meshes or Partial placements.
                sq = g.detach().float().pow(2).sum().full_tensor()
                if is_ep:
                    local_ep_scalars.append(sq)
                else:
                    local_non_ep_scalars.append(sq)
        else:
            loc = g.detach()
            if is_ep:
                local_ep_tensors.append(loc)
            else:
                local_non_ep_tensors.append(loc)

    def _sum_sq(tensors: list[torch.Tensor], scalars: list[torch.Tensor], default_dev) -> torch.Tensor:
        parts = list(scalars)
        if tensors:
            by_dev_dtype: dict[tuple, list[torch.Tensor]] = {}
            for t in tensors:
                if t.numel() > 0:
                    by_dev_dtype.setdefault((t.device, t.dtype), []).append(t)
            for grp in by_dev_dtype.values():
                norms = torch._foreach_norm(grp, 2.0, dtype=torch.float32)
                parts.append(torch.stack(norms).pow(2).sum())
        if not parts:
            return torch.tensor(0.0, dtype=torch.float32, device=default_dev)
        return torch.stack([p_.to(parts[0].device) for p_ in parts]).sum()

    default_dev = leaves[0][1].device
    total_sq = _sum_sq(local_non_ep_tensors, local_non_ep_scalars, default_dev)
    local_ep = list(local_ep_scalars)
    if local_ep_tensors:
        local_ep.append(_sum_sq(local_ep_tensors, [], default_dev))
    for pg, non_ep_list, ep_list in sharded_by_pg.values():
        reduce_dev = "cuda" if torch.distributed.get_backend(pg) == "nccl" else "cpu"
        non_ep_sum = _sum_sq(non_ep_list, [], reduce_dev).to(reduce_dev)
        ep_part_sum = _sum_sq(ep_list, [], reduce_dev).to(reduce_dev)
        buf = torch.stack([non_ep_sum, ep_part_sum])
        torch.distributed.all_reduce(buf, op=torch.distributed.ReduceOp.SUM, group=pg)
        total_sq = total_sq.to(reduce_dev) + buf[0]
        if use_ep:
            local_ep.append(buf[1])

    if use_ep:
        reduce_dev = "cuda" if torch.distributed.get_backend(ep_group) == "nccl" else "cpu"
        ep_sum = (
            torch.stack([t.to(reduce_dev) for t in local_ep]).sum()
            if local_ep
            else torch.tensor(0.0, dtype=torch.float32, device=reduce_dev)
        )
        torch.distributed.all_reduce(ep_sum, op=torch.distributed.ReduceOp.SUM, group=ep_group)
        total_sq = total_sq.to(reduce_dev) + ep_sum
    return torch.sqrt(total_sq)


def _accumulate_and_step(model, optimizer, params, loss_fn, micro_batches, lr,
                         grad_clip, scaler, balancer=None, load_reduce=None,
                         mb_ctx: Optional[Callable] = None,
                         ep_group=None,
                         skip_qk_clip: bool = False) -> dict:
    """Shared accumulate -> (unscale) -> clip -> optimizer-step tail.

    `loss_fn(micro_batch) -> scalar torch loss` is the only objective-specific piece;
    everything below (scaled backward + grad accumulation, fp16 unscale + overflow-skip,
    clipping, the optimizer update, and the returned metrics dict) is identical for
    pretraining, SFT, DPO, and GRPO, so they all funnel through here — the torch mirror of
    `mlx_train_step._accumulate_and_step`.

    `model` is the model whose MoE routers the `balancer` hook (below) reads/writes — for
    DPO this MUST be the policy model, never the frozen reference (see
    `make_dpo_train_step`). `balancer` (a `MoEBalancer`, #213/#214) is the Loss-Free-
    Balancing policy: on a successful (non-skipped) step it reads this step's per-expert
    load counts off the model (`pop_moe_load`), nudges the bias OUTSIDE the gradient
    (`update` — no aux loss ever touches the objective above), and pushes the new biases
    back into the model's MoE blocks (`set_moe_biases`) for the next forward. `None`
    (dense/hybrid models, or MoE without balancing) is a no-op.

    `load_reduce` (#271) is `loads -> loads`, applied BEFORE `balancer.update` — under
    data/expert parallel each rank's `pop_moe_routing_stats()` sees only its own token
    shard, so an un-reduced `update()` would give each rank a DIFFERENT bias vector (and
    that bias rides in the portable weights, changing routing at inference — see
    `src/train/moe_balance.py`'s module docstring). `None` (the default, and every
    single-process call site today) is the identity — see `src.train.parallel.
    reduce_loads`, whose seam this mirrors.
    """
    n = len(micro_batches)
    s = scaler.scale if scaler else 1.0
    optimizer.zero_grad(set_to_none=True)
    fsdp_mods = [
        m for m in model.modules() if hasattr(m, "set_requires_gradient_sync")
    ] if n > 1 else []
    defer_reshard = (
        bool(fsdp_mods)
        and not getattr(model, "_fsdp_reshard_after_forward", True)
    )
    fsdp_reshard_mods = (
        [m for m in fsdp_mods if hasattr(m, "set_reshard_after_backward")]
        if defer_reshard
        else []
    )
    qk_track_mods = [
        m for m in model.modules() if getattr(m, "_track_qk_max", False)
    ] if n > 1 else []
    has_unsharded_dp = getattr(model, "_unsharded_dp_sync", None) is not None
    acc_loss_t: Optional[torch.Tensor] = None
    try:
        if has_unsharded_dp:
            model._defer_unsharded_dp_sync = True
        for idx, mb in enumerate(micro_batches):
            is_last = (idx == n - 1)
            if fsdp_mods:
                for m in fsdp_mods:
                    m.set_requires_gradient_sync(is_last)
            if fsdp_reshard_mods:
                for m in fsdp_reshard_mods:
                    m.set_reshard_after_backward(is_last)
            if qk_track_mods:
                for m in qk_track_mods:
                    m._track_qk_max_now = is_last
            with mb_ctx(mb) if mb_ctx is not None else contextlib.nullcontext():
                loss = loss_fn(mb)
                # Scale for fp16 dynamic range; divide by n so accumulated .grad is the average
                # gradient (matches MLX's acc_grads / n).
                (loss * (s / n)).backward()
            ld = loss.detach().float()
            acc_loss_t = ld if acc_loss_t is None else (acc_loss_t + ld)
        if has_unsharded_dp:
            from .cuda_distributed import sync_unsharded_dp_grads
            sync_unsharded_dp_grads(model)
    finally:
        if fsdp_mods:
            for m in fsdp_mods:
                m.set_requires_gradient_sync(True)
        if fsdp_reshard_mods:
            for m in fsdp_reshard_mods:
                m.set_reshard_after_backward(True)
        if qk_track_mods:
            for m in qk_track_mods:
                m._track_qk_max_now = True
        if has_unsharded_dp:
            model._defer_unsharded_dp_sync = False
    loss = float(acc_loss_t.item()) / n if acc_loss_t is not None else 0.0

    ep_size = (
        torch.distributed.get_world_size(ep_group)
        if (
            ep_group is not None
            and torch.distributed.is_available()
            and torch.distributed.is_initialized()
        )
        else 1
    )
    ep_params = _ep_routed_expert_params(model) if ep_size > 1 else []
    ep_param_ids = {id(p) for p in ep_params} if ep_params else None

    def _foreach_scale_grads(param_iter, scale_factor: float) -> None:
        from torch.distributed.tensor import DTensor
        groups: dict[tuple, list[torch.Tensor]] = {}
        for p in param_iter:
            g = p.grad
            if g is None:
                continue
            loc = g.to_local() if isinstance(g, DTensor) else g
            if loc.numel() > 0:
                groups.setdefault((loc.device, loc.dtype), []).append(loc)
        for grp in groups.values():
            torch._foreach_mul_(grp, scale_factor)

    if scaler:
        _foreach_scale_grads(params, 1.0 / s)
    if ep_size > 1 and ep_params:
        _foreach_scale_grads(ep_params, 1.0 / ep_size)
    norm = _global_grad_norm(params, ep_group=ep_group, ep_param_ids=ep_param_ids)
    if scaler:
        overflow = not bool(torch.isfinite(norm))
        scaler.update(overflow)
        if overflow:                                     # drop the step
            optimizer.zero_grad(set_to_none=True)
            pop_qk = getattr(model, "pop_attention_max_logits", None)
            if pop_qk is not None:
                pop_qk()
            return {"loss": loss, "grad_norm": float("nan"),
                    "loss_scale": scaler.scale, "skipped": True}

    if grad_clip:
        factor = min(1.0, grad_clip / (float(norm) + 1e-6))
        if factor < 1.0:
            _foreach_scale_grads(params, factor)
    for group in optimizer.param_groups:
        group["lr"] = lr * group.get("engram_lr_scale", 1.0)
    optimizer.step()
    out = {"loss": loss, "grad_norm": float(norm)}
    # --- MuonClip QK-clip (#457, arXiv:2507.20534) ---------------------------
    qk_thresh = getattr(getattr(model, "config", None), "qk_clip_threshold", None)
    if qk_thresh is not None:
        pop_qk = getattr(model, "pop_attention_max_logits", None)
        if pop_qk is not None:
            max_logits = pop_qk()
            if not skip_qk_clip:
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    non_none_idx = [i for i, t in enumerate(max_logits) if t is not None]
                    if non_none_idx:
                        reduce_dev = "cuda" if torch.distributed.get_backend() == "nccl" else "cpu"
                        stacked = torch.stack(
                            [max_logits[i].detach().float().to(reduce_dev) for i in non_none_idx]
                        )
                        torch.distributed.all_reduce(stacked, op=torch.distributed.ReduceOp.MAX)
                        for k, i in enumerate(non_none_idx):
                            max_logits[i] = stacked[k]
                from .cuda_muon import apply_qk_clip
                out.update(apply_qk_clip(model, max_logits, float(qk_thresh)))
    if scaler:
        out["loss_scale"] = scaler.scale
        out["skipped"] = False
    # --- MoE routing diagnostics + Loss-Free-Balancing (#213/#214/#217) -------
    # ONE pop per step, shared: `pop_moe_routing_stats` drains the load counters too, so
    # calling `pop_moe_load()` here as well would zero them and hand the balancer nothing.
    # Placed at the VERY END, after `out` is assembled — i.e. AFTER the fp16 overflow
    # early-return above, so a skipped step does NOT pop the counters (intentional,
    # mirrors `mlx_backend.py:717-720` — do not "fix" with a `finally`). NOT gated on
    # `balancer is not None`: diagnostics must work with `moe_balance_rate: null`, which
    # is every config in the tree (#217). `model` here is the same model the caller
    # passed to `_accumulate_and_step` — for DPO that is always `policy_model`, never
    # `ref_model` (see `make_dpo_train_step`).
    pop = getattr(model, "pop_moe_routing_stats", None)
    if pop is not None:
        stats = pop()
        if stats:
            loads = [s["load"] for s in stats]
            if balancer is not None and not getattr(balancer, "frozen", False):
                if load_reduce is not None:
                    loads = load_reduce(loads)      # global counts BEFORE the policy sees them
                balancer.update(loads)
                model.set_moe_biases(balancer.biases())
            out.update(moe_routing_metrics(stats))
    return out


_FUSED_CE_WARNED = False
_FUSED_CE_BACKEND_CACHE: Optional[tuple[str, Any]] = None


def _probe_fused_ce_backend() -> tuple[str, Any]:
    """Detect optional Fused Linear Cross-Entropy kernel (`liger` -> `cce` -> `reference`) once (#576)."""
    global _FUSED_CE_BACKEND_CACHE
    if _FUSED_CE_BACKEND_CACHE is not None:
        return _FUSED_CE_BACKEND_CACHE
    try:
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss  # type: ignore[import-not-found]
        _FUSED_CE_BACKEND_CACHE = ("liger", LigerFusedLinearCrossEntropyLoss())
        return _FUSED_CE_BACKEND_CACHE
    except ImportError:
        pass
    try:
        from cut_cross_entropy import linear_cross_entropy  # type: ignore[import-not-found]
        _FUSED_CE_BACKEND_CACHE = ("cce", linear_cross_entropy)
        return _FUSED_CE_BACKEND_CACHE
    except ImportError:
        pass
    _FUSED_CE_BACKEND_CACHE = ("reference", None)
    return _FUSED_CE_BACKEND_CACHE


def fused_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    bias: Optional[torch.Tensor] = None,
    ignore_index: int = -100,
    check_empty_targets: bool = True,
) -> torch.Tensor:
    """Compute scalar mean cross-entropy directly from post-norm hidden states (#576).

    Uses `Liger-Kernel` or `Cut Cross-Entropy` when installed; falls back cleanly with a
    one-time notice to fp32 PyTorch `F.cross_entropy(F.linear(...))` when neither optional
    kernel package is available, matching reference within <= 1e-4 rel in fp32.

    Set `check_empty_targets=False` on dense pretraining paths where `targets` never uses
    `ignore_index` to avoid a per-microbatch GPU->CPU `.any().item()` synchronization.
    """
    global _FUSED_CE_WARNED
    kind, kernel = _probe_fused_ce_backend()
    flat_h = hidden.reshape(-1, hidden.shape[-1])
    flat_t = targets.reshape(-1)
    if flat_t.numel() == 0 or (
        check_empty_targets and not bool((flat_t != ignore_index).any().item())
    ):
        zero = flat_h.float().sum() * 0.0 + weight.float().sum() * 0.0
        if bias is not None:
            zero = zero + bias.float().sum() * 0.0
        return zero
    if kind == "liger" and kernel is not None:
        if ignore_index != -100:
            from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss  # type: ignore[import-not-found]
            kernel = LigerFusedLinearCrossEntropyLoss(ignore_index=ignore_index)
        # Run Liger FLCE in flat_h.dtype (BF16 on BF16 CUDA runs, FP32 on FP32 parity runs);
        # Liger's online safe-softmax is natively stable in BF16 and avoids 2x HBM/compute tax.
        ce_dt = flat_h.dtype if flat_h.dtype in (torch.bfloat16, torch.float32) else torch.float32
        return kernel(
            weight.to(ce_dt),
            flat_h.to(ce_dt),
            flat_t,
            bias=bias.to(ce_dt) if bias is not None else None,
        )
    if kind == "cce" and kernel is not None and bias is None:
        ce_dt = flat_h.dtype if flat_h.dtype in (torch.bfloat16, torch.float32) else torch.float32
        return kernel(flat_h.to(ce_dt), weight.to(ce_dt), flat_t, ignore_index=ignore_index)
    if not _FUSED_CE_WARNED:
        _FUSED_CE_WARNED = True
        import warnings
        warnings.warn(
            "fused_cross_entropy=True requested, but neither liger-kernel nor cut-cross-entropy "
            "is installed; falling back to PyTorch fp32 reference cross-entropy.",
            RuntimeWarning,
            stacklevel=2,
        )
    logits = F.linear(flat_h.float(), weight.float(), bias.float() if bias is not None else None)
    return F.cross_entropy(logits, flat_t, ignore_index=ignore_index, reduction="mean")


def make_train_step(model, optimizer, *, grad_clip: float = 1.0,
                    scaler=None, balancer=None, load_reduce=None,
                    ep_group=None, freeze_trunk: bool = False,
                    mtp_ce_weight: Optional[float] = None) -> Callable:
    """Build a `train_step(model, micro_batches, lr) -> dict` (pretraining CE).

    `micro_batches` is a list of `(inputs, targets)` numpy pairs or optional 3-tuples
    `(inputs, targets, loss_weights)` for selective token loss (#549); the 2-tuple path
    is unchanged and byte-identical. The step averages grads over micro-batches so an
    effective batch can exceed what fits in memory (one micro-batch is live at a time).
    Closes over `optimizer` so Adam moments persist across steps.

    `scaler` (a portable `DynamicLossScaler`, fp16 path) scales the loss before backprop;
    grads are unscaled before the optimizer step. On a non-finite gradient the step is
    SKIPPED and the scale is backed off; the returned dict carries `loss_scale`/`skipped`.
    Pass None for fp32 (toy/smoke) — numerically identical to a plain unscaled step.
    `balancer` (a `MoEBalancer`, #213/#214) is the Loss-Free-Balancing policy; None (the
    default) for dense/hybrid models and for MoE configs with `moe_balance_rate` unset.
    `load_reduce` (#271) — see `_accumulate_and_step`'s docstring; None (the default) for
    non-distributed runs.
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
        params = []
        for n, p in model.named_parameters():
            is_mtp = n.startswith("mtp_blocks.")
            p.requires_grad_(is_mtp)
            if is_mtp:
                params.append(p)
        if not params:
            raise ValueError("freeze_trunk=True found no trainable mtp_blocks.* parameters")
    else:
        params = list(model.parameters())
    step_seq_aux: list[torch.Tensor] = []

    def _weighted_ce(
        logits_flat: torch.Tensor, targets_flat: torch.Tensor, weights_t: torch.Tensor
    ) -> torch.Tensor:
        ce_tok = F.cross_entropy(logits_flat.float(), targets_flat, reduction="none")
        w = weights_t.reshape(-1)
        wsum = w.sum()
        denom = torch.clamp(wsum, min=1e-8)
        return torch.where(wsum > 0.0, (ce_tok * w).sum() / denom, 0.0 * ce_tok.sum())

    def _loss(mb) -> torch.Tensor:
        if len(mb) == 2:
            inputs, targets = mb
            loss_weights = None
        else:
            inputs, targets, loss_weights = mb
        if getattr(model.config, "mtp_depth", 0) > 0:
            logits, aux_logits = model.forward_with_mtp(inputs, detach_trunk=freeze_trunk)
            V = logits.shape[-1]
            device = logits.device
            t = torch.as_tensor(np.asarray(targets), dtype=torch.long,
                                device=device).reshape(-1)
            if loss_weights is None:
                ce_next = F.cross_entropy(logits.reshape(-1, V).float(), t, reduction="mean")
                w_all = None
            else:
                w_all = torch.as_tensor(
                    np.asarray(loss_weights), dtype=torch.float32, device=device
                )
                ce_next = _weighted_ce(logits.reshape(-1, V), t, w_all)
            mtp_loss = torch.tensor(0.0, device=device)
            targets_t = torch.as_tensor(np.asarray(targets), dtype=torch.long, device=device)
            for k, aux_logit in enumerate(aux_logits, start=1):
                t_k = targets_t[:, k:].reshape(-1)
                if w_all is None:
                    ce_k = F.cross_entropy(aux_logit.reshape(-1, V).float(), t_k, reduction="mean")
                else:
                    ce_k = _weighted_ce(aux_logit.reshape(-1, V), t_k, w_all[:, k:])
                mtp_loss = mtp_loss + ce_k
            alpha = float(getattr(model.config, "mtp_soft_kl_weight", 0.0))
            lam = float(model.config.mtp_loss_weight)
            mtp_aux_scale = (alpha * lam + float(mtp_ce_weight)) if mtp_ce_weight is not None else lam
            loss = ce_next + mtp_aux_scale * mtp_loss
        elif bool(getattr(model.config, "fused_cross_entropy", False)) and loss_weights is None:
            hidden = model.forward_hidden(inputs)                # (B, L, D)
            device = hidden.device
            t = torch.as_tensor(np.asarray(targets), dtype=torch.long,
                                device=device).reshape(-1)
            lm_w, lm_b = model.lm_head_weight()
            loss = fused_linear_cross_entropy(
                hidden, lm_w, t, bias=lm_b, check_empty_targets=False
            )
        else:
            logits = model.forward(inputs)                       # (B, L, V)
            V = logits.shape[-1]
            device = logits.device
            t = torch.as_tensor(np.asarray(targets), dtype=torch.long,
                                device=device).reshape(-1)
            # Cross-entropy in fp32 (wide-vocab softmax stability).
            if loss_weights is None:
                loss = F.cross_entropy(logits.reshape(-1, V).float(), t, reduction="mean")
            else:
                w_all = torch.as_tensor(
                    np.asarray(loss_weights), dtype=torch.float32, device=device
                )
                loss = _weighted_ce(logits.reshape(-1, V), t, w_all)
        if not freeze_trunk and float(getattr(model.config, "moe_seq_aux_loss_alpha", 0.0)) > 0.0:
            pop_aux = getattr(model, "pop_moe_seq_aux_loss", None)
            aux = pop_aux() if pop_aux is not None else None
            if aux is not None:
                step_seq_aux.append(aux.detach())
                loss = loss + aux
        return loss

    def train_step(model, micro_batches, lr: float) -> dict:
        step_seq_aux.clear()
        try:
            out = _accumulate_and_step(model, optimizer, params, _loss, micro_batches, lr,
                                       grad_clip, scaler,
                                       None if freeze_trunk else balancer,
                                       load_reduce,
                                       ep_group=ep_group,
                                       skip_qk_clip=freeze_trunk)
            if step_seq_aux and not out.get("skipped", False):
                out["moe_seq_aux_loss"] = sum(float(a) for a in step_seq_aux) / len(step_seq_aux)
            return out
        finally:
            step_seq_aux.clear()
            pop_aux = getattr(model, "pop_moe_seq_aux_loss", None)
            if pop_aux is not None:
                pop_aux()

    return train_step


# --------------------------------------------------------------------------- #
# Post-training step factories (#110): SFT / DPO / GRPO — torch mirrors of the
# MLX factories in mlx_train_step.py. The objective-specific loss is computed in
# torch (the autodiff path); the portable loss math (src/train/dpo_math.py,
# src/train/grpo.py, src/eval/val_loss.py) is the numpy reference the tests check
# against. All four objectives share `_accumulate_and_step`.
# --------------------------------------------------------------------------- #
def make_sft_train_step(model, optimizer, *, grad_clip: float = 1.0,
                        scaler=None, balancer=None, load_reduce=None,
                        ep_group=None, freeze_trunk: bool = False,
                        mtp_ce_weight: Optional[float] = None) -> Callable:
    """Build an SFT `train_step(model, micro_batches, lr) -> dict` (masked CE).

    `micro_batches` is a list of `(inputs, targets, mask)` (the `SFTLoader` 3-tuple). The
    loss is the per-token cross-entropy averaged over the *response* tokens only:
    `sum(mask * CE) / sum(mask)`, so prompt/padding positions (mask 0) never contribute.
    `balancer` (#213/#214) and `load_reduce` (#271) as in `make_train_step`.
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
        params = []
        for n, p in model.named_parameters():
            is_mtp = n.startswith("mtp_blocks.")
            p.requires_grad_(is_mtp)
            if is_mtp:
                params.append(p)
        if not params:
            raise ValueError("freeze_trunk=True found no trainable mtp_blocks.* parameters")
    else:
        params = list(model.parameters())
    step_seq_aux: list[torch.Tensor] = []

    def _loss(mb) -> torch.Tensor:
        inputs, targets, mask = mb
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
            device = logits.device
            t = torch.as_tensor(np.asarray(targets), dtype=torch.long, device=device).reshape(-1)
            ce = F.cross_entropy(logits.reshape(-1, V).float(), t, reduction="none")
            m = torch.as_tensor(np.asarray(mask), dtype=torch.float32, device=device).reshape(-1)
            loss_next = (ce * m).sum() / torch.clamp(m.sum(), min=1.0)

            mtp_loss = torch.tensor(0.0, device=device)
            targets_t = torch.as_tensor(np.asarray(targets), dtype=torch.long, device=device)
            mask_t = torch.as_tensor(np.asarray(mask), dtype=torch.float32, device=device)
            for k, aux_logit in enumerate(aux_logits, start=1):
                t_k = targets_t[:, k:].reshape(-1)
                m_k = mask_t[:, k:].reshape(-1)
                ce_k = F.cross_entropy(aux_logit.reshape(-1, V).float(), t_k, reduction="none")
                loss_k = (ce_k * m_k).sum() / torch.clamp(m_k.sum(), min=1.0)
                mtp_loss = mtp_loss + loss_k
            mtp_aux_scale = (alpha * lam + float(mtp_ce_weight)) if mtp_ce_weight is not None else lam
            loss = loss_next + mtp_aux_scale * mtp_loss
        else:
            logits = model.forward(inputs)                       # (B, L, V)
            V = logits.shape[-1]
            device = logits.device
            t = torch.as_tensor(np.asarray(targets), dtype=torch.long, device=device).reshape(-1)
            ce = F.cross_entropy(logits.reshape(-1, V).float(), t, reduction="none")   # (B*L,)
            m = torch.as_tensor(np.asarray(mask), dtype=torch.float32, device=device).reshape(-1)
            loss = (ce * m).sum() / torch.clamp(m.sum(), min=1.0)    # response-token mean
        if not freeze_trunk and float(getattr(model.config, "moe_seq_aux_loss_alpha", 0.0)) > 0.0:
            pop_aux = getattr(model, "pop_moe_seq_aux_loss", None)
            aux = pop_aux() if pop_aux is not None else None
            if aux is not None:
                step_seq_aux.append(aux.detach())
                loss = loss + aux
        return loss

    def train_step(model, micro_batches, lr: float) -> dict:
        step_seq_aux.clear()
        try:
            out = _accumulate_and_step(model, optimizer, params, _loss, micro_batches, lr,
                                       grad_clip, scaler,
                                       None if freeze_trunk else balancer,
                                       load_reduce,
                                       ep_group=ep_group,
                                       skip_qk_clip=freeze_trunk)
            if step_seq_aux and not out.get("skipped", False):
                out["moe_seq_aux_loss"] = sum(float(a) for a in step_seq_aux) / len(step_seq_aux)
            return out
        finally:
            step_seq_aux.clear()
            pop_aux = getattr(model, "pop_moe_seq_aux_loss", None)
            if pop_aux is not None:
                pop_aux()

    return train_step


def _masked_seq_logprob(model, inputs, targets, mask) -> torch.Tensor:
    """Per-sequence SUMMED log-prob of `targets` over masked (response) positions. (B,).

    Torch port of `mlx_train_step._masked_seq_logprob` — see its note on the summed (not
    length-normalized) convention and the length-bias it implies. Keep the two in parity:
    if you switch one to a mean (`/ m.sum(-1).clamp_min(1.0)`), switch both."""
    logits = model.forward(inputs).float()                   # (B, L, V)
    device = logits.device
    t = torch.as_tensor(np.asarray(targets), dtype=torch.long, device=device)
    chosen_logits = torch.gather(logits, -1, t.unsqueeze(-1)).squeeze(-1)       # (B, L)
    lse = torch.logsumexp(logits, dim=-1)                                       # (B, L)
    chosen = chosen_logits - lse                                                # (B, L)
    m = torch.as_tensor(np.asarray(mask), dtype=torch.float32, device=device)
    return (chosen * m).sum(dim=-1)                          # (B,)


def make_contrastive_sft_train_step(model, optimizer, *, margin: float = 1.0,
                                    aux_weight: float = 0.5, grad_clip: float = 1.0,
                                    scaler=None, balancer=None,
                                    load_reduce=None, ep_group=None) -> Callable:
    """Build an SFT `train_step(model, micro_batches, lr) -> dict` with contrastive margin loss.

    Torch mirror of `mlx_train_step.make_contrastive_sft_train_step`.
    """
    params = list(model.parameters())

    def _loss(mb) -> torch.Tensor:
        if len(mb) == 3:
            inputs, targets, mask = mb
            logits = model.forward(inputs)
            V = logits.shape[-1]
            device = logits.device
            t = torch.as_tensor(np.asarray(targets), dtype=torch.long, device=device).reshape(-1)
            ce = F.cross_entropy(logits.reshape(-1, V).float(), t, reduction="none")
            m = torch.as_tensor(np.asarray(mask), dtype=torch.float32, device=device).reshape(-1)
            return (ce * m).sum() / torch.clamp(m.sum(), min=1.0)

        pos_in, pos_tgt, pos_mask, neg_in, neg_tgt, neg_mask = mb
        logits = model.forward(pos_in)
        V = logits.shape[-1]
        device = logits.device
        t = torch.as_tensor(np.asarray(pos_tgt), dtype=torch.long, device=device).reshape(-1)
        ce = F.cross_entropy(logits.reshape(-1, V).float(), t, reduction="none")
        m = torch.as_tensor(np.asarray(pos_mask), dtype=torch.float32, device=device).reshape(-1)
        sft_loss = (ce * m).sum() / torch.clamp(m.sum(), min=1.0)

        if aux_weight > 0.0:
            lp_pos = _masked_seq_logprob(model, pos_in, pos_tgt, pos_mask)
            lp_neg = _masked_seq_logprob(model, neg_in, neg_tgt, neg_mask)
            diff = lp_pos - lp_neg
            m_loss = torch.clamp(margin - diff, min=0.0).mean()
            return sft_loss + aux_weight * m_loss
        return sft_loss

    def train_step(model, micro_batches, lr: float) -> dict:
        return _accumulate_and_step(model, optimizer, params, _loss, micro_batches, lr,
                                    grad_clip, scaler, balancer, load_reduce,
                                    ep_group=ep_group)

    return train_step


def make_dpo_train_step(policy_model, ref_model, optimizer, *, beta: float = 0.1,
                        grad_clip: float = 1.0, scaler=None, balancer=None,
                        load_reduce=None, ep_group=None) -> Callable:
    """Build a DPO `train_step(model, micro_batches, lr) -> dict`.

    `micro_batches` is a list of the `DPOLoader` 6-tuple `(c_in, c_tgt, c_mask, r_in,
    r_tgt, r_mask)`. The loss is `-mean(log sigmoid(beta * (pi_logratio - ref_logratio)))`.
    Gradients flow through `policy_model` only: the optimizer holds the policy params and
    the reference forward runs under `torch.no_grad()` (and `ref_model` is a distinct
    object never handed to the optimizer), so the reference stays frozen. `balancer`
    (#213/#214) as in `make_train_step` — its `pop_moe_load`/`set_moe_biases` calls MUST
    target `policy_model`, never `ref_model`: the reference is frozen and keeps whatever
    bias its checkpoint carried (see `src/train/moe_balance.py`'s driver-wiring note).
    `load_reduce` (#271) as in `make_train_step`.
    """
    params = list(policy_model.parameters())
    ref_model.requires_grad_(False)
    ref_model.eval()
    if (
        getattr(getattr(policy_model, "config", None), "precision", None) == "bf16"
        and getattr(ref_model, "_device", None) is not None
        and ref_model._device.type == "cuda"
    ):
        for _layer in getattr(ref_model, "layers", ()):
            _layer.to(dtype=torch.bfloat16)
        for _eng in getattr(ref_model, "engram_modules", {}).values():
            _eng.to(dtype=torch.bfloat16)

    def _loss(mb) -> torch.Tensor:
        c_in, c_tgt, c_mask, r_in, r_tgt, r_mask = mb
        lp_c = _masked_seq_logprob(policy_model, c_in, c_tgt, c_mask)
        lp_r = _masked_seq_logprob(policy_model, r_in, r_tgt, r_mask)
        with torch.no_grad():
            lr_c = _masked_seq_logprob(ref_model, c_in, c_tgt, c_mask)
            lr_r = _masked_seq_logprob(ref_model, r_in, r_tgt, r_mask)
        margin = beta * ((lp_c - lr_c) - (lp_r - lr_r))     # (B,)
        return -F.logsigmoid(margin).mean()

    def train_step(model, micro_batches, lr: float) -> dict:
        return _accumulate_and_step(policy_model, optimizer, params, _loss, micro_batches,
                                    lr, grad_clip, scaler, balancer, load_reduce,
                                    ep_group=ep_group)

    return train_step


def make_grpo_train_step(model, optimizer, *, grad_clip: float = 1.0,
                         scaler=None, balancer=None, load_reduce=None,
                         ep_group=None,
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
      Truncated Importance Sampling weights `w_i = min(s_i.detach(), tis_cap)`.
    - When `track_router_drift=True` (#533): records live training-pass MoE top-k expert
      indices (even when R3 replay overrides dispatch) and reports `router_agreement_*`.
    `balancer` (#213/#214) and `load_reduce` (#271) as in `make_train_step`.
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

    params = list(model.parameters())
    step_train_lps: list[np.ndarray] = []
    step_rollout_lps: list[np.ndarray] = []
    step_tis_train_lps: list[np.ndarray] = []
    step_tis_old_lps: list[np.ndarray] = []
    step_tis_seq_lens: list[np.ndarray] = []
    step_router_pairs: list[tuple] = []

    def _loss(mb) -> torch.Tensor:
        inputs = mb[0]
        targets = mb[1]
        mask = mb[2]
        advantages = mb[3]
        logp = _masked_seq_logprob(model, inputs, targets, mask)     # (B,)
        adv = torch.as_tensor(np.asarray(advantages), dtype=torch.float32,
                              device=logp.device).reshape(-1)        # (B,)
        has_old_logp = len(mb) > 5 and mb[5] is not None
        logp_np_f64 = None
        if has_old_logp:
            old_lp_np = np.asarray(mb[5], dtype=np.float64).reshape(-1)
            logp_np_f64 = logp.detach().to(torch.float64).cpu().numpy()
            step_train_lps.append(logp_np_f64)
            step_rollout_lps.append(old_lp_np)
        tis_w = None
        if use_gspo or use_sapo or use_tis:
            m = torch.as_tensor(np.asarray(mask), dtype=torch.float32, device=logp.device)
            seq_lens = torch.clamp(m.sum(dim=-1), min=1.0)
            if has_old_logp:
                old_lp = torch.as_tensor(np.asarray(mb[5]), dtype=torch.float32,
                                         device=logp.device).reshape(-1)
            else:
                old_lp = logp.detach()
            log_ratio = torch.clamp((logp - old_lp) / seq_lens, -20.0, 20.0)
            ratio = torch.exp(log_ratio)
            if use_tis:
                tis_w = torch.clamp(ratio.detach(), max=float(tis_cap))
                if logp_np_f64 is None:
                    logp_np_f64 = logp.detach().to(torch.float64).cpu().numpy()
                old_for_tis = (
                    np.asarray(mb[5], dtype=np.float64).reshape(-1)
                    if has_old_logp
                    else logp_np_f64
                )
                step_tis_train_lps.append(logp_np_f64)
                step_tis_old_lps.append(old_for_tis)
                step_tis_seq_lens.append(
                    np.maximum(np.asarray(mask, dtype=np.float64).sum(axis=-1), 1.0).reshape(-1)
                )
        if use_gspo:
            clipped = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
            surr = torch.minimum(ratio * adv, clipped * adv)
            loss = -(tis_w * surr).mean() if tis_w is not None else -surr.mean()
        elif use_sapo:
            tau = torch.where(adv > 0.0, float(sapo_tau_pos), float(sapo_tau_neg))
            u = torch.clamp(tau * (ratio - 1.0), -60.0, 60.0)
            gate = (4.0 / tau) * torch.sigmoid(u)
            surr = gate * adv
            loss = -(tis_w * surr).mean() if tis_w is not None else -surr.mean()
        else:
            pg_term = adv * logp
            loss = -(tis_w * pg_term).mean() if tis_w is not None else -pg_term.mean()
        if beta > 0.0 and len(mb) > 4 and mb[4] is not None:
            ref_lp = torch.as_tensor(np.asarray(mb[4]), dtype=torch.float32,
                                     device=logp.device).reshape(-1)
            diff = ref_lp - logp
            if kl_estimator == "schulman":
                kl = torch.exp(torch.clamp(diff, -50.0, 50.0)) - diff - 1.0
            else:
                kl = -diff
            loss = loss + beta * kl.mean()
        return loss

    @contextlib.contextmanager
    def _replay_ctx(active_model, mb):
        replay = mb[6] if len(mb) > 6 else None
        rollout_ref = (
            replay
            if replay is not None
            else (mb[7] if (len(mb) > 7 and mb[7] is not None) else None)
        )
        set_replay = getattr(active_model, "set_moe_replay_routing", None)
        set_record = getattr(active_model, "set_moe_routing_record", None)
        pop_record = getattr(active_model, "pop_moe_recorded_routing", None)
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
            yield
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
                model, optimizer, params, _loss, micro_batches, lr,
                grad_clip, scaler, balancer, load_reduce,
                mb_ctx=lambda mb: _replay_ctx(model, mb),
                ep_group=ep_group,
            )
            if step_train_lps:
                kl_metrics = train_rollout_kl_stats(
                    np.concatenate(step_train_lps),
                    np.concatenate(step_rollout_lps),
                    estimator=kl_estimator,
                )
                out["train_rollout_kl"] = kl_metrics["train_rollout_kl_mean"]
                out.update(kl_metrics)
            if use_tis and step_tis_train_lps:
                out.update(
                    tis_stats(
                        np.concatenate(step_tis_train_lps),
                        np.concatenate(step_tis_old_lps),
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
                         load_reduce=None, ep_group=None,
                         kl_mode: str = "reverse_kl",
                         temperature: float = 1.0,
                         jsd_beta: float = 0.5,
                         ce_weight: float = 0.0) -> Callable:
    """Build an on-policy SDPO / GKD `train_step(model, micro_batches, lr) -> dict` (#551).

    Torch mirror of `mlx_train_step.make_sdpo_train_step`. Distills token-level
    distributions strictly from a frozen Gorgon self-teacher (`teacher_model`) into
    `student_model` over masked response tokens `(inputs, targets, mask)`. Teacher
    forward runs under `torch.no_grad()`, and `balancer` targets `student_model` only.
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
    params = list(student_model.parameters())
    teacher_model.requires_grad_(False)
    teacher_model.eval()
    if (
        getattr(getattr(student_model, "config", None), "precision", None) == "bf16"
        and getattr(teacher_model, "_device", None) is not None
        and teacher_model._device.type == "cuda"
    ):
        for _layer in getattr(teacher_model, "layers", ()):
            _layer.to(dtype=torch.bfloat16)
        for _eng in getattr(teacher_model, "engram_modules", {}).values():
            _eng.to(dtype=torch.bfloat16)
    inv_t = 1.0 / float(temperature)
    t_sq = float(temperature) ** 2
    beta = float(jsd_beta)
    one_minus_beta = 1.0 - beta
    log_beta = float(np.log(beta))
    log_one_minus_beta = float(np.log(one_minus_beta))

    def _loss(mb) -> torch.Tensor:
        inputs, targets, mask = mb
        s_logits = student_model.forward(inputs).float()                      # (B, L, V)
        with torch.no_grad():
            t_logits = teacher_model.forward(inputs).float()
        log_p_s = F.log_softmax(s_logits * inv_t, dim=-1)
        log_p_t = F.log_softmax(t_logits * inv_t, dim=-1)
        p_s = torch.exp(log_p_s)
        p_t = torch.exp(log_p_t)

        if kl_mode == "reverse_kl":
            tok_div = torch.sum(p_s * (log_p_s - log_p_t), dim=-1)
        elif kl_mode == "forward_kl":
            tok_div = torch.sum(p_t * (log_p_t - log_p_s), dim=-1)
        else:
            log_mix = torch.logaddexp(log_beta + log_p_t, log_one_minus_beta + log_p_s)
            kl_t_m = torch.sum(p_t * (log_p_t - log_mix), dim=-1)
            kl_s_m = torch.sum(p_s * (log_p_s - log_mix), dim=-1)
            tok_div = beta * kl_t_m + one_minus_beta * kl_s_m

        m = torch.as_tensor(np.asarray(mask), dtype=torch.float32, device=s_logits.device)
        denom = torch.clamp(m.sum(), min=1.0)
        loss = t_sq * ((tok_div * m).sum() / denom)

        if ce_weight > 0.0:
            V = s_logits.shape[-1]
            t = torch.as_tensor(np.asarray(targets), dtype=torch.long,
                                device=s_logits.device).reshape(-1)
            ce = F.cross_entropy(s_logits.reshape(-1, V), t, reduction="none")
            ce_loss = (ce * m.reshape(-1)).sum() / denom
            loss = loss + float(ce_weight) * ce_loss

        return loss

    def train_step(model, micro_batches, lr: float) -> dict:
        return _accumulate_and_step(student_model, optimizer, params, _loss, micro_batches,
                                    lr, grad_clip, scaler, balancer, load_reduce,
                                    ep_group=ep_group)

    return train_step


# --- optimizer-state (de)serialization for within-backend resume ------------
def _pt_path(path: str) -> str:
    path = str(path)
    return path if path.endswith(".pt") else path + ".pt"


def save_optimizer(optimizer, path: str) -> None:
    torch.save(optimizer.state_dict(), _pt_path(path))


def load_optimizer(optimizer, path: str) -> None:
    # weights_only=False: this is our own trusted optimizer bundle (tensors + the
    # param_group hyperparameters), not untrusted input.
    optimizer.load_state_dict(torch.load(_pt_path(path), weights_only=False))

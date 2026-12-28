"""Muon optimizer + hybrid Muon/AdamW container (#237). Below the seam — imports torch.

Muon (MomentUm Orthogonalized by Newton-Schulz) orthogonalizes the momentum-accumulated
gradient of 2D hidden weight matrices via a 5-iteration quintic Newton-Schulz iteration
before applying the update, reaching target loss in fewer steps than AdamW on those params.
Everything else (embeddings, LM head, router, dt_proj, norms, biases, conv weights — see
`is_muon_param` in `src.model.blocks`) stays on AdamW. `HybridOptimizer` wraps one of each
so `cuda_train_step._accumulate_and_step` can drive them through the single
`optimizer.{param_groups,zero_grad,step,state_dict,load_state_dict}` surface it already uses.

The two-LR hazard: `_accumulate_and_step` writes `group["lr"] = lr` on EVERY param group
every step (a schedule value), so Muon cannot store its own learning rate in `group["lr"]`
— it would be clobbered. Instead Muon stores a constant `lr_scale = muon_lr / base_lr` in
its defaults and computes `group["lr"] * lr_scale` fresh inside `step()`.

The FSDP2 hazard (#271, see `.claude/plans/issue-271.md`'s "Muon hazard" note): under
`fully_shard`, `p` and `p.grad` are `DTensor`s. Newton-Schulz's `X @ X.T` etc. do NOT
crash on a DTensor — they "work" via IMPLICIT redistribute, which is worse than a crash:
5 NS iterations x 2 matmuls each is ~10 hidden all-gather/reduce-scatter round-trips per
Muon param per step, invisible in a profile unless you know to look. `Muon.step` below
gathers the momentum buffer to a full tensor ONCE (one explicit collective),
orthogonalizes in fp32 on the full matrix (mathematically identical to the
single-process path — the whole point, since it makes this a *correctness* fix, testable
against the non-distributed oracle, not just an optimization), then redistributes the
result back to the local shard before applying. `p.shape` on a DTensor is already the
GLOBAL shape, so the non-square rescale below needed no change.
"""

from __future__ import annotations

import math

import torch
from torch.distributed.tensor import DTensor, distribute_tensor


# Minimax-optimal BF16-safe Polar Express quintic coefficients (Amsel et al.,
# arXiv:2505.16932). Each step applies X <- a*X + (b*A + c*A^2) @ X with A = X @ X.T
# after pre-scaling by 1.02 * ||X||_F so spectral radius stays safely inside the
# polynomial convergence interval even under BF16 rounding. For steps > 5, repeat the
# asymptotic Remez fixed-point tuple.
_POLAR_EXPRESS_COEFFS: tuple[tuple[float, float, float], ...] = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.368129193342300, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)


def _newton_schulz5_fixed(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Legacy fixed-coefficient 5-step quintic Newton-Schulz (kept for test comparisons)."""
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    X = X / (X.norm() + 1e-7)
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


def _polar_express(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Orthogonalize `G` (2D) via `steps` Polar Express minimax-optimal iterations (#457).

    Runs in fp32 regardless of the param dtype so it stays deterministic under fp16/bf16
    training configs — required for the smoke gate's bit-exact resume assertion (the
    orthogonalized update must reproduce identically from a restored momentum buffer).
    """
    assert G.ndim == 2
    X = G.float()
    X = X / (X.norm() * 1.02 + 1e-7)
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    for i in range(steps):
        a, b, c = _POLAR_EXPRESS_COEFFS[min(i, len(_POLAR_EXPRESS_COEFFS) - 1)]
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


def _polar_express_batched(G: torch.Tensor, steps: int = 5, *, use_bf16: bool = False) -> torch.Tensor:
    """Batched Polar Express orthogonalization over `(B, m, n)` 2D matrices via `torch.bmm`.

    When `use_bf16=True` on CUDA, runs the minimax-optimal BF16-safe Polar Express
    polynomial (Amsel et al., arXiv:2505.16932) in `bfloat16` for 2x Tensor Core throughput.
    """
    assert G.ndim == 3
    X = G.float()
    norms = X.flatten(1).norm(dim=1).clamp_min(0.0)
    X = X / (norms[:, None, None] * 1.02 + 1e-7)
    if use_bf16 and G.is_cuda:
        X = X.to(torch.bfloat16)
    transposed = X.shape[1] > X.shape[2]
    if transposed:
        X = X.transpose(1, 2).contiguous()
    for i in range(steps):
        a, b, c = _POLAR_EXPRESS_COEFFS[min(i, len(_POLAR_EXPRESS_COEFFS) - 1)]
        A = torch.bmm(X, X.transpose(1, 2))
        B = b * A + c * torch.bmm(A, A)
        X = a * X + torch.bmm(B, X)
    if transposed:
        X = X.transpose(1, 2).contiguous()
    return X.to(G.dtype)


def _newton_schulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Backward-compatible alias delegating to Polar Express orthogonalization (#457)."""
    return _polar_express(G, steps=steps)


class Muon(torch.optim.Optimizer):
    """SGD-momentum + Newton-Schulz orthogonalization, for 2D hidden weight matrices only.

    `lr` seeds `group["lr"]` (so it starts sane before the first scheduled write); the
    effective per-step learning rate is always `group["lr"] * lr_scale` — see the module
    docstring for why the scale (not the raw lr) is what Muon owns.
    """

    def __init__(self, params, lr: float, lr_scale: float,
                momentum: float = 0.95, ns_steps: int = 5,
                weight_decay: float = 0.0, rms_scale: bool = False,
                bf16_ns: bool = False, dp_group=None):
        if weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0.0, got {weight_decay}")
        self._dp_group = dp_group
        defaults = dict(
            lr=lr,
            lr_scale=lr_scale,
            momentum=momentum,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
            rms_scale=rms_scale,
            bf16_ns=bf16_ns,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        import torch.distributed as dist
        from torch.distributed.tensor import Shard

        loss = closure() if closure is not None else None
        chunk_size = 64
        for group in self.param_groups:
            eff_lr = group["lr"] * group["lr_scale"]
            momentum = group["momentum"]
            ns_steps = group["ns_steps"]
            weight_decay = group.get("weight_decay", 0.0)
            rms_scale = group.get("rms_scale", False)
            use_bf16 = bool(group.get("bf16_ns", False))

            plain_buckets: dict[tuple, list[tuple[torch.Tensor, torch.Tensor]]] = {}
            dt_buckets: dict[tuple, list[tuple[torch.Tensor, torch.Tensor]]] = {}
            fused_3d_items: list[tuple[torch.Tensor, torch.Tensor]] = []
            fallback_items: list[tuple[torch.Tensor, torch.Tensor]] = []

            # Group local parameter/buffer/grad shards by (device, dtype) for fused
            # `_foreach_*` weight decay and momentum accumulation instead of per-param loops.
            wd_groups: dict[tuple, list[torch.Tensor]] = {}
            mom_groups: dict[tuple, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}

            for p in group["params"]:
                if p.grad is None:
                    continue
                p_is_dt = isinstance(p, DTensor)
                p_loc = p.to_local() if p_is_dt else p
                p_raw = p_loc.data if isinstance(p_loc, torch.nn.Parameter) else p_loc
                p_is_subclass = type(p_raw) is not torch.Tensor
                state = self.state[p]
                if "momentum_buffer" not in state:
                    if p_is_subclass:
                        base_t = getattr(p_loc, "_tensor", p_loc)
                        zeros_loc = torch.zeros(base_t.shape, dtype=base_t.dtype, device=base_t.device)
                        state["momentum_buffer"] = (
                            DTensor.from_local(zeros_loc, p.device_mesh, p.placements, run_check=False)
                            if p_is_dt
                            else zeros_loc
                        )
                    else:
                        state["momentum_buffer"] = torch.zeros_like(p)
                buf = state["momentum_buffer"]

                b_is_dt = isinstance(buf, DTensor)
                g_is_dt = isinstance(p.grad, DTensor)
                if weight_decay > 0.0 and p_loc.numel() > 0:
                    if p_is_subclass:
                        p.mul_(1.0 - eff_lr * weight_decay)
                    else:
                        wd_groups.setdefault((p_loc.device, p_loc.dtype), []).append(p_loc)
                same_dt_layout = (
                    (not b_is_dt and not g_is_dt)
                    or (
                        b_is_dt and g_is_dt
                        and buf.device_mesh == p.grad.device_mesh
                        and buf.placements == p.grad.placements
                    )
                )
                if same_dt_layout:
                    b_loc = buf.to_local() if b_is_dt else buf
                    g_loc = p.grad.to_local() if g_is_dt else p.grad
                    if b_loc.numel() > 0 and g_loc.numel() > 0:
                        if (
                            type(b_loc) is torch.Tensor
                            and type(g_loc) is torch.Tensor
                            and b_loc.dtype == g_loc.dtype
                            and b_loc.device == g_loc.device
                        ):
                            bs, gs = mom_groups.setdefault((b_loc.device, b_loc.dtype), ([], []))
                            bs.append(b_loc)
                            gs.append(g_loc)
                        else:
                            b_loc.mul_(momentum).add_(g_loc)
                else:
                    buf.mul_(momentum).add_(p.grad)

                if p.ndim == 3:
                    fused_3d_items.append((p, buf))
                elif p_is_subclass:
                    fallback_items.append((p, buf))
                elif isinstance(buf, DTensor):
                    mesh = buf.device_mesh
                    placements = buf.placements
                    if (
                        mesh.ndim == 1
                        and isinstance(placements[0], Shard)
                        and placements[0].dim == 0
                        and mesh.size() > 1
                        and p.shape[0] % mesh.size() == 0
                        and tuple(buf.to_local().shape) == (p.shape[0] // mesh.size(), p.shape[1])
                        and tuple(p.to_local().shape) == (p.shape[0] // mesh.size(), p.shape[1])
                    ):
                        key = (tuple(p.shape), buf.dtype, id(mesh))
                        dt_buckets.setdefault(key, []).append((p, buf))
                    else:
                        fallback_items.append((p, buf))
                else:
                    key = (tuple(p.shape), buf.dtype, str(buf.device))
                    plain_buckets.setdefault(key, []).append((p, buf))

            if wd_groups:
                wd_factor = 1.0 - eff_lr * weight_decay
                for p_list in wd_groups.values():
                    torch._foreach_mul_(p_list, wd_factor)
            for b_list, g_list in mom_groups.values():
                torch._foreach_mul_(b_list, momentum)
                torch._foreach_add_(b_list, g_list)

            def _scale_for(shape: tuple[int, ...]) -> float:
                if rms_scale:
                    return 0.2 * (max(shape[0], shape[1]) ** 0.5)
                return max(1.0, shape[0] / shape[1]) ** 0.5

            # 0. Fused 3D MoE expert weights `(E, in, out)` (transposed relative to nn.Linear):
            # Shard(0) DTensor local shards already contain complete 2D expert matrices ->
            # zero-comm local batched Polar Express! For `w_gate_up` (`_muon_split_last_dim=2`),
            # split gate & up so each `(D, d_ff)` matrix orthogonalizes and scales identically
            # to separate `nn.Linear` experts.
            def _ortho_3d(t3d: torch.Tensor, param: torch.Tensor) -> tuple[torch.Tensor, float]:
                transposed_layout = bool(getattr(param, "_muon_transposed", False))
                split_n = int(getattr(param, "_muon_split_last_dim", 1))
                if split_n > 1 and t3d.shape[2] % split_n == 0:
                    parts = list(torch.chunk(t3d, split_n, dim=2))
                    batched = torch.cat(parts, dim=0)
                    upd_batched = _polar_express_batched(batched, ns_steps, use_bf16=use_bf16)
                    upd = torch.cat(torch.chunk(upd_batched, split_n, dim=0), dim=2)
                    m_dim, n_dim = t3d.shape[1], t3d.shape[2] // split_n
                else:
                    upd = _polar_express_batched(t3d, ns_steps, use_bf16=use_bf16)
                    m_dim, n_dim = t3d.shape[1], t3d.shape[2]
                scale_shape = (n_dim, m_dim) if transposed_layout else (m_dim, n_dim)
                return upd, _scale_for(scale_shape)

            for p, buf in fused_3d_items:
                is_dt = isinstance(buf, DTensor)
                if is_dt and not (
                    buf.device_mesh.ndim == 1
                    and isinstance(buf.placements[0], Shard)
                    and buf.placements[0].dim == 0
                ):
                    full_b = buf.full_tensor()
                    upd_full, scale = _ortho_3d(full_b, p)
                    upd = distribute_tensor(upd_full, buf.device_mesh, buf.placements)
                    p.add_(upd, alpha=-eff_lr * scale)
                    continue
                local_b = buf.to_local() if is_dt else buf
                local_p = p.to_local() if is_dt else p
                if local_b.shape[0] == 0:
                    continue
                upd, scale = _ortho_3d(local_b, p)
                local_p.add_(upd, alpha=-eff_lr * scale)

            # 1. Batched plain (non-DTensor) 2D params (single GPU, DDP, or resident EP experts)
            use_ddp_shard = (
                self._dp_group is not None
                and dist.is_initialized()
                and dist.get_world_size(self._dp_group) > 1
            )
            ddp_world = dist.get_world_size(self._dp_group) if use_ddp_shard else 1
            ddp_rank = dist.get_rank(self._dp_group) if use_ddp_shard else 0
            for (shape, _, _), items in plain_buckets.items():
                scale = _scale_for(shape)
                if len(items) == 1 and not use_ddp_shard:
                    p, buf = items[0]
                    if use_bf16 and buf.is_cuda:
                        p.add_(_polar_express_batched(buf.unsqueeze(0), ns_steps, use_bf16=True)[0], alpha=-eff_lr * scale)
                    else:
                        p.add_(_polar_express(buf, ns_steps), alpha=-eff_lr * scale)
                    continue
                for start in range(0, len(items), chunk_size):
                    chunk = items[start:start + chunk_size]
                    C = len(chunk)
                    if use_ddp_shard and C >= ddp_world:
                        # Shard Polar Express across DP ranks and all-gather updates (#618).
                        c_per_rank = (C + ddp_world - 1) // ddp_world
                        C_pad = c_per_rank * ddp_world
                        r_start = ddp_rank * c_per_rank
                        r_end = min(C, r_start + c_per_rank)
                        owned_bufs = [chunk[i][1] for i in range(r_start, r_end)]
                        if len(owned_bufs) < c_per_rank:
                            pad_t = chunk[0][1].new_zeros(shape)
                            owned_bufs.extend([pad_t] * (c_per_rank - len(owned_bufs)))
                        owned_stack = torch.stack(owned_bufs, dim=0)
                        owned_upd = _polar_express_batched(owned_stack, ns_steps, use_bf16=use_bf16).contiguous()
                        gathered = torch.empty(
                            (C_pad, *shape), dtype=owned_upd.dtype, device=owned_upd.device
                        )
                        dist.all_gather_into_tensor(gathered, owned_upd, group=self._dp_group)
                        updates = gathered[:C]
                    else:
                        stacked = torch.stack([b for _, b in chunk], dim=0)
                        updates = _polar_express_batched(stacked, ns_steps, use_bf16=use_bf16)
                    if chunk:
                        torch._foreach_add_(
                            [p for p, _ in chunk],
                            list(updates.unbind(0)),
                            alpha=-eff_lr * scale,
                        )

            # 2. Batched + DP-sharded FSDP2 Shard(0) DTensor params via all_to_all_single
            for (shape, dtype, _), items in dt_buckets.items():
                scale = _scale_for(shape)
                mesh = items[0][1].device_mesh
                S = mesh.size()
                pg = mesh.get_group()
                m, n = shape
                m_s = m // S
                for start in range(0, len(items), chunk_size):
                    chunk = items[start:start + chunk_size]
                    C = len(chunk)
                    c_per_rank = (C + S - 1) // S
                    C_pad = c_per_rank * S
                    locals_list = [b.to_local() for _, b in chunk]
                    if C_pad > C:
                        pad_t = locals_list[0].new_zeros((m_s, n))
                        locals_list.extend([pad_t] * (C_pad - C))
                    # (S, c_per_rank, m_s, n) -> rank r owns matrices [r*c_per_rank:(r+1)*c_per_rank]
                    send_buf = torch.stack(locals_list, dim=0).reshape(S, c_per_rank, m_s, n).contiguous()
                    recv_buf = torch.empty_like(send_buf)
                    dist.all_to_all_single(recv_buf, send_buf, group=pg)
                    # recv_buf[src_rank, j] is row-shard src_rank of matrix j owned by this rank
                    full_owned = recv_buf.permute(1, 0, 2, 3).reshape(c_per_rank, m, n).contiguous()
                    upd_owned = _polar_express_batched(full_owned, ns_steps, use_bf16=use_bf16)
                    send_back = upd_owned.reshape(c_per_rank, S, m_s, n).permute(1, 0, 2, 3).contiguous()
                    recv_back = torch.empty_like(send_back)
                    dist.all_to_all_single(recv_back, send_back, group=pg)
                    upd_local = recv_back.reshape(C_pad, m_s, n)
                    if chunk:
                        torch._foreach_add_(
                            [p.to_local() for p, _ in chunk],
                            list(upd_local[:C].unbind(0)),
                            alpha=-eff_lr * scale,
                        )

            # 3. Fallback for uneven shapes / non-Shard(0) / single-rank DTensors
            for p, buf in fallback_items:
                if isinstance(buf, DTensor):
                    full_update = _polar_express(buf.full_tensor(), ns_steps)
                    update = distribute_tensor(full_update, buf.device_mesh, buf.placements)
                else:
                    update = _polar_express(buf, ns_steps)
                scale = _scale_for(tuple(p.shape))
                p.add_(update, alpha=-eff_lr * scale)
        return loss


class HybridOptimizer:
    """Wraps an AdamW sub-optimizer (everything else) and a Muon sub-optimizer (2D hidden
    weight matrices), exposing the subset of `torch.optim.Optimizer`'s surface that
    `cuda_train_step.py` and `checkpoint.py` use: `param_groups`, `zero_grad`, `step`,
    `state_dict`, `load_state_dict`. Deliberately does NOT subclass `torch.optim.Optimizer`
    — that base class's `__init__` expects a single flat param-group list, which doesn't fit
    a container of two independent optimizers.

    Either sub-optimizer may be `None` (empty partition — e.g. a config with no 2D
    non-excluded param, not the real case but cheap to guard); its methods then no-op.
    """

    def __init__(self, adam, muon):
        self.adam = adam
        self.muon = muon

    @property
    def param_groups(self):
        # MUST return the sub-optimizers' live group dicts (not copies): this is a fresh
        # list each call, but its elements are the real dicts, so the scheduler's
        # `group["lr"] = lr` write (see `_accumulate_and_step`) reaches both real
        # optimizers — Muon then re-derives its effective lr via `lr_scale` in `step()`.
        groups = []
        if self.adam is not None:
            groups += self.adam.param_groups
        if self.muon is not None:
            groups += self.muon.param_groups
        return groups

    def zero_grad(self, set_to_none: bool = True):
        if self.adam is not None:
            self.adam.zero_grad(set_to_none=set_to_none)
        if self.muon is not None:
            self.muon.zero_grad(set_to_none=set_to_none)

    def step(self, closure=None):
        if self.adam is not None:
            self.adam.step()
        if self.muon is not None:
            self.muon.step()
        return closure() if closure is not None else None

    def state_dict(self):
        return {
            "adam": self.adam.state_dict() if self.adam is not None else None,
            "muon": self.muon.state_dict() if self.muon is not None else None,
        }

    def load_state_dict(self, sd):
        if self.adam is not None and sd.get("adam") is not None:
            self.adam.load_state_dict(sd["adam"])
        if self.muon is not None and sd.get("muon") is not None:
            self.muon.load_state_dict(sd["muon"])

    # --- DCP bridge (#271) -------------------------------------------------
    # torch.distributed.checkpoint's state_dict helpers (`get_state_dict`/
    # `set_state_dict`, used by `cuda_distributed.save_resume_dcp`/`load_resume_dcp` for
    # world-size-resharding resume) expect a real `torch.optim.Optimizer`, correlated to
    # `model` to resolve DTensor sharding info — a plain `sub.state_dict()` call has no
    # such correlation. `HybridOptimizer` is deliberately NOT an `Optimizer` subclass
    # (see the class docstring), so it cannot be handed to those helpers directly; this
    # unwraps it into its real sub-optimizers instead. `Muon` and `torch.optim.AdamW`
    # both ARE real `Optimizer`s, so each can be DCP-bridged independently.
    def real_optimizers(self) -> list:
        return [o for o in (self.adam, self.muon) if o is not None]


def _scale_rows_dtensor_safe(weight: torch.Tensor, row_scale: torch.Tensor) -> None:
    """Multiply rows of 2D `weight` by `(weight.shape[0], 1)` `row_scale` in-place.

    Safe for both plain `torch.Tensor` and FSDP2 `Shard(0)` `DTensor`s: distributes
    `row_scale` onto `weight`'s mesh/placements before `weight.mul_(row_scale)` so
    no dim-0 DTensor slice mutation occurs.
    """
    if isinstance(weight, DTensor):
        row_scale = distribute_tensor(row_scale, weight.device_mesh, weight.placements)
    weight.mul_(row_scale)


def _scale_tensor_dtensor_safe(weight: torch.Tensor, scale: float) -> None:
    """Multiply `weight` (1D or ND plain `torch.Tensor` or FSDP2 `DTensor`) by scalar `scale`."""
    if isinstance(weight, DTensor):
        s = torch.full(weight.shape, scale, device=weight.device, dtype=weight.dtype)
        s = distribute_tensor(s, weight.device_mesh, weight.placements)
        weight.mul_(s)
    else:
        weight.mul_(scale)


@torch.no_grad()
def apply_qk_clip(model, max_logits_per_layer, threshold: float) -> dict:
    """MuonClip QK-clip (#457, arXiv:2507.20534): adaptively rescale per-head W_Q / W_K
    projections on hybrid attention layers whenever max pre-softmax logits exceed
    `threshold`.

    For each head `h` with `s_max > threshold`, sets `gamma = threshold / s_max`:
      - Standard MHA (`qkv_proj`): scales head `h`'s Q and K slices by `sqrt(gamma)`.
      - MLA (`use_mla=True`): scales head `h`'s `q_proj` and `w_uk` slices by `sqrt(gamma)`,
        and `q_rope_proj` slice by `gamma` (leaving shared `w_kr` untouched so non-exceeding
        heads are unaffected).
    """
    if threshold <= 0:
        raise ValueError(f"qk_clip threshold must be > 0, got {threshold}")
    blocks = model.attention_blocks()
    if len(blocks) != len(max_logits_per_layer):
        raise ValueError(
            f"got {len(max_logits_per_layer)} logit vectors for {len(blocks)} attention layers."
        )
    overall_max: float | None = None
    triggers = 0
    for block, head_max in zip(blocks, max_logits_per_layer):
        if head_max is None:
            continue
        vals = head_max.detach().float().tolist()
        triggered: list[tuple[int, float, float]] = []
        for h, s_max in enumerate(vals):
            if overall_max is None or s_max > overall_max:
                overall_max = float(s_max)
            if s_max > threshold:
                gamma = float(threshold) / float(s_max)
                triggered.append((h, gamma, gamma ** 0.5))
        if not triggered:
            continue
        triggers += len(triggered)
        Dh = block.Dh
        if block.use_mla:
            dr = block.dr
            q_w = block.q_proj.weight
            uk_w = block.w_uk.weight
            qr_w = block.q_rope_proj.weight
            q_scale = torch.ones((q_w.shape[0], 1), device=q_w.device, dtype=q_w.dtype)
            uk_scale = torch.ones((uk_w.shape[0], 1), device=uk_w.device, dtype=uk_w.dtype)
            qr_scale = torch.ones((qr_w.shape[0], 1), device=qr_w.device, dtype=qr_w.dtype)
            for h, gamma, sqrt_gamma in triggered:
                q_scale[h * Dh:(h + 1) * Dh] = sqrt_gamma
                uk_scale[h * Dh:(h + 1) * Dh] = sqrt_gamma
                qr_scale[h * dr:(h + 1) * dr] = gamma
            _scale_rows_dtensor_safe(q_w, q_scale)
            _scale_rows_dtensor_safe(uk_w, uk_scale)
            _scale_rows_dtensor_safe(qr_w, qr_scale)
        elif getattr(block, "use_qk_norm", False):
            # QK-Norm (#489): RMSNorm is scale-invariant, so scaling pre-norm qkv_proj
            # would not reduce attention logits and would decay qkv_proj toward 0.
            # Rescale post-norm q_norm/k_norm weights by sqrt(min_gamma) instead.
            min_gamma = min(gamma for _, gamma, _ in triggered)
            scale = math.sqrt(min_gamma)
            _scale_tensor_dtensor_safe(block.q_norm.weight, scale)
            _scale_tensor_dtensor_safe(block.k_norm.weight, scale)
        else:
            H = block.H
            H_kv = getattr(block, "H_kv", H)
            qkv_w = block.qkv_proj.weight
            qkv_scale = torch.ones((qkv_w.shape[0], 1), device=qkv_w.device, dtype=qkv_w.dtype)
            if H_kv < H:
                # GQA (#489): multiple query heads share each KV head; scale only the
                # triggered query head rows by `gamma` (leaving shared KV rows untouched
                # so non-exceeding query heads in the same KV group are unaffected).
                for h, gamma, _sqrt_gamma in triggered:
                    q_start = h * Dh
                    qkv_scale[q_start:q_start + Dh] = gamma
            else:
                for h, _gamma, sqrt_gamma in triggered:
                    q_start = h * Dh
                    k_start = H * Dh + h * Dh
                    qkv_scale[q_start:q_start + Dh] = sqrt_gamma
                    qkv_scale[k_start:k_start + Dh] = sqrt_gamma
            _scale_rows_dtensor_safe(qkv_w, qkv_scale)
    if overall_max is None:
        return {}
    return {
        "qk_clip_max_logit": overall_max,
        "qk_clip_triggers": triggers,
    }

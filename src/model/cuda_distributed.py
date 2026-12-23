"""FSDP2 + in-node expert-parallel plumbing for the CUDA backend (#271). Below the
seam — imports torch/torch.distributed. This is the SEVENTH module allowed to touch a
hardware library (see the seam list in `CLAUDE.md`, updated alongside this file).

Everything here is process-group lifecycle, mesh construction, and collectives — the
*mechanism*. The policy math (partition sizes, who owns which expert) lives in the
portable `src/train/parallel.py`; this module supplies the real `torch.distributed`
collectives that policy's injected callables (`reduce_loads`'s `all_reduce_fn`) need.

Host note (see `.claude/plans/issue-271.md`): `fully_shard` MUST always be called with
an explicit `mesh=` — the no-mesh form resolves the default accelerator and crashes on
macOS (`torch.mps` has no `is_initialized`), which would take `full-macos` CI red. Every
function below that builds an FSDP unit takes `mesh` explicitly for that reason.
"""

from __future__ import annotations

import json
import os
from typing import Any, Callable, List, Optional

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard


# --------------------------------------------------------------------------- #
# Process-group lifecycle
# --------------------------------------------------------------------------- #
def is_distributed() -> bool:
    """True once `init_distributed()` has set up a live default process group."""
    return dist.is_available() and dist.is_initialized()


def init_distributed(*, backend: Optional[str] = None) -> None:
    """Initialize the default process group from `torchrun`'s environment
    (`RANK`/`WORLD_SIZE`/`LOCAL_RANK`/`MASTER_ADDR`/`MASTER_PORT`).

    `backend` defaults to `"nccl"` on a real CUDA device, `"gloo"` otherwise (the CPU
    path this repo's gloo-sim tests and `scripts/train_dist.py --nproc_per_node=N` on a
    CPU host both use). A no-op if already initialized — safe to call from both
    `scripts/train_dist.py` and a test's own setup without double-init errors.
    """
    if is_distributed():
        return
    if backend is None:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
    init_kw: dict[str, Any] = {"backend": backend}
    if torch.cuda.is_available() and "LOCAL_RANK" in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        if backend == "nccl":
            import inspect
            if "device_id" in inspect.signature(dist.init_process_group).parameters:
                init_kw["device_id"] = torch.device(f"cuda:{local_rank}")
    dist.init_process_group(**init_kw)


def shutdown() -> None:
    if is_distributed():
        dist.destroy_process_group()


def barrier() -> None:
    if is_distributed():
        dist.barrier()


def get_rank() -> int:
    return dist.get_rank() if is_distributed() else 0


def get_world_size() -> int:
    return dist.get_world_size() if is_distributed() else 1


def is_primary() -> bool:
    """True on rank 0 (or when not distributed at all) — the rank allowed to write the
    committed checkpoint slot (see `src/train/checkpoint.py`'s `is_primary` param)."""
    return get_rank() == 0


# --------------------------------------------------------------------------- #
# Device mesh: a (dp_size, ep_size) 2D mesh. `mesh["dp"]` is what FSDP2 shards params
# over; `mesh["ep"]` (via `.get_group()`) is the process group `MoEBlock`'s all-to-all
# dispatch uses. ep_size == 1 degenerates to a pure-dp 1D-equivalent mesh.
# --------------------------------------------------------------------------- #
def build_mesh(dp_size: int, ep_size: int) -> DeviceMesh:
    device_type = "cuda" if torch.cuda.is_available() else "cpu"
    if dp_size * ep_size != get_world_size():
        raise ValueError(
            f"dp_size ({dp_size}) * ep_size ({ep_size}) = {dp_size * ep_size} does not "
            f"match world_size ({get_world_size()})."
        )
    return init_device_mesh(device_type, (dp_size, ep_size), mesh_dim_names=("dp", "ep"))


def ep_group(mesh: DeviceMesh):
    """The process group spanning the EP dimension of `mesh` (`None` at ep_size == 1's
    trivial single-rank groups, which is still a valid, degenerate group to pass
    through — `dist.all_to_all_single` on a size-1 group is a no-op copy)."""
    return mesh["ep"].get_group()


def dp_mesh(mesh: DeviceMesh) -> DeviceMesh:
    return mesh["dp"]


# --------------------------------------------------------------------------- #
# FSDP2 wrapping
# --------------------------------------------------------------------------- #
def wrap_backbone(
    model,
    mesh: DeviceMesh,
    *,
    reshard_after_forward: bool = True,
    resident_ep_experts: bool = True,
    dp_mode: str = "fsdp2",
) -> Any:
    """Wrap `model`'s layers + remaining top-level leaves with FSDP2 (`fully_shard`) —
    ZeRO-2 (`reshard_after_forward=False`, keep params materialized after forward, less
    comm — the small-rung default) or ZeRO-3-equivalent (`True` — Large A). `mesh` is
    ALWAYS passed explicitly (see module docstring).

    Wraps `model.layers[i]` individually, then `model.embedding` (and `model.lm_head`
    when untied) — NOT a final root `fully_shard(model, ...)` call. This differs from
    the textbook "per-layer + root" FSDP2 recipe; the deviation is a REAL finding from
    this host, not a simplification:

    `fully_shard` implements itself by swapping `module.__class__` to a dynamically
    injected `FSDP<Cls>` subclass. `CUDAMambaModel(ModelInterface, nn.Module)` inherits
    from `ModelInterface(ABC)`; the ABC metaclass gives its instances a different
    internal layout (`_abc_impl`) than a plain `nn.Module`, and that class-swap raises
    `TypeError: __class__ assignment: ... object layout differs` — reproduced in-session
    with a minimal `class M(ABC, nn.Module)` wrapped in `fully_shard`, independent of
    anything else in this model. Per-layer blocks (`MambaBlock`/`AttentionBlock`/
    `MoEBlock`) are plain `nn.Module` subclasses and wrap fine; only the ABC-rooted
    top-level model cannot itself be a `fully_shard` target.

    Resident Expert-Parallel sharding (`resident_ep_experts=True`, #532): when an
    `MoEBlock` (standalone or `layer.moe` inside `PairedBlock`) has `ep_size > 1`,
    sparse routed `moe.experts` stay resident on their owning EP ranks without FSDP2
    wrapping or per-microbatch all-gather (OLMo-core 3 lesson). Dense 2D submodules
    (`router`, `shared_experts`, `latent_down`/`latent_up`) remain FSDP2-sharded over
    `mesh`, and when `mesh.size() > 1` post-accumulate grad hooks average `moe.experts`,
    `moe.norm`, and `moe.latent_norm` gradients across DP to preserve exact fp32 parity.

    Wrapping `model.embedding` directly (rather than via a root call) still gives the
    tied embedding (`_head` reads `self.embedding.weight.t()`) shard-consistency: both
    reads hit the SAME sharded parameter object, not two independently-resharded
    copies — the property the textbook root-wrap would have given for free.
    `model.norm_f` (a handful of scalars) is deliberately left unsharded — there is
    nothing to save there.
    """
    from .cuda_backend import AttentionBlock, GDN2Block, MoEBlock, PairedBlock

    if dp_mode not in ("fsdp2", "ddp"):
        raise ValueError(f"dp_mode={dp_mode!r} must be one of 'fsdp2', 'ddp'")
    model._dp_mode = dp_mode
    model._fsdp_reshard_after_forward = bool(reshard_after_forward)

    def _make_dp_avg_hook(group, size: int):
        def _hook(param: torch.Tensor) -> None:
            if getattr(model, "_defer_unsharded_dp_sync", False):
                return
            if param.grad is not None:
                dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, group=group)
                param.grad.div_(size)
        return _hook

    if dp_mode == "ddp":
        # Replicated DDP mode: zero FSDP2 all-gathers; syncs all trainable params once
        # per step via coalesced bucketed all_reduce (requires symmetric grad presence
        # across DP ranks, guaranteed by CUDAMambaModel's zero-tied MoE experts).
        if mesh.size() > 1:
            dp_group = mesh.get_group()
            dp_size = mesh.size()
            seen_ids: set[int] = set()
            ddp_params: List[torch.nn.Parameter] = []
            for p in model.parameters():
                if p.requires_grad and id(p) not in seen_ids:
                    seen_ids.add(id(p))
                    ddp_params.append(p)
                    p.register_post_accumulate_grad_hook(_make_dp_avg_hook(dp_group, dp_size))
            model._unsharded_dp_sync = (dp_group, dp_size, ddp_params)
            model._defer_unsharded_dp_sync = False
        return model

    use_bf16_mp = (
        getattr(getattr(model, "config", None), "precision", "fp32") == "bf16"
        and mesh.device_type == "cuda"
    )
    mp_policy = (
        MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        if use_bf16_mp
        else None
    )
    fsdp_fp32_kw: dict[str, Any] = {"mesh": mesh, "reshard_after_forward": reshard_after_forward}
    fsdp_bf16_kw: dict[str, Any] = dict(fsdp_fp32_kw)
    if mp_policy is not None:
        fsdp_bf16_kw["mp_policy"] = mp_policy

    unsharded_modules: List[Any] = []

    def _wrap_moe_block(moe: MoEBlock) -> None:
        if resident_ep_experts and getattr(moe, "ep_size", 1) > 1:
            # Keep sparse routed experts resident on their owning EP ranks (no FSDP2
            # all-gather per microbatch). Keep router in FP32 (#488 guard); shard
            # dense BF16 submodules over `mesh` with `mp_policy`.
            fully_shard(moe.router, **fsdp_fp32_kw)
            for se in getattr(moe, "shared_experts", ()):
                fully_shard(se, **fsdp_bf16_kw)
            latent_down = getattr(moe, "latent_down", None)
            if latent_down is not None:
                fully_shard(latent_down, **fsdp_bf16_kw)
            latent_up = getattr(moe, "latent_up", None)
            if latent_up is not None:
                fully_shard(latent_up, **fsdp_bf16_kw)
            unsharded_modules.append(moe.experts)
            unsharded_modules.append(moe.norm)
            latent_norm = getattr(moe, "latent_norm", None)
            if latent_norm is not None:
                unsharded_modules.append(latent_norm)
        elif mp_policy is not None:
            # Keep router in FP32 (#488 guard) while sharding heavy expert weights in BF16.
            fully_shard(moe.router, **fsdp_fp32_kw)
            fully_shard(moe.experts, **fsdp_bf16_kw)
            for se in getattr(moe, "shared_experts", ()):
                fully_shard(se, **fsdp_bf16_kw)
            latent_down = getattr(moe, "latent_down", None)
            if latent_down is not None:
                fully_shard(latent_down, **fsdp_bf16_kw)
            latent_up = getattr(moe, "latent_up", None)
            if latent_up is not None:
                fully_shard(latent_up, **fsdp_bf16_kw)
            unsharded_modules.append(moe.norm)
            latent_norm = getattr(moe, "latent_norm", None)
            if latent_norm is not None:
                unsharded_modules.append(latent_norm)
        else:
            fully_shard(moe, **fsdp_fp32_kw)
        if getattr(moe, "_use_fused_3d", False):
            moe.experts.w_gate_up._muon_transposed = True
            moe.experts.w_gate_up._muon_split_last_dim = 2
            moe.experts.w_down._muon_transposed = True

    def _wrap_mixer(mixer) -> None:
        # Keep MambaBlock FP32-unsharded so SelectiveSSM (dt_proj, A_log, D) never truncates
        # to BF16; AttentionBlock and GDN2Block safely use BF16 param_dtype.
        if isinstance(mixer, (AttentionBlock, GDN2Block)):
            fully_shard(mixer, **fsdp_bf16_kw)
        else:
            fully_shard(mixer, **fsdp_fp32_kw)

    for layer in model.layers:
        if isinstance(layer, PairedBlock):
            _wrap_mixer(layer.mixer)
            _wrap_moe_block(layer.moe)
        elif isinstance(layer, MoEBlock):
            _wrap_moe_block(layer)
        else:
            _wrap_mixer(layer)
    if getattr(model, "_use_engram", False) and hasattr(model, "engram_blocks"):
        for block in model.engram_blocks:
            fully_shard(block, **fsdp_bf16_kw)
    for block in getattr(model, "mtp_blocks", ()):
        fully_shard(block, **fsdp_fp32_kw)
    critic_heads = getattr(model, "critic_heads", None)
    if critic_heads is not None:
        for head in critic_heads.values():
            fully_shard(head, **fsdp_fp32_kw)
    fully_shard(model.embedding, **fsdp_fp32_kw)
    if not model._tie_embeddings:
        fully_shard(model.lm_head, **fsdp_fp32_kw)
    # `model.norm_f`, `model.attn_res` (#547), and resident EP expert/norm modules (#532)
    # are intentionally left unsharded. Register a post-accumulate grad hook so their
    # gradients are averaged across `mesh` (DP) on direct `.backward()` calls; during
    # multi-microbatch `_accumulate_and_step`, `_defer_unsharded_dp_sync` defers the
    # reduction to a single async wave via `sync_unsharded_dp_grads(model)`.
    if mesh.size() > 1:
        dp_group = mesh.get_group()
        dp_size = mesh.size()

        if hasattr(model, "norm_f") and model.norm_f is not None:
            unsharded_modules.append(model.norm_f)
        if getattr(model, "_use_block_attn_res", False) and hasattr(model, "attn_res"):
            unsharded_modules.append(model.attn_res)

        unsharded_params: List[torch.nn.Parameter] = []
        for mod in unsharded_modules:
            for p in mod.parameters():
                if p.requires_grad:
                    unsharded_params.append(p)
                    p.register_post_accumulate_grad_hook(_make_dp_avg_hook(dp_group, dp_size))
        model._unsharded_dp_sync = (dp_group, dp_size, unsharded_params)
        model._defer_unsharded_dp_sync = False
    return model


def sync_unsharded_dp_grads(model, *, bucket_mb: int = 64) -> None:
    """Coalesced bucketed DP gradient average for unsharded/DDP params after final microbatch."""
    info = getattr(model, "_unsharded_dp_sync", None)
    if info is None or not is_distributed():
        return
    dp_group, dp_size, params = info
    if dp_size <= 1 or not params:
        return
    inv = 1.0 / dp_size
    max_bytes = max(1, int(bucket_mb)) * 1024 * 1024

    by_key: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
    for p in params:
        if p.grad is not None:
            g = p.grad
            by_key.setdefault((g.device, g.dtype), []).append(g)

    for grads in by_key.values():
        bucket: list[torch.Tensor] = []
        bucket_bytes = 0

        def _flush(items: list[torch.Tensor]) -> None:
            if not items:
                return
            if len(items) == 1:
                g0 = items[0]
                dist.all_reduce(g0, op=dist.ReduceOp.SUM, group=dp_group)
                g0.mul_(inv)
                return
            flat = torch.cat([g.reshape(-1) for g in items])
            dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=dp_group)
            flat.mul_(inv)
            offset = 0
            for g in items:
                n = g.numel()
                g.copy_(flat[offset:offset + n].view_as(g))
                offset += n

        for g in grads:
            g_bytes = g.numel() * g.element_size()
            if g_bytes >= max_bytes:
                _flush(bucket)
                bucket = []
                bucket_bytes = 0
                _flush([g])
                continue
            if bucket and bucket_bytes + g_bytes > max_bytes:
                _flush(bucket)
                bucket = []
                bucket_bytes = 0
            bucket.append(g)
            bucket_bytes += g_bytes
        _flush(bucket)


# --------------------------------------------------------------------------- #
# Loss-Free-Balancing: all-reduce load counts BEFORE MoEBalancer.update (#271's
# sharpest correctness risk — see src/train/moe_balance.py and cuda_train_step.py).
# --------------------------------------------------------------------------- #
_MAX_EXACT_FP32_SUM = 2 ** 24   # exact integer range in fp32; see the docstring below


def all_reduce_loads(loads: List[List[float]], *, group=None) -> List[List[float]]:
    """Sum per-expert token counts across every rank in `group` (default: WORLD — every
    rank sees the SAME shard's disagreement, and only a world-wide reduction fixes it,
    not just a dp or ep sub-group).

    Flattens `[n_layers][n_experts]` into one fp32 tensor and does ONE
    `dist.all_reduce(SUM)`, not one per layer. Counts are integers carried in fp32; a
    SUM of integers is exact below `2**24` (~16.7M) — asserted here rather than assumed,
    because a silently-inexact sum would make `MoEBalancer.update`'s `sign()` diverge
    between ranks again, exactly the bug this function exists to prevent.
    """
    if not loads:
        return []
    n_layers = len(loads)
    n_experts = len(loads[0]) if loads[0] else 0
    # NCCL's collectives require CUDA tensors; gloo (the CPU/test backend) requires CPU
    # ones. Build `flat` on whichever device the GROUP's actual backend needs — not just
    # `torch.cuda.is_available()` — so this keeps working under gloo-on-a-CUDA-box (the
    # `[GLOO-SIM]` tests) as well as a real NCCL run.
    device = "cuda" if dist.get_backend(group) == "nccl" else "cpu"
    flat = torch.tensor([v for row in loads for v in row], dtype=torch.float32, device=device)
    if flat.numel() and float(flat.abs().max()) >= _MAX_EXACT_FP32_SUM:
        raise ValueError(
            f"a per-expert load count already exceeds the fp32-exact-sum bound "
            f"({_MAX_EXACT_FP32_SUM}) BEFORE reducing — the all_reduce below can no "
            "longer guarantee a bit-identical sum across ranks."
        )
    dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=group)
    if float(flat.abs().max()) >= _MAX_EXACT_FP32_SUM:
        raise ValueError(
            f"reduced per-expert load count exceeds the fp32-exact-sum bound "
            f"({_MAX_EXACT_FP32_SUM}) — every rank's bias update is no longer "
            "guaranteed to agree bit-for-bit; lower the log/diagnostic cadence or "
            "shrink the effective batch."
        )
    out = flat.tolist()
    return [out[i * n_experts:(i + 1) * n_experts] for i in range(n_layers)]


def make_load_reduce_fn(group=None) -> Callable[[List[List[float]]], List[List[float]]]:
    """Bind `all_reduce_loads` to `group`, matching the `load_reduce` signature
    `cuda_train_step._accumulate_and_step` expects (`loads -> loads`, no group arg)."""
    return lambda loads: all_reduce_loads(loads, group=group)


# --------------------------------------------------------------------------- #
# Portable state-dict gather: DTensor -> full tensor (FSDP2) then, if the model is
# expert-parallel, merge every rank's LOCAL expert shard into one dict (EP). Both
# stages are collectives — EVERY rank must call this, even though only the primary
# rank writes the result to disk (a rank-0-only call deadlocks the others).
#
# The merge uses `gather_object(..., group_dst=0)`, NOT `all_gather_object`: only the
# GROUP's rank 0 needs the merged dict (the caller only ever writes it from
# `is_primary()`, i.e. global rank 0 — which `init_device_mesh`'s row-major layout
# always places at group-local rank 0 of its own EP subgroup). `all_gather_object`
# would materialize every OTHER rank's expert shard on every rank too, defeating the
# memory-savings goal of EP/FSDP and risking an OOM on non-primary ranks during
# checkpointing. `group_dst` (not `dst`) is required here — `dst` is a GLOBAL rank and
# would be invalid/wrong for any EP subgroup that doesn't itself contain global rank 0
# (every EP group besides dp-index 0's).
# --------------------------------------------------------------------------- #
def gather_portable_state_dict(model, *, ep_process_group=None) -> dict:
    sd = model._portable_state_dict()   # DTensor entries already .full_tensor()'d inside
    if ep_process_group is not None and dist.get_world_size(ep_process_group) > 1:
        is_group_dst = dist.get_rank(ep_process_group) == 0
        gathered = [None] * dist.get_world_size(ep_process_group) if is_group_dst else None
        dist.gather_object(sd, gathered, group_dst=0, group=ep_process_group)
        if is_group_dst:
            merged: dict = {}
            for part in gathered:
                merged.update(part)
            sd = merged
        else:
            sd = {}
    return sd


# --------------------------------------------------------------------------- #
# Sharded-optimizer resume via torch.distributed.checkpoint (DCP): reshards DTensor-
# backed (FSDP) optimizer/model state across a CHANGED world size for free. EP-sharded
# expert state is the documented exception (see module docstring / plan step 7): each
# rank's local experts are distinct parameters, not shards of one tensor, so a changed
# `ep_size` cannot be resharded automatically and must raise instead of silently
# dropping or duplicating expert state.
# --------------------------------------------------------------------------- #
def _real_optimizers(optimizer) -> List[torch.optim.Optimizer]:
    # `HybridOptimizer.real_optimizers()` (#271) unwraps to the underlying real
    # `torch.optim.Optimizer`s DCP's helpers need; a plain optimizer (the `adamw`-only
    # config path) already IS one.
    real = getattr(optimizer, "real_optimizers", None)
    return real() if real is not None else [optimizer]


def _meta_path(path: str) -> str:
    return os.path.join(str(path), "dcp_meta.json")


def save_resume_dcp(model, optimizer, path: str, *, step: int, world_size: int,
                    ep_size: int, extra: Optional[dict] = None) -> None:
    """Save model + optimizer state via DCP (world-size-resharding-capable), plus a
    small plain-JSON sidecar (`dcp_meta.json`) recording `step`/`world_size`/`ep_size`
    so a resuming run can check EP-degree compatibility BEFORE attempting the (for EP,
    unsupported) reshard. Every rank must call this — DCP's save is collective."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict

    optims = _real_optimizers(optimizer)
    model_sd, optim_sd = get_state_dict(model, optims)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    dcp.save({"model": model_sd, "optim": optim_sd}, checkpoint_id=str(path))
    if is_primary():
        meta = {"step": int(step), "world_size": int(world_size), "ep_size": int(ep_size)}
        if extra:
            meta.update(extra)
        os.makedirs(str(path), exist_ok=True)
        with open(_meta_path(path), "w") as f:
            json.dump(meta, f)


def load_resume_dcp(model, optimizer, path: str, *, ep_size: int) -> dict:
    """Load a DCP resume bundle written by `save_resume_dcp`, resharding model/optimizer
    DTensor state to THIS run's (possibly different) world size for free. Raises before
    touching any collective if the bundle's `ep_size` differs from this run's — EP
    reshard is unsupported (see module docstring), and DCP would otherwise silently
    load whatever FQNs happen to match, which is exactly the silent-drop/duplicate
    failure #271 forbids."""
    with open(_meta_path(path)) as f:
        meta = json.load(f)
    saved_ep = int(meta.get("ep_size", 1))
    if saved_ep != ep_size:
        raise ValueError(
            f"resume bundle at {path!r} was saved at ep_size={saved_ep}, this run has "
            f"ep_size={ep_size}. Expert-parallel state is sharded by RANK (distinct "
            "parameters per rank, not shards of one tensor), so it cannot be "
            "automatically resharded across a changed EP degree — resume with the same "
            "--ep-size, or start a fresh run."
        )
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

    optims = _real_optimizers(optimizer)
    model_sd, optim_sd = get_state_dict(model, optims)
    state = {"model": model_sd, "optim": optim_sd}
    dcp.load(state, checkpoint_id=str(path))
    set_state_dict(model, optims, model_state_dict=state["model"], optim_state_dict=state["optim"])
    return meta


def has_resume_dcp(path: str) -> bool:
    return os.path.exists(_meta_path(path))

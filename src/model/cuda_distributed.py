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
import uuid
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
    import inspect
    from datetime import timedelta
    sig_params = inspect.signature(dist.init_process_group).parameters
    init_kw: dict[str, Any] = {"backend": backend}
    timeout_sec = int(os.environ.get("GORGON_DIST_TIMEOUT_SEC", "1800"))
    if backend == "nccl":
        os.environ.setdefault("TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC", str(timeout_sec))
    if "timeout" in sig_params:
        init_kw["timeout"] = timedelta(seconds=timeout_sec)
    if torch.cuda.is_available() and "LOCAL_RANK" in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        if backend == "nccl" and "device_id" in sig_params:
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
# Hopper SM 9.0+ FP8 dense-linear conversion (`torchao`, Wave 3)
# --------------------------------------------------------------------------- #
_FP8_EXCLUDED_SEGMENTS = frozenset({
    "embedding", "lm_head", "router", "mtp_blocks", "critic_heads", "attn_res",
})


def is_fp8_eligible_linear(
    mod: torch.nn.Module,
    fqn: str,
    *,
    excluded_prefixes: tuple[str, ...] = (),
) -> bool:
    """Return True if `mod` at `fqn` is safe for Hopper FP8 Float8Linear conversion.

    Enforces 16-byte TMA alignment (`in_features % 16 == 0` and `out_features % 16 == 0`)
    and excludes numerically sensitive modules (`MambaBlock`, `MoEBlock.router`,
    `embedding`, `lm_head`, `mtp_blocks`, `critic_heads`, `attn_res`)."""
    if not isinstance(mod, torch.nn.Linear):
        return False
    if (mod.in_features % 16 != 0) or (mod.out_features % 16 != 0):
        return False
    parts = fqn.split(".")
    if any(p in _FP8_EXCLUDED_SEGMENTS for p in parts):
        return False
    for pref in excluded_prefixes:
        if fqn == pref or fqn.startswith(pref + "."):
            return False
    return True


def apply_fp8_training(
    model: torch.nn.Module,
    *,
    enable_fsdp_all_gather: bool = True,
) -> int:
    """Convert eligible dense `nn.Linear` layers to `torchao` Float8Linear on SM 9.0+ CUDA.

    Must be called BEFORE `wrap_backbone` and `torch.compile`. Gracefully returns 0
    without raising when `torchao` is not installed or CUDA compute capability < 9.0."""
    if not torch.cuda.is_available():
        return 0
    try:
        major, _ = torch.cuda.get_device_capability()
    except Exception:
        return 0
    if major < 9:
        return 0
    try:
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training
    except Exception:
        if is_primary():
            print("[fp8] torchao not installed; skipping dense Float8Linear conversion (pip install torchao)")
        return 0

    from .cuda_backend import MambaBlock

    mamba_prefixes = tuple(
        name for name, mod in model.named_modules() if isinstance(mod, MambaBlock)
    )
    converted = [0]

    def _filter(mod: torch.nn.Module, fqn: str) -> bool:
        ok = is_fp8_eligible_linear(mod, fqn, excluded_prefixes=mamba_prefixes)
        if ok:
            converted[0] += 1
        return ok

    import inspect as _inspect
    cfg_kw: dict[str, Any] = {}
    if "enable_fsdp_float8_all_gather" in _inspect.signature(Float8LinearConfig).parameters:
        cfg_kw["enable_fsdp_float8_all_gather"] = bool(enable_fsdp_all_gather)
    fp8_cfg = Float8LinearConfig(**cfg_kw)
    convert_to_float8_training(model, config=fp8_cfg, module_filter_fn=_filter)
    return converted[0]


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
    reduce_dtype: str = "fp32",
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
    if reduce_dtype not in ("fp32", "bf16"):
        raise ValueError(f"reduce_dtype={reduce_dtype!r} must be one of 'fp32', 'bf16'")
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
    torch_reduce_dtype = torch.bfloat16 if reduce_dtype == "bf16" else torch.float32
    mp_policy = (
        MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch_reduce_dtype)
        if use_bf16_mp
        else None
    )
    fsdp_fp32_kw: dict[str, Any] = {"mesh": mesh, "reshard_after_forward": reshard_after_forward}
    fsdp_bf16_kw: dict[str, Any] = dict(fsdp_fp32_kw)
    if mp_policy is not None:
        fsdp_bf16_kw["mp_policy"] = mp_policy

    unsharded_modules: List[Any] = []
    fsdp_exec_order: List[Any] = []
    import inspect as _inspect
    _has_ignored_params = "ignored_params" in _inspect.signature(fully_shard).parameters

    def _shard(mod, *, track_prefetch: bool = True, **kw) -> None:
        fully_shard(mod, **kw)
        if track_prefetch:
            fsdp_exec_order.append(mod)

    def _wrap_moe_block(moe: MoEBlock) -> None:
        if resident_ep_experts and getattr(moe, "ep_size", 1) > 1:
            # Keep sparse routed experts resident on their owning EP ranks (no FSDP2
            # all-gather per microbatch). Keep router in FP32 (#488 guard); shard
            # dense BF16 submodules over `mesh` with `mp_policy`.
            _shard(moe.router, **fsdp_fp32_kw)
            for se in getattr(moe, "shared_experts", ()):
                _shard(se, **fsdp_bf16_kw)
            latent_down = getattr(moe, "latent_down", None)
            if latent_down is not None:
                _shard(latent_down, **fsdp_bf16_kw)
            latent_up = getattr(moe, "latent_up", None)
            if latent_up is not None:
                _shard(latent_up, **fsdp_bf16_kw)
            unsharded_modules.append(moe.experts)
            unsharded_modules.append(moe.norm)
            latent_norm = getattr(moe, "latent_norm", None)
            if latent_norm is not None:
                unsharded_modules.append(latent_norm)
        elif mp_policy is not None:
            # Keep router and norms in FP32 (#488 guard) while sharding heavy expert +
            # shared-expert weights in a single coarsened BF16 FSDP2 unit when
            # `ignored_params` is available (cuts FSDP2 hooks/all-gathers by ~3x).
            latent_norm = getattr(moe, "latent_norm", None)
            if _has_ignored_params:
                ignored: set[torch.nn.Parameter] = set(moe.router.parameters()) | set(moe.norm.parameters())
                if latent_norm is not None:
                    ignored |= set(latent_norm.parameters())
                _shard(moe, ignored_params=ignored, **fsdp_bf16_kw)
                unsharded_modules.append(moe.router)
                unsharded_modules.append(moe.norm)
                if latent_norm is not None:
                    unsharded_modules.append(latent_norm)
            else:
                _shard(moe.router, **fsdp_fp32_kw)
                _shard(moe.experts, **fsdp_bf16_kw)
                for se in getattr(moe, "shared_experts", ()):
                    _shard(se, **fsdp_bf16_kw)
                latent_down = getattr(moe, "latent_down", None)
                if latent_down is not None:
                    _shard(latent_down, **fsdp_bf16_kw)
                latent_up = getattr(moe, "latent_up", None)
                if latent_up is not None:
                    _shard(latent_up, **fsdp_bf16_kw)
                unsharded_modules.append(moe.norm)
                if latent_norm is not None:
                    unsharded_modules.append(latent_norm)
        else:
            _shard(moe, **fsdp_fp32_kw)
        if getattr(moe, "_use_fused_3d", False):
            moe.experts.w_gate_up._muon_transposed = True
            moe.experts.w_gate_up._muon_split_last_dim = 2
            moe.experts.w_down._muon_transposed = True

    def _wrap_mixer(mixer) -> None:
        # Keep MambaBlock FP32-unsharded so SelectiveSSM (dt_proj, A_log, D) never truncates
        # to BF16; AttentionBlock and GDN2Block safely use BF16 param_dtype.
        if isinstance(mixer, (AttentionBlock, GDN2Block)):
            _shard(mixer, **fsdp_bf16_kw)
        else:
            _shard(mixer, **fsdp_fp32_kw)

    _shard(model.embedding, **fsdp_fp32_kw)
    engram_layer_map = getattr(model, "_engram_layer_map", {}) if getattr(model, "_use_engram", False) else {}
    engram_blocks = getattr(model, "engram_blocks", ()) if getattr(model, "_use_engram", False) else ()
    sharded_engrams: set[int] = set()
    for i, layer in enumerate(model.layers):
        e_idx = engram_layer_map.get(i)
        if e_idx is not None and e_idx < len(engram_blocks) and e_idx not in sharded_engrams:
            _shard(engram_blocks[e_idx], **fsdp_bf16_kw)
            sharded_engrams.add(e_idx)
        if isinstance(layer, PairedBlock):
            _wrap_mixer(layer.mixer)
            _wrap_moe_block(layer.moe)
        elif isinstance(layer, MoEBlock):
            _wrap_moe_block(layer)
        else:
            _wrap_mixer(layer)
    for e_idx, block in enumerate(engram_blocks):
        if e_idx not in sharded_engrams:
            _shard(block, track_prefetch=False, **fsdp_bf16_kw)
    for block in getattr(model, "mtp_blocks", ()):
        _shard(block, track_prefetch=False, **fsdp_fp32_kw)
    critic_heads = getattr(model, "critic_heads", None)
    if critic_heads is not None:
        for head in critic_heads.values():
            _shard(head, track_prefetch=False, **fsdp_fp32_kw)
    if not model._tie_embeddings:
        _shard(model.lm_head, **fsdp_fp32_kw)

    # Explicit FSDP2 prefetching (2 units ahead in forward & backward) on multi-rank CUDA
    # along the unconditional forward spine: embedding -> interleaved engram/layers -> lm_head.
    # Because `CUDAMambaModel` has no root `fully_shard(model)` (ABC layout constraint),
    # each module is an independent FSDP2 root whose `FSDPCommContext` must be lazily
    # initialized before another module prefetches it.
    if mesh.device_type == "cuda" and mesh.size() > 1 and len(fsdp_exec_order) > 1:
        try:
            from torch.distributed.fsdp._fully_shard._fsdp_state import _get_module_fsdp_state
        except Exception:
            _get_module_fsdp_state = None
        if _get_module_fsdp_state is not None:
            for mod in fsdp_exec_order:
                st = _get_module_fsdp_state(mod)
                if st is not None and hasattr(st, "_lazy_init"):
                    st._lazy_init()
            n_fsdp = len(fsdp_exec_order)
            for i, mod in enumerate(fsdp_exec_order):
                fwd_fn = getattr(mod, "set_modules_to_forward_prefetch", None)
                if fwd_fn is not None and i + 1 < n_fsdp:
                    fwd_fn(fsdp_exec_order[i + 1 : min(n_fsdp, i + 3)])
                bwd_fn = getattr(mod, "set_modules_to_backward_prefetch", None)
                if bwd_fn is not None and i > 0:
                    bwd_fn(list(reversed(fsdp_exec_order[max(0, i - 2) : i])))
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
    """Async-pipelined coalesced bucketed DP gradient average for unsharded/DDP params (#618)."""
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

    pending: list[tuple[Any, list[torch.Tensor], Optional[torch.Tensor]]] = []
    max_in_flight = 2

    def _drain_one() -> None:
        work, items, flat = pending.pop(0)
        if work is not None:
            work.wait()
        if flat is None:
            items[0].mul_(inv)
        else:
            flat.mul_(inv)
            offset = 0
            for g in items:
                n = g.numel()
                g.copy_(flat[offset:offset + n].view_as(g))
                offset += n

    def _call_all_reduce(tensor: torch.Tensor):
        try:
            return dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=dp_group, async_op=True)
        except TypeError:
            return dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=dp_group)

    def _submit(items: list[torch.Tensor]) -> None:
        if not items:
            return
        while len(pending) >= max_in_flight:
            _drain_one()
        if len(items) == 1:
            g0 = items[0]
            work = _call_all_reduce(g0)
            pending.append((work, items, None))
            return
        flat = torch.cat([g.reshape(-1) for g in items])
        work = _call_all_reduce(flat)
        pending.append((work, items, flat))

    for grads in by_key.values():
        bucket: list[torch.Tensor] = []
        bucket_bytes = 0
        for g in grads:
            g_bytes = g.numel() * g.element_size()
            if g_bytes >= max_bytes:
                _submit(bucket)
                bucket = []
                bucket_bytes = 0
                _submit([g])
                continue
            if bucket and bucket_bytes + g_bytes > max_bytes:
                _submit(bucket)
                bucket = []
                bucket_bytes = 0
            bucket.append(g)
            bucket_bytes += g_bytes
        _submit(bucket)

    while pending:
        _drain_one()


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
    flat_vals = [v for row in loads for v in row]
    if flat_vals and max(abs(v) for v in flat_vals) >= _MAX_EXACT_FP32_SUM:
        raise ValueError(
            f"a per-expert load count already exceeds the fp32-exact-sum bound "
            f"({_MAX_EXACT_FP32_SUM}) BEFORE reducing — the all_reduce below can no "
            "longer guarantee a bit-identical sum across ranks."
        )
    flat = torch.tensor(flat_vals, dtype=torch.float32, device=device)
    dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=group)
    out = flat.tolist()
    if out and max(abs(v) for v in out) >= _MAX_EXACT_FP32_SUM:
        raise ValueError(
            f"reduced per-expert load count exceeds the fp32-exact-sum bound "
            f"({_MAX_EXACT_FP32_SUM}) — every rank's bias update is no longer "
            "guaranteed to agree bit-for-bit; lower the log/diagnostic cadence or "
            "shrink the effective batch."
        )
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


_COMMIT_LATEST_FILENAME = "COMMIT_LATEST"
_DCP_LATEST_FILENAME = "DCP_LATEST"
_DCP_SLOTS = ("dcp-slot-a", "dcp-slot-b")


def _meta_path(path: str) -> str:
    return os.path.join(str(path), "dcp_meta.json")


def _atomic_write_text(path: str, content: str) -> None:
    parent = os.path.dirname(str(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _is_safe_child_name(name: str) -> bool:
    return (
        bool(name)
        and name not in (".", "..")
        and "/" not in name
        and "\\" not in name
        and os.path.basename(name) == name
    )


def _resolve_dcp_slot(path: str) -> str:
    """Resolve immutable `COMMIT_LATEST` first, then double-buffered `DCP_LATEST`, then legacy flat `path`."""
    commit_latest_file = os.path.join(str(path), _COMMIT_LATEST_FILENAME)
    if os.path.isfile(commit_latest_file):
        try:
            commit_name = open(commit_latest_file, encoding="utf-8").read().strip()
        except OSError:
            commit_name = ""
        if _is_safe_child_name(commit_name):
            candidate = os.path.join(str(path), commit_name)
            if os.path.isfile(_meta_path(candidate)):
                return candidate

    latest_file = os.path.join(str(path), _DCP_LATEST_FILENAME)
    if os.path.isfile(latest_file):
        try:
            slot_name = open(latest_file, encoding="utf-8").read().strip()
        except OSError:
            slot_name = ""
        if slot_name in _DCP_SLOTS:
            candidate = os.path.join(str(path), slot_name)
            if os.path.isfile(_meta_path(candidate)):
                return candidate
    return str(path)


def _make_cached_save_planner():
    """Return a `DefaultSavePlanner(enable_plan_caching=True)` when supported by PyTorch."""
    import inspect
    import torch.distributed.checkpoint as dcp

    planner_cls = getattr(dcp, "DefaultSavePlanner", None)
    if planner_cls is None:
        return None
    try:
        sig = inspect.signature(planner_cls.__init__)
        if "enable_plan_caching" in sig.parameters:
            return planner_cls(enable_plan_caching=True)
    except (TypeError, ValueError):
        pass
    return planner_cls()


class AsyncDCPCheckpointer:
    """Asynchronous, double-buffered PyTorch DCP checkpointer (#616).

    Overlaps DCP disk serialization with training via `dcp.async_save` and cached
    save plans, optionally rotating between `dcp-slot-a` and `dcp-slot-b` with an
    atomic `DCP_LATEST` commit pointer so background R2 uploads never race with the
    next checkpoint write.
    """

    def __init__(self, *, async_save: bool = True, double_buffer: bool = True) -> None:
        self.async_save = bool(async_save)
        self.double_buffer = bool(double_buffer)
        self._pending_future: Any = None
        self._pending_commit: Optional[tuple] = None
        self._next_slot_idx: int = 0
        self._planner: Any = None
        self._async_pg: Any = None

    def _select_target_dir(self, resume_root: str) -> tuple[str, Optional[str]]:
        if not self.double_buffer:
            return str(resume_root), None
        # If resuming into an existing double-buffered directory, write into the INACTIVE slot.
        latest_file = os.path.join(str(resume_root), _DCP_LATEST_FILENAME)
        if self._next_slot_idx == 0 and os.path.isfile(latest_file):
            try:
                active = open(latest_file, encoding="utf-8").read().strip()
                if active == _DCP_SLOTS[0]:
                    self._next_slot_idx = 1
            except OSError:
                pass
        slot_name = _DCP_SLOTS[self._next_slot_idx % len(_DCP_SLOTS)]
        self._next_slot_idx += 1
        return os.path.join(str(resume_root), slot_name), slot_name

    def _commit_pending_metadata(self) -> None:
        if self._pending_commit is None:
            return
        pending = self._pending_commit
        self._pending_commit = None
        if len(pending) == 4:
            resume_root, target_dir, meta, on_committed = pending
            pointer_file = _DCP_LATEST_FILENAME if self.double_buffer else None
        else:
            resume_root, target_dir, meta, on_committed, pointer_file = pending
        if is_primary():
            os.makedirs(target_dir, exist_ok=True)
            _atomic_write_text(_meta_path(target_dir), json.dumps(meta))
            if pointer_file is not None:
                slot_name = os.path.basename(target_dir)
                _atomic_write_text(
                    os.path.join(resume_root, pointer_file), f"{slot_name}\n"
                )
        if on_committed is not None:
            on_committed()

    def poll(self) -> bool:
        """Non-blocking check: if the in-flight async DCP future finished, commit metadata now."""
        if self._pending_future is None:
            return False
        done_fn = getattr(self._pending_future, "done", None)
        if callable(done_fn) and done_fn():
            self.wait()
            return True
        return False

    def wait(self) -> None:
        """Wait for any in-flight async DCP future and atomically commit its metadata."""
        if self._pending_future is not None:
            fut = self._pending_future
            self._pending_future = None
            try:
                fut.result()
            except BaseException:
                # Never commit dcp_meta.json / DCP_LATEST for a failed save.
                self._pending_commit = None
                raise
        self._commit_pending_metadata()

    def drain(self) -> None:
        """Alias for `wait()` used during teardown/preemption."""
        self.wait()

    def save(
        self,
        model,
        optimizer,
        path: str,
        *,
        step: int,
        world_size: int,
        ep_size: int,
        extra: Optional[dict] = None,
        on_committed: Optional[Callable[[], None]] = None,
        commit_dir: Optional[str] = None,
        emergency: bool = False,
        update_commit_latest: bool = True,
    ) -> str:
        """Save model + optimizer state into the next slot or an immutable commit directory.

        When `emergency=True` (e.g. on `SIGTERM`), writes synchronously into a fresh isolated
        `.tmp-emergency-<step:08d>-<uid>` staging directory and atomically promotes to the
        final commit directory only after `dcp.save` + `dcp_meta.json` complete, guaranteeing
        that a mid-write hard kill never corrupts any existing valid local checkpoint slot.
        """
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.state_dict import get_state_dict

        # Always finish and commit any previous async save before reusing state/slots.
        self.wait()

        root_str = str(path)
        optims = _real_optimizers(optimizer)
        model_sd, optim_sd = get_state_dict(model, optims)
        state = {"model": model_sd, "optim": optim_sd}

        meta = {"step": int(step), "world_size": int(world_size), "ep_size": int(ep_size)}
        if extra:
            meta.update(extra)

        if self._planner is None:
            self._planner = _make_cached_save_planner()

        if emergency:
            uid = uuid.uuid4().hex[:12] if is_primary() else ""
            if dist.is_initialized() and dist.get_world_size() > 1:
                uid_box = [uid]
                dist.broadcast_object_list(uid_box, src=0)
                uid = str(uid_box[0])
            staging_dir = os.path.join(root_str, f".tmp-emergency-{int(step):08d}-{uid}")
            if commit_dir is not None:
                final_dir = (
                    str(commit_dir)
                    if os.path.isabs(str(commit_dir))
                    else os.path.join(root_str, str(commit_dir))
                )
            else:
                final_dir = os.path.join(root_str, f"commit-emergency-{int(step):08d}-{uid}")

            os.makedirs(staging_dir, exist_ok=True)
            save_kw: dict[str, Any] = {"checkpoint_id": staging_dir}
            if self._planner is not None:
                save_kw["planner"] = self._planner
            dcp.save(state, **save_kw)
            if dist.is_initialized():
                barrier()
            if is_primary():
                _atomic_write_text(_meta_path(staging_dir), json.dumps(meta))
                parent = os.path.dirname(os.path.abspath(final_dir))
                if parent:
                    os.makedirs(parent, exist_ok=True)
                os.rename(staging_dir, final_dir)
                if (
                    update_commit_latest
                    and os.path.dirname(os.path.abspath(final_dir)) == os.path.abspath(root_str)
                ):
                    _atomic_write_text(
                        os.path.join(root_str, _COMMIT_LATEST_FILENAME),
                        f"{os.path.basename(final_dir)}\n",
                    )
            if dist.is_initialized():
                barrier()
            if on_committed is not None:
                on_committed()
            return final_dir

        pointer_file: Optional[str]
        if commit_dir is not None:
            target_dir = (
                str(commit_dir)
                if os.path.isabs(str(commit_dir))
                else os.path.join(root_str, str(commit_dir))
            )
            pointer_file = (
                _COMMIT_LATEST_FILENAME
                if (
                    update_commit_latest
                    and os.path.dirname(os.path.abspath(target_dir)) == os.path.abspath(root_str)
                )
                else None
            )
        else:
            target_dir, _slot_name = self._select_target_dir(root_str)
            pointer_file = _DCP_LATEST_FILENAME if self.double_buffer else None

        os.makedirs(target_dir, exist_ok=True)
        save_kw = {"checkpoint_id": target_dir}
        if self._planner is not None:
            save_kw["planner"] = self._planner

        use_async = (
            self.async_save
            and hasattr(dcp, "async_save")
            and dist.is_initialized()
        )
        if use_async:
            # PyTorch `dcp.async_save` requires a dedicated gloo process group so
            # background checkpoint collectives never race with training collectives on
            # the default ProcessGroup.
            if self._async_pg is None:
                self._async_pg = dist.new_group(backend="gloo")
            save_kw["process_group"] = self._async_pg
            self._pending_future = dcp.async_save(state, **save_kw)
            self._pending_commit = (root_str, target_dir, meta, on_committed, pointer_file)
        else:
            dcp.save(state, **save_kw)
            self._pending_commit = (root_str, target_dir, meta, on_committed, pointer_file)
            self._commit_pending_metadata()
            if dist.is_initialized():
                dist.barrier()
        return target_dir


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
    dcp.save({"model": model_sd, "optim": optim_sd}, checkpoint_id=str(path))
    if is_primary():
        meta = {"step": int(step), "world_size": int(world_size), "ep_size": int(ep_size)}
        if extra:
            meta.update(extra)
        os.makedirs(str(path), exist_ok=True)
        _atomic_write_text(_meta_path(path), json.dumps(meta))
    if dist.is_initialized():
        dist.barrier()


def load_resume_dcp(model, optimizer, path: str, *, ep_size: int) -> dict:
    """Load a DCP resume bundle written by `save_resume_dcp` or `AsyncDCPCheckpointer`,
    resharding model/optimizer DTensor state to THIS run's (possibly different) world
    size for free. Raises before touching any collective if the bundle's `ep_size`
    differs from this run's — EP reshard is unsupported (see module docstring), and DCP
    would otherwise silently load whatever FQNs happen to match, which is exactly the
    silent-drop/duplicate failure #271 forbids."""
    slot_dir = _resolve_dcp_slot(str(path))
    with open(_meta_path(slot_dir)) as f:
        meta = json.load(f)
    saved_ep = int(meta.get("ep_size", 1))
    if saved_ep != ep_size:
        raise ValueError(
            f"resume bundle at {slot_dir!r} was saved at ep_size={saved_ep}, this run has "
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
    dcp.load(state, checkpoint_id=str(slot_dir))
    set_state_dict(model, optims, model_state_dict=state["model"], optim_state_dict=state["optim"])
    return meta


def has_resume_dcp(path: str) -> bool:
    return os.path.exists(_meta_path(_resolve_dcp_slot(str(path))))

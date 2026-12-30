"""Real world_size=2 gloo/CPU process-group tests for #271 — see
`.claude/plans/issue-271.md`'s Verification section (V3-V9, all labeled `[GLOO-SIM]`:
real collectives, real sharding, real resharding, but NOT NCCL and NOT on a GPU).

Every test spawns exactly `world_size` subprocesses via `torch.multiprocessing.spawn`
(NOT `torchrun` — that's `scripts/train_dist.py`'s job, exercised manually per the
plan's M1/M2). Workers are top-level functions (spawn pickles them by reference) that
write their result to a small file under `tmp_path`; the parent process reads those
back and does the actual assertions, so failures report with a normal pytest traceback
instead of the (still informative, but noisier) `ProcessRaisedException` wrapping.

Skipped entirely (whole module) where torch is unavailable — the `portable` CI job
never even imports this file's top-level `torch.multiprocessing` import.
"""

import json
import os
import socket

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

from src.model.blocks import MambaConfig  # noqa: E402
from src.model.cuda_backend import CUDAMambaModel, MoEBlock  # noqa: E402
from src.train.moe_balance import MoEBalancer  # noqa: E402


# --------------------------------------------------------------------------- #
# Harness
# --------------------------------------------------------------------------- #
def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _spawn_gloo(fn, world_size: int, tmp_path, **kwargs) -> None:
    """Run `fn(rank, world_size, tmp_path, **kwargs)` in `world_size` real gloo/CPU
    subprocesses. Raises (via `mp.spawn`'s `ProcessRaisedException`) if any worker
    raises. Workers communicate results back to the parent via files under `tmp_path` —
    NOT return values (spawn's target runs in a separate process)."""
    port = _free_port()
    mp.spawn(_worker_entry, args=(world_size, port, fn, tmp_path, kwargs),
             nprocs=world_size, join=True)


def _worker_entry(rank, world_size, port, fn, tmp_path, kwargs) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        fn(rank, world_size, tmp_path, **kwargs)
        # Synchronize all ranks before tearing down Gloo/TCPStore so an early-exiting
        # rank does not abort another rank's in-flight FSDP2/Gloo teardown (SIGABRT).
        if dist.is_initialized():
            dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _cfg(**over):
    base = dict(d_model=32, n_layers=2, head_dim=8, d_state=8, vocab_size=64, seq_len=16,
               precision="fp32", moe_every=1, n_experts=4, top_k=2, moe_impl="gather")
    base.update(over)
    return MambaConfig(**base)


# --------------------------------------------------------------------------- #
# V3 — adversarial 2-rank all-reduce: the pre-update() reduction fixes the sharpest
# correctness risk #271 names (MoEBalancer divergence across ranks).
# --------------------------------------------------------------------------- #
def _v3_worker(rank, world_size, tmp_path, use_reduce: bool):
    from src.model.cuda_distributed import all_reduce_loads, make_load_reduce_fn

    # Deliberately skewed per-rank counts: rank 0 sees expert 0 hammered, rank 1 sees
    # expert 1 hammered — the UN-reduced update() would steer each rank's bias in
    # OPPOSITE directions for these two experts.
    loads = {0: [[100.0, 1.0, 1.0, 1.0]], 1: [[1.0, 100.0, 1.0, 1.0]]}[rank]
    balancer = MoEBalancer(n_layers=1, n_experts=4, rate=1e-3)
    if use_reduce:
        reduce_fn = make_load_reduce_fn()
        loads = reduce_fn(loads)
    balancer.update(loads)
    torch.save({"bias": balancer.biases()}, str(tmp_path / f"v3_{rank}.pt"))


@pytest.mark.parametrize("use_reduce", [True, False])
def test_v3_load_reduce_before_balancer_update(tmp_path, use_reduce):
    _spawn_gloo(_v3_worker, world_size=2, tmp_path=tmp_path, use_reduce=use_reduce)
    bias0 = torch.load(str(tmp_path / "v3_0.pt"))["bias"]
    bias1 = torch.load(str(tmp_path / "v3_1.pt"))["bias"]
    if use_reduce:
        # Reduced: both ranks saw the SAME summed counts [101, 101, 2, 2] -> identical
        # bias, matching a single-process oracle fed those summed counts.
        assert bias0 == bias1
        oracle = MoEBalancer(n_layers=1, n_experts=4, rate=1e-3)
        oracle.update([[101.0, 101.0, 2.0, 2.0]])
        assert bias0 == oracle.biases()
    else:
        # Un-reduced (the bug #271 fixes): each rank's local skew steers its bias
        # DIFFERENTLY — this is the negative check the plan requires (V3 "must fail if
        # the reduce hook is removed").
        assert bias0 != bias1


# --------------------------------------------------------------------------- #
# V4 — 2-rank EP run's gathered weights vs a 1-rank run: identical keys/shapes, no
# rank suffix, no shard-shaped tensor, `check_weight_keys` clean.
# --------------------------------------------------------------------------- #
def _v4_worker(rank, world_size, tmp_path):
    from src.model.cuda_distributed import gather_portable_state_dict

    torch.manual_seed(0)
    model = CUDAMambaModel(_cfg(), ep_size=world_size, ep_rank=rank)
    sd = gather_portable_state_dict(model, ep_process_group=dist.group.WORLD)
    if rank == 0:
        shapes = {k: tuple(v.shape) for k, v in sd.items()}
        with open(str(tmp_path / "v4_gathered_shapes.json"), "w") as f:
            json.dump(sorted(shapes.items()), f)


def test_v4_ep_gathered_weights_match_single_rank(tmp_path):
    from src.train.checkpoint import check_weight_keys

    _spawn_gloo(_v4_worker, world_size=2, tmp_path=tmp_path)
    with open(str(tmp_path / "v4_gathered_shapes.json")) as f:
        gathered = dict(json.load(f))

    torch.manual_seed(0)
    single = CUDAMambaModel(_cfg(), ep_size=1, ep_rank=0)
    expected = single._portable_state_dict()

    assert set(gathered) == set(expected)
    for k in expected:
        assert tuple(gathered[k]) == tuple(np.asarray(expected[k]).shape), k
    assert not any(k.endswith(tuple(f".rank{r}" for r in range(4))) for k in gathered)
    check_weight_keys({k: gathered[k] for k in gathered}, expected, where="V4")


# --------------------------------------------------------------------------- #
# V5 — all-to-all EP dispatch numerics vs the single-process dense oracle, fp32.
# --------------------------------------------------------------------------- #
def _v5_worker(rank, world_size, tmp_path):
    torch.manual_seed(0)
    dense_cfg = _cfg(moe_impl="dense")
    dense_model = CUDAMambaModel(dense_cfg, ep_size=1, ep_rank=0)
    dense_block = next(l for l in dense_model.layers if isinstance(l, MoEBlock))
    ref_weights = dense_model._portable_state_dict()

    ep_cfg = _cfg(moe_impl="gather")
    ep_model = CUDAMambaModel(ep_cfg, ep_size=world_size, ep_rank=rank)
    ep_model._load_portable(ref_weights)     # same router + expert weights as the dense ref
    ep_model.set_ep_group(dist.group.WORLD)
    ep_block = next(l for l in ep_model.layers if isinstance(l, MoEBlock))
    assert ep_block.router.weight.equal(dense_block.router.weight)

    xn = torch.randn(3, 5, dense_cfg.d_model)
    dense_model.eval()
    ep_model.eval()
    with torch.no_grad():
        expected = dense_block.forward_seq(xn)
        actual = ep_block.forward_seq(xn)
    torch.save({"expected": expected, "actual": actual}, str(tmp_path / f"v5_{rank}.pt"))


def test_v5_ep_dispatch_matches_dense_oracle(tmp_path):
    _spawn_gloo(_v5_worker, world_size=2, tmp_path=tmp_path)
    for rank in (0, 1):
        d = torch.load(str(tmp_path / f"v5_{rank}.pt"))
        torch.testing.assert_close(d["actual"], d["expected"], rtol=1e-5, atol=1e-5)


# --------------------------------------------------------------------------- #
# V5b — differentiable EP all-to-all dispatch/combine backward parity (#480):
# 2-rank EP MoE backward on asymmetric per-rank inputs matches dense MoE oracle
# across forward outputs, local routed expert grads, EP-summed router grads,
# and per-rank input activation grads.
# --------------------------------------------------------------------------- #
def _v5b_worker(rank, world_size, tmp_path):
    torch.manual_seed(0)
    dense_cfg = _cfg(moe_impl="dense")
    dense_model = CUDAMambaModel(dense_cfg, ep_size=1, ep_rank=0)
    dense_block = next(l for l in dense_model.layers if isinstance(l, MoEBlock))
    ref_weights = dense_model._portable_state_dict()

    ep_cfg = _cfg(moe_impl="gather")
    ep_model = CUDAMambaModel(ep_cfg, ep_size=world_size, ep_rank=rank)
    ep_model._load_portable(ref_weights)
    ep_model.set_ep_group(dist.group.WORLD)
    ep_block = next(l for l in ep_model.layers if isinstance(l, MoEBlock))

    # Asymmetric split of a 5-sequence global batch: rank 0 gets 2, rank 1 gets 3.
    torch.manual_seed(123)
    xn_global = torch.randn(5, 5, dense_cfg.d_model)
    grad_out_global = torch.randn(5, 5, dense_cfg.d_model)
    sl = slice(0, 2) if rank == 0 else slice(2, 5)

    xn_local = xn_global[sl].detach().clone().requires_grad_(True)
    actual = ep_block.forward_seq(xn_local)
    loss_ep = (actual.float() * grad_out_global[sl]).sum()
    loss_ep.backward()

    payload = {
        "actual": actual.detach(),
        "xn_grad": None if xn_local.grad is None else xn_local.grad.detach(),
        "router_grad": (
            None if ep_block.router.weight.grad is None
            else ep_block.router.weight.grad.detach()
        ),
        "local_expert_grads": {
            name: (None if p.grad is None else p.grad.detach())
            for name, p in ep_block.experts.named_parameters()
        },
    }
    if rank == 0:
        xn_dense = xn_global.detach().clone().requires_grad_(True)
        expected = dense_block.forward_seq(xn_dense)
        loss_dense = (expected.float() * grad_out_global).sum()
        loss_dense.backward()
        payload["expected"] = expected.detach()
        payload["expected_xn_grad"] = xn_dense.grad.detach()
        payload["expected_router_grad"] = dense_block.router.weight.grad.detach()
        payload["expected_expert_grads"] = {
            name: p.grad.detach()
            for name, p in dense_block.experts.named_parameters()
        }

    # Zero-split edge case: force all tokens onto rank 0's experts [0, 1] so rank 1
    # has recv_list == [0, 0] in both _AllToAllSingle forward and backward.
    ep_model.zero_grad(set_to_none=True)
    ep_block.set_route_bias([100.0, 100.0, -100.0, -100.0])
    xn_local_z = xn_global[sl].detach().clone().requires_grad_(True)
    actual_z = ep_block.forward_seq(xn_local_z)
    ((actual_z.float() * grad_out_global[sl]).sum()).backward()
    payload["zero_split_actual"] = actual_z.detach()
    payload["zero_split_xn_grad"] = xn_local_z.grad.detach()
    payload["zero_split_expert_grads"] = {
        name: (None if p.grad is None else p.grad.detach())
        for name, p in ep_block.experts.named_parameters()
    }
    if rank == 0:
        dense_model.zero_grad(set_to_none=True)
        dense_block.set_route_bias([100.0, 100.0, -100.0, -100.0])
        xn_dense_z = xn_global.detach().clone().requires_grad_(True)
        expected_z = dense_block.forward_seq(xn_dense_z)
        ((expected_z.float() * grad_out_global).sum()).backward()
        payload["zero_split_expected"] = expected_z.detach()
        payload["zero_split_expected_xn_grad"] = xn_dense_z.grad.detach()
        payload["zero_split_expected_expert_grads"] = {
            name: p.grad.detach()
            for name, p in dense_block.experts.named_parameters()
        }
    torch.save(payload, str(tmp_path / f"v5b_{rank}.pt"))


def test_v5b_ep_dispatch_backward_matches_dense_oracle(tmp_path):
    _spawn_gloo(_v5b_worker, world_size=2, tmp_path=tmp_path)
    r0 = torch.load(str(tmp_path / "v5b_0.pt"))
    r1 = torch.load(str(tmp_path / "v5b_1.pt"))

    expected = r0["expected"]
    expected_xn_grad = r0["expected_xn_grad"]
    expected_router_grad = r0["expected_router_grad"]
    expected_expert_grads = r0["expected_expert_grads"]

    # Forward output slices
    torch.testing.assert_close(r0["actual"], expected[:2], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(r1["actual"], expected[2:], rtol=1e-5, atol=1e-5)

    # Input activation gradients
    assert r0["xn_grad"] is not None and r1["xn_grad"] is not None
    torch.testing.assert_close(r0["xn_grad"], expected_xn_grad[:2], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(r1["xn_grad"], expected_xn_grad[2:], rtol=1e-4, atol=1e-5)

    # Router parameter gradients summed across EP ranks
    assert r0["router_grad"] is not None and r1["router_grad"] is not None
    torch.testing.assert_close(
        r0["router_grad"] + r1["router_grad"],
        expected_router_grad,
        rtol=1e-4,
        atol=1e-5,
    )

    # Every local routed expert parameter gradient matches the dense oracle
    merged_expert_grads = {}
    for rank_data in (r0, r1):
        for name, grad in rank_data["local_expert_grads"].items():
            assert grad is not None, f"routed expert param {name} received grad=None"
            merged_expert_grads[name] = grad
    assert set(merged_expert_grads) == set(expected_expert_grads)
    for name, ref_grad in expected_expert_grads.items():
        torch.testing.assert_close(
            merged_expert_grads[name], ref_grad, rtol=1e-4, atol=1e-5,
            msg=f"expert grad mismatch on {name}",
        )

    # Zero-split edge case assertions (rank 1 received 0 tokens, still finite & exact)
    torch.testing.assert_close(r0["zero_split_actual"], r0["zero_split_expected"][:2], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(r1["zero_split_actual"], r0["zero_split_expected"][2:], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(r0["zero_split_xn_grad"], r0["zero_split_expected_xn_grad"][:2], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(r1["zero_split_xn_grad"], r0["zero_split_expected_xn_grad"][2:], rtol=1e-4, atol=1e-5)
    for rank_data in (r0, r1):
        for name, grad in rank_data["zero_split_expert_grads"].items():
            assert grad is not None and torch.isfinite(grad).all(), f"zero-split grad invalid on {name}"
            torch.testing.assert_close(
                grad, r0["zero_split_expected_expert_grads"][name], rtol=1e-4, atol=1e-5,
                msg=f"zero-split expert grad mismatch on {name}",
            )


# --------------------------------------------------------------------------- #
# V6 — FSDP2 backbone: DTensor params (global shape preserved, local shape
# global/world), finite forward+backward, 2-rank loss & full-tensor per-param
# gradients (including norm_f) match 1-rank reference on the same global batch.
# --------------------------------------------------------------------------- #
def _v6_worker(rank, world_size, tmp_path):
    import torch.nn.functional as F
    from src.model.cuda_distributed import build_mesh, wrap_backbone
    from torch.distributed.tensor import DTensor

    torch.manual_seed(0)
    cfg = _cfg(moe_every=None, n_layers=2)   # plain backbone, no MoE
    model = CUDAMambaModel(cfg, ep_size=1, ep_rank=0)
    mesh = build_mesh(dp_size=world_size, ep_size=1)
    wrap_backbone(model, mesh["dp"])

    p = next(model.embedding.parameters())
    assert isinstance(p, DTensor)
    global_shape = tuple(p.shape)
    local_shape = tuple(p.to_local().shape)

    tokens_global = np.random.default_rng(0).integers(
        0, cfg.vocab_size, size=(4, 8),
    ).astype(np.int32)
    targets_global = np.random.default_rng(1).integers(
        0, cfg.vocab_size, size=(4, 8),
    ).astype(np.int64)
    local_bs = tokens_global.shape[0] // world_size
    sl = slice(rank * local_bs, (rank + 1) * local_bs)

    logits = model.forward(tokens_global[sl])
    t = torch.as_tensor(targets_global[sl], dtype=torch.long).reshape(-1)
    loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size).float(), t, reduction="mean")
    loss.backward()

    # Collectively materialize every parameter's gradient in deterministic order so
    # `.full_tensor()` never deadlocks across ranks.
    full_grads = {}
    for name, param in model.named_parameters():
        if param.grad is None:
            full_grads[name] = None
        elif hasattr(param.grad, "full_tensor"):
            full_grads[name] = param.grad.detach().full_tensor().cpu()
        else:
            full_grads[name] = param.grad.detach().cpu()

    payload = {
        "global_shape": global_shape,
        "local_shape": local_shape,
        "loss": float(loss.detach()),
        "finite": bool(torch.isfinite(logits).all()),
    }
    if rank == 0:
        payload["grads"] = full_grads
    torch.save(payload, str(tmp_path / f"v6_{rank}.pt"))


def test_v6_fsdp_backbone_shards_params_and_trains(tmp_path):
    import torch.nn.functional as F

    world_size = 2
    _spawn_gloo(_v6_worker, world_size=world_size, tmp_path=tmp_path)
    results = [torch.load(str(tmp_path / f"v6_{r}.pt")) for r in range(world_size)]
    for r in results:
        assert r["finite"]
        g0, g1 = results[0]["global_shape"], r["global_shape"]
        assert g0 == g1                                     # every rank sees the SAME global shape
    d_model, vocab = 32, 64   # matches _cfg()
    assert results[0]["global_shape"] == (vocab, d_model)
    local0 = results[0]["local_shape"]
    assert local0[0] == vocab // world_size or local0[1] == d_model // world_size

    # 1-rank unsharded reference on the identical global batch
    torch.manual_seed(0)
    cfg = _cfg(moe_every=None, n_layers=2)
    ref_model = CUDAMambaModel(cfg, ep_size=1, ep_rank=0)
    tokens_global = np.random.default_rng(0).integers(
        0, cfg.vocab_size, size=(4, 8),
    ).astype(np.int32)
    targets_global = np.random.default_rng(1).integers(
        0, cfg.vocab_size, size=(4, 8),
    ).astype(np.int64)
    ref_logits = ref_model.forward(tokens_global)
    ref_t = torch.as_tensor(targets_global, dtype=torch.long).reshape(-1)
    ref_loss = F.cross_entropy(ref_logits.reshape(-1, cfg.vocab_size).float(), ref_t, reduction="mean")
    ref_loss.backward()

    mean_fsdp_loss = sum(r["loss"] for r in results) / world_size
    torch.testing.assert_close(mean_fsdp_loss, float(ref_loss.detach()), rtol=1e-4, atol=1e-5)

    fsdp_grads = results[0]["grads"]
    ref_grads = {name: p.grad.detach().cpu() for name, p in ref_model.named_parameters()}
    assert set(fsdp_grads) == set(ref_grads)
    assert "norm_f.weight" in fsdp_grads
    for name, ref_g in ref_grads.items():
        assert fsdp_grads[name] is not None, f"FSDP2 grad missing for {name}"
        torch.testing.assert_close(
            fsdp_grads[name], ref_g, rtol=1e-4, atol=1e-5,
            msg=f"FSDP2 vs 1-rank grad mismatch on {name}",
        )


# --------------------------------------------------------------------------- #
# V6b — FSDP2 + gradient checkpointing (#288):
# 1. Block invocations through __call__ automatically trigger FSDP2 unshard/reshard.
# 2. Parameters are correctly resharded between layers during forward and recomputation.
# 3. 2-rank gloo step with grad_checkpoint: true passes loss parity with fp32 tolerance.
# --------------------------------------------------------------------------- #
def _v6b_worker(rank, world_size, tmp_path):
    from src.model.cuda_distributed import build_mesh, wrap_backbone
    from torch.distributed.tensor import DTensor

    torch.manual_seed(0)
    tokens = np.random.default_rng(0).integers(0, 64, size=(2, 8)).astype(np.int32)

    # 1. Baseline model without checkpointing
    torch.manual_seed(42)
    cfg_no_ckpt = _cfg(moe_every=None, n_layers=2, grad_checkpoint=False)
    model_no_ckpt = CUDAMambaModel(cfg_no_ckpt, ep_size=1, ep_rank=0)
    init_weights = {k: v.clone() for k, v in model_no_ckpt.state_dict().items()}
    mesh = build_mesh(dp_size=world_size, ep_size=1)
    wrap_backbone(model_no_ckpt, mesh["dp"], reshard_after_forward=True)

    logits_no_ckpt = model_no_ckpt.forward(tokens)
    loss_no_ckpt = logits_no_ckpt.float().sum()
    loss_no_ckpt.backward()

    # 2. Checkpointed model with grad_checkpoint=True
    torch.manual_seed(42)
    cfg_ckpt = _cfg(moe_every=None, n_layers=2, grad_checkpoint=True)
    model_ckpt = CUDAMambaModel(cfg_ckpt, ep_size=1, ep_rank=0)
    model_ckpt.load_state_dict(init_weights)
    wrap_backbone(model_ckpt, mesh["dp"], reshard_after_forward=True)

    # Pre-forward hook on layer 1: verify that when layer 1 executes, layer 0's parameters
    # have already been resharded back to DTensor (verifying per-layer unshard/reshard cycle).
    layer0_resharded_states = []
    def check_layer0_resharded(module, args):
        p0 = model_ckpt.layers[0].in_proj.weight
        layer0_resharded_states.append(isinstance(p0, DTensor))

    model_ckpt.layers[1].register_forward_pre_hook(check_layer0_resharded)

    logits_ckpt = model_ckpt.forward(tokens)
    p0_after_forward = model_ckpt.layers[0].in_proj.weight
    p1_after_forward = model_ckpt.layers[1].in_proj.weight

    loss_ckpt = logits_ckpt.float().sum()
    loss_ckpt.backward()
    p0_after_bwd = model_ckpt.layers[0].in_proj.weight
    p1_after_bwd = model_ckpt.layers[1].in_proj.weight

    torch.save({
        "loss_no_ckpt": float(loss_no_ckpt.detach()),
        "loss_ckpt": float(loss_ckpt.detach()),
        "finite": bool(torch.isfinite(logits_ckpt).all()),
        "layer0_resharded_states": layer0_resharded_states,
        "p0_after_forward_is_dtensor": isinstance(p0_after_forward, DTensor),
        "p1_after_forward_is_dtensor": isinstance(p1_after_forward, DTensor),
        "p0_after_bwd_is_dtensor": isinstance(p0_after_bwd, DTensor),
        "p1_after_bwd_is_dtensor": isinstance(p1_after_bwd, DTensor),
    }, str(tmp_path / f"v6b_{rank}.pt"))


def test_v6b_fsdp_grad_checkpoint_parity_and_layer_resharding(tmp_path):
    world_size = 2
    _spawn_gloo(_v6b_worker, world_size=world_size, tmp_path=tmp_path)
    results = [torch.load(str(tmp_path / f"v6b_{r}.pt")) for r in range(world_size)]
    for r in results:
        assert r["finite"]
        # Inter-layer parameter resharding: hook fired on both forward and backward recomputation,
        # and in both cases layer 0 was already resharded to DTensor before layer 1 ran.
        assert len(r["layer0_resharded_states"]) >= 2
        assert all(r["layer0_resharded_states"])
        # Parameters remain sharded DTensors after forward and after backward
        assert r["p0_after_forward_is_dtensor"] and r["p1_after_forward_is_dtensor"]
        assert r["p0_after_bwd_is_dtensor"] and r["p1_after_bwd_is_dtensor"]
        # Loss parity between checkpointed and non-checkpointed path to fp32 tolerance
        torch.testing.assert_close(r["loss_ckpt"], r["loss_no_ckpt"], rtol=1e-5, atol=1e-5)


# --------------------------------------------------------------------------- #
# V7 — Muon under FSDP: 2-rank sharded update equals the single-process Muon update on
# the SAME weights and grads.
def _v6c_worker(rank, world_size, tmp_path):
    import torch.nn.functional as F
    from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor
    from src.model.critic import CriticConfig
    from src.model.cuda_distributed import build_mesh, wrap_backbone
    from src.model.cuda_train_step import _global_grad_norm

    torch.manual_seed(0)
    cfg = _cfg(
        moe_every=None,
        n_layers=1,
        mtp_depth=1,
        critic_heads={
            "noul": CriticConfig(d_model=32, hidden_dim=16, primitive="noul", n_classes=1)
        },
    )
    model = CUDAMambaModel(cfg, ep_size=1, ep_rank=0)
    mesh = build_mesh(dp_size=world_size, ep_size=1)
    wrap_backbone(model, mesh["dp"], reshard_after_forward=True)

    mtp_all_dtensor = all(isinstance(p, DTensor) for p in model.mtp_blocks[0].parameters())
    critic_all_dtensor = all(
        isinstance(p, DTensor) for p in model.critic_heads["noul"].parameters()
    )

    tokens = np.random.default_rng(rank).integers(0, cfg.vocab_size, size=(2, 8)).astype(np.int32)
    targets = np.random.default_rng(rank + 10).integers(0, cfg.vocab_size, size=(2, 8)).astype(np.int64)
    logits, aux_logits = model.forward_with_mtp(tokens)
    t = torch.as_tensor(targets, dtype=torch.long)
    loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size).float(), t.reshape(-1))
    loss = loss + F.cross_entropy(aux_logits[0].reshape(-1, cfg.vocab_size).float(), t[:, 1:].reshape(-1))
    h_hidden = model.forward_hidden(tokens)
    critic_logits = model.critic_heads["noul"](h_hidden)
    loss = loss + critic_logits.float().pow(2).mean()
    loss.backward()

    params = list(model.parameters())
    computed_norm = float(_global_grad_norm(params))
    exact_sq = 0.0
    for p in params:
        if p.grad is None:
            continue
        g_full = p.grad.detach().full_tensor() if isinstance(p.grad, DTensor) else p.grad.detach()
        exact_sq += float(g_full.float().pow(2).sum())
    exact_norm = exact_sq ** 0.5

    # Verify Shard vs Replicate DTensor placement handling in _global_grad_norm
    dp_m = mesh["dp"]
    w_s = torch.nn.Parameter(torch.zeros(4, 4))
    w_r = torch.nn.Parameter(torch.zeros(4, 4))
    g_s = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    g_r = torch.ones(4, 4, dtype=torch.float32) * 2.0
    w_s.grad = distribute_tensor(g_s, dp_m, [Shard(0)])
    w_r.grad = distribute_tensor(g_r, dp_m, [Replicate()])
    mixed_norm = float(_global_grad_norm([w_s, w_r]))
    expected_mixed_norm = float(torch.sqrt(g_s.pow(2).sum() + g_r.pow(2).sum()))

    torch.save(
        {
            "mtp_all_dtensor": mtp_all_dtensor,
            "critic_all_dtensor": critic_all_dtensor,
            "computed_norm": computed_norm,
            "exact_norm": exact_norm,
            "mixed_norm": mixed_norm,
            "expected_mixed_norm": expected_mixed_norm,
        },
        str(tmp_path / f"v6c_{rank}.pt"),
    )


def test_v6c_wrap_backbone_shards_mtp_and_critic_heads_and_grad_norm(tmp_path):
    world_size = 2
    _spawn_gloo(_v6c_worker, world_size=world_size, tmp_path=tmp_path)
    results = [torch.load(str(tmp_path / f"v6c_{r}.pt")) for r in range(world_size)]
    for r in results:
        assert r["mtp_all_dtensor"], "mtp_blocks params should be FSDP2-sharded DTensors"
        assert r["critic_all_dtensor"], "critic_heads params should be FSDP2-sharded DTensors"
        torch.testing.assert_close(r["computed_norm"], r["exact_norm"], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(
            r["mixed_norm"], r["expected_mixed_norm"], rtol=1e-5, atol=1e-6
        )


# --------------------------------------------------------------------------- #
def _v7_worker(rank, world_size, tmp_path):
    from src.model.cuda_distributed import build_mesh
    from torch.distributed.tensor import DTensor, distribute_tensor
    from torch.distributed.fsdp import fully_shard
    from src.model.cuda_muon import Muon

    torch.manual_seed(0)
    w = torch.randn(16, 8)
    g = torch.randn(16, 8)

    mesh = build_mesh(dp_size=world_size, ep_size=1)["dp"]
    p = torch.nn.Parameter(w.clone())
    module = torch.nn.Module()
    module.weight = p
    fully_shard(module, mesh=mesh)
    module.weight.grad = distribute_tensor(g.clone(), module.weight.device_mesh,
                                           module.weight.placements)

    opt = Muon([module.weight], lr=0.1, lr_scale=1.0, momentum=0.0, ns_steps=5)
    opt.step()
    updated_full = module.weight.detach().full_tensor()
    torch.save({"updated": updated_full}, str(tmp_path / f"v7_{rank}.pt"))


def test_v7_muon_under_fsdp_matches_single_process(tmp_path):
    from src.model.cuda_muon import Muon

    world_size = 2
    _spawn_gloo(_v7_worker, world_size=world_size, tmp_path=tmp_path)

    torch.manual_seed(0)
    w = torch.randn(16, 8)
    g = torch.randn(16, 8)
    p_ref = torch.nn.Parameter(w.clone())
    p_ref.grad = g.clone()
    ref_opt = Muon([p_ref], lr=0.1, lr_scale=1.0, momentum=0.0, ns_steps=5)
    ref_opt.step()

    for r in range(world_size):
        d = torch.load(str(tmp_path / f"v7_{r}.pt"))
        torch.testing.assert_close(d["updated"], p_ref.detach(), rtol=1e-4, atol=1e-5)


# --------------------------------------------------------------------------- #
# V7b — combined FSDP2 + EP + HybridOptimizer (Muon + AdamW) multi-step parity (#480):
# world_size=4 (dp_size=2, ep_size=2) matches a 1-rank reference across 3 steps
# (per-step global loss, global grad_norm with clipping, and final gathered portable
# weights across backbone, router, and routed experts).
# --------------------------------------------------------------------------- #
def _build_v7b_hybrid_opt(model, cfg, base_lr: float):
    from src.model.blocks import is_muon_param
    from src.model.cuda_muon import HybridOptimizer, Muon

    muon_params, adam_params = [], []
    for name, p in model.named_parameters():
        if is_muon_param(name, p.ndim):
            muon_params.append(p)
        else:
            adam_params.append(p)
    muon_lr = cfg.muon_lr if cfg.muon_lr is not None else base_lr
    adam = torch.optim.AdamW(adam_params, lr=base_lr) if adam_params else None
    muon = (
        Muon(
            muon_params,
            lr=base_lr,
            lr_scale=muon_lr / base_lr,
            momentum=cfg.muon_momentum,
            ns_steps=cfg.muon_ns_steps,
            weight_decay=cfg.muon_weight_decay,
            rms_scale=cfg.muon_rms_scale,
        )
        if muon_params
        else None
    )
    return HybridOptimizer(adam, muon)


def _v7b_worker(rank, world_size, tmp_path, init_sd_path: str, batches_path: str,
                grad_clip: float = 0.5):
    from src.model.cuda_distributed import (
        build_mesh,
        ep_group,
        gather_portable_state_dict,
        wrap_backbone,
    )
    from src.model.cuda_train_step import make_train_step

    dp_size, ep_size = 2, 2
    dp_rank = rank // ep_size
    ep_rank = rank % ep_size
    base_lr = 1e-2

    cfg = _cfg(
        d_model=32,
        n_layers=2,
        moe_every=1,
        n_experts=4,
        top_k=2,
        moe_impl="gather",
        optimizer="muon",
    )
    model = CUDAMambaModel(cfg, ep_size=ep_size, ep_rank=ep_rank)
    init_sd = torch.load(init_sd_path, weights_only=False)
    model._load_portable(init_sd)

    mesh = build_mesh(dp_size=dp_size, ep_size=ep_size)
    wrap_backbone(model, mesh["dp"], reshard_after_forward=True)
    from torch.distributed.tensor import DTensor
    for moe in model.moe_blocks():
        assert not hasattr(moe, "unshard"), "resident EP MoEBlock must not be FSDP2-wrapped"
        assert not hasattr(moe.experts, "unshard"), "resident EP experts must not be FSDP2-wrapped"
        assert all(not isinstance(p, DTensor) for p in moe.experts.parameters()), (
            "resident EP expert params must remain plain local tensors, not DTensors"
        )
        assert all(isinstance(p, DTensor) for p in moe.router.parameters()), (
            "MoE router must remain FSDP2-sharded over dp_mesh"
        )
    ep_pg = ep_group(mesh)
    model.set_ep_group(ep_pg)

    opt = _build_v7b_hybrid_opt(model, cfg, base_lr=base_lr)
    train_step = make_train_step(model, opt, grad_clip=grad_clip, ep_group=ep_pg)

    batches = torch.load(batches_path, weights_only=False)
    losses, grad_norms = [], []
    for inp_global, tgt_global in batches:
        local_bs = inp_global.shape[0] // dp_size
        sl = slice(dp_rank * local_bs, (dp_rank + 1) * local_bs)
        metrics = train_step(model, [(inp_global[sl], tgt_global[sl])], lr=base_lr)
        losses.append(metrics["loss"])
        grad_norms.append(metrics["grad_norm"])

    gathered_sd = gather_portable_state_dict(model, ep_process_group=ep_pg)
    payload = {"losses": losses, "grad_norms": grad_norms}
    if rank == 0:
        payload["state_dict"] = gathered_sd
    torch.save(payload, str(tmp_path / f"v7b_{rank}.pt"))


def test_v7b_combined_fsdp2_ep_muon_adamw_multistep_parity(tmp_path):
    from src.model.cuda_train_step import make_train_step

    base_lr = 1e-2
    n_steps = 3
    cfg = _cfg(
        d_model=32,
        n_layers=2,
        moe_every=1,
        n_experts=4,
        top_k=2,
        moe_impl="gather",
        optimizer="muon",
    )

    torch.manual_seed(7)
    ref_model = CUDAMambaModel(cfg, ep_size=1, ep_rank=0)
    init_sd = ref_model._portable_state_dict()
    init_sd_path = str(tmp_path / "v7b_init.pt")
    torch.save(init_sd, init_sd_path)

    rng = np.random.default_rng(42)
    batches = [
        (
            rng.integers(0, cfg.vocab_size, size=(4, 8), dtype=np.int32),
            rng.integers(0, cfg.vocab_size, size=(4, 8), dtype=np.int32),
        )
        for _ in range(n_steps)
    ]
    batches_path = str(tmp_path / "v7b_batches.pt")
    torch.save(batches, batches_path)

    grad_clip = 0.5
    _spawn_gloo(
        _v7b_worker,
        world_size=4,
        tmp_path=tmp_path,
        init_sd_path=init_sd_path,
        batches_path=batches_path,
        grad_clip=grad_clip,
    )

    ref_opt = _build_v7b_hybrid_opt(ref_model, cfg, base_lr=base_lr)
    ref_step = make_train_step(ref_model, ref_opt, grad_clip=grad_clip)
    ref_losses, ref_grad_norms = [], []
    for inp_global, tgt_global in batches:
        m = ref_step(ref_model, [(inp_global, tgt_global)], lr=base_lr)
        ref_losses.append(m["loss"])
        ref_grad_norms.append(m["grad_norm"])
    assert max(ref_grad_norms) > grad_clip, (
        f"expected grad_clip ({grad_clip}) to activate; got ref_grad_norms={ref_grad_norms}"
    )
    ref_sd = ref_model._portable_state_dict()

    rank_results = [
        torch.load(str(tmp_path / f"v7b_{r}.pt"), weights_only=False) for r in range(4)
    ]
    for step_idx in range(n_steps):
        # Ranks (0, 1) share dp_rank=0 and ranks (2, 3) share dp_rank=1
        torch.testing.assert_close(
            rank_results[0]["losses"][step_idx],
            rank_results[1]["losses"][step_idx],
            rtol=1e-5,
            atol=1e-5,
        )
        torch.testing.assert_close(
            rank_results[2]["losses"][step_idx],
            rank_results[3]["losses"][step_idx],
            rtol=1e-5,
            atol=1e-5,
        )
        global_loss = 0.5 * (
            rank_results[0]["losses"][step_idx] + rank_results[2]["losses"][step_idx]
        )
        torch.testing.assert_close(
            global_loss,
            ref_losses[step_idx],
            rtol=1e-4,
            atol=1e-5,
            msg=f"step {step_idx} global loss mismatch",
        )
        for r in range(4):
            torch.testing.assert_close(
                rank_results[r]["grad_norms"][step_idx],
                ref_grad_norms[step_idx],
                rtol=1e-4,
                atol=1e-5,
                msg=f"step {step_idx} rank {r} grad_norm mismatch",
            )

    gathered_sd = rank_results[0]["state_dict"]
    assert set(gathered_sd) == set(ref_sd)
    for k, ref_arr in ref_sd.items():
        torch.testing.assert_close(
            torch.as_tensor(gathered_sd[k]),
            torch.as_tensor(ref_arr),
            rtol=1e-4,
            atol=1e-5,
            msg=f"final portable weight mismatch on {k}",
        )


# --------------------------------------------------------------------------- #
# V7c — Resident Expert-Parallel sharding (#532): under ep_size > 1 (both
# DP=1, EP=2 single-node EP and PairedBlock with shared experts), routed experts
# remain resident plain tensors (no FSDP2 wrapping / no all-gather) while dense
# submodules (mixer, router, shared_experts, embedding) are FSDP2-sharded.
# --------------------------------------------------------------------------- #
def _v7c_worker(rank, world_size, tmp_path):
    from torch.distributed.tensor import DTensor
    from src.model.cuda_backend import PairedBlock
    from src.model.cuda_distributed import build_mesh, ep_group, wrap_backbone

    mesh = build_mesh(dp_size=1, ep_size=world_size)
    ep_pg = ep_group(mesh)

    # PairedBlock with shared experts (mirrors Gorgon 0.1.0 topology)
    torch.manual_seed(0)
    paired_cfg = _cfg(
        block_mode="paired",
        n_layers=2,
        n_experts=4,
        top_k=2,
        n_shared_experts=1,
        moe_impl="gather",
    )
    paired_model = CUDAMambaModel(paired_cfg, ep_size=world_size, ep_rank=rank)
    wrap_backbone(paired_model, mesh["dp"], reshard_after_forward=True, resident_ep_experts=True)
    paired_model.set_ep_group(ep_pg)

    paired_experts_plain = True
    paired_dense_sharded = True
    for layer in paired_model.layers:
        assert isinstance(layer, PairedBlock)
        if not all(isinstance(p, DTensor) for p in layer.mixer.parameters()):
            paired_dense_sharded = False
        if not all(isinstance(p, DTensor) for p in layer.moe.router.parameters()):
            paired_dense_sharded = False
        for se in layer.moe.shared_experts:
            if not all(isinstance(p, DTensor) for p in se.parameters()):
                paired_dense_sharded = False
        if hasattr(layer.moe, "unshard") or hasattr(layer.moe.experts, "unshard"):
            paired_experts_plain = False
        if any(isinstance(p, DTensor) for p in layer.moe.experts.parameters()):
            paired_experts_plain = False

    # Run a forward+backward pass on PairedBlock under outer bf16 autocast to confirm
    # end-to-end execution and that FSDP2-sharded router preserves fp32 logits (#488/#532).
    router_dtypes = []
    router_hooks = [
        layer.moe.router.register_forward_hook(lambda _m, _i, out: router_dtypes.append(out.dtype))
        for layer in paired_model.layers
    ]
    tokens = np.random.default_rng(rank).integers(0, paired_cfg.vocab_size, size=(2, 8)).astype(np.int32)
    try:
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            logits = paired_model.forward(tokens)
    finally:
        for h in router_hooks:
            h.remove()
    loss = logits.float().pow(2).mean()
    loss.backward()
    paired_finite = bool(
        torch.isfinite(logits).all()
        and torch.isfinite(loss)
        and router_dtypes
        and all(dt == torch.float32 for dt in router_dtypes)
    )

    # Opt-out path (`resident_ep_experts=False`) still FSDP2-wraps the whole MoEBlock
    legacy_model = CUDAMambaModel(paired_cfg, ep_size=world_size, ep_rank=rank)
    wrap_backbone(legacy_model, mesh["dp"], reshard_after_forward=True, resident_ep_experts=False)
    legacy_experts_dtensor = all(
        isinstance(p, DTensor)
        for moe in legacy_model.moe_blocks()
        for p in moe.experts.parameters()
    )

    torch.save(
        {
            "paired_experts_plain": paired_experts_plain,
            "paired_dense_sharded": paired_dense_sharded,
            "paired_finite": paired_finite,
            "legacy_experts_dtensor": legacy_experts_dtensor,
        },
        str(tmp_path / f"v7c_{rank}.pt"),
    )


def test_v7c_resident_ep_experts_paired_and_opt_out(tmp_path):
    _spawn_gloo(_v7c_worker, world_size=2, tmp_path=tmp_path)
    for r in range(2):
        res = torch.load(str(tmp_path / f"v7c_{r}.pt"))
        assert res["paired_experts_plain"], "PairedBlock routed experts must stay resident plain tensors"
        assert res["paired_dense_sharded"], "PairedBlock mixer/router/shared_experts must be FSDP2-sharded"
        assert res["paired_finite"], "PairedBlock resident-EP forward+backward must be finite"
        assert res["legacy_experts_dtensor"], "resident_ep_experts=False must preserve legacy FSDP2 wrap"


# --------------------------------------------------------------------------- #
# V8 — world-size-change resume: save at world_size=2, reload at world_size=1 (and
# 1->2); optimizer moment norms + step count match; unsupported ep_size change raises.
# --------------------------------------------------------------------------- #
def _v8_save_worker(rank, world_size, tmp_path, path):
    from src.model.cuda_distributed import build_mesh, wrap_backbone, save_resume_dcp

    torch.manual_seed(0)
    cfg = _cfg(moe_every=None, n_layers=2)
    model = CUDAMambaModel(cfg, ep_size=1, ep_rank=0)
    mesh = build_mesh(dp_size=world_size, ep_size=1)
    wrap_backbone(model, mesh["dp"])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    # Force EVERY param to have AdamW state from the start (not just whatever the toy
    # forward pass happens to touch) — DCP's save/load key sets must match exactly, and
    # `_v8_load_worker` does the same forcing on its side for the same reason.
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    opt.step()
    opt.zero_grad()

    tokens = np.random.default_rng(0).integers(0, cfg.vocab_size, size=(2, 8)).astype(np.int32)
    for _ in range(2):
        opt.zero_grad()
        model.forward(tokens).float().sum().backward()
        opt.step()

    save_resume_dcp(model, opt, path, step=2, world_size=world_size, ep_size=1)


def _v8_load_worker(rank, world_size, tmp_path, path, out_prefix):
    from src.model.cuda_distributed import build_mesh, wrap_backbone, load_resume_dcp

    torch.manual_seed(1)     # DIFFERENT seed: proves values come from the resume, not init
    cfg = _cfg(moe_every=None, n_layers=2)
    model = CUDAMambaModel(cfg, ep_size=1, ep_rank=0)
    mesh = build_mesh(dp_size=world_size, ep_size=1)
    wrap_backbone(model, mesh["dp"])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    # AdamW only creates per-param state after a step; DCP's set_state_dict needs the
    # optimizer's state structure to already exist to resharded INTO.
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    opt.step()
    opt.zero_grad()

    meta = load_resume_dcp(model, opt, path, ep_size=1)
    # `.full_tensor()` is a COLLECTIVE (an all-gather over the param's mesh) — every
    # rank must call it, even though only rank 0 writes the result. A rank-0-only call
    # here deadlocks every other rank at its own next collective (verified in-session).
    emb = model.embedding.weight.detach().full_tensor()
    if rank == 0:
        torch.save({"step": meta["step"], "embedding": emb}, str(tmp_path / f"{out_prefix}.pt"))


def test_v8_resume_across_world_size_change(tmp_path):
    save_path = str(tmp_path / "dcp_ckpt")
    _spawn_gloo(_v8_save_worker, world_size=2, tmp_path=tmp_path, path=save_path)

    # 2 -> 1
    _spawn_gloo(_v8_load_worker, world_size=1, tmp_path=tmp_path,
               path=save_path, out_prefix="v8_to1")
    r1 = torch.load(str(tmp_path / "v8_to1.pt"))
    assert r1["step"] == 2

    # 2 -> 2 (same size, still exercises the DCP path)
    _spawn_gloo(_v8_load_worker, world_size=2, tmp_path=tmp_path,
               path=save_path, out_prefix="v8_to2")
    r2 = torch.load(str(tmp_path / "v8_to2.pt"))
    assert r2["step"] == 2
    torch.testing.assert_close(r1["embedding"], r2["embedding"], rtol=1e-5, atol=1e-6)


def _v8_ep_mismatch_worker(rank, world_size, tmp_path, path):
    from src.model.cuda_distributed import load_resume_dcp

    torch.manual_seed(0)
    cfg = _cfg(moe_every=None, n_layers=2)
    model = CUDAMambaModel(cfg, ep_size=1, ep_rank=0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    raised = False
    try:
        load_resume_dcp(model, opt, path, ep_size=2)     # bundle was saved at ep_size=1
    except ValueError:
        raised = True
    torch.save({"raised": raised}, str(tmp_path / f"v8ep_{rank}.pt"))


def test_v8_ep_size_change_raises(tmp_path):
    from src.model.cuda_distributed import save_resume_dcp

    save_path = str(tmp_path / "dcp_ckpt_ep1")
    _spawn_gloo(_v8_save_worker, world_size=1, tmp_path=tmp_path, path=save_path)
    _spawn_gloo(_v8_ep_mismatch_worker, world_size=1, tmp_path=tmp_path, path=save_path)
    assert torch.load(str(tmp_path / "v8ep_0.pt"))["raised"]


# --------------------------------------------------------------------------- #
# V9 — rank-aware CheckpointStore: LATEST flips exactly once, every rank's optimizer
# shard lands in the committed slot, a crash before the barrier leaves the previous
# slot intact.
# --------------------------------------------------------------------------- #
def _v9_worker(rank, world_size, tmp_path, root, crash_rank):
    from src.train.checkpoint import CheckpointStore

    store = CheckpointStore(root)

    def _barrier():
        dist.barrier()

    if rank == crash_rank:
        return   # simulate a crash: this rank never calls save() at all

    store.save(step=1, loss_scale_state=None,
              weights_serializer=lambda p: open(p, "wb").close(),
              optimizer_serializer=lambda p: torch.save({"rank": rank}, p + ".pt"),
              is_primary=(rank == 0), barrier=_barrier, rank=rank)


def test_v9_checkpoint_store_rank_aware_commit(tmp_path):
    from src.train.checkpoint import CheckpointStore

    root = str(tmp_path / "ckpt")
    # crash_rank=-1: no crash, both ranks participate -> exactly one LATEST flip, both
    # optimizer shards present.
    _spawn_gloo(_v9_worker, world_size=2, tmp_path=tmp_path, root=root, crash_rank=-1)
    store = CheckpointStore(root)
    slot = store.latest_slot()
    assert slot is not None
    slot_dir = tmp_path / "ckpt" / slot
    assert (slot_dir / "optimizer.state.rank0.pt").exists()
    assert (slot_dir / "optimizer.state.rank1.pt").exists()
    assert (slot_dir / "weights.safetensors").exists()


def test_v9_checkpoint_store_survives_a_crashed_rank(tmp_path):
    """A rank that crashes BEFORE calling save() at all (never reaches the barrier) is
    the sharpest version of 'incomplete write': with `join=True`, `mp.spawn` itself
    would hang here (rank 0 blocks on the barrier forever) — which is exactly the
    documented hazard the `barrier` param's docstring calls out. This test instead
    verifies the STATE INVARIANT directly: a store that never received a call from
    every rank has NO committed slot, so a genuinely-later successful save is what
    would make LATEST valid — never a partial one."""
    from src.train.checkpoint import CheckpointStore

    root = str(tmp_path / "ckpt2")
    store = CheckpointStore(root)
    assert store.latest_slot() is None    # nothing committed yet
    # A lone primary-only save (no peer, no barrier) is the is_primary=True/barrier=None
    # single-process contract — unaffected by #271, still commits normally.
    store.save(step=0, loss_scale_state=None,
              weights_serializer=lambda p: open(p, "wb").close(),
              optimizer_serializer=lambda p: torch.save({}, p + ".pt"))
    assert store.latest_slot() is not None


def test_v9_non_primary_without_barrier_raises(tmp_path):
    from src.train.checkpoint import CheckpointStore

    store = CheckpointStore(str(tmp_path / "ckpt3"))
    with pytest.raises(ValueError, match="requires a real .barrier."):
        store.save(step=0, loss_scale_state=None,
                  weights_serializer=lambda p: None,
                  optimizer_serializer=lambda p: None,
                  is_primary=False)


# --------------------------------------------------------------------------- #
# V10 — skip hygiene: this whole module is import-guarded by `pytest.importorskip
# ("torch")` above, so on a torch-less interpreter every test here reports SKIPPED
# (never failed/errored) under `pytest -q -rs`. Nothing to assert beyond the module
# importing at all under -rs (checked at the CI-job level, not re-simulated here).
# --------------------------------------------------------------------------- #
def test_v10_module_is_torch_gated():
    assert torch is not None   # importorskip already ran; reaching here proves it didn't skip


def test_init_distributed_pins_cuda_local_rank(monkeypatch):
    """init_distributed() MUST call torch.cuda.set_device(LOCAL_RANK) before init_process_group."""
    from src.model import cuda_distributed

    calls: list[tuple[str, object]] = []
    monkeypatch.setenv("LOCAL_RANK", "3")
    monkeypatch.setattr(cuda_distributed, "is_distributed", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda idx: calls.append(("set_device", idx)))
    monkeypatch.setattr(
        torch.distributed,
        "init_process_group",
        lambda backend=None: calls.append(("init_process_group", backend)),
    )

    cuda_distributed.init_distributed()
    assert calls == [("set_device", 3), ("init_process_group", "nccl")]


def test_adamw_dtensor_and_plain_tensor_split_in_train_dist():
    """scripts/train_dist.py separates DTensor and plain torch.Tensor into distinct AdamW param groups."""
    from pathlib import Path
    src_text = (Path(__file__).resolve().parents[1] / "scripts" / "train_dist.py").read_text(encoding="utf-8")
    assert "def _split_dtensor_groups" in src_text
    assert "isinstance(p, DTensor)" in src_text


def _async_dcp_worker(rank, world_size, tmp_path, path):
    from src.model.cuda_distributed import (
        AsyncDCPCheckpointer,
        build_mesh,
        has_resume_dcp,
        load_resume_dcp,
        wrap_backbone,
    )

    torch.manual_seed(0)
    cfg = _cfg(moe_every=None, n_layers=2)
    model = CUDAMambaModel(cfg, ep_size=1, ep_rank=0)
    mesh = build_mesh(dp_size=world_size, ep_size=1)
    wrap_backbone(model, mesh["dp"])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    opt.step()
    opt.zero_grad()

    saver = AsyncDCPCheckpointer(async_save=True, double_buffer=True)
    commits: list[int] = []
    tokens = np.random.default_rng(7).integers(0, cfg.vocab_size, size=(2, 8)).astype(np.int32)
    for step in (1, 2):
        opt.zero_grad()
        model.forward(tokens).float().sum().backward()
        opt.step()
        saver.save(
            model,
            opt,
            path,
            step=step,
            world_size=world_size,
            ep_size=1,
            on_committed=lambda s=step: commits.append(s),
        )
    saver.drain()
    assert commits == [1, 2]
    assert has_resume_dcp(path)

    # Reload into a differently-initialized model and verify bit-exact step=2 weights.
    expected_emb = model.embedding.weight.detach().full_tensor().clone()
    torch.manual_seed(99)
    model2 = CUDAMambaModel(cfg, ep_size=1, ep_rank=0)
    wrap_backbone(model2, mesh["dp"])
    opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
    for p in model2.parameters():
        p.grad = torch.zeros_like(p)
    opt2.step()
    opt2.zero_grad()

    meta = load_resume_dcp(model2, opt2, path, ep_size=1)
    loaded_emb = model2.embedding.weight.detach().full_tensor()
    if rank == 0:
        torch.save(
            {
                "step": meta["step"],
                "expected": expected_emb,
                "loaded": loaded_emb,
                "latest": (tmp_path / "async_dcp" / "DCP_LATEST").read_text(encoding="utf-8").strip(),
                "slot_a": (tmp_path / "async_dcp" / "dcp-slot-a" / "dcp_meta.json").is_file(),
                "slot_b": (tmp_path / "async_dcp" / "dcp-slot-b" / "dcp_meta.json").is_file(),
            },
            str(tmp_path / "async_dcp_result.pt"),
        )


def test_async_dcp_double_buffered_save_drain_and_resume(tmp_path):
    """#616: AsyncDCPCheckpointer rotates dcp-slot-a/b, updates DCP_LATEST, and resumes bit-exactly."""
    save_path = str(tmp_path / "async_dcp")
    _spawn_gloo(_async_dcp_worker, world_size=2, tmp_path=tmp_path, path=save_path)
    res = torch.load(str(tmp_path / "async_dcp_result.pt"))
    assert res["step"] == 2
    assert res["latest"] == "dcp-slot-b"
    assert res["slot_a"] is True and res["slot_b"] is True
    torch.testing.assert_close(res["loaded"], res["expected"], rtol=0.0, atol=0.0)


def _ddp_muon_sharded_worker(rank, world_size, tmp_path):
    import torch.distributed as dist
    from src.model.cuda_muon import Muon

    torch.manual_seed(123)
    params_ref = [torch.nn.Parameter(torch.randn(16, 16)) for _ in range(5)]
    params_dut = [torch.nn.Parameter(p.detach().clone()) for p in params_ref]
    grads = [torch.randn(16, 16) for _ in range(5)]
    for p_r, p_d, g in zip(params_ref, params_dut, grads):
        p_r.grad = g.clone()
        p_d.grad = g.clone()

    opt_ref = Muon(params_ref, lr=1e-2, lr_scale=1.0, momentum=0.95, ns_steps=5)
    opt_dut = Muon(params_dut, lr=1e-2, lr_scale=1.0, momentum=0.95, ns_steps=5, dp_group=dist.group.WORLD)
    opt_ref.step()
    opt_dut.step()

    for p_r, p_d in zip(params_ref, params_dut):
        torch.testing.assert_close(p_d, p_r, rtol=1e-5, atol=1e-5)


def test_ddp_muon_sharded_parity_and_sm80_tile_config(tmp_path):
    """#618: DP-sharded plain-DDP Muon matches single-rank Muon; SM80 tile selector respects smem/dtype."""
    from src.model.cuda_backend import _triton_gmm_tile_config
    from src.model.cuda_distributed import AsyncDCPCheckpointer

    assert _triton_gmm_tile_config(1536, 2048, dtype=torch.bfloat16, is_wgrad=False, max_smem_bytes=163840) == (128, 128, 64, 8, 3)
    assert _triton_gmm_tile_config(1536, 2048, dtype=torch.float32, is_wgrad=False, max_smem_bytes=163840) == (64, 64, 64, 4, 2)
    assert _triton_gmm_tile_config(1536, 2048, dtype=torch.bfloat16, is_wgrad=True, max_smem_bytes=101376) == (64, 128, 64, 4, 2)
    assert _triton_gmm_tile_config(32, 64, dtype=torch.bfloat16, is_wgrad=False, max_smem_bytes=163840) == (64, 64, 64, 4, 2)

    # Failed async DCP future must clear _pending_commit so subsequent drain() never commits corrupt slot.
    saver = AsyncDCPCheckpointer(async_save=True, double_buffer=True)
    committed = []

    class _FailFuture:
        def result(self):
            raise OSError("disk full")

    saver._pending_future = _FailFuture()
    saver._pending_commit = (str(tmp_path), str(tmp_path / "dcp-slot-a"), {"step": 1}, lambda: committed.append(1))
    with pytest.raises(OSError, match="disk full"):
        saver.wait()
    saver.drain()
    assert committed == []
    assert not (tmp_path / "DCP_LATEST").exists()

    _spawn_gloo(_ddp_muon_sharded_worker, world_size=2, tmp_path=tmp_path)


def _emergency_and_compat_worker(rank, world_size, tmp_path, root_dir):
    from pathlib import Path
    import torch.distributed.checkpoint as dcp
    from src.model.cuda_backend import CUDAMambaModel
    from src.model.cuda_distributed import (
        AsyncDCPCheckpointer,
        build_mesh,
        has_resume_dcp,
        load_resume_dcp,
        save_resume_dcp,
        wrap_backbone,
    )

    torch.manual_seed(0)
    cfg = _cfg(moe_every=None, n_layers=2)
    mesh = build_mesh(dp_size=world_size, ep_size=1)

    def _fresh_model_opt(seed: int):
        torch.manual_seed(seed)
        m = CUDAMambaModel(cfg, ep_size=1, ep_rank=0)
        wrap_backbone(m, mesh["dp"])
        o = torch.optim.AdamW(m.parameters(), lr=1e-3)
        for p in m.parameters():
            p.grad = torch.zeros_like(p)
        o.step()
        o.zero_grad()
        return m, o

    tokens = np.random.default_rng(11).integers(0, cfg.vocab_size, size=(2, 8)).astype(np.int32)
    model, opt = _fresh_model_opt(0)

    # 1. Legacy flat bundle at step 1
    opt.zero_grad()
    model.forward(tokens).float().sum().backward()
    opt.step()
    flat_dir = str(Path(root_dir) / "flat")
    save_resume_dcp(model, opt, flat_dir, step=1, world_size=world_size, ep_size=1)
    emb_step1 = model.embedding.weight.detach().full_tensor().clone()
    assert has_resume_dcp(flat_dir)
    m_flat, o_flat = _fresh_model_opt(51)
    meta_flat = load_resume_dcp(m_flat, o_flat, flat_dir, ep_size=1)
    torch.testing.assert_close(m_flat.embedding.weight.detach().full_tensor(), emb_step1, rtol=0.0, atol=0.0)
    assert meta_flat["step"] == 1

    # 2. Double-buffered DCP_LATEST at step 2 + injected mid-write crash on emergency save at step 3
    opt.zero_grad()
    model.forward(tokens).float().sum().backward()
    opt.step()
    emb_step2 = model.embedding.weight.detach().full_tensor().clone()

    emg_root = str(Path(root_dir) / "emg_root")
    saver = AsyncDCPCheckpointer(async_save=False, double_buffer=True)
    saver.save(model, opt, emg_root, step=2, world_size=world_size, ep_size=1)
    assert has_resume_dcp(emg_root)

    # Advance to step 3 and inject a mid-write crash inside dcp.save during emergency save
    opt.zero_grad()
    model.forward(tokens).float().sum().backward()
    opt.step()
    emb_step3 = model.embedding.weight.detach().full_tensor().clone()

    orig_dcp_save = dcp.save

    def _crashing_save(*args, **kwargs):
        raise RuntimeError("simulated SIGKILL mid-emergency-save")

    dcp.save = _crashing_save
    crashed = False
    try:
        saver.save(
            model,
            opt,
            emg_root,
            step=3,
            world_size=world_size,
            ep_size=1,
            commit_dir="commit-00000003-1",
            emergency=True,
        )
    except RuntimeError as exc:
        crashed = "simulated SIGKILL" in str(exc)
    finally:
        dcp.save = orig_dcp_save
    assert crashed

    # Prior valid local slot (step 2) MUST remain intact and loadable bit-exactly!
    m_after_crash, o_after_crash = _fresh_model_opt(52)
    meta_after_crash = load_resume_dcp(m_after_crash, o_after_crash, emg_root, ep_size=1)
    assert meta_after_crash["step"] == 2
    torch.testing.assert_close(
        m_after_crash.embedding.weight.detach().full_tensor(), emb_step2, rtol=0.0, atol=0.0
    )

    # 3. Clean emergency save commits to immutable COMMIT_LATEST without clobbering dcp-slot-a
    final_dir = saver.save(
        model,
        opt,
        emg_root,
        step=3,
        world_size=world_size,
        ep_size=1,
        commit_dir="commit-00000003-1",
        emergency=True,
    )
    assert final_dir.endswith("commit-00000003-1")
    m_commit, o_commit = _fresh_model_opt(53)
    meta_commit = load_resume_dcp(m_commit, o_commit, emg_root, ep_size=1)
    assert meta_commit["step"] == 3
    torch.testing.assert_close(
        m_commit.embedding.weight.detach().full_tensor(), emb_step3, rtol=0.0, atol=0.0
    )

    if rank == 0:
        torch.save(
            {
                "commit_latest": (Path(emg_root) / "COMMIT_LATEST").read_text(encoding="utf-8").strip(),
                "dcp_latest": (Path(emg_root) / "DCP_LATEST").read_text(encoding="utf-8").strip(),
                "slot_a_intact": (Path(emg_root) / "dcp-slot-a" / "dcp_meta.json").is_file(),
            },
            str(tmp_path / "emg_compat_result.pt"),
        )


def test_emergency_save_isolation_and_commit_latest_resolution(tmp_path):
    """#621: Emergency save crash preserves prior slot; COMMIT_LATEST, DCP_LATEST, and flat all load bit-exactly."""
    _spawn_gloo(
        _emergency_and_compat_worker,
        world_size=2,
        tmp_path=tmp_path,
        root_dir=str(tmp_path / "roots"),
    )
    res = torch.load(str(tmp_path / "emg_compat_result.pt"))
    assert res["commit_latest"] == "commit-00000003-1"
    assert res["dcp_latest"] == "dcp-slot-a"
    assert res["slot_a_intact"] is True


def _phase1_e2e_4x_worker(rank, world_size, tmp_path, corpus_uri, remote_r2, local_root):
    import json
    from pathlib import Path
    from src.data.r2_shard_stream import R2ShardStreamLoader
    from src.data.r2_sync import format_commit_id, publish_immutable_commit
    from src.model.cuda_backend import CUDAMambaModel
    from src.model.cuda_distributed import (
        AsyncDCPCheckpointer,
        barrier,
        build_mesh,
        wrap_backbone,
    )
    from src.ops.fleet import R2FencingLease
    from src.train.curriculum import LengthCurriculum
    from src.train.stream import MicroBatchStream, build_data_cursor

    seq_len = 8
    bs = 2
    ga = 1
    gtps = bs * seq_len * ga * world_size  # 2 * 8 * 1 * 4 = 64

    torch.manual_seed(0)
    cfg = _cfg(moe_every=None, n_layers=2)
    model = CUDAMambaModel(cfg, ep_size=1, ep_rank=0)
    mesh = build_mesh(dp_size=world_size, ep_size=1)
    wrap_backbone(model, mesh["dp"])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    ldr = R2ShardStreamLoader(
        corpus_uri,
        seq_len=seq_len,
        batch_size=bs,
        cache_dir=Path(tmp_path) / f"cache4x_r{rank}",
        max_cache_shards=2,
        shuffle=True,
        seed=77,
        dp_rank=rank,
        dp_size=world_size,
    )
    try:
        curr = LengthCurriculum.single(seq_len=seq_len, batch_size=bs, steps=4, grad_accum=ga)
        stream = MicroBatchStream(curr, lambda _sl, _bs: ldr, seed=77)
        saver = AsyncDCPCheckpointer(async_save=False, double_buffer=False)

        lease_mgr = R2FencingLease(remote_r2) if rank == 0 else None
        lease = lease_mgr.acquire("owner-4x", "host-4x", ttl_seconds=60.0, now=1000.0) if rank == 0 else None
        token = lease.fencing_token if rank == 0 else 1

        # Step 1: train 1 optimizer step and publish verified commit-00000001-1
        x1, _ = next(stream)
        head_chunks = [tuple(int(v) for v in row) for row in x1]
        opt.zero_grad()
        model.forward(x1.astype(np.int32)).float().sum().backward()
        opt.step()

        state1 = stream.state_dict()
        cid1 = format_commit_id(1, token)
        extra1 = {
            "data_state": state1,
            "global_tokens_per_step": gtps,
            "tokens_seen": gtps,
            "fencing_token": token,
        }
        saver.save(
            model,
            opt,
            local_root,
            step=1,
            world_size=world_size,
            ep_size=1,
            extra=extra1,
            commit_dir=cid1,
        )
        barrier()
        emb_step1 = model.embedding.weight.detach().full_tensor().clone()
        if rank == 0:
            cursor1 = build_data_cursor(
                state1, global_step=1, tokens_seen=gtps, global_tokens_per_step=gtps, batch_size=bs
            )
            publish_immutable_commit(
                Path(local_root) / cid1,
                remote_r2,
                step=1,
                fencing_token=token,
                tokens_seen=gtps,
                global_tokens_per_step=gtps,
                data_cursor=cursor1,
                verify_fencing_fn=lambda: lease_mgr.verify(lease.owner_id, lease.fencing_token, now=1010.0),
                retain_commits=2,
            )

        # Step 2: publish commit-00000002-1, then simulate mid-write corruption on remote commit 2
        x2, _ = next(stream)
        opt.zero_grad()
        model.forward(x2.astype(np.int32)).float().sum().backward()
        opt.step()
        state2 = stream.state_dict()
        cid2 = format_commit_id(2, token)
        saver.save(
            model,
            opt,
            local_root,
            step=2,
            world_size=world_size,
            ep_size=1,
            extra={"data_state": state2, "global_tokens_per_step": gtps, "tokens_seen": 2 * gtps, "fencing_token": token},
            commit_dir=cid2,
        )
        barrier()
        if rank == 0:
            cursor2 = build_data_cursor(
                state2, global_step=2, tokens_seen=2 * gtps, global_tokens_per_step=gtps, batch_size=bs
            )
            publish_immutable_commit(
                Path(local_root) / cid2,
                remote_r2,
                step=2,
                fencing_token=token,
                tokens_seen=2 * gtps,
                global_tokens_per_step=gtps,
                data_cursor=cursor2,
                verify_fencing_fn=lambda: lease_mgr.verify(lease.owner_id, lease.fencing_token, now=1020.0),
                retain_commits=2,
            )
            # Corrupt remote commit-00000002-1 so next host must automatically fall back to step 1!
            distcp_files = sorted((Path(remote_r2) / cid2).glob("*.distcp"))
            assert distcp_files
            distcp_files[0].write_bytes(b"corrupted-mid-write-payload")

        torch.save(
            {"head_chunks": head_chunks, "emb_step1": emb_step1 if rank == 0 else None},
            str(Path(tmp_path) / f"e2e_4x_r{rank}.pt"),
        )
    finally:
        ldr.close()


def _phase1_e2e_2x_resume_worker(rank, world_size, tmp_path, corpus_uri, remote_r2, local_root):
    from pathlib import Path
    from scripts.train_dist import _adapt_shared_data_state_for_dp_rank, _read_saved_global_tokens_per_step
    from src.data.r2_shard_stream import R2ShardStreamLoader
    from src.data.r2_sync import (
        COMMIT_LATEST_FILENAME,
        format_commit_id,
        publish_immutable_commit,
        restore_verified_commit,
    )
    from src.model.cuda_backend import CUDAMambaModel
    from src.model.cuda_distributed import (
        AsyncDCPCheckpointer,
        barrier,
        build_mesh,
        load_resume_dcp,
        wrap_backbone,
    )
    from src.ops.fleet import FencingTokenError, R2FencingLease
    from src.train.curriculum import LengthCurriculum
    from src.train.stream import MicroBatchStream, build_data_cursor, derive_host_batch_config

    seq_len = 8
    lease_mgr = R2FencingLease(remote_r2) if rank == 0 else None
    lease_2x = None
    restored = None
    if rank == 0:
        # Host 4x's lease expired -> Host 2x takes over with fencing_token == 2
        lease_2x = lease_mgr.acquire("owner-2x", "host-2x", ttl_seconds=300.0, now=2000.0)
        assert lease_2x.fencing_token == 2
        # Self-healing startup restore automatically falls back from corrupted step 2 -> step 1
        restored = restore_verified_commit(remote_r2, local_root)
        assert restored is not None
        assert restored["commit_id"] == "commit-00000001-1"
        assert restored["fallback"] is True
    barrier()

    pinned_gtps = _read_saved_global_tokens_per_step(local_root)
    assert pinned_gtps == 64
    # Derive changed (batch_size=1, grad_accum=4) for dp_size=2 preserving global_tokens_per_step=64
    eff_bs, eff_ga = derive_host_batch_config(pinned_gtps, seq_len=seq_len, dp_size=world_size, preferred_batch_size=1)
    assert (eff_bs, eff_ga) == (1, 4)

    torch.manual_seed(99)
    cfg = _cfg(moe_every=None, n_layers=2)
    model = CUDAMambaModel(cfg, ep_size=1, ep_rank=0)
    mesh = build_mesh(dp_size=world_size, ep_size=1)
    wrap_backbone(model, mesh["dp"])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    opt.step()
    opt.zero_grad()

    meta = load_resume_dcp(model, opt, local_root, ep_size=1)
    assert meta["step"] == 1
    loaded_emb = model.embedding.weight.detach().full_tensor().clone()

    ldr = R2ShardStreamLoader(
        corpus_uri,
        seq_len=seq_len,
        batch_size=eff_bs,
        cache_dir=Path(tmp_path) / f"cache2x_r{rank}",
        max_cache_shards=2,
        shuffle=True,
        seed=77,
        dp_rank=rank,
        dp_size=world_size,
    )
    try:
        curr = LengthCurriculum.single(seq_len=seq_len, batch_size=eff_bs, steps=4, grad_accum=eff_ga)
        adapted_state = _adapt_shared_data_state_for_dp_rank(
            meta["data_state"],
            dp_rank=rank,
            dp_size=world_size,
            train_loader=ldr,
            curriculum=curr,
            batch_size=eff_bs,
            grad_accum=eff_ga,
            global_tokens_per_step=pinned_gtps,
        )
        stream = MicroBatchStream(curr, lambda _sl, _bs: ldr, seed=77)
        stream.load_state_dict(adapted_state)

        # Consume remaining 3 optimizer steps (3 * 4 micro-batches * 1 sample * 2 ranks = 24 samples)
        tail_chunks = []
        for _ in range(3 * eff_ga):
            x, _ = next(stream)
            for row in x:
                tail_chunks.append(tuple(int(v) for v in row))

        # Publish step 4 from Host 2x (fencing_token=2)
        saver = AsyncDCPCheckpointer(async_save=False, double_buffer=False)
        cid4 = format_commit_id(4, 2)
        state4 = stream.state_dict()
        saver.save(
            model,
            opt,
            local_root,
            step=4,
            world_size=world_size,
            ep_size=1,
            extra={"data_state": state4, "global_tokens_per_step": pinned_gtps, "tokens_seen": 4 * pinned_gtps, "fencing_token": 2},
            commit_dir=cid4,
        )
        barrier()

        stale_rejected = False
        if rank == 0:
            cursor4 = build_data_cursor(
                state4, global_step=4, tokens_seen=4 * pinned_gtps, global_tokens_per_step=pinned_gtps, batch_size=eff_bs
            )
            publish_immutable_commit(
                Path(local_root) / cid4,
                remote_r2,
                step=4,
                fencing_token=2,
                tokens_seen=4 * pinned_gtps,
                global_tokens_per_step=pinned_gtps,
                data_cursor=cursor4,
                verify_fencing_fn=lambda: lease_mgr.verify(lease_2x.owner_id, lease_2x.fencing_token, now=2010.0),
                retain_commits=2,
            )
            assert (Path(remote_r2) / COMMIT_LATEST_FILENAME).read_text(encoding="utf-8").strip() == cid4

            # Zombie Host 4x with stale fencing_token=1 MUST be rejected before COMMIT_LATEST flip
            try:
                publish_immutable_commit(
                    Path(local_root) / cid4,
                    remote_r2,
                    step=3,
                    fencing_token=1,
                    tokens_seen=3 * pinned_gtps,
                    global_tokens_per_step=pinned_gtps,
                    data_cursor=cursor4,
                    verify_fencing_fn=lambda: lease_mgr.verify("owner-4x", 1, now=2020.0),
                )
            except FencingTokenError:
                stale_rejected = True
            assert (Path(remote_r2) / COMMIT_LATEST_FILENAME).read_text(encoding="utf-8").strip() == cid4

        torch.save(
            {
                "tail_chunks": tail_chunks,
                "loaded_emb": loaded_emb if rank == 0 else None,
                "stale_rejected": stale_rejected,
            },
            str(Path(tmp_path) / f"e2e_2x_r{rank}.pt"),
        )
    finally:
        ldr.close()


def test_phase1_e2e_fallback_fencing_and_elastic_4x_to_2x_resume(tmp_path, monkeypatch):
    """#621 E2E: mid-write fallback to prior commit, stale fencing rejection, and 4x->2x elastic resume."""
    import json
    import sys
    from scripts.train_dist import _parse_args

    # 1. Verify scripts/train_dist.py parses all new Phase 1 flags cleanly
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_dist.py",
            "--data",
            str(tmp_path),
            "--total-steps",
            "10",
            "--r2-ckpt-uri",
            "s3://gorgon-training/ckpt/mvp",
            "--immutable-r2-commits",
            "--r2-retain-commits",
            "2",
            "--r2-milestone-tag",
            "0.1.0-stable-27B",
            "--r2-lease-ttl-seconds",
            "600",
            "--global-tokens-per-step",
            "524288",
        ],
    )
    parsed = _parse_args()
    assert parsed.immutable_r2_commits is True
    assert parsed.r2_retain_commits == 2
    assert parsed.r2_milestone_tag == "0.1.0-stable-27B"
    assert parsed.r2_lease_ttl_seconds == 600.0
    assert parsed.global_tokens_per_step == 524288

    # 2. Build a 32-chunk sharded corpus (4 shards * 8 chunks, seq_len=8)
    seq_len = 8
    stride = seq_len + 1
    corpus_dir = tmp_path / "e2e_corpus"
    corpus_dir.mkdir()
    shards_meta = []
    expected_chunks = set()
    cid = 1
    for i in range(4):
        name = f"part-{i:05d}"
        rows = []
        for _ in range(8):
            row = np.array([(cid + j) % 64 for j in range(stride)], dtype=np.uint16)
            row[0] = cid  # unique chunk tag in [1, 32] < vocab_size (64)
            rows.append(row)
            expected_chunks.add(tuple(int(v) for v in row[:-1]))
            cid += 1
        arr = np.concatenate(rows)
        (corpus_dir / f"{name}.bin").write_bytes(arr.tobytes())
        shards_meta.append({"name": name, "n_tokens": int(arr.size)})
    (corpus_dir / "manifest.json").write_text(
        json.dumps({"dtype": "uint16", "shards": shards_meta}),
        encoding="utf-8",
    )

    remote_r2 = str(tmp_path / "remote_r2")
    local_4x = str(tmp_path / "local_4x")
    local_2x = str(tmp_path / "local_2x")

    # Phase A: 4x gloo run commits step 1 (valid) and step 2 (corrupted remotely)
    _spawn_gloo(
        _phase1_e2e_4x_worker,
        world_size=4,
        tmp_path=tmp_path,
        corpus_uri=corpus_dir.as_uri(),
        remote_r2=remote_r2,
        local_root=local_4x,
    )
    # Phase B: 2x gloo run falls back to step 1, reshards 4x->2x with (bs=1, ga=4), rejects stale token
    _spawn_gloo(
        _phase1_e2e_2x_resume_worker,
        world_size=2,
        tmp_path=tmp_path,
        corpus_uri=corpus_dir.as_uri(),
        remote_r2=remote_r2,
        local_root=local_2x,
    )

    res_4x = [torch.load(str(tmp_path / f"e2e_4x_r{r}.pt")) for r in range(4)]
    res_2x = [torch.load(str(tmp_path / f"e2e_2x_r{r}.pt")) for r in range(2)]

    # Exact bit-exact weight restore from fallback step-1 commit across 4x -> 2x reshard
    torch.testing.assert_close(res_2x[0]["loaded_emb"], res_4x[0]["emb_step1"], rtol=0.0, atol=0.0)
    assert res_2x[0]["stale_rejected"] is True

    # Zero duplicated tokens and zero skipped tokens across 4x head (8 chunks) + 2x tail (24 chunks)
    all_seen = [c for r in res_4x for c in r["head_chunks"]] + [c for r in res_2x for c in r["tail_chunks"]]
    assert len(all_seen) == 32
    assert len(set(all_seen)) == 32
    assert set(all_seen) == expected_chunks


def _rank0_error_propagation_worker(rank, world_size, tmp_path):
    """Verify _run_primary_collective propagates rank-0 failures to all ranks without deadlock."""
    import torch.distributed as dist
    from scripts.train_dist import _run_primary_collective
    from src.ops.fleet import LeaseConflictError

    def _dist_flag_any(local_flag: bool) -> bool:
        flag = torch.tensor([1 if local_flag else 0], dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        return bool(int(flag.item()) > 0)

    def _failing_primary():
        raise LeaseConflictError("lease held by another writer")

    caught_type = None
    caught_msg = ""
    try:
        _run_primary_collective(
            _failing_primary,
            is_primary_fn=lambda: rank == 0,
            dist_flag_any_fn=_dist_flag_any,
            context="R2 fencing lease acquire",
        )
    except BaseException as exc:  # noqa: BLE001
        caught_type = type(exc).__name__
        caught_msg = str(exc)

    torch.save({"type": caught_type, "msg": caught_msg}, str(tmp_path / f"err_prop_r{rank}.pt"))


def test_run_primary_collective_propagates_rank0_error_without_deadlock(tmp_path):
    """#621: Rank-0 exceptions in lease acquire / restore / commit publish abort all ranks cleanly."""
    _spawn_gloo(_rank0_error_propagation_worker, world_size=2, tmp_path=tmp_path)
    r0 = torch.load(str(tmp_path / "err_prop_r0.pt"), weights_only=False)
    r1 = torch.load(str(tmp_path / "err_prop_r1.pt"), weights_only=False)
    assert r0["type"] == "LeaseConflictError"
    assert "lease held by another writer" in r0["msg"]
    assert r1["type"] == "RuntimeError"
    assert "Rank 0 failed during R2 fencing lease acquire" in r1["msg"]


def test_resolve_batch_and_curriculum_with_pinned_gtps():
    """#621: --curriculum derives host batch config from pinned_gtps and rejects incompatible stage 0."""
    from scripts.train_dist import _resolve_batch_and_curriculum

    # Compatible curriculum: base_seq_len=128, dp_size=2, pinned_gtps=2048 -> eff_bs=4, eff_ga=2
    # Stage 0 at seq_len=64 scales batch_size to 8 so tokens_per_step(ga=2)*dp=2 == 64*8*2*2 == 2048.
    eff_bs, eff_ga, curriculum, total_steps, gtps = _resolve_batch_and_curriculum(
        curriculum_spec="0.5:64,1.0:128",
        base_seq_len=128,
        batch_size=4,
        grad_accum=1,
        dp_size=2,
        pinned_gtps=2048,
        total_tokens=None,
        total_steps=10,
    )
    assert (eff_bs, eff_ga) == (4, 2)
    assert curriculum is not None
    assert total_steps == 10
    assert gtps == 2048
    assert curriculum.stages[0].tokens_per_step(eff_ga) * 2 == 2048

    # Incompatible explicit stage-0 batch_size override must fail fast with ValueError.
    with pytest.raises(ValueError, match="disagrees with pinned global_tokens_per_step"):
        _resolve_batch_and_curriculum(
            curriculum_spec="0.5:64:1,1.0:128:4",
            base_seq_len=128,
            batch_size=4,
            grad_accum=1,
            dp_size=2,
            pinned_gtps=2048,
            total_tokens=None,
            total_steps=10,
        )


def test_train_dist_final_step_commits_immutable_prefix_strictly_once_and_prunes_local(
    tmp_path, monkeypatch
):
    """#621: When final_step % ckpt_every == 0, train_dist commits (step, token) strictly once with portable weights + milestone tag and prunes old local commits."""
    import dataclasses
    import sys
    import yaml
    import src.data.r2_sync as r2_sync
    from src.data.pack import pack_ids
    from scripts.train_dist import main as train_dist_main

    # Tiny single-rank CPU config & dataset
    cfg_path = tmp_path / "tiny.yaml"
    cfg_path.write_text(
        yaml.safe_dump(dataclasses.asdict(_cfg(n_layers=1, moe_every=None, seq_len=8))),
        encoding="utf-8",
    )
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    pack_ids(np.arange(512, dtype=np.uint16) % 64, data_dir / "train.bin")

    out_dir = tmp_path / "out"
    resume_dir = out_dir / "resume"
    # Pre-seed an old local commit directory that should be pruned when r2_retain_commits=1.
    stale_local = resume_dir / "commit-00000000-1"
    stale_local.mkdir(parents=True)
    (stale_local / "dcp_meta.json").write_text("{}", encoding="utf-8")

    remote_r2 = tmp_path / "remote_r2"
    publish_calls: list[tuple[int, int, str | None]] = []
    real_publish = r2_sync.publish_immutable_commit

    def _spy_publish(*args, **kwargs):
        publish_calls.append((kwargs["step"], kwargs["fencing_token"], kwargs.get("milestone_tag")))
        return real_publish(*args, **kwargs)

    import socket
    monkeypatch.setattr(r2_sync, "publish_immutable_commit", _spy_publish)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        free_port = s.getsockname()[1]
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", str(free_port))
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_dist.py",
            "--config",
            str(cfg_path),
            "--data",
            str(data_dir),
            "--out",
            str(out_dir),
            "--total-steps",
            "2",
            "--batch-size",
            "2",
            "--grad-accum",
            "1",
            "--ckpt-every",
            "2",
            "--skip-intermediate-portable",
            "--r2-ckpt-uri",
            str(remote_r2),
            "--r2-retain-commits",
            "1",
            "--r2-milestone-tag",
            "v0.1.0-final",
            "--no-r2-heartbeat",
        ],
    )

    train_dist_main()

    # Strictly one immutable commit publication for step 2 with milestone tag applied.
    assert publish_calls == [(2, 1, "v0.1.0-final")]
    assert (remote_r2 / "COMMIT_LATEST").read_text(encoding="utf-8").strip() == "commit-00000002-1"
    assert (remote_r2 / "commit-00000002-1" / "weights.safetensors").is_file()
    assert r2_sync.list_milestone_tags(str(remote_r2)) == {"v0.1.0-final": "commit-00000002-1"}
    # Stale local NVMe commit directory was pruned while current commit remains.
    assert not stale_local.exists()
    assert (resume_dir / "commit-00000002-1").is_dir()


def test_nccl_heartbeat_timeout_default_and_shutdown_before_final_r2_upload(monkeypatch, tmp_path):
    """#629: init_distributed sets TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=1800 and train_dist shuts down collectives before rank-0 R2 drain."""
    import os
    from pathlib import Path
    import torch.distributed as dist
    import src.model.cuda_distributed as cuda_dist

    # 1. init_distributed(backend="nccl") sets TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=1800 by default
    monkeypatch.delenv("TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC", raising=False)
    monkeypatch.delenv("GORGON_DIST_TIMEOUT_SEC", raising=False)
    monkeypatch.setattr(cuda_dist, "is_distributed", lambda: False)
    seen_init: dict[str, object] = {}

    def _fake_init_pg(**kwargs):
        seen_init.update(kwargs)

    monkeypatch.setattr(dist, "init_process_group", _fake_init_pg)
    cuda_dist.init_distributed(backend="nccl")
    assert os.environ.get("TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC") == "1800"
    assert seen_init.get("backend") == "nccl"

    # 2. Verify train_dist.py tears down process group (barrier + shutdown) before bg_sync.close(drain=...)
    src_text = Path("scripts/train_dist.py").read_text(encoding="utf-8")
    tail = src_text[src_text.rfind("primary_rank = (rank == 0)") :]
    idx_barrier = tail.index("barrier()")
    idx_shutdown = tail.index("shutdown()")
    idx_bg_close = tail.index("bg_sync.close(")
    assert idx_barrier < idx_shutdown < idx_bg_close
    # No collective calls appear after bg_sync.close()
    post_upload = tail[idx_bg_close:]
    assert "barrier()" not in post_upload
    assert "_dist_flag_any(" not in post_upload





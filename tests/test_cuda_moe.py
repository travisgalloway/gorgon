"""CUDA/PyTorch twin of tests/test_moe.py (#214): the CUDA MoE block, mirroring the MLX
dense reference plus the new grouped-gather routing.

Skipped where torch is unavailable (runs on CPU — no GPU needed, like the rest of the
`test_cuda_*` suite).
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from src.model.blocks import MambaConfig  # noqa: E402
from src.model.cuda_backend import CUDAMambaModel, MambaBlock, MoEBlock  # noqa: E402


def _cfg(**over):
    base = dict(d_model=64, n_layers=4, head_dim=16, d_state=16, vocab_size=256,
                seq_len=32, precision="fp32", moe_every=2, n_experts=4, top_k=2)
    base.update(over)
    return MambaConfig(**base)


def _np(a):
    return a.detach().cpu().numpy()


def _moe_block(model):
    return next(l for l in model.layers if isinstance(l, MoEBlock))


# --------------------------------------------------------------------------- #
# Block types + param accounting
# --------------------------------------------------------------------------- #
def test_moe_model_builds_with_expected_block_types():
    cfg = _cfg()
    torch.manual_seed(0)
    model = CUDAMambaModel(cfg)
    types = [type(l).__name__ for l in model.layers]
    assert types == ["MambaBlock", "MoEBlock", "MambaBlock", "MoEBlock"]


def test_moe_param_count_matches_formula():
    cfg = _cfg()
    torch.manual_seed(0)
    model = CUDAMambaModel(cfg)
    actual = sum(int(v.size) for v in model._portable_state_dict().values())
    assert cfg.num_parameters() == actual


def test_moe_shared_expert_param_count_matches_formula():
    cfg = _cfg(n_shared_experts=1)
    torch.manual_seed(0)
    model = CUDAMambaModel(cfg)
    block = _moe_block(model)
    assert len(block.shared_experts) == 1
    actual = sum(int(v.size) for v in model._portable_state_dict().values())
    assert cfg.num_parameters() == actual


# --------------------------------------------------------------------------- #
# forward/step parity (MoE is pointwise -> trivially exact, but pinned anyway)
# --------------------------------------------------------------------------- #
def test_moe_forward_step_parity():
    from src.conformance.forward_step_parity import check_forward_step_parity

    cfg = _cfg()
    torch.manual_seed(0)
    model = CUDAMambaModel(cfg)
    model.eval()
    tokens = np.random.default_rng(0).integers(0, cfg.vocab_size, size=(2, 32)).astype(np.int32)
    with torch.no_grad():
        result = check_forward_step_parity(model, tokens, to_numpy=_np, rtol=1e-4, atol=1e-5)
    assert result["ok"], result


@pytest.mark.parametrize("impl", ["dense", "gather"])
def test_moe_forward_step_parity_both_impls(impl):
    from src.conformance.forward_step_parity import check_forward_step_parity

    cfg = _cfg(moe_impl=impl)
    torch.manual_seed(0)
    model = CUDAMambaModel(cfg)
    model.eval()
    tokens = np.random.default_rng(1).integers(0, cfg.vocab_size, size=(2, 32)).astype(np.int32)
    with torch.no_grad():
        result = check_forward_step_parity(model, tokens, to_numpy=_np, rtol=1e-4, atol=1e-5)
    assert result["ok"], result


# --------------------------------------------------------------------------- #
# init_state / forward_prefill / clone_state: the (B,0) placeholder round-trip
# --------------------------------------------------------------------------- #
def test_moe_state_placeholder_round_trip():
    cfg = _cfg()
    torch.manual_seed(0)
    model = CUDAMambaModel(cfg)
    model.eval()
    moe_idx = 1
    assert cfg.is_moe_layer(moe_idx)

    state = model.init_state(2)
    conv, ssm = state[moe_idx]
    assert conv.shape == (2, 0) and ssm.shape == (2, 0)

    tokens = np.random.default_rng(0).integers(0, cfg.vocab_size, size=(2, 16)).astype(np.int32)
    with torch.no_grad():
        _, pf_state = model.prefill(tokens)
    pconv, pssm = pf_state[moe_idx]
    assert pconv.shape == (2, 0) and pssm.shape == (2, 0)

    cloned = model.clone_state(state)
    cconv, cssm = cloned[moe_idx]
    assert cconv.shape == (2, 0) and cssm.shape == (2, 0)
    assert cconv is not conv and cssm is not ssm     # independent snapshot, not aliased


# --------------------------------------------------------------------------- #
# mixing_matrices: MoE layers (like attention) are skipped -- no mixing_matrix exists
# --------------------------------------------------------------------------- #
def test_mixing_matrices_skips_moe_layers():
    cfg = _cfg()
    torch.manual_seed(0)
    model = CUDAMambaModel(cfg)
    model.eval()
    tokens = np.random.default_rng(0).integers(0, cfg.vocab_size, size=(2, 16)).astype(np.int32)
    with torch.no_grad():
        out = model.mixing_matrices(tokens)
    indices = [i for i, _ in out]
    assert indices == [0, 2]                          # the Mamba layers only (1, 3 are MoE)
    for i, m in out:
        assert torch.isfinite(m).all()


# --------------------------------------------------------------------------- #
# Routing correctness
# --------------------------------------------------------------------------- #
def test_router_top_k_one_equals_argmax_expert():
    cfg = _cfg(top_k=1)
    torch.manual_seed(0)
    model = CUDAMambaModel(cfg)
    model.eval()
    block = _moe_block(model)
    xn = torch.randn(5, cfg.d_model)
    cd = torch.float32
    with torch.no_grad():
        logits = _np(block.router(xn))
        chosen = logits.argmax(axis=-1)
        combined = _np(block._moe(xn))
        expert_outs = np.stack([_np(e(xn, cd)) for e in block.experts.values()], axis=1)  # (5,E,d)
    for i, e in enumerate(chosen):
        assert np.allclose(combined[i], expert_outs[i, e], atol=1e-5)


@pytest.mark.parametrize("impl", ["dense", "gather"])
def test_router_keeps_exactly_k_on_ties(impl):
    """A zeroed router makes all experts tie; exactly top_k must be kept (ranks break
    ties by index), for BOTH compute strategies — the whole point of the gather kernel
    is to reproduce the dense reference's decision, not just its logits."""
    cfg = _cfg(moe_impl=impl)
    torch.manual_seed(0)
    model = CUDAMambaModel(cfg)
    model.eval()
    block = _moe_block(model)
    with torch.no_grad():
        block.router.weight.zero_()
    xn = torch.randn(3, cfg.d_model)
    cd = torch.float32
    with torch.no_grad():
        combined = _np(block._moe(xn))
        expert_outs = np.stack([_np(e(xn, cd)) for e in block.experts.values()], axis=1)  # (3,E,d)
    mean_first_k = expert_outs[:, :cfg.top_k, :].mean(axis=1)   # ranks break ties by index
    assert np.allclose(combined, mean_first_k, atol=1e-5)
    assert not np.allclose(combined, expert_outs.mean(axis=1), atol=1e-5)   # NOT all E


def test_moe_degenerate_single_expert_equals_hand_computed_swiglu():
    """E=1 (the dense-upcycle source, #214): softmax over a single logit is exactly 1.0
    in fp32, so the block's output must equal the raw SwiGLU computation bit-for-bit."""
    cfg = _cfg(n_experts=1, top_k=1)
    torch.manual_seed(0)
    model = CUDAMambaModel(cfg)
    model.eval()
    block = _moe_block(model)
    xn = torch.randn(4, cfg.d_model)
    with torch.no_grad():
        combined = block._moe(xn)
        e = block.experts["0"]
        g = xn @ e.gate.weight.t()
        u = xn @ e.up.weight.t()
        expected = (F.silu(g) * u) @ e.down.weight.t()
    assert torch.equal(combined, expected)


# --------------------------------------------------------------------------- #
# #217 routing-entropy diagnostics — torch mirror of tests/test_moe.py
# --------------------------------------------------------------------------- #
def test_entropy_uniform_routing_approaches_log_n_experts():
    cfg = _cfg()
    torch.manual_seed(0)
    model = CUDAMambaModel(cfg)
    block = _moe_block(model)
    with torch.no_grad():
        block.router.weight.zero_()
    block.set_load_counting(True)
    xn = torch.randn(5, cfg.d_model)
    with torch.no_grad():
        block._moe(xn)
    stats = block.pop_routing_stats()
    assert stats["entropy"] == pytest.approx(np.log(cfg.n_experts), abs=1e-4)
    assert stats["n_tokens"] == 5


def test_entropy_near_zero_when_router_is_sharply_one_hot():
    cfg = _cfg()
    torch.manual_seed(0)
    model = CUDAMambaModel(cfg)
    block = _moe_block(model)
    with torch.no_grad():
        block.router.weight.fill_(-10.0)
        block.router.weight[0, :] = 10.0
    block.set_load_counting(True)
    xn = torch.ones(5, cfg.d_model)
    with torch.no_grad():
        block._moe(xn)
    stats = block.pop_routing_stats()
    assert stats["entropy"] < 1e-3


def test_entropy_reported_at_top_k_equals_n_experts_while_load_is_zero():
    cfg = _cfg(top_k=4)   # n_experts=4 (the _cfg default) -> k == E, no mask exists
    torch.manual_seed(0)
    model = CUDAMambaModel(cfg)
    block = _moe_block(model)
    block.set_load_counting(True)
    xn = torch.randn(5, cfg.d_model)
    with torch.no_grad():
        block._moe(xn)
    stats = block.pop_routing_stats()
    assert stats["entropy"] is not None
    assert all(c == 0.0 for c in stats["load"])


def test_pop_routing_stats_resets_the_accumulator():
    cfg = _cfg()
    torch.manual_seed(0)
    model = CUDAMambaModel(cfg)
    block = _moe_block(model)
    block.set_load_counting(True)
    xn = torch.randn(5, cfg.d_model)
    with torch.no_grad():
        block._moe(xn)
    block.pop_routing_stats()
    second = block.pop_routing_stats()
    assert second["entropy"] is None
    assert second["n_tokens"] == 0
    assert second["load"] == [0.0] * cfg.n_experts


def test_entropy_grad_checkpoint_ratio_invariant():
    """`cuda_backend` has no grad-checkpoint concept identical to MLX's `mx.checkpoint`
    wrapper for this toy path, but the entropy accumulation itself is checkpoint-agnostic
    (it just sums whatever forward calls happen); pinned here at the block level: TWO
    forward calls through the same accumulator must double both entropy_sum and
    n_routed, leaving the reported MEAN unchanged (mirrors mlx_backend's D5 argument)."""
    cfg = _cfg()
    torch.manual_seed(0)
    model = CUDAMambaModel(cfg)
    block = _moe_block(model)
    block.set_load_counting(True)
    xn = torch.randn(5, cfg.d_model)
    with torch.no_grad():
        block._moe(xn)
    once = block.pop_routing_stats()

    torch.manual_seed(0)
    model2 = CUDAMambaModel(cfg)
    block2 = _moe_block(model2)
    block2.set_load_counting(True)
    with torch.no_grad():
        block2._moe(xn)
        block2._moe(xn)
    twice = block2.pop_routing_stats()

    assert once["entropy"] == pytest.approx(twice["entropy"], abs=1e-5)
    assert twice["n_tokens"] == 2 * once["n_tokens"]


def test_no_balancer_path_still_emits_routing_metrics():
    """Diagnostics must work with `moe_balance_rate: null` (#217) -- decoupled from
    `balancer is not None`."""
    from src.model.cuda_train_step import make_train_step

    cfg = _cfg(moe_balance_rate=None)
    torch.manual_seed(0)
    model = CUDAMambaModel(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    step = make_train_step(model, opt, grad_clip=1.0, scaler=None, balancer=None)
    model.set_moe_load_counting(True)
    rng = np.random.default_rng(0)
    tokens = rng.integers(0, cfg.vocab_size, size=(4, cfg.seq_len + 1))
    out = step(model, [(tokens[:, :-1], tokens[:, 1:])], 1e-3)
    for key in ("moe_router_entropy", "moe_router_entropy_per_layer",
               "moe_util_var", "moe_util_var_per_layer"):
        assert key in out


def test_pop_once_balancer_gets_the_counts_and_they_are_not_popped_twice():
    from src.model.cuda_train_step import make_train_step
    from src.train.moe_balance import attach_balancer, balancer_for_config

    cfg = _cfg(moe_balance_rate=0.1)
    torch.manual_seed(0)
    model = CUDAMambaModel(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    balancer = balancer_for_config(cfg)
    step = make_train_step(model, opt, grad_clip=1.0, scaler=None, balancer=balancer)
    attach_balancer(balancer, model)

    rng = np.random.default_rng(0)
    tokens = rng.integers(0, cfg.vocab_size, size=(4, cfg.seq_len + 1))
    step(model, [(tokens[:, :-1], tokens[:, 1:])], 1e-3)

    assert model.pop_moe_load() == [[0.0] * cfg.n_experts for _ in range(cfg.n_moe_layers)]
    assert any(any(v != 0.0 for v in layer) for layer in balancer.biases())


# --------------------------------------------------------------------------- #
# Tie-break contract (#214).
#
# MLX, Swift and this backend all rank with `argsort(argsort(-sel))`, whose ties break by
# ASCENDING EXPERT INDEX. `MoEBlock._moe` deliberately does not use `torch.topk`, whose
# tie order torch does not specify and which is observably platform-dependent: on the tie
# vector below, torch 2.12.0 returns {2,5,6} on macOS/arm64 but {0,5,6} on Linux/x86_64.
# That is WHY topk is avoided -- but it is rationale, not an invariant, and asserting
# `topk != reference` asserts on behaviour torch never promised (it fails whenever topk
# happens to coincide, which says nothing about this code). So the assertions below pin
# the two things that ARE contractual: the reference semantics, and the block obeying them.
# --------------------------------------------------------------------------- #
def test_double_argsort_breaks_ties_by_ascending_index():
    """The primitive MLX/Swift/CUDA all agree on. Ties -> lowest expert index wins."""
    sel = torch.tensor([1., 1., 1., 0., 0., 2., 2., 0.])
    order = torch.argsort(-sel, stable=True)
    assert set(order[:3].tolist()) == {0, 5, 6}
    # stable=True is the whole contract; without it the tie order is unspecified.
    assert order[:3].tolist() == [5, 6, 0]


@pytest.mark.parametrize("impl", ["dense", "gather"])
def test_moe_block_selection_obeys_double_argsort_tie_break(impl):
    """The real routing path, on a deliberate all-ties fixture.

    A zeroed router makes every logit 0, so `sel` is exactly the route bias and the
    top-k choice is decided purely by the tie-break. Both impls must land on {0,5,6}
    -- ascending index among equals -- for every token.
    """
    cfg = _cfg(n_experts=8, top_k=3, moe_impl=impl)
    torch.manual_seed(0)
    model = CUDAMambaModel(cfg)
    block = _moe_block(model)
    with torch.no_grad():
        block.router.weight.zero_()
    block.set_route_bias([1., 1., 1., 0., 0., 2., 2., 0.])
    block.set_load_counting(True)

    x = torch.randn(2, 5, cfg.d_model)
    with torch.no_grad():
        block.forward_seq(x)

    loads = block.pop_load()
    n_tokens = 2 * 5
    assert [i for i, c in enumerate(loads) if c > 0] == [0, 5, 6]
    assert all(loads[i] == n_tokens for i in (0, 5, 6))


@pytest.mark.parametrize("mode", ["full", "every_2", "moe_only", "none"])
def test_grad_checkpoint_modes_gradient_parity(mode: str):
    """Selective Activation Checkpointing modes produce identical loss and grads to uncheckpointed baseline."""
    from src.model.blocks import MambaConfig
    from src.model.cuda_backend import CUDAMambaModel

    base_kw = dict(
        block_mode="paired",
        d_model=32,
        n_layers=2,
        d_state=8,
        head_dim=16,
        attn_every=2,
        n_attn_heads=2,
        n_experts=4,
        top_k=2,
        n_shared_experts=1,
        moe_d_ff=32,
        moe_seq_aux_loss_alpha=1e-4,
        use_block_attn_res=True,
        attn_res_block_size=2,
        vocab_size=64,
        seq_len=16,
        precision="fp32",
        torch_compile=False,
    )
    torch.manual_seed(7)
    ref = CUDAMambaModel(MambaConfig(**base_kw, grad_checkpoint=False))
    torch.manual_seed(7)
    dut = CUDAMambaModel(MambaConfig(**base_kw, grad_checkpoint=True, grad_checkpoint_mode=mode))

    x = torch.randint(0, 64, (2, 12))
    y = torch.randint(0, 64, (2, 12))

    loss_ref = torch.nn.functional.cross_entropy(ref.forward(x).reshape(-1, 64), y.reshape(-1))
    loss_ref.backward()
    loss_dut = torch.nn.functional.cross_entropy(dut.forward(x).reshape(-1, 64), y.reshape(-1))
    loss_dut.backward()

    assert torch.allclose(loss_dut.detach(), loss_ref.detach(), atol=1e-5, rtol=1e-4)
    for (n1, p1), (n2, p2) in zip(ref.named_parameters(), dut.named_parameters()):
        assert n1 == n2
        assert (p1.grad is None) == (p2.grad is None), f"grad presence mismatch on {n1}"
        if p1.grad is not None:
            assert torch.allclose(p2.grad, p1.grad, atol=1e-5, rtol=1e-4), (
                f"grad mismatch on {n1} for mode={mode}"
            )


def test_grad_checkpoint_layers_partial_parity_and_validation():
    """Partial layer checkpointing (`grad_checkpoint_layers=K`) validates bounds and matches fp32 grads."""
    from src.model.blocks import MambaConfig, load_config
    from src.model.cuda_backend import CUDAMambaModel

    # Tier 0 config defaults on 0.1.0 production YAML
    cfg_010 = load_config("config/gorgon-0.1.0.yaml")
    assert cfg_010.moe_fused_3d is True
    assert cfg_010.chunk_size == 128

    base_kw = dict(
        block_mode="paired",
        d_model=32,
        n_layers=2,
        d_state=8,
        head_dim=16,
        attn_every=2,
        n_attn_heads=2,
        n_experts=4,
        top_k=2,
        n_shared_experts=1,
        moe_d_ff=32,
        vocab_size=64,
        seq_len=16,
        precision="fp32",
        torch_compile=False,
    )
    for bad in (-1, 3, True):
        with pytest.raises(ValueError, match="grad_checkpoint_layers"):
            MambaConfig(**base_kw, grad_checkpoint=True, grad_checkpoint_layers=bad)

    torch.manual_seed(11)
    ref = CUDAMambaModel(MambaConfig(**base_kw, grad_checkpoint=False))
    torch.manual_seed(11)
    dut = CUDAMambaModel(MambaConfig(**base_kw, grad_checkpoint=True, grad_checkpoint_layers=1))
    assert dut._should_ckpt_layer(0) is True
    assert dut._should_ckpt_layer(1) is False

    # every_2 + grad_checkpoint_layers composes cleanly (cap, not override)
    dut_e2 = CUDAMambaModel(
        MambaConfig(**base_kw, grad_checkpoint=True, grad_checkpoint_mode="every_2", grad_checkpoint_layers=2)
    )
    assert dut_e2._should_ckpt_layer(0) is True
    assert dut_e2._should_ckpt_layer(1) is False

    # RoPE range cache populated under inference_mode must not break subsequent autograd backward
    x = torch.randint(0, 64, (2, 12))
    y = torch.randint(0, 64, (2, 12))
    with torch.inference_mode():
        _ = dut.forward(x)
    torch.nn.functional.cross_entropy(ref.forward(x).reshape(-1, 64), y.reshape(-1)).backward()
    torch.nn.functional.cross_entropy(dut.forward(x).reshape(-1, 64), y.reshape(-1)).backward()
    for (n1, p1), (n2, p2) in zip(ref.named_parameters(), dut.named_parameters()):
        assert n1 == n2
        if p1.grad is not None:
            assert torch.allclose(p2.grad, p1.grad, atol=1e-5, rtol=1e-4)

    # wrap_backbone validates reduce_dtype
    from src.model.cuda_distributed import wrap_backbone
    with pytest.raises(ValueError, match="reduce_dtype"):
        wrap_backbone(dut, mesh=None, reduce_dtype="fp16")


def test_hopper_fp8_weight_cache_probes_and_decoupled_2d_ep():
    """#619: FP8 weight cache invalidates on version bump, Hopper probes degrade cleanly, and ParallelConfig.decoupled_dp decouples dense DP."""
    from src.model import cuda_backend as cb
    from src.train.parallel import ParallelConfig

    # 1. ParallelConfig decoupled 2D DP x EP
    p_coupled = ParallelConfig(world_size=8, ep_size=4, n_experts=32, decoupled_dp=False)
    assert p_coupled.dense_dp_size == 2 and p_coupled.moe_dp_size == 2
    assert [p_coupled.dense_dp_rank(r) for r in range(8)] == [0, 0, 0, 0, 1, 1, 1, 1]

    p_decoupled = ParallelConfig(world_size=8, ep_size=4, n_experts=32, decoupled_dp=True)
    assert p_decoupled.dense_dp_size == 8 and p_decoupled.moe_dp_size == 2
    assert [p_decoupled.dense_dp_rank(r) for r in range(8)] == list(range(8))

    # 2. Per-version FP8 expert weight quantization cache
    if hasattr(torch, "float8_e4m3fn"):
        w = torch.randn(4, 16, 32, dtype=torch.bfloat16)
        q1, s1 = cb._quantize_fp8_weight_cached(w, torch.bfloat16)
        q2, s2 = cb._quantize_fp8_weight_cached(w, torch.bfloat16)
        assert q1 is q2 and s1 is s2
        w.add_(0.5)
        q3, s3 = cb._quantize_fp8_weight_cached(w, torch.bfloat16)
        assert q3 is not q1 and s3 is not s1

    # 3. Lazy Hopper probes degrade cleanly when optional packages are absent
    assert cb._deepgemm_grouped_mm_fn() is None or callable(cb._deepgemm_grouped_mm_fn())
    assert cb._flash_attn_3_fn() is None or callable(cb._flash_attn_3_fn())


def test_moe_fused_3d_portable_roundtrip_parity_and_muon():
    """Fused 3D expert weights round-trip identical portable safetensors keys, match ModuleDict
    forward/backward parity, and step cleanly under Muon."""
    import math
    from src.model.blocks import MambaConfig, is_muon_param
    from src.model.cuda_backend import CUDAMambaModel
    from src.model.cuda_muon import HybridOptimizer, Muon
    from src.model.cuda_train_step import make_train_step

    base_kw = dict(
        block_mode="paired",
        d_model=32,
        n_layers=2,
        d_state=8,
        head_dim=16,
        attn_every=2,
        n_attn_heads=2,
        n_experts=4,
        top_k=2,
        n_shared_experts=1,
        moe_d_ff=24,
        vocab_size=64,
        seq_len=16,
        precision="fp32",
        torch_compile=False,
    )
    torch.manual_seed(11)
    ref = CUDAMambaModel(MambaConfig(**base_kw, moe_fused_3d=False))
    fused = CUDAMambaModel(MambaConfig(**base_kw, moe_fused_3d=True))

    ref_sd = ref._portable_state_dict()
    fused._load_portable(ref_sd)
    fused_sd = fused._portable_state_dict()
    assert set(fused_sd.keys()) == set(ref_sd.keys())
    for k in ref_sd:
        assert np.allclose(fused_sd[k], ref_sd[k], atol=1e-6), f"portable key mismatch: {k}"

    x = torch.randint(0, 64, (2, 12))
    y = torch.randint(0, 64, (2, 12))
    logits_ref = ref.forward(x)
    logits_fused = fused.forward(x)
    assert torch.allclose(logits_fused, logits_ref, atol=1e-5, rtol=1e-4)

    loss_ref = torch.nn.functional.cross_entropy(logits_ref.reshape(-1, 64), y.reshape(-1))
    loss_ref.backward()
    loss_fused = torch.nn.functional.cross_entropy(logits_fused.reshape(-1, 64), y.reshape(-1))
    loss_fused.backward()
    assert torch.allclose(fused.embedding.weight.grad, ref.embedding.weight.grad, atol=1e-5, rtol=1e-4)

    # Verify Muon routes 3D fused expert weights and matches ModuleDict post-step weights
    for rms_scale in (False, True):
        torch.manual_seed(21)
        m_ref = CUDAMambaModel(MambaConfig(**base_kw, moe_fused_3d=False))
        m_f3d = CUDAMambaModel(MambaConfig(**base_kw, moe_fused_3d=True))
        m_f3d._load_portable(m_ref._portable_state_dict())

        def _make_opt(m):
            mp, ap = [], []
            for name, p in m.named_parameters():
                (mp if is_muon_param(name, p.ndim) else ap).append(p)
            return HybridOptimizer(
                torch.optim.AdamW(ap, lr=1e-3),
                Muon(mp, lr=1e-3, lr_scale=1.0, rms_scale=rms_scale),
            )

        opt_ref = _make_opt(m_ref)
        opt_f3d = _make_opt(m_f3d)
        out_ref = make_train_step(m_ref, opt_ref, grad_clip=1.0)(m_ref, [(x.numpy(), y.numpy())], 1e-3)
        out_f3d = make_train_step(m_f3d, opt_f3d, grad_clip=1.0)(m_f3d, [(x.numpy(), y.numpy())], 1e-3)
        assert math.isfinite(out_f3d["loss"]) and math.isfinite(out_f3d["grad_norm"])
        assert abs(out_f3d["loss"] - out_ref["loss"]) < 1e-4

        sd_ref = m_ref._portable_state_dict()
        sd_f3d = m_f3d._portable_state_dict()
        for k in sd_ref:
            assert np.allclose(sd_f3d[k], sd_ref[k], atol=1e-4, rtol=1e-3), (
                f"post-Muon weight mismatch on {k} (rms_scale={rms_scale}): "
                f"max_abs={np.max(np.abs(sd_f3d[k] - sd_ref[k])):.2e}"
            )


def test_attention_record_qk_max_fp16_no_overflow():
    """AttentionBlock._record_qk_max stays finite on fp16 inputs whose raw dot product exceeds 65504."""
    from src.model.blocks import MambaConfig
    from src.model.cuda_backend import AttentionBlock

    cfg = MambaConfig(
        d_model=64, n_layers=1, d_state=8, head_dim=16, vocab_size=64,
        seq_len=16, attn_every=1, n_attn_heads=2, precision="fp16", qk_clip_threshold=100.0,
    )
    blk = AttentionBlock(cfg)
    # 32 dims * 50 * 50 = 80,000 > fp16 max (65504) if unscaled before matmul
    q = torch.full((1, 2, 8, 32), 50.0, dtype=torch.float16)
    k = torch.full((1, 2, 8, 32), 50.0, dtype=torch.float16)
    blk._record_qk_max(q, k, scale=1.0 / (32.0 ** 0.5))
    max_logits = blk.pop_qk_max_logits()
    assert max_logits is not None
    assert torch.isfinite(max_logits).all(), f"fp16 overflow in _record_qk_max: {max_logits}"


def test_rms_norm_skips_liger_when_compiling(monkeypatch):
    """RMSNorm bypasses @_dynamo_disable Liger wrapper under torch.compile unless overridden,
    retains Liger on eager CUDA, and keeps FP32 bit-identical."""
    from src.model import cuda_backend as cb

    norm = cb.RMSNorm(16)
    calls = []

    def _fake_liger(x, w, eps, offset, mode, in_place):
        calls.append((x.dtype, w.dtype))
        xf = x.to(torch.float32)
        return (w.to(torch.float32) * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps))).to(x.dtype)

    monkeypatch.setattr(cb, "_liger_rms_norm_fn", lambda: _fake_liger)

    # Simulate a CUDA-like bf16 tensor by monkeypatching Tensor.is_cuda via a subclass isn't needed:
    # test _is_dynamo_compiling + GORGON_LIGER_IN_COMPILE directly on a minimal proxy or monkeypatch.
    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self):  # type: ignore[override]
            return True

    x_bf16 = torch.randn(2, 4, 16, dtype=torch.bfloat16)
    x_cuda_bf16 = x_bf16.as_subclass(_FakeCudaTensor)

    # 1. Under torch.compile -> skips Liger (zero graph breaks)
    monkeypatch.delenv("GORGON_LIGER_IN_COMPILE", raising=False)
    monkeypatch.setattr(cb, "_is_dynamo_compiling", lambda: True)
    y_compiled = norm(x_cuda_bf16)
    assert calls == []
    assert y_compiled.dtype == torch.bfloat16

    # 2. Under torch.compile with GORGON_LIGER_IN_COMPILE=1 -> calls Liger
    monkeypatch.setenv("GORGON_LIGER_IN_COMPILE", "1")
    y_override = norm(x_cuda_bf16)
    assert len(calls) == 1
    assert torch.allclose(y_compiled.float(), y_override.float(), atol=1e-3, rtol=1e-2)

    # 3. Eager CUDA -> calls Liger
    calls.clear()
    monkeypatch.delenv("GORGON_LIGER_IN_COMPILE", raising=False)
    monkeypatch.setattr(cb, "_is_dynamo_compiling", lambda: False)
    _ = norm(x_cuda_bf16)
    assert len(calls) == 1

    # 4. FP32 -> never calls Liger (bit-identical fp32 reference)
    calls.clear()
    x_f32 = torch.randn(2, 4, 16, dtype=torch.float32)
    y_f32 = norm(x_f32.as_subclass(_FakeCudaTensor))
    ref_f32 = norm.weight * (x_f32 * torch.rsqrt(torch.mean(x_f32 * x_f32, dim=-1, keepdim=True) + norm.eps))
    assert calls == []
    assert torch.equal(y_f32.as_subclass(torch.Tensor), ref_f32)


def test_mamba_conv1d_silu_fused_and_seg_ids_isolation(monkeypatch):
    """MambaBlock.forward passes activation='silu' to causal_conv1d_fn when seg_ids is None on CUDA,
    matches the unfused reference, and preserves _conv_seq_seg + _silu when seg_ids is provided."""
    from src.model.blocks import MambaConfig
    from src.model import cuda_backend as cb

    cfg = MambaConfig(
        d_model=16, n_layers=1, d_state=8, head_dim=16, d_conv=4,
        vocab_size=32, seq_len=8, precision="fp32", torch_compile=False,
    )
    torch.manual_seed(7)
    blk = cb.MambaBlock(cfg)
    x = torch.randn(2, 8, 16)

    # Reference unfused output (CPU F.conv1d + _silu)
    monkeypatch.setattr(cb, "_CAUSAL_CONV1D", None)
    y_ref = blk(x)

    # Mock CUDA causal_conv1d_fn and verify activation="silu" is passed when seg_ids is None
    seen_activations = []

    def _fake_causal_conv1d(x_t, w, bias, activation=None):
        seen_activations.append(activation)
        # x_t: (B, C, L), w: (C, K)
        y = torch.nn.functional.conv1d(
            x_t, w.unsqueeze(1), bias, padding=w.shape[-1] - 1, groups=w.shape[0]
        )[..., :x_t.shape[-1]]
        return torch.nn.functional.silu(y) if activation == "silu" else y

    monkeypatch.setattr(cb, "_CAUSAL_CONV1D", _fake_causal_conv1d)

    class _FakeCudaDeviceTensor(torch.Tensor):
        @property
        def device(self):  # type: ignore[override]
            return torch.device("cuda")

    # Exercise the real production MambaBlock._conv_seq CUDA dispatch (no monkeypatch of _conv_seq)
    x_main_ref = torch.randn(2, 8, cfg.d_inner)
    x_main_cuda = x_main_ref.as_subclass(_FakeCudaDeviceTensor)
    xc_fused = blk._conv_seq(x_main_cuda, torch.float32, fused_silu=True)
    assert seen_activations == ["silu"]
    monkeypatch.setattr(cb, "_CAUSAL_CONV1D", None)
    xc_ref = blk._conv_seq(x_main_ref, torch.float32, fused_silu=True)
    assert torch.allclose(xc_fused, xc_ref, atol=1e-5, rtol=1e-4)

    # Verify d_conv=1 falls back to F.conv1d + _silu even on CUDA when _CAUSAL_CONV1D is present
    monkeypatch.setattr(cb, "_CAUSAL_CONV1D", _fake_causal_conv1d)
    seen_activations.clear()
    cfg_d1 = MambaConfig(
        d_model=16, n_layers=1, d_state=8, head_dim=16, d_conv=1,
        vocab_size=32, seq_len=8, precision="fp32", torch_compile=False,
    )
    blk_d1 = cb.MambaBlock(cfg_d1)
    y_d1 = blk_d1._conv_seq(x_main_cuda, torch.float32, fused_silu=True)
    assert seen_activations == []
    assert y_d1.shape == x_main_ref.shape

    # With seg_ids != None, _conv_seq / causal_conv1d_fn MUST NOT be called, and doc boundaries stay isolated
    seen_activations.clear()
    seg_ids = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 0, 0, 1, 1, 1, 1]])
    y_seg = blk(x, seg_ids=seg_ids)
    assert seen_activations == []
    assert torch.allclose(y_seg[:, :4], blk(x[:, :4]), atol=1e-5, rtol=1e-4)
    assert torch.allclose(y_seg[:, 4:], blk(x[:, 4:]), atol=1e-5, rtol=1e-4)

    # forward == step and prefill == decode parity for both d_conv=4 and d_conv=1
    for d_conv in (4, 1):
        cfg_k = MambaConfig(
            d_model=16, n_layers=1, d_state=8, head_dim=16, d_conv=d_conv,
            vocab_size=32, seq_len=8, precision="fp32", torch_compile=False,
        )
        torch.manual_seed(11 + d_conv)
        blk_k = cb.MambaBlock(cfg_k)
        xk = torch.randn(2, 8, 16)
        yk_fwd = blk_k(xk)
        st = (
            torch.zeros(2, d_conv - 1, cfg_k.d_inner),
            torch.zeros(2, cfg_k.n_heads, cfg_k.head_dim, cfg_k.d_state),
        )
        step_outs = []
        for t in range(8):
            yt, st = blk_k.step(xk[:, t], st)
            step_outs.append(yt)
        assert torch.allclose(yk_fwd, torch.stack(step_outs, dim=1), atol=1e-5, rtol=1e-4)
        y_pre, st_pre = blk_k.forward_prefill(xk[:, :5])
        dec = [y_pre]
        for t in range(5, 8):
            yt, st_pre = blk_k.step(xk[:, t], st_pre)
            dec.append(yt.unsqueeze(1))
        assert torch.allclose(yk_fwd, torch.cat(dec, dim=1), atol=1e-5, rtol=1e-4)


def test_grouped_mm_empty_expert_guard(monkeypatch):
    """_run_grouped_mm_3d and _run_grouped_mm_experts filter zero-token experts out of offs
    so gmm_fn never receives duplicate consecutive offsets (PyTorch #152668 / #172439)."""
    from src.model import cuda_backend as cb

    E, D, d_ff = 4, 16, 16
    # Expert 1 and Expert 3 have 0 tokens
    counts = torch.tensor([3, 0, 5, 0], dtype=torch.long)
    sorted_x = torch.randn(8, D, dtype=torch.float32)

    seen_offs = []

    def _strict_gmm(a, b, *, offs):
        # Assert strictly monotonic positive group lengths (no empty groups!)
        prev = 0
        out_chunks = []
        assert offs.shape[0] == b.shape[0]
        for idx, end in enumerate(offs.tolist()):
            assert end > prev, f"zero-length group in offs={offs.tolist()}"
            out_chunks.append(a[prev:end] @ b[idx])
            prev = end
        seen_offs.append(offs.tolist())
        return torch.cat(out_chunks, dim=0)

    torch.manual_seed(13)
    f3d = cb._Fused3DExperts(E, D, d_ff, list(range(E)))
    f3d_ref = cb._Fused3DExperts(E, D, d_ff, list(range(E)))
    with torch.no_grad():
        f3d_ref.w_gate_up.copy_(f3d.w_gate_up)
        f3d_ref.w_down.copy_(f3d.w_down)
    monkeypatch.setenv("GORGON_GUARD_EMPTY_EXPERTS", "1")

    sx_3d = sorted_x.detach().clone().requires_grad_(True)
    sx_ref = sorted_x.detach().clone().requires_grad_(True)
    out_3d = cb._run_grouped_mm_3d(_strict_gmm, sx_3d, counts, f3d.w_gate_up, f3d.w_down, torch.float32)
    assert seen_offs == [[3, 8], [3, 8]]
    out_3d.sum().backward()

    # Compare forward and backward grads against explicit loop reference
    ref_chunks = []
    off = 0
    for e, c in enumerate(counts.tolist()):
        gu = sx_ref[off:off + c] @ f3d_ref.w_gate_up[e]
        g, u = gu.chunk(2, dim=-1)
        ref_chunks.append((torch.nn.functional.silu(g) * u) @ f3d_ref.w_down[e])
        off += c
    ref = torch.cat(ref_chunks, dim=0)
    ref.sum().backward()
    assert torch.allclose(out_3d.detach(), ref.detach(), atol=1e-5, rtol=1e-4)
    assert torch.allclose(sx_3d.grad, sx_ref.grad, atol=1e-5, rtol=1e-4)
    assert torch.allclose(f3d.w_gate_up.grad, f3d_ref.w_gate_up.grad, atol=1e-5, rtol=1e-4)
    assert torch.allclose(f3d.w_down.grad, f3d_ref.w_down.grad, atol=1e-5, rtol=1e-4)
    assert (f3d.w_gate_up.grad[[1, 3]] == 0).all()
    assert (f3d.w_down.grad[[1, 3]] == 0).all()

    # Also test ModuleDict path (_run_grouped_mm_experts) with non-zero-based EP expert_ids=[4, 5, 6, 7]
    from src.model.blocks import MambaConfig
    cfg_e = MambaConfig(d_model=D, n_layers=1, moe_d_ff=d_ff, precision="fp32")
    ep_ids = [4, 5, 6, 7]
    experts = torch.nn.ModuleDict({
        str(gid): cb._Expert(D, d_ff, cfg_e, torch.device("cpu")) for gid in ep_ids
    })
    with torch.no_grad():
        for i, gid in enumerate(ep_ids):
            g_w, u_w = f3d.w_gate_up[i].t().chunk(2, dim=0)
            experts[str(gid)].gate.weight.copy_(g_w)
            experts[str(gid)].up.weight.copy_(u_w)
            experts[str(gid)].down.weight.copy_(f3d.w_down[i].t())
    seen_offs.clear()
    out_md = cb._run_grouped_mm_experts(_strict_gmm, sorted_x, counts, experts, ep_ids, torch.float32)
    assert seen_offs == [[3, 8], [3, 8]]
    assert torch.allclose(out_md.detach(), ref.detach(), atol=1e-5, rtol=1e-4)
    out_md.sum().backward()
    for gid in (ep_ids[1], ep_ids[3]):
        ex = experts[str(gid)]
        for p in (ex.gate.weight, ex.up.weight, ex.down.weight):
            assert p.grad is not None, f"inactive expert {gid} missing zero grad"
            assert (p.grad == 0).all()

    # All-empty counts = [0, 0, 0, 0] -> returns (0, D) without calling gmm_fn, preserving autograd edges
    seen_offs.clear()
    f3d.zero_grad()
    experts.zero_grad()
    empty_counts = torch.zeros(E, dtype=torch.long)
    empty_x = torch.empty(0, D, dtype=torch.float32)
    out_3d_empty = cb._run_grouped_mm_3d(_strict_gmm, empty_x, empty_counts, f3d.w_gate_up, f3d.w_down, torch.float32)
    out_md_empty = cb._run_grouped_mm_experts(_strict_gmm, empty_x, empty_counts, experts, ep_ids, torch.float32)
    assert seen_offs == []
    assert out_3d_empty.shape == (0, D) and out_md_empty.shape == (0, D)
    out_3d_empty.sum().backward()
    out_md_empty.sum().backward()
    assert f3d.w_gate_up.grad is not None and (f3d.w_gate_up.grad == 0).all()
    assert f3d.w_down.grad is not None and (f3d.w_down.grad == 0).all()
    for gid in ep_ids:
        ex = experts[str(gid)]
        assert ex.gate.weight.grad is not None and (ex.gate.weight.grad == 0).all()

    # Verify env precedence: unset auto-guards small batches, "1" forces on large, "0" disables on small
    monkeypatch.delenv("GORGON_GUARD_EMPTY_EXPERTS", raising=False)
    assert cb._should_guard_empty_experts(8, E, sorted_x.device) is True
    assert cb._should_guard_empty_experts(E * 32, E, sorted_x.device) is False
    monkeypatch.setenv("GORGON_GUARD_EMPTY_EXPERTS", "1")
    assert cb._should_guard_empty_experts(E * 32, E, sorted_x.device) is True
    monkeypatch.setenv("GORGON_GUARD_EMPTY_EXPERTS", "0")
    assert cb._should_guard_empty_experts(8, E, sorted_x.device) is False


def test_compile_mode_and_train_dist_cli_and_profiler(tmp_path, monkeypatch):
    """MambaConfig validates torch_compile_mode, and train_dist.py parses --chunk-size,
    --compile-mode, --profile-steps and exports a Chrome trace when profiling."""
    import sys
    import pytest
    from src.model.blocks import MambaConfig
    import scripts.train_dist as train_dist

    with pytest.raises(ValueError, match="torch_compile_mode"):
        MambaConfig(d_model=32, n_layers=1, torch_compile_mode="invalid-mode")
    cfg = MambaConfig(d_model=32, n_layers=1, torch_compile_mode="max-autotune-no-cudagraphs")
    assert cfg.torch_compile_mode == "max-autotune-no-cudagraphs"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_dist.py",
            "--config", "config/gorgon-0.1.0.yaml",
            "--data", str(tmp_path),
            "--total-steps", "4",
            "--chunk-size", "128",
            "--compile-mode", "max-autotune-no-cudagraphs",
            "--profile-steps", "2",
        ],
    )
    args = train_dist._parse_args()
    assert args.chunk_size == 128
    assert args.compile_mode == "max-autotune-no-cudagraphs"
    assert args.profile_steps == 2

    # Invalid CLI values rejected
    for bad_flag in (["--chunk-size", "0"], ["--profile-steps", "-1"]):
        monkeypatch.setattr(
            sys,
            "argv",
            ["train_dist.py", "--config", "config/gorgon-0.1.0.yaml", "--data", str(tmp_path), *bad_flag],
        )
        with pytest.raises(SystemExit):
            train_dist._parse_args()

    called = []

    def _dummy_step(model, micro_batches, lr):
        x = torch.randn(4, 4) @ torch.randn(4, 4)
        called.append(float(x.sum()))
        return {"loss": 1.0, "grad_norm": 0.1}

    # Default export_trace=False -> prints table without writing profiler_trace.json
    out_notrace = tmp_path / "notrace"
    wrapped_nt = train_dist._wrap_profiled_train_step(
        _dummy_step, profile_steps=1, total_steps=2, out_dir=out_notrace
    )
    wrapped_nt(None, [], 1e-3)
    wrapped_nt(None, [], 1e-3)
    assert not (out_notrace / "profiler_trace.json").exists()

    # export_trace=True -> runs warmup + profiled steps and writes trace
    called.clear()
    wrapped = train_dist._wrap_profiled_train_step(
        _dummy_step, profile_steps=1, total_steps=2, out_dir=tmp_path, export_trace=True
    )
    wrapped(None, [], 1e-3)
    assert not (tmp_path / "profiler_trace.json").exists()  # warmup step 0
    wrapped(None, [], 1e-3)
    assert (tmp_path / "profiler_trace.json").exists()      # profiled step 1
    assert len(called) == 2

    # total_steps=1 -> no warmup, captures immediately on step 0
    out_single = tmp_path / "single"
    wrapped_single = train_dist._wrap_profiled_train_step(
        _dummy_step, profile_steps=2, total_steps=1, out_dir=out_single, export_trace=True
    )
    wrapped_single(None, [], 1e-3)
    assert (out_single / "profiler_trace.json").exists()

    # Exception safety mid-profile -> prof.__exit__ runs cleanly and does not leak profiler state
    out_err = tmp_path / "err"
    err_calls = {"n": 0}

    def _failing_step(model, micro_batches, lr):
        err_calls["n"] += 1
        if err_calls["n"] == 2:  # step 1 (first active profiled step of 2)
            raise RuntimeError("boom mid-profile")
        return {"loss": 1.0, "grad_norm": 0.1}

    wrapped_err = train_dist._wrap_profiled_train_step(
        _failing_step, profile_steps=2, total_steps=4, out_dir=out_err, export_trace=True
    )
    wrapped_err(None, [], 1e-3)  # warmup step 0
    with pytest.raises(RuntimeError, match="boom mid-profile"):
        wrapped_err(None, [], 1e-3)  # step 1 raises mid-profile
    assert not (out_err / "profiler_trace.json").exists()
    # Confirm no leaked profiler context: a fresh torch.profiler.profile enters/exits cleanly
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]):
        _ = torch.randn(2, 2) @ torch.randn(2, 2)

    # Early-stop safety: close() finalizes and exports an open profiler context cleanly
    out_early = tmp_path / "early"
    wrapped_early = train_dist._wrap_profiled_train_step(
        _dummy_step, profile_steps=2, total_steps=4, out_dir=out_early, export_trace=True
    )
    wrapped_early(None, [], 1e-3)  # warmup step 0
    wrapped_early(None, [], 1e-3)  # active step 1 (still open; expects step 2)
    assert not (out_early / "profiler_trace.json").exists()
    wrapped_early.close()
    assert (out_early / "profiler_trace.json").exists()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]):
        _ = torch.randn(2, 2) @ torch.randn(2, 2)


def test_triton_grouped_mm_dispatch_and_fallback(monkeypatch):
    """_grouped_mm_fn() falls back to _triton_grouped_mm when native torch._grouped_mm fails
    on SM 8.0/12.0, honors GORGON_FORCE_TRITON_GROUPED_MM and GORGON_DISABLE_GROUPED_MM."""
    from src.model import cuda_backend as cb

    monkeypatch.setattr(cb, "_GROUPED_MM_FN", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **kw: (12, 0))
    monkeypatch.setattr(cb, "_get_triton_gmm_kernels", lambda: ("fwd", "wgrad"))

    # 1. Disable env var overrides everything
    monkeypatch.setenv("GORGON_DISABLE_GROUPED_MM", "1")
    monkeypatch.delenv("GORGON_FORCE_TRITON_GROUPED_MM", raising=False)
    assert cb._grouped_mm_fn() is None

    # 2. Force Triton env var returns _triton_grouped_mm immediately
    monkeypatch.delenv("GORGON_DISABLE_GROUPED_MM", raising=False)
    monkeypatch.setenv("GORGON_FORCE_TRITON_GROUPED_MM", "1")
    assert cb._grouped_mm_fn() is cb._triton_grouped_mm

    # 3. Auto probe: native _grouped_mm raises SM 9.0 RuntimeError -> falls back to _triton_grouped_mm
    monkeypatch.delenv("GORGON_FORCE_TRITON_GROUPED_MM", raising=False)
    monkeypatch.setattr(cb, "_GROUPED_MM_FN", None)
    def _sm90_only(*args, **kwargs):
        raise RuntimeError("torch._grouped_mm is only supported on CUDA devices with compute capability = 9.0")
    monkeypatch.setattr(torch, "_grouped_mm", _sm90_only, raising=False)
    monkeypatch.setattr(cb, "_probe_grouped_mm_callable", lambda fn: fn is cb._triton_grouped_mm)
    assert cb._grouped_mm_fn() is cb._triton_grouped_mm


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA + Triton")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_triton_grouped_mm_cuda_parity_and_empty_experts(dtype):
    """_triton_grouped_mm forward and backward match the loop reference on CUDA including
    empty experts (exact zero grad), non-contiguous inputs, and total_m == 0."""
    from src.model import cuda_backend as cb

    torch.manual_seed(17)
    E, K, N = 6, 96, 128
    counts = [19, 0, 73, 0, 128, 5]
    total_m = sum(counts)
    offs = torch.tensor(counts, device="cuda", dtype=torch.int32).cumsum(0)
    a_ref = torch.randn(total_m, K, device="cuda", dtype=dtype, requires_grad=True)
    b_ref = torch.randn(E, K, N, device="cuda", dtype=dtype, requires_grad=True)
    a_tri = a_ref.detach().clone().requires_grad_(True)
    b_tri = b_ref.detach().clone().requires_grad_(True)
    grad_out = torch.randn(total_m, N, device="cuda", dtype=dtype)

    y_tri = cb._triton_grouped_mm(a_tri, b_tri, offs=offs)
    y_tri.backward(grad_out)

    chunks = [a_ref.split(counts, dim=0)[e] @ b_ref.unbind(0)[e] for e in range(E)]
    y_ref = torch.cat(chunks, dim=0)
    y_ref.backward(grad_out)

    atol, rtol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (1e-4, 1e-4)
    assert torch.allclose(y_tri, y_ref, atol=atol, rtol=rtol)
    assert torch.allclose(a_tri.grad, a_ref.grad, atol=atol, rtol=rtol)
    assert torch.allclose(b_tri.grad, b_ref.grad, atol=atol, rtol=rtol)
    assert (b_tri.grad[[1, 3]] == 0).all()

    # total_m == 0 edge case
    a0 = torch.empty(0, K, device="cuda", dtype=dtype, requires_grad=True)
    b0 = torch.randn(E, K, N, device="cuda", dtype=dtype, requires_grad=True)
    offs0 = torch.zeros(E, device="cuda", dtype=torch.int32)
    y0 = cb._triton_grouped_mm(a0, b0, offs=offs0)
    assert y0.shape == (0, N)
    y0.sum().backward()
    assert b0.grad is not None and (b0.grad == 0).all()


def test_nccl_device_id_passed_to_init_process_group(monkeypatch):
    """init_distributed(backend='nccl') binds device_id on CUDA to avoid NCCL hang warnings."""
    import torch.distributed as dist
    from src.model import cuda_distributed as cd_mod

    seen = {}

    def _fake_init(*, backend=None, device_id=None):
        seen["backend"] = backend
        seen["device_id"] = device_id

    monkeypatch.setattr(cd_mod, "is_distributed", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda idx: seen.__setitem__("set_device", idx))
    monkeypatch.setattr(dist, "init_process_group", _fake_init)
    monkeypatch.setenv("LOCAL_RANK", "0")

    cd_mod.init_distributed(backend="nccl")
    assert seen["set_device"] == 0
    assert seen["backend"] == "nccl"
    assert seen["device_id"] == torch.device("cuda:0")


def test_fsdp2_reshard_after_backward_deferral_and_dp_mode_ddp(monkeypatch):
    """_accumulate_and_step defers set_reshard_after_backward in ZeRO-2 (not ZeRO-3),
    and wrap_backbone(dp_mode='ddp') skips fully_shard + buckets gradient all_reduce."""
    import pytest
    import torch.distributed as dist
    from src.model import cuda_distributed as cd_mod
    from src.model.cuda_train_step import _accumulate_and_step

    class _FakeFSDPMod(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(4))
            self.sync_calls = []
            self.reshard_calls = []

        def set_requires_gradient_sync(self, flag: bool):
            self.sync_calls.append(bool(flag))

        def set_reshard_after_backward(self, flag: bool):
            self.reshard_calls.append(bool(flag))

    for reshard_after_fwd, expected_reshard in (
        (False, [False, False, True, True]),   # ZeRO-2: deferred + restored in finally
        (True, []),                             # ZeRO-3: never disabled
    ):
        m = _FakeFSDPMod()
        m._fsdp_reshard_after_forward = reshard_after_fwd
        opt = torch.optim.SGD(m.parameters(), lr=1e-2)
        _accumulate_and_step(
            m, opt, list(m.parameters()),
            lambda mb: (m.w * mb).sum(),
            [1.0, 2.0, 3.0],
            lr=1e-2, grad_clip=0.0, scaler=None,
        )
        assert m.sync_calls == [False, False, True, True]
        assert m.reshard_calls == expected_reshard

    # dp_mode validation + DDP wrapping + bucketed sync_unsharded_dp_grads
    class _FakeMesh:
        device_type = "cpu"
        def size(self): return 2
        def get_group(self): return "fake_pg"

    tiny = torch.nn.Sequential(torch.nn.Linear(8, 8, bias=False), torch.nn.Linear(8, 4, bias=False))
    with pytest.raises(ValueError, match="dp_mode"):
        cd_mod.wrap_backbone(tiny, _FakeMesh(), dp_mode="invalid")

    cd_mod.wrap_backbone(tiny, _FakeMesh(), dp_mode="ddp")
    assert tiny._dp_mode == "ddp"
    assert hasattr(tiny, "_unsharded_dp_sync")
    _, dp_size, ddp_params = tiny._unsharded_dp_sync
    assert dp_size == 2 and len(ddp_params) == 2

    # Verify coalesced bucketed all_reduce averages grads across dp_size=2 in 1 call
    ar_calls = []
    def _fake_all_reduce(tensor, op=None, group=None):
        ar_calls.append(tensor.numel())
        tensor.mul_(2.0)  # simulate sum of two identical ranks

    monkeypatch.setattr(cd_mod, "is_distributed", lambda: True)
    monkeypatch.setattr(dist, "all_reduce", _fake_all_reduce)
    for p in ddp_params:
        p.grad = torch.ones_like(p) * 3.0
    cd_mod.sync_unsharded_dp_grads(tiny, bucket_mb=64)
    assert len(ar_calls) == 1  # both tiny params coalesced into 1 flat bucket
    for p in ddp_params:
        assert torch.allclose(p.grad, torch.ones_like(p) * 3.0)


def test_wave1_coarsened_fsdp2_wrapping_and_explicit_prefetch(monkeypatch):
    """wrap_backbone collapses BF16 MoEBlock into 1 unit via ignored_params and registers
    forward/backward prefetch on CUDA meshes."""
    from src.model import cuda_distributed as cd_mod
    from src.model.cuda_backend import CUDAMambaModel

    cfg = MambaConfig(
        vocab_size=64, d_model=32, n_layers=2, block_mode="paired",
        attn_layers=(1,), n_attn_heads=4, n_kv_heads=2,
        n_experts=4, top_k=2, moe_d_ff=32, n_shared_experts=1,
        precision="bf16", tie_embeddings=True,
    )
    model = CUDAMambaModel(cfg, device="cpu")

    sharded = []
    fwd_prefetches = []
    bwd_prefetches = []

    def _fake_fully_shard(mod, *, ignored_params=None, **kw):
        if ignored_params is not None:
            kw["ignored_params"] = ignored_params
        sharded.append((mod, kw))
        mod.set_modules_to_forward_prefetch = lambda mods, m=mod: fwd_prefetches.append((m, list(mods)))
        mod.set_modules_to_backward_prefetch = lambda mods, m=mod: bwd_prefetches.append((m, list(mods)))

    class _FakeCudaMesh:
        device_type = "cuda"
        def size(self): return 2
        def get_group(self): return "fake_pg"

    monkeypatch.setattr(cd_mod, "fully_shard", _fake_fully_shard)
    cd_mod.wrap_backbone(model, _FakeCudaMesh(), reshard_after_forward=False)

    # 2 mixers + 2 coarsened MoEBlocks + 1 embedding = 5 units (down from 9 without ignored_params)
    assert len(sharded) == 5
    moe_calls = [(m, kw) for m, kw in sharded if m is model.layers[0].moe or m is model.layers[1].moe]
    assert len(moe_calls) == 2
    for moe_mod, kw in moe_calls:
        ignored = kw.get("ignored_params", set())
        for p in moe_mod.router.parameters():
            assert p in ignored
        for p in moe_mod.norm.parameters():
            assert p in ignored
    # Forward prefetch starts at embedding and chains 2 units ahead
    assert fwd_prefetches[0][0] is model.embedding
    assert len(fwd_prefetches[0][1]) == 2
    assert len(bwd_prefetches) == 4


def test_wave1_batched_routing_stats_cached_attnres_gqa_and_foreach_muon():
    """Verify Wave 1 optimizations preserve exact FP32 parity for batched routing stats,
    cached BlockAttnRes key_norm, native SDPA GQA, foreach Muon, and foreach grad_norm."""
    from src.model.cuda_backend import AttentionBlock, BlockAttnRes, CUDAMambaModel
    from src.model.cuda_muon import Muon
    from src.model.cuda_train_step import _global_grad_norm

    torch.manual_seed(0)
    # 1. Batched pop_moe_routing_stats matches per-block values and drains counters
    cfg = MambaConfig(
        vocab_size=64, d_model=32, n_layers=2, block_mode="paired",
        attn_layers=(1,), n_attn_heads=4, n_kv_heads=2,
        n_experts=4, top_k=2, moe_d_ff=32, n_shared_experts=1,
        use_block_attn_res=True, attn_res_block_size=1,
        precision="fp32", tie_embeddings=True,
    )
    model = CUDAMambaModel(cfg, device="cpu")
    for blk in model.moe_blocks():
        blk._count_loads = True
    ids = torch.randint(0, 64, (2, 16))
    logits = model.forward(ids)
    assert logits.shape == (2, 16, 64)
    stats = model.pop_moe_routing_stats()
    assert len(stats) == 2
    for s in stats:
        assert len(s["load"]) == 4
        assert sum(s["load"]) == 2 * 16 * 2
        assert s["n_tokens"] == 32
        assert s["entropy"] is not None and s["entropy"] >= 0.0
    # Second pop is drained
    stats2 = model.pop_moe_routing_stats()
    assert all(s["n_tokens"] == 0 and s["entropy"] is None for s in stats2)

    # 2. Cached BlockAttnRes key_norm matches uncached read()
    ar = BlockAttnRes(cfg)
    bank = [torch.randn(2, 8, 32), torch.randn(2, 8, 32)]
    partial = torch.randn(2, 8, 32)
    bank_keys = [ar.norm_entry(b, torch.float32) for b in bank]
    out_uncached = ar.read(1, bank, partial, torch.float32)
    out_cached = ar.read(1, bank, partial, torch.float32, bank_keys=bank_keys)
    assert torch.allclose(out_uncached, out_cached, atol=1e-6, rtol=1e-5)

    # 3. Native SDPA GQA matches explicit repeat_interleave attention
    attn = AttentionBlock(cfg)
    x = torch.randn(2, 16, 32)
    out_gqa = attn(x, seg_ids=None)
    # Compare against seg_ids all-zero (which uses explicit repeat_interleave path)
    out_rep = attn(x, seg_ids=torch.zeros(2, 16, dtype=torch.long))
    assert torch.allclose(out_gqa, out_rep, atol=1e-5, rtol=1e-4)

    # 4. Foreach _global_grad_norm and Muon.step match scalar L2 norm and update cleanly
    p1 = torch.nn.Parameter(torch.randn(16, 16))
    p2 = torch.nn.Parameter(torch.randn(16, 16))
    p1.grad = torch.randn_like(p1)
    p2.grad = torch.randn_like(p2)
    expected_norm = torch.sqrt(p1.grad.pow(2).sum() + p2.grad.pow(2).sum())
    got_norm = _global_grad_norm([p1, p2])
    assert torch.allclose(got_norm, expected_norm, atol=1e-5, rtol=1e-5)

    before = p1.detach().clone()
    opt = Muon([p1, p2], lr=1e-2, lr_scale=1.0, weight_decay=0.1)
    opt.step()
    assert not torch.allclose(p1, before)
    assert torch.isfinite(p1).all() and torch.isfinite(p2).all()

    # 5. FP16 _global_grad_norm must accumulate in FP32 without overflowing > 65504
    big_fp16 = torch.nn.Parameter(torch.zeros(1000, 1000, dtype=torch.float16))
    big_fp16.grad = torch.full((1000, 1000), 100.0, dtype=torch.float16)
    norm_fp16 = _global_grad_norm([big_fp16])
    assert torch.isfinite(norm_fp16) and abs(float(norm_fp16) - 100000.0) < 500.0

    # 6. SelectiveSSM.parallel(..., z=z) gates output on fallback path and keep_bc_compute_dtype keeps bf16
    from src.model.cuda_backend import SelectiveSSM
    cfg_bf16 = MambaConfig(vocab_size=64, d_model=32, n_layers=1, precision="bf16")
    ssm = SelectiveSSM(cfg_bf16)
    x_ssm = torch.randn(2, 8, cfg_bf16.d_inner)
    z_ssm = torch.randn(2, 8, cfg_bf16.d_inner)
    _, _, Bm_bf16, Cm_bf16 = ssm._project(x_ssm, keep_bc_compute_dtype=True)
    assert Bm_bf16.dtype == torch.bfloat16 and Cm_bf16.dtype == torch.bfloat16
    y_with_z = ssm.parallel(x_ssm, z=z_ssm)
    y_manual = ssm.parallel(x_ssm) * torch.nn.functional.silu(z_ssm.to(torch.bfloat16))
    assert torch.allclose(y_with_z.float(), y_manual.float(), atol=1e-2, rtol=1e-2)


def test_wave2_custom_op_triton_gmm_and_compiled_moe_block():
    """Verify gorgon::triton_grouped_mm custom_op fake registration and compiled MoEBlock parity."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from src.model.cuda_backend import MoEBlock

    assert hasattr(torch.ops.gorgon, "triton_grouped_mm")
    assert hasattr(torch.ops.gorgon, "triton_grouped_mm_da")
    assert hasattr(torch.ops.gorgon, "triton_grouped_mm_db")
    with FakeTensorMode():
        fa = torch.empty((16, 32), dtype=torch.bfloat16)
        fb = torch.empty((4, 32, 64), dtype=torch.bfloat16)
        fo = torch.empty((4,), dtype=torch.int32)
        fy = torch.ops.gorgon.triton_grouped_mm(fa, fb, fo)
        assert tuple(fy.shape) == (16, 64) and fy.dtype == torch.bfloat16
        fda = torch.ops.gorgon.triton_grouped_mm_da(fy, fb, fo)
        assert tuple(fda.shape) == (16, 32) and fda.dtype == torch.bfloat16
        fdb = torch.ops.gorgon.triton_grouped_mm_db(fa, fy, fo)
        assert tuple(fdb.shape) == (4, 32, 64) and fdb.dtype == torch.bfloat16

    torch.manual_seed(7)
    cfg = MambaConfig(
        vocab_size=64, d_model=32, n_layers=1, block_mode="paired",
        n_experts=4, top_k=2, moe_d_ff=32, n_shared_experts=1,
        moe_fused_3d=True, precision="fp32",
    )
    eager = MoEBlock(cfg, device="cpu")
    eager._count_loads = True
    compiled_mod = MoEBlock(cfg, device="cpu")
    compiled_mod.load_state_dict(eager.state_dict())
    compiled_mod._count_loads = True
    compiled_fn = torch.compile(compiled_mod, backend="eager")

    x_e = torch.randn(2, 8, 32, requires_grad=True)
    x_c = x_e.detach().clone().requires_grad_(True)
    y_e = eager(x_e)
    y_e.sum().backward()
    y_c = compiled_fn(x_c)
    y_c.sum().backward()

    assert torch.allclose(y_e, y_c, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x_e.grad, x_c.grad, atol=1e-5, rtol=1e-5)
    s_e = eager.pop_routing_stats()
    s_c = compiled_mod.pop_routing_stats()
    assert s_e["load"] == s_c["load"]
    assert s_e["n_tokens"] == s_c["n_tokens"] == 16
    assert abs(s_e["entropy"] - s_c["entropy"]) < 1e-5

    # Verify zero Dynamo graph breaks on the MoEBlock._moe + _run_grouped_mm_3d fast path
    # using a pure-tensor grouped-mm stub (mirrors native torch._grouped_mm / custom_op).
    from src.model import cuda_backend as cb

    def _pure_tensor_gmm(a, b, *, offs):
        return a @ b[0]  # shape-faithful pure-tensor stub for Dynamo graph-break check

    exp_res = torch._dynamo.explain(
        lambda x_in, cnt, wgu, wdn: cb._run_grouped_mm_3d(_pure_tensor_gmm, x_in, cnt, wgu, wdn, torch.float32)
    )(
        torch.randn(64, 32),
        torch.tensor([16, 16, 16, 16], dtype=torch.int64),
        torch.randn(4, 32, 64),
        torch.randn(4, 32, 32),
    )
    assert exp_res.graph_break_count == 0


def test_wave3_hopper_fp8_config_filter_and_fallback(monkeypatch):
    """Verify fp8_training validation, precision-safe FP8 linear filter, and graceful fallback."""
    import pytest
    from src.model import cuda_backend as cb
    from src.model import cuda_distributed as cd_mod
    from src.model.cuda_backend import CUDAMambaModel

    with pytest.raises(ValueError, match="precision='bf16'"):
        MambaConfig(vocab_size=64, d_model=32, n_layers=1, precision="fp32", fp8_training=True)

    cfg = MambaConfig(
        vocab_size=64, d_model=32, n_layers=2, block_mode="paired",
        attn_layers=(1,), n_attn_heads=4, n_kv_heads=2,
        n_experts=4, top_k=2, moe_d_ff=32, n_shared_experts=1,
        moe_fused_3d=True, precision="bf16", fp8_training=True,
    )
    model = CUDAMambaModel(cfg, device="cpu")
    assert model.layers[0].moe.experts.fp8_training is True

    mamba_prefixes = tuple(
        name for name, mod in model.named_modules() if isinstance(mod, cb.MambaBlock)
    )
    assert len(mamba_prefixes) == 1
    assert not cd_mod.is_fp8_eligible_linear(
        model.layers[0].mixer.in_proj, "layers.0.mixer.in_proj", excluded_prefixes=mamba_prefixes
    )
    assert not cd_mod.is_fp8_eligible_linear(
        model.layers[0].moe.router, "layers.0.moe.router", excluded_prefixes=mamba_prefixes
    )
    assert not cd_mod.is_fp8_eligible_linear(
        torch.nn.Linear(12, 32), "layers.1.mixer.q_proj", excluded_prefixes=mamba_prefixes
    )
    assert cd_mod.is_fp8_eligible_linear(
        model.layers[1].mixer.qkv_proj, "layers.1.mixer.qkv_proj", excluded_prefixes=mamba_prefixes
    )
    assert cd_mod.is_fp8_eligible_linear(
        model.layers[1].moe.shared_experts[0].gate,
        "layers.1.moe.shared_experts.0.gate",
        excluded_prefixes=mamba_prefixes,
    )

    # On CPU / without Hopper, apply_fp8_training gracefully returns 0
    assert cd_mod.apply_fp8_training(model) == 0

    # GORGON_DISABLE_FP8_GROUPED_MM=1 disables _scaled_grouped_mm_fn
    monkeypatch.setenv("GORGON_DISABLE_FP8_GROUPED_MM", "1")
    assert cb._scaled_grouped_mm_fn() is None

    # Verify remaining excluded FQNs
    lin32 = torch.nn.Linear(32, 32)
    for bad_fqn in ("lm_head", "mtp_blocks.0.proj", "critic_heads.v.proj", "attn_res.queries.0"):
        assert not cd_mod.is_fp8_eligible_linear(lin32, bad_fqn, excluded_prefixes=mamba_prefixes)

    # Verify _linear dispatches nn.Linear subclasses (such as Float8Linear) through .forward() in BF16
    class _SpyLinear(torch.nn.Linear):
        called = False
        def forward(self, inp):
            self.called = True
            return super().forward(inp.to(self.weight.dtype))

    spy = _SpyLinear(16, 16, bias=False).to(torch.bfloat16)
    out = cb._linear(spy, torch.randn(2, 16, dtype=torch.bfloat16), torch.bfloat16)
    assert spy.called and out.shape == (2, 16)


def test_wave4_triton_moe_permute_fake_qk_max_gating_and_sac():
    """Verify Wave 4: Triton MoE gather/weighted-unpermute fake ops, last-microbatch QK-max
    gating, and grad_checkpoint_mode='sac' forward+backward."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from src.model import cuda_backend as cb
    from src.model.cuda_train_step import _accumulate_and_step

    # 1. Custom-op fake tensor shapes
    with FakeTensorMode():
        fx = torch.empty((16, 32), dtype=torch.bfloat16)
        fp = torch.empty((32,), dtype=torch.int64)
        fip = torch.empty((32,), dtype=torch.int64)
        fg = torch.empty((16, 2), dtype=torch.float32)
        fgath = torch.ops.gorgon.triton_moe_gather(fx, fp, fip, 2)
        assert tuple(fgath.shape) == (32, 32) and fgath.dtype == torch.bfloat16
        funp = torch.ops.gorgon.triton_moe_weighted_unpermute(fgath, fip, fg)
        assert tuple(funp.shape) == (16, 32) and funp.dtype == torch.float32

    # 2. Last-microbatch QK-max gating in _accumulate_and_step
    class _TinyQKModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(4))
            self._track_qk_max = True
            self.seen_flags = []

        def forward(self, mb):
            self.seen_flags.append(getattr(self, "_track_qk_max_now", True))
            return (self.w * mb).sum()

    tm = _TinyQKModel()
    opt = torch.optim.SGD(tm.parameters(), lr=1e-2)
    _accumulate_and_step(tm, opt, list(tm.parameters()), lambda mb: tm(mb), [1.0, 2.0, 3.0], 1e-2, 0.0, None)
    assert tm.seen_flags == [False, False, True]
    assert tm._track_qk_max_now is True

    # 3. grad_checkpoint_mode='sac' validates and runs forward+backward cleanly
    cfg_sac = MambaConfig(
        vocab_size=64, d_model=32, n_layers=2, block_mode="paired",
        attn_layers=(1,), n_attn_heads=4, n_kv_heads=2,
        n_experts=4, top_k=2, moe_d_ff=32, n_shared_experts=1,
        grad_checkpoint=True, grad_checkpoint_mode="sac",
        use_block_attn_res=True, attn_res_block_size=1,
        precision="fp32", tie_embeddings=True,
    )
    model_sac = cb.CUDAMambaModel(cfg_sac, device="cpu")
    ids = torch.randint(0, 64, (2, 16))
    loss = model_sac.forward(ids).sum()
    loss.backward()
    assert torch.isfinite(loss)












"""CUDA/PyTorch Muon + hybrid optimizer (#237). Runs on CPU — no GPU needed.

Covers: Newton-Schulz orthogonality, the Adam sub-group bit-matching a stock AdamW,
optimizer-state resume through `HybridOptimizer`'s state_dict round-trip, and the
two-LR wiring (`group["lr"] * lr_scale`) that survives the scheduler clobbering
`group["lr"]` every step (see `_accumulate_and_step` in `cuda_train_step.py`).
"""

import pytest

torch = pytest.importorskip("torch")

from src.model.blocks import is_muon_param, load_config
from src.model.backend import get_backend
from src.model.cuda_backend import CUDAMambaModel
from src.model.cuda_muon import (
    HybridOptimizer,
    Muon,
    _newton_schulz5,
    _newton_schulz5_fixed,
    _polar_express,
    apply_qk_clip,
)

TOY_MUON_CFG = "config/toy-muon.yaml"


def _orthogonality_check(G):
    # The standard Muon quintic coefficients (3.4445, -4.7750, 2.0315) do not converge
    # singular values exactly to 1 in 5 steps — by design they push them into a tight
    # band (empirically ~[0.68, 1.13] here), which is sufficient orthogonalization for
    # the optimizer's purpose. Assert the band, not exact unit singular values.
    X = _newton_schulz5(G, steps=5)
    sv = torch.linalg.svdvals(X)
    assert sv.min() > 0.5 and sv.max() < 1.25, sv


def test_newton_schulz5_orthogonal_tall():
    torch.manual_seed(0)
    _orthogonality_check(torch.randn(40, 10))


def test_newton_schulz5_orthogonal_wide():
    torch.manual_seed(0)
    _orthogonality_check(torch.randn(10, 40))


def test_newton_schulz5_runs_in_fp32_regardless_of_input_dtype():
    torch.manual_seed(0)
    G = torch.randn(20, 6, dtype=torch.float16)
    X = _newton_schulz5(G, steps=5)
    assert X.dtype == torch.float16                # returned in the param dtype
    sv = torch.linalg.svdvals(X.float())
    assert sv.min() > 0.5 and sv.max() < 1.25, sv


def test_adam_subgroup_bitmatches_stock_adamw():
    """The AdamW half of HybridOptimizer, driven through the scheduler-write pattern
    (`group["lr"] = lr` every step), must reproduce a stock AdamW exactly."""
    torch.manual_seed(0)
    p1 = torch.nn.Parameter(torch.randn(8))
    p2 = torch.nn.Parameter(torch.randn(4, 4))
    ref1 = torch.nn.Parameter(p1.detach().clone())
    ref2 = torch.nn.Parameter(p2.detach().clone())

    hybrid = HybridOptimizer(torch.optim.AdamW([p1, p2], lr=1e-3), None)
    ref_opt = torch.optim.AdamW([ref1, ref2], lr=1e-3)

    for _ in range(5):
        for g in hybrid.param_groups:
            g["lr"] = 1e-3
        p1.grad = torch.full_like(p1, 0.1)
        p2.grad = torch.full_like(p2, 0.1)
        hybrid.step()
        hybrid.zero_grad()

        ref1.grad = torch.full_like(ref1, 0.1)
        ref2.grad = torch.full_like(ref2, 0.1)
        ref_opt.step()
        ref_opt.zero_grad()

    assert torch.equal(p1, ref1)
    assert torch.equal(p2, ref2)


def test_hybrid_state_dict_round_trip_resumes_exactly():
    """Save mid-run, rebuild fresh sub-optimizers, load_state_dict, and continue —
    the post-resume trajectory must match the uninterrupted reference exactly (fp32,
    fixed grads — mirrors the smoke gate's save/kill/resume protocol)."""
    torch.manual_seed(0)

    def fresh_params():
        torch.manual_seed(0)
        return (torch.nn.Parameter(torch.randn(8)),        # AdamW
                torch.nn.Parameter(torch.randn(6, 3)))      # Muon

    def make_hybrid(p_adam, p_muon):
        adam = torch.optim.AdamW([p_adam], lr=1e-2)
        muon = Muon([p_muon], lr=1e-2, lr_scale=2.0, momentum=0.9, ns_steps=5)
        return HybridOptimizer(adam, muon)

    def grads_for(step, p_adam, p_muon):
        g = torch.Generator().manual_seed(step)
        return (torch.randn(p_adam.shape, generator=g),
               torch.randn(p_muon.shape, generator=g))

    def run(p_adam, p_muon, hybrid, lo, hi):
        for s in range(lo, hi):
            ga, gm = grads_for(s, p_adam, p_muon)
            p_adam.grad, p_muon.grad = ga, gm
            for g in hybrid.param_groups:
                g["lr"] = 1e-2
            hybrid.step()
            hybrid.zero_grad()

    # Uninterrupted reference.
    ref_adam, ref_muon = fresh_params()
    ref_hybrid = make_hybrid(ref_adam, ref_muon)
    run(ref_adam, ref_muon, ref_hybrid, 0, 8)

    # Save/kill/resume at step 4.
    a_p, m_p = fresh_params()
    hybrid = make_hybrid(a_p, m_p)
    run(a_p, m_p, hybrid, 0, 4)
    sd = hybrid.state_dict()

    a_p2, m_p2 = torch.nn.Parameter(a_p.detach().clone()), torch.nn.Parameter(m_p.detach().clone())
    hybrid2 = make_hybrid(a_p2, m_p2)
    hybrid2.load_state_dict(sd)
    run(a_p2, m_p2, hybrid2, 4, 8)

    assert torch.allclose(a_p2, ref_adam, atol=1e-6)
    assert torch.allclose(m_p2, ref_muon, atol=1e-6)


def test_effective_lr_is_group_lr_times_lr_scale():
    """Pins the two-LR wiring: the scheduler writes a plain `group["lr"]` every step
    (see `_accumulate_and_step`), and Muon must derive its effective lr as
    `group["lr"] * lr_scale`, never persisting `muon_lr` directly into the group."""
    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.randn(6, 3))
    grad = torch.randn(6, 3)
    p.grad = grad.clone()

    muon = Muon([p], lr=1.0, lr_scale=2.5, momentum=0.9, ns_steps=5)
    hybrid = HybridOptimizer(None, muon)

    scheduled_lr = 0.02
    for g in hybrid.param_groups:
        g["lr"] = scheduled_lr
    before = p.detach().clone()
    hybrid.step()

    # Momentum buffer starts at zero, so after one step buf == grad exactly.
    ns = _newton_schulz5(grad, steps=5)
    scale = max(1.0, p.shape[0] / p.shape[1]) ** 0.5
    expected = before - (scheduled_lr * 2.5) * scale * ns
    assert torch.allclose(p, expected, atol=1e-6)


def test_hybrid_optimizer_tolerates_empty_side():
    """An all-AdamW or all-Muon partition (one side empty) must not crash step/zero_grad/
    state_dict/load_state_dict."""
    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.randn(4, 4))
    p.grad = torch.ones_like(p)
    hybrid = HybridOptimizer(torch.optim.AdamW([p], lr=1e-3), None)
    hybrid.step()
    hybrid.zero_grad()
    sd = hybrid.state_dict()
    assert sd["muon"] is None
    hybrid.load_state_dict(sd)                       # no-op on the muon side, must not raise


@pytest.mark.parametrize("cfg_path", [
    TOY_MUON_CFG,
    "config/toy-moe-muon.yaml",   # #214: covers MoE expert gate/up/down (Muon) + router (AdamW)
])
def test_backend_partitions_real_model_params_via_is_muon_param(cfg_path):
    """End-to-end: `get_backend("cuda").make_optimizer` on a `optimizer: muon` config
    partitions the real CUDA model's named_parameters() exactly per `is_muon_param`.
    Parametrized over a plain hybrid config and an MoE one (#214) — the MoE case
    additionally proves expert gate/up/down matrices land on Muon while the router
    (also 2D, but excluded by `is_muon_param`'s router carve-out) stays on AdamW."""
    cfg = load_config(cfg_path)
    assert cfg.optimizer == "muon"
    torch.manual_seed(0)
    model = CUDAMambaModel(cfg)
    backend = get_backend("cuda")
    opt = backend.make_optimizer(model, 1e-3)
    assert isinstance(opt, HybridOptimizer)

    muon_ids = {id(p) for g in opt.muon.param_groups for p in g["params"]}
    adam_ids = {id(p) for g in opt.adam.param_groups for p in g["params"]}
    saw_in_proj = saw_x_proj = saw_out_proj = False
    for name, p in model.named_parameters():
        expected_muon = is_muon_param(name, p.ndim)
        assert (id(p) in muon_ids) == expected_muon, name
        assert (id(p) in adam_ids) == (not expected_muon), name
        if name.endswith(".in_proj.weight"):
            saw_in_proj = True
            assert id(p) in adam_ids, f"{name} must route to AdamW (#487)"
        elif name.endswith(".x_proj.weight"):
            saw_x_proj = True
            assert id(p) in adam_ids, f"{name} must route to AdamW (#487)"
        elif name.endswith(".out_proj.weight"):
            saw_out_proj = True
            assert id(p) in muon_ids, f"{name} must route to Muon (#487)"

    # Sanity: a hybrid model has both attention and Mamba 2D matrices, so neither side
    # of the real partition is empty, and all three Mamba projection families were checked.
    assert muon_ids and adam_ids
    assert saw_in_proj and saw_x_proj and saw_out_proj


def test_mlx_backend_raises_on_muon_config():
    pytest.importorskip("mlx")
    cfg = load_config(TOY_MUON_CFG)
    backend = get_backend("mlx")
    model = backend.model_cls(cfg)
    with pytest.raises(NotImplementedError):
        backend.make_optimizer(model, 1e-3)


def test_polar_express_bf16_beats_fixed_ns5():
    """Polar Express (#457, arXiv:2505.16932) achieves strictly tighter orthogonality
    than fixed 5-step Newton-Schulz on BF16 gradients with finite outputs."""
    torch.manual_seed(42)
    G = torch.randn(64, 32, dtype=torch.bfloat16)
    U_pe = _polar_express(G, steps=5)
    U_ns = _newton_schulz5_fixed(G, steps=5)
    assert U_pe.dtype == torch.bfloat16
    assert torch.isfinite(U_pe).all()

    eye = torch.eye(32)
    err_pe = (U_pe.float().T @ U_pe.float() - eye).norm()
    err_ns = (U_ns.float().T @ U_ns.float() - eye).norm()
    assert err_pe < err_ns, f"expected Polar Express err ({err_pe:.4f}) < NS-5 ({err_ns:.4f})"


def test_muon_decoupled_weight_decay_and_rms_scaling():
    """Decoupled weight decay shrinks parameters independently of gradient orthogonality,
    and Moonlight RMS scaling keeps update RMS consistent across square/tall/wide shapes."""
    torch.manual_seed(0)
    p_zero_grad = torch.nn.Parameter(torch.ones(8, 8))
    p_zero_grad.grad = torch.zeros_like(p_zero_grad)
    opt_wd = Muon([p_zero_grad], lr=0.1, lr_scale=1.0, weight_decay=0.5)
    opt_wd.step()
    assert torch.allclose(p_zero_grad, torch.full((8, 8), 0.95), atol=1e-6)

    rms_vals = []
    for shape in [(16, 16), (32, 8), (8, 32)]:
        torch.manual_seed(7)
        p = torch.nn.Parameter(torch.zeros(shape))
        p.grad = torch.randn(shape)
        opt = Muon([p], lr=1.0, lr_scale=1.0, rms_scale=True)
        opt.step()
        rms = p.detach().pow(2).mean().sqrt().item()
        rms_vals.append(rms)
    for r in rms_vals:
        assert 0.15 < r < 0.25, f"expected Moonlight RMS ~0.2, got {rms_vals}"


def test_qk_clip_trigger_noop_and_disabled():
    """MuonClip QK-clip (#457) rescales only heads whose max pre-softmax logit exceeds
    threshold, no-ops when below threshold, and stays dormant when disabled (None)."""
    from src.model.blocks import MambaConfig

    cfg_off = MambaConfig(
        d_model=32, n_layers=2, d_state=8, head_dim=16, vocab_size=64,
        seq_len=16, attn_every=2, n_attn_heads=2, qk_clip_threshold=None,
    )
    torch.manual_seed(0)
    m_off = CUDAMambaModel(cfg_off)
    m_off.train()
    x = torch.randint(0, 64, (2, 8))
    _ = m_off.forward(x)
    assert all(v is None for v in m_off.pop_attention_max_logits())

    cfg_on = MambaConfig(
        d_model=32, n_layers=2, d_state=8, head_dim=16, vocab_size=64,
        seq_len=16, attn_every=2, n_attn_heads=2, qk_clip_threshold=10.0,
    )
    torch.manual_seed(0)
    m_on = CUDAMambaModel(cfg_on)
    m_on.train()
    attn = m_on.attention_blocks()[0]
    w_before = attn.qkv_proj.weight.detach().clone()

    # No-op when all heads <= threshold
    res_noop = apply_qk_clip(m_on, [torch.tensor([5.0, 10.0])], threshold=10.0)
    assert res_noop["qk_clip_triggers"] == 0
    assert torch.equal(attn.qkv_proj.weight, w_before)

    # Trigger on head 0 (40.0 > 10.0 => gamma=0.25, sqrt(gamma)=0.5), head 1 unchanged
    res_trig = apply_qk_clip(m_on, [torch.tensor([40.0, 8.0])], threshold=10.0)
    assert res_trig["qk_clip_triggers"] == 1
    assert res_trig["qk_clip_max_logit"] == pytest.approx(40.0)
    Dh, H = attn.Dh, attn.H
    w_after = attn.qkv_proj.weight.detach()
    assert torch.allclose(w_after[0:Dh], w_before[0:Dh] * 0.5, atol=1e-6)
    assert torch.allclose(w_after[H * Dh:H * Dh + Dh], w_before[H * Dh:H * Dh + Dh] * 0.5, atol=1e-6)
    # Head 1 Q/K and all V rows untouched
    assert torch.equal(w_after[Dh:2 * Dh], w_before[Dh:2 * Dh])
    assert torch.equal(w_after[H * Dh + Dh:2 * H * Dh], w_before[H * Dh + Dh:2 * H * Dh])
    assert torch.equal(w_after[2 * H * Dh:], w_before[2 * H * Dh:])


def test_qk_clip_record_max_and_train_step_integration():
    """Exercises AttentionBlock._record_qk_max (causal + seg_ids + chunking),
    MLA apply_qk_clip (w_kr untouched), and end-to-end make_train_step QK-clip."""
    import numpy as np
    from src.model.blocks import MambaConfig
    from src.model.cuda_train_step import make_train_step

    cfg = MambaConfig(
        d_model=32, n_layers=2, d_state=8, head_dim=16, vocab_size=64,
        seq_len=16, attn_every=2, n_attn_heads=2, qk_clip_threshold=0.01,
    )
    torch.manual_seed(0)
    model = CUDAMambaModel(cfg)
    model.train()
    attn = model.attention_blocks()[0]

    # Verify _record_qk_max matches eager causal max across chunk boundaries & seg_ids
    q = torch.randn(2, 2, 10, 16)
    k = torch.randn(2, 2, 10, 16)
    seg_ids = torch.tensor([[0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
                            [0, 0, 0, 1, 1, 1, 2, 2, 2, 2]])
    scale = 1.0 / (16 ** 0.5)
    attn.pop_qk_max_logits()
    attn._record_qk_max(q, k, scale, seg_ids=seg_ids, chunk_size=3)
    got_max = attn.pop_qk_max_logits()
    assert got_max is not None
    scores = torch.matmul(q, k.transpose(-1, -2)) * scale
    causal = torch.tril(torch.ones((10, 10), dtype=torch.bool))
    same = seg_ids[:, :, None] == seg_ids[:, None, :]
    allow = causal[None] & same
    scores = scores.masked_fill(~allow[:, None], float("-inf"))
    expected_max = scores.amax(dim=(0, 2, 3))
    assert torch.allclose(got_max, expected_max, atol=1e-5)

    # End-to-end make_train_step triggers QK-clip when threshold is tiny
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    step = make_train_step(model, opt, grad_clip=1.0)
    rng = np.random.default_rng(0)
    toks = rng.integers(0, 64, size=(2, 17))
    out = step(model, [(toks[:, :-1], toks[:, 1:])], 1e-3)
    assert "qk_clip_max_logit" in out
    assert out["qk_clip_triggers"] >= 1

    # MLA path: scales q_proj, w_uk by sqrt(gamma), q_rope_proj by gamma; leaves w_kr intact
    cfg_mla = MambaConfig(
        d_model=32, n_layers=2, d_state=8, head_dim=16, vocab_size=64,
        seq_len=16, attn_every=2, n_attn_heads=2, use_mla=True,
        mla_latent_dim=16, mla_rope_dim=8, qk_clip_threshold=10.0,
    )
    torch.manual_seed(1)
    m_mla = CUDAMambaModel(cfg_mla)
    attn_mla = m_mla.attention_blocks()[0]
    q_before = attn_mla.q_proj.weight.detach().clone()
    uk_before = attn_mla.w_uk.weight.detach().clone()
    qr_before = attn_mla.q_rope_proj.weight.detach().clone()
    kr_before = attn_mla.w_kr.weight.detach().clone()
    res = apply_qk_clip(m_mla, [torch.tensor([40.0, 5.0])], threshold=10.0)
    assert res["qk_clip_triggers"] == 1
    Dh, dr = attn_mla.Dh, attn_mla.dr
    assert torch.allclose(attn_mla.q_proj.weight[:Dh], q_before[:Dh] * 0.5, atol=1e-6)
    assert torch.allclose(attn_mla.w_uk.weight[:Dh], uk_before[:Dh] * 0.5, atol=1e-6)
    assert torch.allclose(attn_mla.q_rope_proj.weight[:dr], qr_before[:dr] * 0.25, atol=1e-6)
    assert torch.equal(attn_mla.q_proj.weight[Dh:], q_before[Dh:])
    assert torch.equal(attn_mla.w_kr.weight, kr_before)


@pytest.mark.parametrize(
    "cfg_path",
    [
        "config/code-small-dense.yaml",
        "config/code-small-moe.yaml",
        "config/code-large-a.yaml",
    ],
)
def test_pretraining_configs_enable_moonlight_and_qk_clip_defaults(cfg_path):
    """Production pretraining configs enable Moonlight RMS scaling, decoupled Muon WD,
    and QK-clip defaults (#487), while omitted configs keep backward-compatible defaults."""
    from src.model.blocks import MambaConfig

    cfg = load_config(cfg_path)
    assert cfg.muon_rms_scale is True
    assert cfg.muon_weight_decay == pytest.approx(0.1)
    assert cfg.qk_clip_threshold == pytest.approx(100.0)

    omitted = MambaConfig(d_model=32, n_layers=2, head_dim=16)
    omitted.validate()
    assert omitted.muon_rms_scale is False
    assert omitted.muon_weight_decay == 0.0
    assert omitted.qk_clip_threshold is None

    toy = load_config(TOY_MUON_CFG)
    assert toy.muon_rms_scale is False
    assert toy.muon_weight_decay == 0.0
    assert toy.qk_clip_threshold is None


def test_muon_moe_train_step_emits_first_layer_load_span_telemetry():
    """End-to-end Muon + MoE train step emits finite first-MoE-layer MaxVio/MinVio/span (#487)."""
    import math
    import numpy as np
    from src.model.blocks import MambaConfig
    from src.model.cuda_train_step import make_train_step
    from src.train.moe_balance import attach_balancer, balancer_for_config

    cfg = MambaConfig(
        d_model=32,
        n_layers=4,
        d_state=8,
        head_dim=16,
        vocab_size=64,
        seq_len=16,
        attn_every=4,
        n_attn_heads=2,
        moe_every=2,
        n_experts=4,
        top_k=2,
        moe_balance_rate=0.01,
        optimizer="muon",
        muon_rms_scale=True,
        muon_weight_decay=0.1,
        qk_clip_threshold=100.0,
    )
    cfg.validate()
    torch.manual_seed(0)
    model = CUDAMambaModel(cfg)
    backend = get_backend("cuda")
    opt = backend.make_optimizer(model, 1e-3)
    balancer = balancer_for_config(cfg)
    attach_balancer(balancer, model)

    step = make_train_step(model, opt, grad_clip=1.0, balancer=balancer)
    rng = np.random.default_rng(0)
    toks = rng.integers(0, cfg.vocab_size, size=(2, cfg.seq_len + 1))
    out = step(model, [(toks[:, :-1], toks[:, 1:])], 1e-3)

    for key in (
        "moe_max_vio",
        "moe_first_layer_max_vio",
        "moe_first_layer_min_vio",
        "moe_first_layer_load_span",
    ):
        assert key in out, f"missing {key} in train_step metrics"
        assert math.isfinite(out[key]) and out[key] >= 0.0

    assert out["moe_first_layer_load_span"] == pytest.approx(
        out["moe_first_layer_max_vio"] + out["moe_first_layer_min_vio"], abs=1e-12
    )
    assert out["moe_max_vio"] >= out["moe_first_layer_max_vio"] - 1e-12


def test_polar_express_batched_matches_single():
    """Batched `_polar_express_batched` matches per-matrix `_polar_express` on tall, square, and wide shapes."""
    from src.model.cuda_muon import _polar_express_batched

    for shape in [(4, 16, 16), (5, 32, 12), (3, 12, 32)]:
        torch.manual_seed(123)
        G = torch.randn(shape, dtype=torch.float32)
        batched = _polar_express_batched(G, steps=5)
        single = torch.stack([_polar_express(G[i], steps=5) for i in range(shape[0])], dim=0)
        assert torch.allclose(batched, single, atol=1e-5, rtol=1e-4), (
            f"batched vs single Polar Express mismatch for shape {shape}: "
            f"max_abs={(batched - single).abs().max().item():.2e}"
        )


def test_muon_plain_parameters_use_batched_polar_express_path(monkeypatch):
    """Plain 2D `nn.Parameter`s must route through `_polar_express_batched`, not `fallback_items`."""
    import src.model.cuda_muon as cuda_muon

    batched_calls: list[tuple[int, ...]] = []
    orig_batched = cuda_muon._polar_express_batched

    def spy_batched(G, *args, **kwargs):
        batched_calls.append(tuple(G.shape))
        return orig_batched(G, *args, **kwargs)

    monkeypatch.setattr(cuda_muon, "_polar_express_batched", spy_batched)

    torch.manual_seed(0)
    p1 = torch.nn.Parameter(torch.randn(16, 8))
    p2 = torch.nn.Parameter(torch.randn(16, 8))
    opt = Muon([p1, p2], lr=1e-2, lr_scale=1.0, momentum=0.9, ns_steps=5, weight_decay=0.1)
    p1.grad = torch.randn_like(p1)
    p2.grad = torch.randn_like(p2)
    opt.step()

    assert batched_calls == [(2, 16, 8)]


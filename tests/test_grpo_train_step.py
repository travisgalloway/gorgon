"""MLX GRPO train_step (Apple Silicon only). Verifies the step's loss matches the portable
numpy reference `-mean(advantage * seq_logp)` and that the policy is updated.
"""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
import mlx.optimizers as optim
from mlx.utils import tree_flatten

from src.model.blocks import load_config
from src.model.mlx_backend import MLXMambaModel
from src.model.mlx_train_step import _masked_seq_logprob, make_grpo_train_step

TOY_CFG = "config/toy.yaml"


def _batch(cfg, B=4, L=16, seed=0):
    rng = np.random.default_rng(seed)
    inp = rng.integers(0, cfg.vocab_size, size=(B, L)).astype(np.int64)
    tgt = rng.integers(0, cfg.vocab_size, size=(B, L)).astype(np.int64)
    mask = (rng.random((B, L)) > 0.4).astype(np.float32)
    adv = rng.standard_normal(B).astype(np.float32)
    return inp, tgt, mask, adv


def _flat(model):
    return [np.array(v) for _, v in tree_flatten(model.parameters())]


def test_grpo_loss_matches_reference_and_updates_policy():
    cfg = load_config(TOY_CFG)
    mx.random.seed(0)
    model = MLXMambaModel(cfg)
    batch = _batch(cfg)

    # numpy reference loss at the initial params
    logp = np.array(_masked_seq_logprob(model, batch[0], batch[1], batch[2]))
    ref_loss = float(-np.mean(batch[3] * logp))

    before = _flat(model)
    opt = optim.AdamW(learning_rate=1e-3)
    step = make_grpo_train_step(model, opt)
    out = step(model, [batch], 1e-3)

    assert np.isfinite(out["loss"])
    assert np.isclose(out["loss"], ref_loss, rtol=1e-4, atol=1e-4)
    after = _flat(model)
    assert any(not np.allclose(a, b) for a, b in zip(before, after))   # policy updated


def test_zero_advantage_gives_no_update():
    cfg = load_config(TOY_CFG)
    mx.random.seed(1)
    model = MLXMambaModel(cfg)
    inp, tgt, mask, _ = _batch(cfg, seed=2)
    batch = (inp, tgt, mask, np.zeros(inp.shape[0], dtype=np.float32))   # all-zero advantage
    before = _flat(model)
    step = make_grpo_train_step(model, optim.AdamW(learning_rate=1e-3, weight_decay=0.0))
    out = step(model, [batch], 1e-3)
    assert out["loss"] == 0.0
    after = _flat(model)
    assert all(np.allclose(a, b) for a, b in zip(before, after))        # no gradient -> no change


def test_grpo_loss_with_kl_penalty_updates_policy():
    cfg = load_config(TOY_CFG)
    mx.random.seed(42)
    model = MLXMambaModel(cfg)
    batch = _batch(cfg, seed=42)

    # Compute reference log-probs
    logp = np.array(_masked_seq_logprob(model, batch[0], batch[1], batch[2]))
    ref_logp = logp + 0.1  # slightly different reference distribution
    beta = 0.05

    # 5-element batch: (inputs, targets, mask, adv, ref_logp)
    batch_5 = (batch[0], batch[1], batch[2], batch[3], ref_logp)

    from src.train.grpo import compute_kl_penalty
    kl = compute_kl_penalty(logp, ref_logp, estimator="schulman")
    ref_loss = float(-np.mean(batch[3] * logp) + beta * np.mean(kl))

    before = _flat(model)
    opt = optim.AdamW(learning_rate=1e-3)
    step = make_grpo_train_step(model, opt, beta=beta)
    out = step(model, [batch_5], 1e-3)

    assert np.isfinite(out["loss"])
    assert np.isclose(out["loss"], ref_loss, rtol=1e-3, atol=1e-3)
    after = _flat(model)
    assert any(not np.allclose(a, b) for a, b in zip(before, after))


def test_gspo_loss_matches_reference_and_clips_asymmetrically():
    from src.train.grpo import gspo_loss_from_logprobs

    cfg = load_config(TOY_CFG)
    mx.random.seed(7)
    model = MLXMambaModel(cfg)
    inp, tgt, mask, _ = _batch(cfg, B=4, L=16, seed=7)
    adv = np.array([1.0, 1.0, -1.0, -0.5], dtype=np.float32)

    logp = np.array(_masked_seq_logprob(model, inp, tgt, mask))
    seq_lens = np.maximum(mask.sum(axis=-1), 1.0)
    # Default tight bounds (3e-4 / 4e-4): exercise unclipped upper (1.00035),
    # clipped upper (1.00060), clipped lower (0.99950), and on-policy (1.0).
    target_ratios = np.array([1.00035, 1.00060, 0.99950, 1.0], dtype=np.float32)
    old_logp = (logp - seq_lens * np.log(target_ratios)).astype(np.float32)
    ref_logp = (logp + 0.1).astype(np.float32)
    beta = 0.04

    ref_loss, _ = gspo_loss_from_logprobs(
        logp, old_logp, adv, seq_lens, ref_logp=ref_logp, beta=beta,
    )

    before = _flat(model)
    opt = optim.AdamW(learning_rate=1e-3)
    step = make_grpo_train_step(model, opt, beta=beta, use_gspo=True)
    out = step(model, [(inp, tgt, mask, adv, ref_logp, old_logp)], 1e-3)

    assert np.isfinite(out["loss"])
    assert np.isclose(out["loss"], ref_loss, rtol=1e-4, atol=1e-4)
    assert "train_rollout_kl" in out and np.isfinite(out["train_rollout_kl"]) and out["train_rollout_kl"] >= 0.0
    after = _flat(model)
    assert any(not np.allclose(a, b) for a, b in zip(before, after))

    # On-policy 4-tuple fallback (old_logp=None -> mx.stop_gradient(logp)) matches ratio=1 & updates
    logp_on = np.array(_masked_seq_logprob(model, inp, tgt, mask))
    ref_on_loss, _ = gspo_loss_from_logprobs(logp_on, logp_on, adv, seq_lens)
    before_on = _flat(model)
    step_on = make_grpo_train_step(model, optim.AdamW(learning_rate=1e-3), use_gspo=True)
    out_on = step_on(model, [(inp, tgt, mask, adv)], 1e-3)
    assert np.isclose(out_on["loss"], ref_on_loss, rtol=1e-4, atol=1e-4)
    assert any(not np.allclose(a, b) for a, b in zip(before_on, _flat(model)))

    with pytest.raises(ValueError):
        make_grpo_train_step(model, opt, use_gspo=True, eps_low=1.0)
    with pytest.raises(ValueError):
        make_grpo_train_step(model, opt, use_gspo=True, eps_high=float("nan"))
    with pytest.raises(ValueError):
        make_grpo_train_step(model, opt, use_gspo=True, use_sapo=True)


def test_sapo_loss_matches_reference_and_updates_policy():
    from src.train.grpo import sapo_loss_from_logprobs

    cfg = load_config(TOY_CFG)
    mx.random.seed(11)
    model = MLXMambaModel(cfg)
    inp, tgt, mask, _ = _batch(cfg, B=4, L=16, seed=11)
    adv = np.array([1.2, 0.4, -1.0, -0.6], dtype=np.float32)

    logp = np.array(_masked_seq_logprob(model, inp, tgt, mask))
    seq_lens = np.maximum(mask.sum(axis=-1), 1.0)
    target_ratios = np.array([1.15, 0.90, 1.25, 0.80], dtype=np.float32)
    old_logp = (logp - seq_lens * np.log(target_ratios)).astype(np.float32)
    ref_logp = (logp + 0.05).astype(np.float32)
    beta = 0.03

    ref_loss, _ = sapo_loss_from_logprobs(
        logp, old_logp, adv, seq_lens, tau_pos=1.0, tau_neg=1.2,
        ref_logp=ref_logp, beta=beta,
    )
    before = _flat(model)
    opt = optim.AdamW(learning_rate=1e-3)
    step = make_grpo_train_step(
        model, opt, beta=beta, use_sapo=True, sapo_tau_pos=1.0, sapo_tau_neg=1.2
    )
    out = step(model, [(inp, tgt, mask, adv, ref_logp, old_logp)], 1e-3)
    assert np.isfinite(out["loss"])
    assert np.isclose(out["loss"], ref_loss, rtol=1e-4, atol=1e-4)
    assert "train_rollout_kl" in out and out["train_rollout_kl"] >= 0.0
    assert any(not np.allclose(a, b) for a, b in zip(before, _flat(model)))

    with pytest.raises(ValueError):
        make_grpo_train_step(model, opt, use_sapo=True, sapo_tau_pos=0.0)
    with pytest.raises(ValueError):
        make_grpo_train_step(model, opt, use_sapo=True, sapo_tau_neg=-1.0)


@pytest.mark.parametrize("precision", ["bf16", "fp16"])
def test_moe_router_fp32_guard_under_low_precision(precision):
    from src.model.blocks import MambaConfig

    cfg = MambaConfig(
        d_model=32, n_layers=1, head_dim=8, d_state=8, vocab_size=32,
        seq_len=8, precision=precision, moe_every=1, n_experts=4, top_k=2,
        moe_d_ff=32, moe_impl="dense",
    )
    mx.random.seed(3)
    model = MLXMambaModel(cfg)
    block = model.moe_blocks()[0]

    # Craft deterministic near-tie activations/weights where experts 1 and 2 differ
    # by 2e-4 in fp32 (below bf16 ULP ~7.8e-3 and fp16 ULP ~9.8e-4 around 1.0).
    # Low-precision matmul collapses expert 2 onto 1.0 (tie-broken to expert 1 -> [0, 1]),
    # whereas fp32 preserves expert 2 > expert 1 -> [0, 2].
    xn_np = np.zeros((2, 8, 32), dtype=np.float32)
    xn_np[..., 0] = 1.0
    xn_np[..., 1] = 1.0
    w_np = np.zeros((4, 32), dtype=np.float32)
    w_np[0, 0] = 2.0
    w_np[1, 0] = 1.0
    w_np[2, 0] = 1.0
    w_np[2, 1] = 2e-4
    w_np[3, 0] = -1.0
    block.router.weight = mx.array(w_np, dtype=mx.float32)

    xn = mx.array(xn_np, dtype=mx.float32)
    cd = mx.bfloat16 if precision == "bf16" else mx.float16
    lowp_logits = np.array((xn.astype(cd) @ block.router.weight.astype(cd).T).astype(mx.float32))
    lowp_topk = np.sort(np.argsort(-lowp_logits, axis=-1, kind="stable")[..., :2], axis=-1)

    expected_logits = np.array(xn.astype(mx.float32) @ block.router.weight.astype(mx.float32).T)
    assert np.allclose(expected_logits[..., 2] - expected_logits[..., 1], 2e-4, atol=1e-6)
    expected_probs = np.exp(expected_logits - expected_logits.max(axis=-1, keepdims=True))
    expected_probs = expected_probs / expected_probs.sum(axis=-1, keepdims=True)
    expected_topk = np.sort(np.argsort(-expected_probs, axis=-1, kind="stable")[..., :2], axis=-1)
    assert not np.array_equal(lowp_topk, expected_topk)

    model.set_moe_routing_record(True)
    _ = block._moe(xn)
    model.set_moe_routing_record(False)
    recorded = model.pop_moe_recorded_routing()
    assert len(recorded) == 1 and len(recorded[0]) == 1
    assert np.array_equal(recorded[0][0], expected_topk)
    assert not np.array_equal(recorded[0][0], lowp_topk)


@pytest.mark.parametrize("moe_impl", ["dense", "gather"])
def test_moe_r3_replay_overrides_selection_preserves_router_grad_and_clears(moe_impl):
    import mlx.nn as nn
    from src.model.blocks import MambaConfig

    cfg = MambaConfig(
        d_model=16, n_layers=1, head_dim=8, d_state=8, vocab_size=32,
        seq_len=8, precision="fp32", moe_every=1, n_experts=4, top_k=2,
        moe_d_ff=16, moe_impl=moe_impl,
    )
    mx.random.seed(9)
    model = MLXMambaModel(cfg)
    block = model.moe_blocks()[0]
    inp = np.random.default_rng(9).integers(0, cfg.vocab_size, size=(2, 8)).astype(np.int64)

    # Record live routing first, then construct a strictly different replay selection
    model.set_moe_routing_record(True)
    out_live = np.array(model.forward(inp))
    model.set_moe_routing_record(False)
    live_ids = model.pop_moe_recorded_routing()[0][0]
    replay_ids = ((live_ids + 2) % cfg.n_experts).astype(np.int32)
    replay_ids = np.sort(replay_ids, axis=-1)
    assert not np.array_equal(live_ids, replay_ids)

    # Forward + backward with replay must change output and keep router.weight grad live
    def loss_fn(m):
        return mx.mean(m.forward(inp).astype(mx.float32) ** 2)

    model.set_moe_replay_routing([replay_ids])
    out_replay = np.array(model.forward(inp))
    assert not np.allclose(out_live, out_replay, atol=1e-5)

    _, grads = nn.value_and_grad(model, loss_fn)(model)
    mx.eval(grads)
    router_grad = np.array(grads["layers"][0]["router"]["weight"])
    assert np.all(np.isfinite(router_grad))
    assert np.linalg.norm(router_grad) > 0.0
    model.set_moe_replay_routing(None)

    # Train step clears replay state even when an error is raised mid-step
    opt = optim.AdamW(learning_rate=1e-3)
    step = make_grpo_train_step(model, opt, use_gspo=True)
    bad_replay = [np.broadcast_to(np.array([0, 1], dtype=np.int32), (2, 5, 2)).copy()]  # wrong seq_len -> raises ValueError
    with pytest.raises(ValueError):
        step(model, [(inp, inp, np.ones((2, 8), dtype=np.float32), np.ones(2, dtype=np.float32), None, None, bad_replay)], 1e-3)
    assert block._replay_topk_ids is None

    # Duplicate expert IDs within a token's top_k row must be rejected
    dup_replay = np.zeros((2, 8, 2), dtype=np.int32)
    with pytest.raises(ValueError, match="unique"):
        block.set_replay_routing(dup_replay)


def test_gspo_moe_multi_step_rlvr_stability():
    from src.model.blocks import MambaConfig
    from src.train.grpo import (
        align_rollout_routing_for_training,
        filter_zero_variance_groups,
        group_advantages,
    )
    from src.train.moe_balance import attach_balancer, balancer_for_config

    cfg = MambaConfig(
        d_model=32, n_layers=2, head_dim=8, d_state=8, vocab_size=32,
        seq_len=16, precision="fp32", moe_every=1, n_experts=4, top_k=2,
        moe_d_ff=32, moe_balance_rate=0.05,
    )
    mx.random.seed(0)
    model = MLXMambaModel(cfg)
    balancer = balancer_for_config(cfg)
    opt = optim.AdamW(learning_rate=1e-3)
    step = make_grpo_train_step(model, opt, balancer=balancer, use_gspo=True)
    attach_balancer(balancer, model)

    for s in range(5):
        inp, tgt, mask, _ = _batch(cfg, B=4, L=16, seed=s)
        rewards = np.array([[0.0, 1.0, 0.0, 1.0]])
        f_r, _ = filter_zero_variance_groups(rewards)
        adv = group_advantages(f_r, normalize_std=False)[0].astype(np.float32)

        # Record rollout routing via prefill + step decode, then align for training replay
        model.set_moe_routing_record(True)
        _, state = model.prefill(inp[:, :8], last_only=True)
        for t in range(8, 16):
            _, state = model.step(inp[:, t], state)
        model.set_moe_routing_record(False)
        recorded = model.pop_moe_recorded_routing()
        replay = align_rollout_routing_for_training(recorded, seq_len=16, top_k=cfg.top_k)

        old_lp = np.array(_masked_seq_logprob(model, inp, tgt, mask))
        out = step(model, [(inp, tgt, mask, adv, None, old_lp, replay)], 1e-3)
        assert np.isfinite(out["loss"])
        assert "moe_util_var" in out and np.isfinite(out["moe_util_var"])
        assert "train_rollout_kl" in out and np.isfinite(out["train_rollout_kl"])
        assert out["train_rollout_kl"] < 1.0
        for blk in model.moe_blocks():
            assert blk._replay_topk_ids is None

    assert all(np.all(np.isfinite(p)) for p in _flat(model))
    for layer_bias in model.moe_biases():
        assert all(np.isfinite(b) and abs(b) < 5.0 for b in layer_bias)


# --------------------------------------------------------------------------- #
# #533: TIS Off-Policy Weighting & Live MoE Router-Drift Telemetry (MLX + Parity)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("mode", ["grpo", "gspo", "sapo"])
def test_tis_loss_matches_reference_and_emits_diagnostics(mode):
    from src.train.grpo import tis_weighted_loss_from_logprobs

    cfg = load_config(TOY_CFG)
    mx.random.seed(19)
    model = MLXMambaModel(cfg)
    inp, tgt, mask, _ = _batch(cfg, B=4, L=16, seed=19)
    adv = np.array([1.0, -0.5, 0.75, -1.25], dtype=np.float32)

    logp = np.array(_masked_seq_logprob(model, inp, tgt, mask))
    seq_lens = np.maximum(mask.sum(axis=-1), 1.0)
    # Ratios [0.6, 1.0, 2.5, 4.0] with tis_cap=2.0 -> 2 of 4 sequences truncated (0.5)
    target_ratios = np.array([0.6, 1.0, 2.5, 4.0], dtype=np.float32)
    old_logp = (logp - seq_lens * np.log(target_ratios)).astype(np.float32)
    ref_logp = (logp + 0.05).astype(np.float32)
    beta = 0.02

    ref_loss, ref_stats = tis_weighted_loss_from_logprobs(
        logp, old_logp, adv, seq_lens, tis_cap=2.0, mode=mode, ref_logp=ref_logp, beta=beta
    )

    opt = optim.AdamW(learning_rate=1e-3)
    step = make_grpo_train_step(
        model,
        opt,
        beta=beta,
        use_gspo=(mode == "gspo"),
        use_sapo=(mode == "sapo"),
        use_tis=True,
        tis_cap=2.0,
    )
    out = step(model, [(inp, tgt, mask, adv, ref_logp, old_logp)], 1e-3)

    assert np.isfinite(out["loss"])
    assert np.isclose(out["loss"], ref_loss, rtol=1e-4, atol=1e-4)
    assert np.isclose(out["tis_mean_weight"], ref_stats["tis_mean_weight"], rtol=1e-4, atol=1e-4)
    assert out["tis_max_weight"] <= 2.0 + 1e-5
    assert np.isclose(out["tis_trunc_frac"], 0.5, atol=1e-6)
    assert np.isclose(out["tis_ess"], ref_stats["tis_ess"], rtol=1e-4, atol=1e-4)

    with pytest.raises(ValueError, match="tis_cap"):
        make_grpo_train_step(model, opt, use_tis=True, tis_cap=0.0)
    with pytest.raises(ValueError, match="tis_cap"):
        make_grpo_train_step(model, opt, use_tis=True, tis_cap=float("nan"))


@pytest.mark.parametrize("moe_impl", ["dense", "gather"])
def test_live_router_agreement_under_r3_replay_is_non_vacuous(moe_impl):
    from src.model.blocks import MambaConfig

    cfg = MambaConfig(
        d_model=16, n_layers=2, head_dim=8, d_state=8, vocab_size=32,
        seq_len=8, precision="fp32", moe_every=1, n_experts=4, top_k=2,
        moe_d_ff=16, moe_impl=moe_impl,
    )
    mx.random.seed(23)
    model = MLXMambaModel(cfg)
    inp, tgt, mask, adv = _batch(cfg, B=2, L=8, seed=23)

    # Capture live routing first
    model.set_moe_routing_record(True)
    _ = model.forward(inp)
    model.set_moe_routing_record(False)
    live_routing = [layer_recs[0] for layer_recs in model.pop_moe_recorded_routing()]

    # Construct strictly disjoint replay indices: for E=4, k=2, (id + 2) % 4 is disjoint
    # whenever live_ids are [0,1] or [2,3]; guarantee disjointness by taking complement set.
    disjoint_replay = []
    for layer_ids in live_routing:
        comp = np.zeros_like(layer_ids)
        for b in range(layer_ids.shape[0]):
            for t in range(layer_ids.shape[1]):
                chosen = set(int(x) for x in layer_ids[b, t])
                comp[b, t] = sorted(e for e in range(cfg.n_experts) if e not in chosen)
        disjoint_replay.append(comp)

    old_lp = np.array(_masked_seq_logprob(model, inp, tgt, mask))
    opt = optim.AdamW(learning_rate=0.0)
    step = make_grpo_train_step(model, opt, use_gspo=True, track_router_drift=True)

    # 1. Under R3 replay with disjoint indices, live router agreement MUST be non-vacuously < 100%
    # (layer 0 sees the exact same input -> strictly 0.0%; layer 1 sees layer 0's replayed output)
    out_div = step(model, [(inp, tgt, mask, adv, None, old_lp, disjoint_replay)], 0.0)
    assert out_div["router_agreement_per_layer"][0] == pytest.approx(0.0, abs=1e-6)
    assert out_div["router_agreement_pct"] < 50.0
    assert out_div["router_exact_match_pct"] < 50.0
    assert len(out_div["router_agreement_per_layer"]) == 2
    assert all(blk._record_routing is False and blk._replay_topk_ids is None for blk in model.moe_blocks())

    # 2. Under R3 replay with identical live indices, agreement MUST be 100.0%
    out_same = step(model, [(inp, tgt, mask, adv, None, old_lp, live_routing)], 0.0)
    assert out_same["router_agreement_pct"] == pytest.approx(100.0, abs=1e-6)
    assert out_same["router_exact_match_pct"] == pytest.approx(100.0, abs=1e-6)

    # 3. Without R3 replay (mb[6]=None, mb[7]=disjoint_replay), 8-tuple telemetry also measures 0.0%
    out_no_r3 = step(model, [(inp, tgt, mask, adv, None, old_lp, None, disjoint_replay)], 0.0)
    assert out_no_r3["router_agreement_pct"] == pytest.approx(0.0, abs=1e-6)


def test_tis_and_router_agreement_cuda_mlx_parity():
    torch = pytest.importorskip("torch")
    from src.model.blocks import MambaConfig
    from src.model.cuda_backend import CUDAMambaModel
    from src.model.cuda_train_step import (
        _masked_seq_logprob as cuda_masked_seq_logprob,
        make_grpo_train_step as cuda_make_grpo_train_step,
    )

    cfg = MambaConfig(
        d_model=16, n_layers=2, head_dim=8, d_state=8, vocab_size=32,
        seq_len=8, precision="fp32", moe_every=1, n_experts=4, top_k=2,
        moe_d_ff=16, moe_impl="dense",
    )
    mx.random.seed(31)
    mlx_model = MLXMambaModel(cfg)
    cuda_model = CUDAMambaModel(cfg)
    cuda_model._load_portable(mlx_model._portable_state_dict())

    inp, tgt, mask, adv = _batch(cfg, B=4, L=8, seed=31)
    mlx_lp = np.array(_masked_seq_logprob(mlx_model, inp, tgt, mask))
    with torch.no_grad():
        cuda_lp = cuda_masked_seq_logprob(cuda_model, inp, tgt, mask).cpu().numpy()
    assert np.allclose(mlx_lp, cuda_lp, rtol=1e-4, atol=1e-4)

    seq_lens = np.maximum(mask.sum(axis=-1), 1.0)
    old_lp = (mlx_lp - seq_lens * np.log(np.array([0.7, 1.0, 2.4, 3.5], dtype=np.float32))).astype(np.float32)

    mlx_model.set_moe_routing_record(True)
    _ = mlx_model.forward(inp)
    mlx_model.set_moe_routing_record(False)
    live_routing = [recs[0] for recs in mlx_model.pop_moe_recorded_routing()]
    # Shift one layer's expert IDs so agreement is strictly between 0 and 100
    shifted = [
        np.sort(((live_routing[0] + 1) % cfg.n_experts).astype(np.int32), axis=-1),
        live_routing[1].copy(),
    ]

    mlx_step = make_grpo_train_step(
        mlx_model, optim.AdamW(learning_rate=0.0), use_gspo=True, use_tis=True, tis_cap=2.0, track_router_drift=True
    )
    cuda_step = cuda_make_grpo_train_step(
        cuda_model, torch.optim.AdamW(cuda_model.parameters(), lr=0.0), use_gspo=True, use_tis=True, tis_cap=2.0, track_router_drift=True
    )
    mb = (inp, tgt, mask, adv, None, old_lp, shifted)
    out_mlx = mlx_step(mlx_model, [mb], 0.0)
    out_cuda = cuda_step(cuda_model, [mb], 0.0)

    assert np.isclose(out_mlx["loss"], out_cuda["loss"], rtol=1e-4, atol=1e-4)
    assert np.isclose(out_mlx["tis_mean_weight"], out_cuda["tis_mean_weight"], rtol=1e-4, atol=1e-4)
    assert np.isclose(out_mlx["tis_ess"], out_cuda["tis_ess"], rtol=1e-4, atol=1e-4)
    assert np.isclose(out_mlx["router_agreement_pct"], out_cuda["router_agreement_pct"], atol=1e-5)
    assert np.allclose(out_mlx["router_agreement_per_layer"], out_cuda["router_agreement_per_layer"], atol=1e-5)


def test_mlx_tis_weights_are_stop_gradient():
    """Verify MLX TIS weights min(stop_gradient(ratio), tis_cap) do not backprop through ratio."""
    from src.train.grpo import tis_importance_weights

    cfg = load_config(TOY_CFG)
    mx.random.seed(43)
    model_tis = MLXMambaModel(cfg)
    model_ref = MLXMambaModel(cfg)
    model_ref._load_portable(model_tis._portable_state_dict())

    inp, tgt, mask, _ = _batch(cfg, B=4, L=12, seed=43)
    adv = np.array([1.2, -0.8, 0.5, -1.5], dtype=np.float32)

    logp = np.array(_masked_seq_logprob(model_tis, inp, tgt, mask))
    seq_lens = np.maximum(mask.sum(axis=-1), 1.0)
    target_ratios = np.array([0.7, 1.4, 2.1, 3.0], dtype=np.float32)
    old_logp = (logp - seq_lens * np.log(target_ratios)).astype(np.float32)
    const_tis_w = tis_importance_weights(logp, old_logp, seq_lens, tis_cap=4.0).astype(np.float32)

    lr = 1e-2
    step_tis = make_grpo_train_step(
        model_tis, optim.SGD(learning_rate=lr), grad_clip=100.0, use_tis=True, tis_cap=4.0
    )
    step_ref = make_grpo_train_step(
        model_ref, optim.SGD(learning_rate=lr), grad_clip=100.0, use_tis=False
    )

    out_tis = step_tis(model_tis, [(inp, tgt, mask, adv, None, old_logp)], lr)
    out_ref = step_ref(model_ref, [(inp, tgt, mask, adv * const_tis_w)], lr)

    assert np.isclose(out_tis["loss"], out_ref["loss"], rtol=1e-4, atol=1e-4)
    sd_tis = model_tis._portable_state_dict()
    sd_ref = model_ref._portable_state_dict()
    for k in sd_tis:
        assert np.allclose(sd_tis[k], sd_ref[k], rtol=1e-4, atol=1e-5), (
            f"MLX TIS gradient leaked through ratio on param {k}"
        )

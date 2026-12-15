"""CUDA/torch post-training step factories (#110): SFT / DPO / GRPO.

Torch mirror of tests/test_sft_train_step.py, test_dpo_train_step.py, and
test_grpo_train_step.py. Runs on torch-CPU (no GPU), so the CUDA post-training path is
verified on the Mac before it ships to a CUDA host. Each objective is checked against the
same portable numpy reference the MLX suites use (masked_cross_entropy, dpo_math,
grpo loss), proving the two backends compute the same objective.
"""

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.model.blocks import load_config
from src.model.cuda_backend import CUDAMambaModel
from src.model.cuda_train_step import (_masked_seq_logprob, make_sft_train_step,
                                       make_dpo_train_step, make_grpo_train_step)
from src.eval.val_loss import masked_cross_entropy
from src.train.dpo_math import masked_sequence_logprob
from src.train.loss_scale import DynamicLossScaler

TOY_CFG = "config/toy.yaml"


def _adamw(model, lr, wd=0.01):
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)


def _flat(model):
    return [p.detach().clone().cpu().numpy() for p in model.parameters()]


# --------------------------------------------------------------------------- #
# SFT
# --------------------------------------------------------------------------- #
def _rand_sft_batch(cfg, B=4, L=32, seed=0):
    rng = np.random.default_rng(seed)
    inp = rng.integers(0, cfg.vocab_size, size=(B, L)).astype(np.int64)
    tgt = rng.integers(0, cfg.vocab_size, size=(B, L)).astype(np.int64)
    mask = (rng.random((B, L)) > 0.5).astype(np.float32)
    return inp, tgt, mask


def test_sft_masked_loss_matches_numpy_reference():
    cfg = load_config(TOY_CFG)
    inp, tgt, mask = _rand_sft_batch(cfg)
    torch.manual_seed(0)
    model = CUDAMambaModel(cfg)
    with torch.no_grad():
        logits = model.forward(inp).cpu().numpy()
    expected = masked_cross_entropy(logits, tgt, mask)
    step = make_sft_train_step(model, _adamw(model, 0.0), grad_clip=0.0)
    out = step(model, [(inp, tgt, mask)], 0.0)
    assert abs(out["loss"] - expected) < 1e-4


def test_sft_grad_accum_two_identical_microbatches_equal_single():
    cfg = load_config(TOY_CFG)
    inp, tgt, mask = _rand_sft_batch(cfg)

    torch.manual_seed(0)
    m1 = CUDAMambaModel(cfg)
    r1 = make_sft_train_step(m1, _adamw(m1, 1e-3), grad_clip=1.0)(m1, [(inp, tgt, mask)], 1e-3)

    torch.manual_seed(0)
    m2 = CUDAMambaModel(cfg)
    r2 = make_sft_train_step(m2, _adamw(m2, 1e-3), grad_clip=1.0)(
        m2, [(inp, tgt, mask), (inp, tgt, mask)], 1e-3)

    assert abs(r1["loss"] - r2["loss"]) < 1e-4
    assert abs(r1["grad_norm"] - r2["grad_norm"]) < 1e-4


def test_sft_fp16_overflow_skips_update_and_backs_off():
    cfg = load_config(TOY_CFG)
    inp, tgt, mask = _rand_sft_batch(cfg)

    torch.manual_seed(0)
    model = CUDAMambaModel(cfg)
    scaler = DynamicLossScaler(init_scale=1e40, backoff=0.5, min_scale=1.0)
    step = make_sft_train_step(model, _adamw(model, 1e-3), grad_clip=1.0, scaler=scaler)

    before = _flat(model)
    out = step(model, [(inp, tgt, mask)], 1e-3)
    after = _flat(model)

    assert out["skipped"] is True
    assert scaler.scale == 0.5e40
    for b, a in zip(before, after):
        assert np.array_equal(b, a)


def test_sft_all_zero_mask_is_safe():
    cfg = load_config(TOY_CFG)
    inp, tgt, _ = _rand_sft_batch(cfg)
    mask = np.zeros_like(inp, dtype=np.float32)

    torch.manual_seed(0)
    model = CUDAMambaModel(cfg)
    step = make_sft_train_step(model, _adamw(model, 1e-3), grad_clip=1.0)
    out = step(model, [(inp, tgt, mask)], 1e-3)

    assert out["loss"] == 0.0
    assert out["grad_norm"] == 0.0


# --------------------------------------------------------------------------- #
# DPO
# --------------------------------------------------------------------------- #
def _side(cfg, L, seed, B=3):
    rng = np.random.default_rng(seed)
    inp = rng.integers(0, cfg.vocab_size, size=(B, L)).astype(np.int64)
    tgt = rng.integers(0, cfg.vocab_size, size=(B, L)).astype(np.int64)
    mask = (rng.random((B, L)) > 0.4).astype(np.float32)
    return inp, tgt, mask


def _dpo_batch(cfg):
    return (*_side(cfg, 20, 0), *_side(cfg, 24, 100))


def test_dpo_policy_equals_reference_loss_is_ln2():
    cfg = load_config(TOY_CFG)
    batch = _dpo_batch(cfg)
    torch.manual_seed(0)
    policy = CUDAMambaModel(cfg)
    torch.manual_seed(0)
    ref = CUDAMambaModel(cfg)                  # identical init -> margin 0 everywhere
    step = make_dpo_train_step(policy, ref, _adamw(policy, 0.0), beta=0.1, grad_clip=0.0)
    out = step(policy, [batch], 0.0)
    assert abs(out["loss"] - math.log(2.0)) < 1e-4
    assert np.isfinite(out["grad_norm"]) and out["grad_norm"] > 0   # real policy gradient


def test_dpo_reference_frozen_policy_updates():
    cfg = load_config(TOY_CFG)
    batch = _dpo_batch(cfg)
    torch.manual_seed(0)
    policy = CUDAMambaModel(cfg)
    torch.manual_seed(1)
    ref = CUDAMambaModel(cfg)                  # different -> nonzero margin and gradient
    ref_before, pol_before = _flat(ref), _flat(policy)

    step = make_dpo_train_step(policy, ref, _adamw(policy, 1e-2), beta=0.1, grad_clip=1.0)
    step(policy, [batch], 1e-2)

    for b, a in zip(ref_before, _flat(ref)):
        assert np.array_equal(b, a)            # reference untouched
    assert any(not np.array_equal(b, a) for b, a in zip(pol_before, _flat(policy)))


def test_dpo_seq_logprob_matches_numpy_reference():
    cfg = load_config(TOY_CFG)
    inp, tgt, mask = _side(cfg, 24, 7)
    torch.manual_seed(0)
    model = CUDAMambaModel(cfg)
    with torch.no_grad():
        torch_val = _masked_seq_logprob(model, inp, tgt, mask).cpu().numpy()
        np_val = masked_sequence_logprob(model.forward(inp).cpu().numpy(), tgt, mask)
    assert np.allclose(torch_val, np_val, atol=1e-3)


# --------------------------------------------------------------------------- #
# GRPO
# --------------------------------------------------------------------------- #
def _grpo_batch(cfg, B=4, L=16, seed=0):
    rng = np.random.default_rng(seed)
    inp = rng.integers(0, cfg.vocab_size, size=(B, L)).astype(np.int64)
    tgt = rng.integers(0, cfg.vocab_size, size=(B, L)).astype(np.int64)
    mask = (rng.random((B, L)) > 0.4).astype(np.float32)
    adv = rng.standard_normal(B).astype(np.float32)
    return inp, tgt, mask, adv


def test_grpo_loss_matches_reference_and_updates_policy():
    cfg = load_config(TOY_CFG)
    torch.manual_seed(0)
    model = CUDAMambaModel(cfg)
    batch = _grpo_batch(cfg)

    with torch.no_grad():
        logp = _masked_seq_logprob(model, batch[0], batch[1], batch[2]).cpu().numpy()
    ref_loss = float(-np.mean(batch[3] * logp))

    before = _flat(model)
    step = make_grpo_train_step(model, _adamw(model, 1e-3))
    out = step(model, [batch], 1e-3)

    assert np.isfinite(out["loss"])
    assert np.isclose(out["loss"], ref_loss, rtol=1e-4, atol=1e-4)
    after = _flat(model)
    assert any(not np.allclose(a, b) for a, b in zip(before, after))   # policy updated


def test_grpo_zero_advantage_gives_no_update():
    cfg = load_config(TOY_CFG)
    torch.manual_seed(1)
    model = CUDAMambaModel(cfg)
    inp, tgt, mask, _ = _grpo_batch(cfg, seed=2)
    batch = (inp, tgt, mask, np.zeros(inp.shape[0], dtype=np.float32))   # all-zero advantage
    before = _flat(model)
    # weight_decay=0 so the decoupled decay can't move params when the gradient is zero.
    step = make_grpo_train_step(model, _adamw(model, 1e-3, wd=0.0))
    out = step(model, [batch], 1e-3)
    assert out["loss"] == 0.0
    after = _flat(model)
    assert all(np.allclose(a, b) for a, b in zip(before, after))        # no gradient -> no change


def test_gspo_loss_matches_reference_and_clips_asymmetrically():
    from src.train.grpo import gspo_loss_from_logprobs

    cfg = load_config(TOY_CFG)
    torch.manual_seed(7)
    model = CUDAMambaModel(cfg)
    inp, tgt, mask, _ = _grpo_batch(cfg, B=4, L=16, seed=7)
    adv = np.array([1.0, 1.0, -1.0, -0.5], dtype=np.float32)

    with torch.no_grad():
        logp = _masked_seq_logprob(model, inp, tgt, mask).cpu().numpy()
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
    step = make_grpo_train_step(model, _adamw(model, 1e-3), beta=beta, use_gspo=True)
    out = step(model, [(inp, tgt, mask, adv, ref_logp, old_logp)], 1e-3)
    assert np.isfinite(out["loss"])
    assert np.isclose(out["loss"], ref_loss, rtol=1e-4, atol=1e-4)
    assert "train_rollout_kl" in out and np.isfinite(out["train_rollout_kl"]) and out["train_rollout_kl"] >= 0.0
    after = _flat(model)
    assert any(not np.allclose(a, b) for a, b in zip(before, after))

    # On-policy 4-tuple fallback (old_logp=None -> logp.detach()) matches ratio=1 reference & updates
    with torch.no_grad():
        logp_on = _masked_seq_logprob(model, inp, tgt, mask).cpu().numpy()
    ref_on_loss, _ = gspo_loss_from_logprobs(logp_on, logp_on, adv, seq_lens)
    before_on = _flat(model)
    step_on = make_grpo_train_step(model, _adamw(model, 1e-3), use_gspo=True)
    out_on = step_on(model, [(inp, tgt, mask, adv)], 1e-3)
    assert np.isclose(out_on["loss"], ref_on_loss, rtol=1e-4, atol=1e-4)
    assert any(not np.allclose(a, b) for a, b in zip(before_on, _flat(model)))

    with pytest.raises(ValueError):
        make_grpo_train_step(model, _adamw(model, 1e-3), use_gspo=True, eps_low=1.0)
    with pytest.raises(ValueError):
        make_grpo_train_step(model, _adamw(model, 1e-3), use_gspo=True, eps_high=float("nan"))
    with pytest.raises(ValueError):
        make_grpo_train_step(model, _adamw(model, 1e-3), use_gspo=True, use_sapo=True)


def test_sapo_loss_matches_reference_and_updates_policy():
    from src.train.grpo import sapo_loss_from_logprobs

    cfg = load_config(TOY_CFG)
    torch.manual_seed(11)
    model = CUDAMambaModel(cfg)
    inp, tgt, mask, _ = _grpo_batch(cfg, B=4, L=16, seed=11)
    adv = np.array([1.2, 0.4, -1.0, -0.6], dtype=np.float32)

    with torch.no_grad():
        logp = _masked_seq_logprob(model, inp, tgt, mask).cpu().numpy()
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
    step = make_grpo_train_step(
        model, _adamw(model, 1e-3), beta=beta, use_sapo=True, sapo_tau_pos=1.0, sapo_tau_neg=1.2
    )
    out = step(model, [(inp, tgt, mask, adv, ref_logp, old_logp)], 1e-3)
    assert np.isfinite(out["loss"])
    assert np.isclose(out["loss"], ref_loss, rtol=1e-4, atol=1e-4)
    assert "train_rollout_kl" in out and out["train_rollout_kl"] >= 0.0
    assert any(not np.allclose(a, b) for a, b in zip(before, _flat(model)))

    with pytest.raises(ValueError):
        make_grpo_train_step(model, _adamw(model, 1e-3), use_sapo=True, sapo_tau_pos=0.0)
    with pytest.raises(ValueError):
        make_grpo_train_step(model, _adamw(model, 1e-3), use_sapo=True, sapo_tau_neg=-1.0)


@pytest.mark.parametrize("precision", ["bf16", "fp16"])
def test_moe_router_fp32_guard_under_low_precision(precision):
    from src.model.blocks import MambaConfig

    cfg = MambaConfig(
        d_model=32, n_layers=1, head_dim=8, d_state=8, vocab_size=32,
        seq_len=8, precision=precision, moe_every=1, n_experts=4, top_k=2,
        moe_d_ff=32, moe_impl="dense",
    )
    torch.manual_seed(3)
    model = CUDAMambaModel(cfg)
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
    with torch.no_grad():
        block.router.weight.copy_(torch.tensor(w_np, dtype=torch.float32))

    xn = torch.tensor(xn_np, dtype=torch.float32)
    cd = torch.bfloat16 if precision == "bf16" else torch.float16
    with torch.no_grad():
        lowp_logits = torch.nn.functional.linear(
            xn.to(cd), block.router.weight.to(cd)
        ).float().numpy()
        expected_logits = torch.nn.functional.linear(
            xn.float(), block.router.weight.float()
        ).numpy()
    lowp_topk = np.sort(np.argsort(-lowp_logits, axis=-1, kind="stable")[..., :2], axis=-1)
    assert np.allclose(expected_logits[..., 2] - expected_logits[..., 1], 2e-4, atol=1e-6)
    expected_probs = np.exp(expected_logits - expected_logits.max(axis=-1, keepdims=True))
    expected_probs = expected_probs / expected_probs.sum(axis=-1, keepdims=True)
    expected_topk = np.sort(np.argsort(-expected_probs, axis=-1, kind="stable")[..., :2], axis=-1)
    assert not np.array_equal(lowp_topk, expected_topk)

    model.set_moe_routing_record(True)
    with torch.no_grad():
        _ = block._moe(xn)
    model.set_moe_routing_record(False)
    recorded = model.pop_moe_recorded_routing()
    assert len(recorded) == 1 and len(recorded[0]) == 1
    assert np.array_equal(recorded[0][0], expected_topk)
    assert not np.array_equal(recorded[0][0], lowp_topk)


@pytest.mark.parametrize("moe_impl", ["dense", "gather"])
def test_moe_r3_replay_overrides_selection_preserves_router_grad_and_clears(moe_impl):
    from src.model.blocks import MambaConfig

    cfg = MambaConfig(
        d_model=16, n_layers=1, head_dim=8, d_state=8, vocab_size=32,
        seq_len=8, precision="fp32", moe_every=1, n_experts=4, top_k=2,
        moe_d_ff=16, moe_impl=moe_impl,
    )
    torch.manual_seed(9)
    model = CUDAMambaModel(cfg)
    block = model.moe_blocks()[0]
    inp = np.random.default_rng(9).integers(0, cfg.vocab_size, size=(2, 8)).astype(np.int64)

    model.set_moe_routing_record(True)
    with torch.no_grad():
        out_live = model.forward(inp).cpu().numpy()
    model.set_moe_routing_record(False)
    live_ids = model.pop_moe_recorded_routing()[0][0]
    replay_ids = np.sort(((live_ids + 2) % cfg.n_experts).astype(np.int32), axis=-1)
    assert not np.array_equal(live_ids, replay_ids)

    model.zero_grad(set_to_none=True)
    model.set_moe_replay_routing([replay_ids])
    out_replay_t = model.forward(inp)
    assert not np.allclose(out_live, out_replay_t.detach().cpu().numpy(), atol=1e-5)
    (out_replay_t.float() ** 2).mean().backward()
    assert block.router.weight.grad is not None
    router_grad = block.router.weight.grad.detach().cpu().numpy()
    assert np.all(np.isfinite(router_grad))
    assert np.linalg.norm(router_grad) > 0.0
    model.set_moe_replay_routing(None)

    # Train step clears replay state even when an error is raised mid-step
    step = make_grpo_train_step(model, _adamw(model, 1e-3), use_gspo=True)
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
    torch.manual_seed(0)
    model = CUDAMambaModel(cfg)
    balancer = balancer_for_config(cfg)
    step = make_grpo_train_step(
        model, _adamw(model, 1e-3), balancer=balancer, use_gspo=True
    )
    attach_balancer(balancer, model)

    for s in range(5):
        inp, tgt, mask, _ = _grpo_batch(cfg, B=4, L=16, seed=s)
        rewards = np.array([[0.0, 1.0, 0.0, 1.0]])
        f_r, _ = filter_zero_variance_groups(rewards)
        adv = group_advantages(f_r, normalize_std=False)[0].astype(np.float32)

        model.set_moe_routing_record(True)
        with torch.no_grad():
            _, state = model.prefill(inp[:, :8], last_only=True)
            for t in range(8, 16):
                _, state = model.step(inp[:, t], state)
        model.set_moe_routing_record(False)
        recorded = model.pop_moe_recorded_routing()
        replay = align_rollout_routing_for_training(recorded, seq_len=16, top_k=cfg.top_k)

        with torch.no_grad():
            old_lp = _masked_seq_logprob(model, inp, tgt, mask).cpu().numpy()
        out = step(model, [(inp, tgt, mask, adv, None, old_lp, replay)], 1e-3)
        assert np.isfinite(out["loss"])
        assert "moe_util_var" in out and np.isfinite(out["moe_util_var"])
        assert "train_rollout_kl" in out and np.isfinite(out["train_rollout_kl"])
        assert out["train_rollout_kl"] < 1.0
        for blk in model.moe_blocks():
            assert blk._replay_topk_ids is None

    assert all(np.all(np.isfinite(p)) for p in _flat(model))
    # Router biases remain finite and bounded (no collapse/explosion)
    for layer_bias in model.moe_biases():
        assert all(np.isfinite(b) and abs(b) < 5.0 for b in layer_bias)


@pytest.mark.parametrize("mode", ["grpo", "gspo", "sapo"])
def test_tis_loss_matches_reference_and_emits_diagnostics(mode):
    from src.train.grpo import tis_weighted_loss_from_logprobs

    cfg = load_config(TOY_CFG)
    torch.manual_seed(19)
    model = CUDAMambaModel(cfg)
    inp, tgt, mask, _ = _grpo_batch(cfg, B=4, L=16, seed=19)
    adv = np.array([1.0, -0.5, 0.75, -1.25], dtype=np.float32)

    with torch.no_grad():
        logp = _masked_seq_logprob(model, inp, tgt, mask).cpu().numpy()
    seq_lens = np.maximum(mask.sum(axis=-1), 1.0)
    target_ratios = np.array([0.6, 1.0, 2.5, 4.0], dtype=np.float32)
    old_logp = (logp - seq_lens * np.log(target_ratios)).astype(np.float32)
    ref_logp = (logp + 0.05).astype(np.float32)
    beta = 0.02

    ref_loss, ref_stats = tis_weighted_loss_from_logprobs(
        logp, old_logp, adv, seq_lens, tis_cap=2.0, mode=mode, ref_logp=ref_logp, beta=beta
    )

    step = make_grpo_train_step(
        model,
        _adamw(model, 1e-3),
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
        make_grpo_train_step(model, _adamw(model, 1e-3), use_tis=True, tis_cap=0.0)


@pytest.mark.parametrize("moe_impl", ["dense", "gather"])
def test_live_router_agreement_under_r3_replay_is_non_vacuous(moe_impl):
    from src.model.blocks import MambaConfig

    cfg = MambaConfig(
        d_model=16, n_layers=2, head_dim=8, d_state=8, vocab_size=32,
        seq_len=8, precision="fp32", moe_every=1, n_experts=4, top_k=2,
        moe_d_ff=16, moe_impl=moe_impl,
    )
    torch.manual_seed(23)
    model = CUDAMambaModel(cfg)
    inp, tgt, mask, adv = _grpo_batch(cfg, B=2, L=8, seed=23)

    model.set_moe_routing_record(True)
    with torch.no_grad():
        _ = model.forward(inp)
    model.set_moe_routing_record(False)
    live_routing = [layer_recs[0] for layer_recs in model.pop_moe_recorded_routing()]

    disjoint_replay = []
    for layer_ids in live_routing:
        comp = np.zeros_like(layer_ids)
        for b in range(layer_ids.shape[0]):
            for t in range(layer_ids.shape[1]):
                chosen = set(int(x) for x in layer_ids[b, t])
                comp[b, t] = sorted(e for e in range(cfg.n_experts) if e not in chosen)
        disjoint_replay.append(comp)

    with torch.no_grad():
        old_lp = _masked_seq_logprob(model, inp, tgt, mask).cpu().numpy()
    step = make_grpo_train_step(model, _adamw(model, 0.0, wd=0.0), use_gspo=True, track_router_drift=True)

    out_div = step(model, [(inp, tgt, mask, adv, None, old_lp, disjoint_replay)], 0.0)
    assert out_div["router_agreement_per_layer"][0] == pytest.approx(0.0, abs=1e-6)
    assert out_div["router_agreement_pct"] < 50.0
    assert out_div["router_exact_match_pct"] < 50.0
    assert len(out_div["router_agreement_per_layer"]) == 2
    assert all(blk._record_routing is False and blk._replay_topk_ids is None for blk in model.moe_blocks())

    out_same = step(model, [(inp, tgt, mask, adv, None, old_lp, live_routing)], 0.0)
    assert out_same["router_agreement_pct"] == pytest.approx(100.0, abs=1e-6)
    assert out_same["router_exact_match_pct"] == pytest.approx(100.0, abs=1e-6)

    out_no_r3 = step(model, [(inp, tgt, mask, adv, None, old_lp, None, disjoint_replay)], 0.0)
    assert out_no_r3["router_agreement_pct"] == pytest.approx(0.0, abs=1e-6)


def test_tis_weights_are_detached_from_policy_gradient():
    """Verify TIS weights min(ratio, tis_cap) are strictly detached (no gradient through ratio)."""
    from src.train.grpo import tis_importance_weights

    cfg = load_config(TOY_CFG)
    torch.manual_seed(41)
    model_tis = CUDAMambaModel(cfg)
    model_ref = CUDAMambaModel(cfg)
    model_ref._load_portable(model_tis._portable_state_dict())

    inp, tgt, mask, _ = _grpo_batch(cfg, B=4, L=12, seed=41)
    adv = np.array([1.2, -0.8, 0.5, -1.5], dtype=np.float32)

    with torch.no_grad():
        logp = _masked_seq_logprob(model_tis, inp, tgt, mask).cpu().numpy()
    seq_lens = np.maximum(mask.sum(axis=-1), 1.0)
    # Choose ratios strictly below tis_cap=4.0 so min(ratio, tis_cap) == ratio;
    # if .detach() were missing, d(ratio)/d(theta) would contaminate the gradient.
    target_ratios = np.array([0.7, 1.4, 2.1, 3.0], dtype=np.float32)
    old_logp = (logp - seq_lens * np.log(target_ratios)).astype(np.float32)
    const_tis_w = tis_importance_weights(logp, old_logp, seq_lens, tis_cap=4.0).astype(np.float32)

    lr = 1e-2
    step_tis = make_grpo_train_step(
        model_tis, torch.optim.SGD(model_tis.parameters(), lr=lr), grad_clip=100.0, use_tis=True, tis_cap=4.0
    )
    step_ref = make_grpo_train_step(
        model_ref, torch.optim.SGD(model_ref.parameters(), lr=lr), grad_clip=100.0, use_tis=False
    )

    out_tis = step_tis(model_tis, [(inp, tgt, mask, adv, None, old_logp)], lr)
    out_ref = step_ref(model_ref, [(inp, tgt, mask, adv * const_tis_w)], lr)

    assert np.isclose(out_tis["loss"], out_ref["loss"], rtol=1e-4, atol=1e-4)
    sd_tis = model_tis._portable_state_dict()
    sd_ref = model_ref._portable_state_dict()
    for k in sd_tis:
        assert np.allclose(sd_tis[k], sd_ref[k], rtol=1e-4, atol=1e-5), (
            f"TIS gradient leaked through ratio on param {k}"
        )


def test_live_router_agreement_diverges_after_gradient_step():
    """After a real gradient step shifts router weights, R3 replay reports live agreement < 100%."""
    from src.model.blocks import MambaConfig

    cfg = MambaConfig(
        d_model=16, n_layers=2, head_dim=8, d_state=8, vocab_size=32,
        seq_len=8, precision="fp32", moe_every=1, n_experts=4, top_k=2,
        moe_d_ff=16, moe_impl="dense",
    )
    torch.manual_seed(53)
    model = CUDAMambaModel(cfg)
    inp, tgt, mask, adv = _grpo_batch(cfg, B=4, L=8, seed=53)

    model.set_moe_routing_record(True)
    with torch.no_grad():
        _ = model.forward(inp)
    model.set_moe_routing_record(False)
    rollout_routing = [recs[0] for recs in model.pop_moe_recorded_routing()]

    with torch.no_grad():
        old_lp = _masked_seq_logprob(model, inp, tgt, mask).cpu().numpy()

    opt = _adamw(model, 0.5, wd=0.0)
    step = make_grpo_train_step(model, opt, use_gspo=False, track_router_drift=True)

    # Step 0: identical weights -> 100% live agreement; applies a large weight update.
    out0 = step(model, [(inp, tgt, mask, adv, None, old_lp, rollout_routing)], 0.5)
    assert out0["router_agreement_pct"] == pytest.approx(100.0, abs=1e-6)

    # Step 1: replay the stale rollout_routing after weights shifted -> live router diverged (< 100%).
    out1 = step(model, [(inp, tgt, mask, adv, None, old_lp, rollout_routing)], 0.0)
    assert 0.0 <= out1["router_agreement_pct"] < 100.0
    assert out1["router_exact_match_pct"] < 100.0

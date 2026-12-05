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
    target_ratios = np.array([1.25, 1.40, 0.70, 1.0], dtype=np.float32)
    old_logp = (logp - seq_lens * np.log(target_ratios)).astype(np.float32)
    ref_logp = (logp + 0.1).astype(np.float32)
    beta = 0.04

    ref_loss, _ = gspo_loss_from_logprobs(
        logp, old_logp, adv, seq_lens, eps_low=0.2, eps_high=0.28,
        ref_logp=ref_logp, beta=beta,
    )

    before = _flat(model)
    opt = optim.AdamW(learning_rate=1e-3)
    step = make_grpo_train_step(
        model, opt, beta=beta, use_gspo=True, eps_low=0.2, eps_high=0.28
    )
    out = step(model, [(inp, tgt, mask, adv, ref_logp, old_logp)], 1e-3)

    assert np.isfinite(out["loss"])
    assert np.isclose(out["loss"], ref_loss, rtol=1e-4, atol=1e-4)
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


def test_gspo_moe_multi_step_rlvr_stability():
    from src.model.blocks import MambaConfig
    from src.train.grpo import filter_zero_variance_groups, group_advantages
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
    step = make_grpo_train_step(
        model, opt, balancer=balancer, use_gspo=True, eps_low=0.2, eps_high=0.28
    )
    attach_balancer(balancer, model)

    for s in range(5):
        inp, tgt, mask, _ = _batch(cfg, B=4, L=16, seed=s)
        rewards = np.array([[0.0, 1.0, 0.0, 1.0]])
        f_r, _ = filter_zero_variance_groups(rewards)
        adv = group_advantages(f_r, normalize_std=False)[0].astype(np.float32)
        old_lp = np.array(_masked_seq_logprob(model, inp, tgt, mask))
        out = step(model, [(inp, tgt, mask, adv, None, old_lp)], 1e-3)
        assert np.isfinite(out["loss"])
        assert "moe_util_var" in out and np.isfinite(out["moe_util_var"])

    assert all(np.all(np.isfinite(p)) for p in _flat(model))
    for layer_bias in model.moe_biases():
        assert all(np.isfinite(b) and abs(b) < 5.0 for b in layer_bias)

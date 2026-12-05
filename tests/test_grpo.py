"""GRPO math (#78). Pure numpy reference for the group baseline + policy-gradient loss."""

import numpy as np
import pytest

from src.train.grpo import group_advantages, grpo_loss_from_logprobs, reward_stats


def test_group_advantages_all_equal_is_zero():
    # A group that's all-correct or all-wrong yields ~0 advantage -> no gradient.
    adv = group_advantages([[1.0, 1.0, 1.0]])
    assert np.allclose(adv, 0.0, atol=1e-5)


def test_group_advantages_standardized_per_group():
    adv = group_advantages([[0.0, 1.0], [5.0, 5.0]])
    assert np.isclose(adv[0].mean(), 0.0, atol=1e-9)
    assert adv[0, 1] > adv[0, 0]                 # higher reward -> higher advantage
    assert np.allclose(adv[1], 0.0, atol=1e-5)   # second group independent + degenerate


def test_grpo_loss_matches_formula():
    # Hand-computed reference (NOT a recompute of the function's own expression, which
    # would be tautological): adv*logp = [1*-1, -1*-2, 0*-0.5] = [-1, 2, 0];
    # loss = -mean([-1, 2, 0]) = -(1/3); mean|adv| = mean([1, 1, 0]) = 2/3.
    logp = np.array([-1.0, -2.0, -0.5])
    adv = np.array([1.0, -1.0, 0.0])
    loss, mabs = grpo_loss_from_logprobs(logp, adv)
    assert loss == pytest.approx(-1.0 / 3.0)
    assert mabs == pytest.approx(2.0 / 3.0)


def test_grpo_loss_zero_advantage_is_zero():
    loss, _ = grpo_loss_from_logprobs([-1.0, -2.0], [0.0, 0.0])
    assert loss == 0.0


def test_reward_stats():
    s = reward_stats([1.0, 0.0, 1.0])
    assert s["mean_reward"] == pytest.approx(2 / 3)
    assert s["frac_solved"] == pytest.approx(2 / 3)   # two perfect (1.0) of three


def test_reward_stats_partial_credit_not_solved():
    # No completion is perfect -> frac_solved must be 0, not 1 (the group-max trap).
    s = reward_stats([0.2, 0.4, 0.6])
    assert s["mean_reward"] == pytest.approx(0.4) and s["frac_solved"] == 0.0


def test_reward_stats_empty_is_zero_not_nan():
    assert reward_stats([]) == {"mean_reward": 0.0, "frac_solved": 0.0}


def test_compute_kl_penalty_schulman_zero_diff():
    # If policy matches reference, KL penalty must be 0.0
    from src.train.grpo import compute_kl_penalty
    logp = np.array([-1.5, -2.0, -0.5])
    kl = compute_kl_penalty(logp, logp, estimator="schulman")
    assert np.allclose(kl, 0.0, atol=1e-7)


def test_compute_kl_penalty_schulman_non_negative():
    # Schulman estimator exp(ref - pol) - (ref - pol) - 1 is >= 0 for all inputs
    from src.train.grpo import compute_kl_penalty
    pol = np.array([-1.0, -3.0, -0.5, -2.5])
    ref = np.array([-2.0, -1.0, -0.5, -4.0])
    kl = compute_kl_penalty(pol, ref, estimator="schulman")
    assert np.all(kl >= -1e-12)


def test_compute_kl_penalty_log_ratio():
    from src.train.grpo import compute_kl_penalty
    pol = np.array([-1.0, -2.0])
    ref = np.array([-1.5, -1.0])
    kl = compute_kl_penalty(pol, ref, estimator="log_ratio")
    # logp - ref_logp = [-1 - (-1.5), -2 - (-1)] = [0.5, -1.0]
    assert np.allclose(kl, [0.5, -1.0])


def test_grpo_loss_with_kl_penalty():
    from src.train.grpo import compute_kl_penalty, grpo_loss_from_logprobs
    logp = np.array([-1.0, -2.0, -0.5])
    adv = np.array([1.0, -1.0, 0.0])
    ref = np.array([-1.5, -1.5, -0.5])
    beta = 0.1

    kl = compute_kl_penalty(logp, ref, estimator="schulman")
    expected_pg = -1.0 / 3.0
    expected_loss = expected_pg + beta * float(np.mean(kl))

    loss, mabs = grpo_loss_from_logprobs(logp, adv, ref_logp=ref, beta=beta)
    assert np.isclose(loss, expected_loss)
    assert np.isclose(mabs, 2.0 / 3.0)


def test_advantage_and_kl_stats():
    from src.train.grpo import advantage_stats, kl_stats
    adv = np.array([-1.0, 0.0, 1.0])
    a_stats = advantage_stats(adv)
    assert np.isclose(a_stats["mean_adv"], 0.0)
    assert np.isclose(a_stats["mean_abs_adv"], 2.0 / 3.0)
    assert a_stats["min_adv"] == -1.0 and a_stats["max_adv"] == 1.0

    k_stats = kl_stats(adv, adv)
    assert np.isclose(k_stats["mean_kl"], 0.0)


# --------------------------------------------------------------------------- #
# P0.1 (#460): GSPO, DAPO dynamic sampling, Dr. GRPO, execution-gated rewards
# --------------------------------------------------------------------------- #
def test_gspo_sequence_ratios_analytical_and_length_invariant():
    from src.train.grpo import gspo_sequence_ratios

    # Hand-computed: (logp - old_logp) / len = [0.0, ln(2), -ln(2)] -> ratios = [1.0, 2.0, 0.5]
    ln2 = float(np.log(2.0))
    logp = np.array([-10.0, -10.0 + 4.0 * ln2, -10.0 - 8.0 * ln2])
    old_logp = np.array([-10.0, -10.0, -10.0])
    seq_lens = np.array([5, 4, 8])
    ratios = gspo_sequence_ratios(logp, old_logp, seq_lens)
    assert np.allclose(ratios, [1.0, 2.0, 0.5], rtol=1e-9)

    # Length invariance: scaling both delta and seq_len by 10 leaves sequence ratio unchanged
    ratios_scaled = gspo_sequence_ratios(
        old_logp + 10.0 * (logp - old_logp), old_logp, seq_lens * 10
    )
    assert np.allclose(ratios_scaled, ratios, rtol=1e-9)


def test_gspo_sequence_ratios_clamps_extreme_delta_and_zero_length():
    from src.train.grpo import gspo_sequence_ratios

    ratios = gspo_sequence_ratios([1000.0, -1000.0], [0.0, 0.0], [0.0, 1.0], max_log_ratio=10.0)
    assert np.all(np.isfinite(ratios))
    assert np.isclose(ratios[0], np.exp(10.0))
    assert np.isclose(ratios[1], np.exp(-10.0))


def test_gspo_loss_asymmetric_clip_higher_and_kl():
    from src.train.grpo import compute_kl_penalty, gspo_loss_from_logprobs

    # Construct exact ratios [1.25, 1.35, 0.70] with seq_len = [10, 10, 10]
    target_ratios = np.array([1.25, 1.35, 0.70])
    seq_lens = np.array([10.0, 10.0, 10.0])
    old_logp = np.array([-20.0, -20.0, -20.0])
    logp = old_logp + seq_lens * np.log(target_ratios)
    adv = np.array([1.0, 1.0, -1.0])

    # Default clip-higher bounds: eps_low=0.2 (0.8), eps_high=0.28 (1.28)
    # seq 0: ratio=1.25 (unclipped under 1.28!), adv=+1.0 -> surr = 1.25
    # seq 1: ratio=1.35 (clipped to 1.28), adv=+1.0 -> min(1.35, 1.28) = 1.28
    # seq 2: ratio=0.70 (clipped to 0.80), adv=-1.0 -> min(-0.70, -0.80) = -0.80
    # loss = -mean([1.25, 1.28, -0.80]) = -1.73 / 3
    loss, stats = gspo_loss_from_logprobs(logp, old_logp, adv, seq_lens)
    assert loss == pytest.approx(-(1.25 + 1.28 - 0.80) / 3.0, rel=1e-9)
    assert stats["clip_high_frac"] == pytest.approx(1.0 / 3.0)
    assert stats["clip_low_frac"] == pytest.approx(1.0 / 3.0)
    assert stats["clip_frac"] == pytest.approx(2.0 / 3.0)
    assert stats["mean_abs_adv"] == pytest.approx(1.0)

    # Symmetric eps_high=0.20 WOULD clip seq 0 (1.25 -> 1.20), proving clip-higher asymmetry
    loss_sym, stats_sym = gspo_loss_from_logprobs(
        logp, old_logp, adv, seq_lens, eps_low=0.2, eps_high=0.2
    )
    assert loss_sym == pytest.approx(-(1.20 + 1.20 - 0.80) / 3.0, rel=1e-9)
    assert stats_sym["clip_high_frac"] == pytest.approx(2.0 / 3.0)

    # With KL penalty
    ref_logp = old_logp - 0.5
    beta = 0.05
    expected_kl = float(np.mean(compute_kl_penalty(logp, ref_logp, estimator="schulman")))
    loss_kl, _ = gspo_loss_from_logprobs(
        logp, old_logp, adv, seq_lens, ref_logp=ref_logp, beta=beta
    )
    assert loss_kl == pytest.approx(loss + beta * expected_kl, rel=1e-9)


@pytest.mark.parametrize(
    "eps_low,eps_high",
    [(-0.1, 0.28), (1.0, 0.28), (1.2, 0.28), (0.2, -0.05), (float("nan"), 0.28), (0.2, float("nan"))],
)
def test_gspo_rejects_invalid_clip_bounds(eps_low, eps_high):
    from src.train.grpo import gspo_clip_stats, gspo_loss_from_logprobs

    with pytest.raises(ValueError):
        gspo_loss_from_logprobs([-1.0], [-1.0], [1.0], [4.0], eps_low=eps_low, eps_high=eps_high)
    with pytest.raises(ValueError):
        gspo_clip_stats([1.0], eps_low=eps_low, eps_high=eps_high)


def test_dapo_filter_zero_variance_groups_and_aligned_payloads():
    from src.train.grpo import filter_zero_variance_groups, is_zero_variance_group

    rewards = np.array([
        [1.0, 1.0, 1.0, 1.0],   # all-pass -> drop
        [0.0, 1.0, 0.0, 1.0],   # mixed -> keep
        [0.0, 0.0, 0.0, 0.0],   # all-fail -> drop
        [0.5, 0.5, 0.5, 0.5],   # constant partial -> drop
        [0.2, 0.8, 0.5, 1.0],   # mixed partial -> keep
    ])
    prompts = ["p0", "p1", "p2", "p3", "p4"]
    logp = np.arange(20, dtype=np.float64).reshape(5, 4)

    f_r, f_p, f_lp, stats = filter_zero_variance_groups(rewards, prompts, logp)
    assert f_r.shape == (2, 4)
    assert np.allclose(f_r, rewards[[1, 4]])
    assert f_p == ["p1", "p4"]
    assert np.allclose(f_lp, logp[[1, 4]])
    assert stats == {"n_total": 5, "n_kept": 2, "n_dropped": 3, "drop_frac": pytest.approx(0.6)}

    assert is_zero_variance_group([1.0, 1.0, 1.0]) is True
    assert is_zero_variance_group([0.0, 1.0, 0.0]) is False
    assert is_zero_variance_group([float("nan"), 1.0]) is True


def test_dapo_filter_all_zero_variance_returns_empty_cleanly():
    from src.train.grpo import filter_zero_variance_groups

    rewards = np.array([[1.0, 1.0], [0.0, 0.0]])
    f_r, stats = filter_zero_variance_groups(rewards)
    assert f_r.shape == (0, 2)
    assert stats == {"n_total": 2, "n_kept": 0, "n_dropped": 2, "drop_frac": 1.0}


def test_dr_grpo_removes_group_std_division_bias():
    # Two groups with different reward spreads: [0.0, 0.2] (small spread) vs [0.0, 1.0] (large spread)
    rewards = np.array([[0.0, 0.2], [0.0, 1.0]])
    adv_grpo = group_advantages(rewards, normalize_std=True)
    adv_dr = group_advantages(rewards, normalize_std=False)

    # Standard GRPO normalizes both groups to ~[-1, +1] despite 5x different reward gaps
    assert np.allclose(adv_grpo[0], adv_grpo[1], atol=1e-4)
    # Dr. GRPO preserves raw mean-centered differences: [-0.1, +0.1] and [-0.5, +0.5]
    assert np.allclose(adv_dr[0], [-0.1, 0.1], atol=1e-12)
    assert np.allclose(adv_dr[1], [-0.5, 0.5], atol=1e-12)


def test_execution_gated_reward_strictly_gates_static_lsp_signal():
    from src.train.grpo import execution_gated_reward

    # Rollouts:
    # 0: failed execution (0.0), perfect static/LSP (1.0) -> lint-clean trivial stub
    # 1: failed execution (0.0), messy static/LSP (-1.0)  -> failing attempt with lint errors
    # 2: passed execution (1.0), messy static/LSP (0.0)   -> passing but lint-dirty
    # 3: passed execution (1.0), clean static/LSP (1.0)   -> passing and lint-clean
    exec_r = np.array([0.0, 0.0, 1.0, 1.0])
    static_r = np.array([1.0, -1.0, 0.0, 1.0])

    gated = execution_gated_reward(exec_r, static_r, pass_threshold=1.0, static_weight=0.2)
    assert np.allclose(gated, [0.0, 0.0, 1.0, 1.2])
    # Both failing rollouts tie strictly at 0.0 (no lint-clean stub advantage)
    assert gated[0] == gated[1] == 0.0
    # Passing rollouts rank strictly by static cleanliness above any failing rollout
    assert gated[3] > gated[2] > gated[0]

    # Partial execution credit (< pass_threshold) also blocks static bonus; optional fail_reward overrides
    partial_gated = execution_gated_reward([0.5, 1.0], [1.0, 1.0], pass_threshold=1.0, static_weight=0.25)
    assert np.allclose(partial_gated, [0.5, 1.25])
    hard_gated = execution_gated_reward(
        [0.5, 1.0], [1.0, 1.0], pass_threshold=1.0, static_weight=0.25, fail_reward=0.0
    )
    assert np.allclose(hard_gated, [0.0, 1.25])

    with pytest.raises(ValueError):
        execution_gated_reward([1.0], [1.0], static_weight=-0.1)
    with pytest.raises(ValueError):
        execution_gated_reward([1.0], [1.0], static_weight=float("nan"))

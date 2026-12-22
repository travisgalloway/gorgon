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
    from src.train.grpo import (
        DEFAULT_GSPO_EPS_HIGH,
        DEFAULT_GSPO_EPS_LOW,
        compute_kl_penalty,
        gspo_loss_from_logprobs,
    )

    assert DEFAULT_GSPO_EPS_LOW == pytest.approx(3e-4)
    assert DEFAULT_GSPO_EPS_HIGH == pytest.approx(4e-4)

    # Construct exact ratios [1.00035, 1.00060, 0.99950] with seq_len = [10, 10, 10]
    target_ratios = np.array([1.00035, 1.00060, 0.99950])
    seq_lens = np.array([10.0, 10.0, 10.0])
    old_logp = np.array([-20.0, -20.0, -20.0])
    logp = old_logp + seq_lens * np.log(target_ratios)
    adv = np.array([1.0, 1.0, -1.0])

    # Default tight clip-higher bounds: eps_low=3e-4 (0.99970), eps_high=4e-4 (1.00040)
    # seq 0: ratio=1.00035 (unclipped under 1.00040!), adv=+1.0 -> surr = 1.00035
    # seq 1: ratio=1.00060 (clipped to 1.00040), adv=+1.0 -> min(1.00060, 1.00040) = 1.00040
    # seq 2: ratio=0.99950 (clipped to 0.99970), adv=-1.0 -> min(-0.99950, -0.99970) = -0.99970
    loss, stats = gspo_loss_from_logprobs(logp, old_logp, adv, seq_lens)
    assert loss == pytest.approx(-(1.00035 + 1.00040 - 0.99970) / 3.0, rel=1e-9)
    assert stats["clip_high_frac"] == pytest.approx(1.0 / 3.0)
    assert stats["clip_low_frac"] == pytest.approx(1.0 / 3.0)
    assert stats["clip_frac"] == pytest.approx(2.0 / 3.0)
    assert stats["mean_abs_adv"] == pytest.approx(1.0)

    # Symmetric eps_high=3e-4 WOULD clip seq 0 (1.00035 -> 1.00030), proving clip-higher asymmetry
    loss_sym, stats_sym = gspo_loss_from_logprobs(
        logp, old_logp, adv, seq_lens, eps_low=3e-4, eps_high=3e-4
    )
    assert loss_sym == pytest.approx(-(1.00030 + 1.00030 - 0.99970) / 3.0, rel=1e-9)
    assert stats_sym["clip_high_frac"] == pytest.approx(2.0 / 3.0)

    # Explicit custom wider bounds (e.g., 0.2 / 0.28) remain supported
    wide_ratios = np.array([1.25, 1.35, 0.70])
    wide_logp = old_logp + seq_lens * np.log(wide_ratios)
    loss_wide, stats_wide = gspo_loss_from_logprobs(
        wide_logp, old_logp, adv, seq_lens, eps_low=0.2, eps_high=0.28
    )
    assert loss_wide == pytest.approx(-(1.25 + 1.28 - 0.80) / 3.0, rel=1e-9)
    assert stats_wide["clip_frac"] == pytest.approx(2.0 / 3.0)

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


# --------------------------------------------------------------------------- #
# #488: SAPO soft gating, R3 rollout alignment, and train-vs-rollout KL
# --------------------------------------------------------------------------- #
def test_sapo_soft_gate_derivative_and_asymmetry():
    from src.train.grpo import sapo_soft_gate

    # Finite-difference derivative check at s = 1.0 must equal 1.0 for both signs
    eps = 1e-6
    adv = np.array([1.0, -1.0])
    df_at_1 = (
        sapo_soft_gate(np.array([1.0 + eps, 1.0 + eps]), adv, tau_pos=1.0, tau_neg=1.05)
        - sapo_soft_gate(np.array([1.0 - eps, 1.0 - eps]), adv, tau_pos=1.0, tau_neg=1.05)
    ) / (2.0 * eps)
    assert np.allclose(df_at_1, [1.0, 1.0], atol=1e-6)

    # Off-policy decay: equal deviation |s - 1| = 0.5 -> derivative in (0, 1),
    # and negative advantage (tau_neg=1.5 > tau_pos=1.0) decays strictly faster
    s_off = np.array([1.5, 1.5])
    df_off = (
        sapo_soft_gate(s_off + eps, adv, tau_pos=1.0, tau_neg=1.5)
        - sapo_soft_gate(s_off - eps, adv, tau_pos=1.0, tau_neg=1.5)
    ) / (2.0 * eps)
    assert np.all((df_off > 0.0) & (df_off < 1.0))
    assert df_off[1] < df_off[0]


def test_sapo_loss_matches_formula_and_kl():
    from src.train.grpo import compute_kl_penalty, sapo_loss_from_logprobs, sapo_soft_gate

    ratios = np.array([1.0, 1.2, 0.85])
    seq_lens = np.array([8.0, 10.0, 12.0])
    old_logp = np.array([-15.0, -18.0, -22.0])
    logp = old_logp + seq_lens * np.log(ratios)
    adv = np.array([1.0, 0.5, -1.5])

    gate = sapo_soft_gate(ratios, adv, tau_pos=1.0, tau_neg=1.05)
    expected_pg = float(-np.mean(gate * adv))
    loss, stats = sapo_loss_from_logprobs(logp, old_logp, adv, seq_lens)
    assert loss == pytest.approx(expected_pg, rel=1e-9)
    assert 0.0 < stats["mean_gate_weight"] <= 1.0

    ref_logp = old_logp - 0.25
    beta = 0.04
    expected_kl = float(np.mean(compute_kl_penalty(logp, ref_logp, estimator="schulman")))
    loss_kl, _ = sapo_loss_from_logprobs(logp, old_logp, adv, seq_lens, ref_logp=ref_logp, beta=beta)
    assert loss_kl == pytest.approx(expected_pg + beta * expected_kl, rel=1e-9)

    empty_loss, empty_stats = sapo_loss_from_logprobs([], [], [], [])
    assert empty_loss == 0.0
    assert empty_stats["mean_gate_weight"] == 1.0


@pytest.mark.parametrize(
    "tau_pos,tau_neg",
    [(0.0, 1.05), (-1.0, 1.05), (1.0, 0.0), (1.0, -0.5), (float("nan"), 1.05), (1.0, float("inf"))],
)
def test_sapo_rejects_invalid_temperatures(tau_pos, tau_neg):
    from src.train.grpo import sapo_loss_from_logprobs, sapo_soft_gate

    with pytest.raises(ValueError):
        sapo_soft_gate([1.0], [1.0], tau_pos=tau_pos, tau_neg=tau_neg)
    with pytest.raises(ValueError):
        sapo_loss_from_logprobs([-1.0], [-1.0], [1.0], [4.0], tau_pos=tau_pos, tau_neg=tau_neg)


def test_align_rollout_routing_for_training():
    from src.train.grpo import align_rollout_routing_for_training

    B, L_p, k = 3, 4, 2
    prefill_l0 = np.tile(np.array([[0, 2]], dtype=np.int32), (B, L_p, 1))
    step1_l0 = np.tile(np.array([1, 3], dtype=np.int32), (B, 1))
    step2_l0 = np.tile(np.array([0, 3], dtype=np.int32), (B, 1))

    # Exact fit + right-padding to seq_len=8 (prefill 4 + 2 steps = 6 -> 2 pad positions)
    aligned = align_rollout_routing_for_training([[prefill_l0, step1_l0, step2_l0]], seq_len=8, top_k=k)
    assert len(aligned) == 1
    assert aligned[0].shape == (B, 8, k)
    assert aligned[0].dtype == np.int32
    assert np.array_equal(aligned[0][:, :4, :], prefill_l0)
    assert np.array_equal(aligned[0][:, 4, :], step1_l0)
    assert np.array_equal(aligned[0][:, 5, :], step2_l0)
    assert np.array_equal(aligned[0][:, 6:, :], np.broadcast_to([0, 1], (B, 2, k)))

    # Truncation when recording is longer than seq_len
    trimmed = align_rollout_routing_for_training([[prefill_l0, step1_l0, step2_l0]], seq_len=5, top_k=k)
    assert trimmed[0].shape == (B, 5, k)
    assert np.array_equal(trimmed[0][:, 4, :], step1_l0)

    with pytest.raises(ValueError):
        align_rollout_routing_for_training([[]], seq_len=4, top_k=2)
    with pytest.raises(ValueError):
        align_rollout_routing_for_training([[prefill_l0]], seq_len=0, top_k=2)


def test_train_rollout_kl_stats():
    from src.train.grpo import train_rollout_kl_stats

    lp = np.array([-4.0, -5.5, -3.2])
    same = train_rollout_kl_stats(lp, lp)
    assert same["train_rollout_kl_mean"] == pytest.approx(0.0, abs=1e-12)
    assert same["train_rollout_kl_max"] == pytest.approx(0.0, abs=1e-12)
    assert same["train_rollout_log_ratio_abs_mean"] == pytest.approx(0.0, abs=1e-12)

    drifted = train_rollout_kl_stats(lp + np.array([0.2, -0.3, 0.1]), lp)
    assert drifted["train_rollout_kl_mean"] > 0.0
    assert drifted["train_rollout_kl_max"] >= drifted["train_rollout_kl_mean"]
    assert drifted["train_rollout_log_ratio_abs_mean"] == pytest.approx(0.2, rel=1e-9)

    empty = train_rollout_kl_stats([], [])
    assert empty["train_rollout_kl_mean"] == 0.0


# --------------------------------------------------------------------------- #
# #533: Truncated Importance Sampling (TIS) & MoE Router-Agreement Telemetry
# --------------------------------------------------------------------------- #
def test_tis_weights_truncation_ess_and_on_policy_identity():
    from src.train.grpo import (
        DEFAULT_TIS_CAP,
        grpo_loss_from_logprobs,
        gspo_loss_from_logprobs,
        sapo_loss_from_logprobs,
        tis_importance_weights,
        tis_stats,
        tis_weighted_loss_from_logprobs,
    )

    assert DEFAULT_TIS_CAP == pytest.approx(2.0)

    # Hand-computed ratios: [0.5, 1.0, 2.5, 4.0] with tis_cap = 2.0
    # -> truncated weights = [0.5, 1.0, 2.0, 2.0]
    # sum_w = 5.5, sum_w2 = 0.25 + 1.0 + 4.0 + 4.0 = 9.25 -> ESS = 30.25 / 9.25
    target_ratios = np.array([0.5, 1.0, 2.5, 4.0])
    seq_lens = np.array([4.0, 6.0, 8.0, 10.0])
    old_logp = np.array([-8.0, -12.0, -16.0, -20.0])
    logp = old_logp + seq_lens * np.log(target_ratios)

    w = tis_importance_weights(logp, old_logp, seq_lens, tis_cap=2.0)
    assert np.allclose(w, [0.5, 1.0, 2.0, 2.0], rtol=1e-9)

    st = tis_stats(logp, old_logp, seq_lens, tis_cap=2.0)
    assert st["tis_mean_weight"] == pytest.approx(5.5 / 4.0, rel=1e-9)
    assert st["tis_max_weight"] == pytest.approx(2.0, rel=1e-9)
    assert st["tis_trunc_frac"] == pytest.approx(0.5, rel=1e-9)
    assert st["tis_ess"] == pytest.approx(30.25 / 9.25, rel=1e-9)

    # On-policy (logp == old_logp): weights == 1.0, trunc_frac == 0.0, ESS == N,
    # and TIS-weighted losses match unweighted GRPO/GSPO/SAPO identically.
    adv = np.array([1.0, -0.5, 0.25, -0.75])
    w_on = tis_importance_weights(old_logp, old_logp, seq_lens, tis_cap=2.0)
    assert np.allclose(w_on, 1.0)
    st_on = tis_stats(old_logp, old_logp, seq_lens, tis_cap=2.0)
    assert st_on["tis_trunc_frac"] == 0.0
    assert st_on["tis_ess"] == pytest.approx(4.0)

    grpo_base, _ = grpo_loss_from_logprobs(old_logp, adv)
    grpo_tis, _ = tis_weighted_loss_from_logprobs(old_logp, old_logp, adv, seq_lens, mode="grpo")
    assert grpo_tis == pytest.approx(grpo_base, rel=1e-9)

    gspo_base, _ = gspo_loss_from_logprobs(old_logp, old_logp, adv, seq_lens)
    gspo_tis, _ = tis_weighted_loss_from_logprobs(old_logp, old_logp, adv, seq_lens, mode="gspo")
    assert gspo_tis == pytest.approx(gspo_base, rel=1e-9)

    sapo_base, _ = sapo_loss_from_logprobs(old_logp, old_logp, adv, seq_lens)
    sapo_tis, _ = tis_weighted_loss_from_logprobs(old_logp, old_logp, adv, seq_lens, mode="sapo")
    assert sapo_tis == pytest.approx(sapo_base, rel=1e-9)

    # Off-policy GRPO hand-computed: -mean([0.5*1*(-8+4*ln(0.5)), ...])
    expected_off = float(-np.mean(w * adv * logp))
    off_loss, off_stats = tis_weighted_loss_from_logprobs(
        logp, old_logp, adv, seq_lens, tis_cap=2.0, mode="grpo"
    )
    assert off_loss == pytest.approx(expected_off, rel=1e-9)
    assert off_stats["tis_trunc_frac"] == pytest.approx(0.5)

    # Empty input is safe
    empty_loss, empty_stats = tis_weighted_loss_from_logprobs([], [], [], [])
    assert empty_loss == 0.0
    assert empty_stats["tis_trunc_frac"] == 0.0


@pytest.mark.parametrize("bad_cap", [0.0, -1.0, float("nan"), float("inf"), True])
def test_tis_rejects_invalid_cap(bad_cap):
    from src.train.grpo import (
        tis_importance_weights,
        tis_stats,
        tis_weighted_loss_from_logprobs,
    )

    with pytest.raises(ValueError, match="tis_cap"):
        tis_importance_weights([-1.0], [-1.0], [4.0], tis_cap=bad_cap)
    with pytest.raises(ValueError, match="tis_cap"):
        tis_stats([-1.0], [-1.0], [4.0], tis_cap=bad_cap)
    with pytest.raises(ValueError, match="tis_cap"):
        tis_weighted_loss_from_logprobs([-1.0], [-1.0], [1.0], [4.0], tis_cap=bad_cap)


def test_router_agreement_stats_exact_partial_disjoint_masked_and_empty():
    from src.train.grpo import router_agreement_stats

    # Layer 0: 2 tokens in batch (1, 2, 2):
    # token 0: rollout [0, 1] vs train [1, 0] -> same set (reordered) -> 100% overlap, exact match
    # token 1: rollout [0, 1] vs train [1, 2] -> 1/2 overlap (50%), not exact match
    r_l0 = np.array([[[0, 1], [0, 1]]], dtype=np.int32)
    t_l0 = np.array([[[1, 0], [1, 2]]], dtype=np.int32)
    # Layer 1:
    # token 0: rollout [2, 3] vs train [0, 1] -> 0/2 overlap (0%)
    # token 1: rollout [2, 3] vs train [2, 3] -> 2/2 overlap (100%), exact match
    r_l1 = np.array([[[2, 3], [2, 3]]], dtype=np.int32)
    t_l1 = np.array([[[0, 1], [2, 3]]], dtype=np.int32)

    all_stats = router_agreement_stats([r_l0, r_l1], [t_l0, t_l1])
    assert all_stats["router_agreement_per_layer"] == [pytest.approx(75.0), pytest.approx(50.0)]
    assert all_stats["router_agreement_pct"] == pytest.approx(62.5)
    assert all_stats["router_exact_match_pct"] == pytest.approx(50.0)
    assert all_stats["router_n_tokens"] == 2

    # Masking out token 1 leaves only token 0: layer 0 = 100%, layer 1 = 0% -> mean 50%
    mask_t0 = np.array([[1.0, 0.0]], dtype=np.float32)
    masked_stats = router_agreement_stats([r_l0, r_l1], [t_l0, t_l1], mask=mask_t0)
    assert masked_stats["router_agreement_per_layer"] == [pytest.approx(100.0), pytest.approx(0.0)]
    assert masked_stats["router_agreement_pct"] == pytest.approx(50.0)
    assert masked_stats["router_exact_match_pct"] == pytest.approx(50.0)
    assert masked_stats["router_n_tokens"] == 1

    # All-zero mask returns 0.0 cleanly (no NaN)
    zero_mask = np.zeros((1, 2), dtype=np.float32)
    empty_stats = router_agreement_stats([r_l0, r_l1], [t_l0, t_l1], mask=zero_mask)
    assert empty_stats["router_agreement_pct"] == 0.0
    assert empty_stats["router_exact_match_pct"] == 0.0
    assert empty_stats["router_n_tokens"] == 0

    # Validation errors on mismatched layer count, shape, or mask shape
    with pytest.raises(ValueError, match="layers"):
        router_agreement_stats([r_l0], [t_l0, t_l1])
    with pytest.raises(ValueError, match="shape mismatch"):
        router_agreement_stats([r_l0], [t_l0[:, :1, :]])
    with pytest.raises(ValueError, match="mask shape"):
        router_agreement_stats([r_l0], [t_l0], mask=np.ones((2, 2)))


def test_tis_hypothesis_invariants():
    """Property-based fuzzing of TIS weights and Kish ESS across extreme logp diffs and caps."""
    from hypothesis import given, settings
    from hypothesis import strategies as st
    from src.train.grpo import tis_importance_weights, tis_stats

    @settings(max_examples=80, deadline=None)
    @given(
        n=st.integers(min_value=1, max_value=32),
        data=st.data(),
        tis_cap=st.one_of(
            st.floats(min_value=1e-6, max_value=1e6, allow_nan=False, allow_infinity=False),
            st.sampled_from([1e-200, 1e-100, 0.5, 1.0, 2.0, 1e12]),
        ),
    )
    def _check(n, data, tis_cap):
        logp = np.array(
            data.draw(
                st.lists(
                    st.floats(min_value=-1000.0, max_value=1000.0, allow_nan=False, allow_infinity=False),
                    min_size=n,
                    max_size=n,
                )
            ),
            dtype=np.float64,
        )
        old_logp = np.array(
            data.draw(
                st.lists(
                    st.floats(min_value=-1000.0, max_value=1000.0, allow_nan=False, allow_infinity=False),
                    min_size=n,
                    max_size=n,
                )
            ),
            dtype=np.float64,
        )
        seq_lens = np.array(
            data.draw(
                st.lists(
                    st.floats(min_value=0.0, max_value=2048.0, allow_nan=False, allow_infinity=False),
                    min_size=n,
                    max_size=n,
                )
            ),
            dtype=np.float64,
        )

        weights = tis_importance_weights(logp, old_logp, seq_lens, tis_cap=tis_cap)
        stats = tis_stats(logp, old_logp, seq_lens, tis_cap=tis_cap)

        assert weights.shape == (n,)
        assert np.all(np.isfinite(weights))
        assert np.all(weights > 0.0)
        assert np.all(weights <= tis_cap)
        assert np.isfinite(stats["tis_mean_weight"]) and stats["tis_mean_weight"] > 0.0
        assert np.isfinite(stats["tis_max_weight"]) and stats["tis_max_weight"] <= tis_cap
        assert 0.0 <= stats["tis_trunc_frac"] <= 1.0
        assert np.isfinite(stats["tis_ess"])
        assert 1.0 <= stats["tis_ess"] <= float(n)

    _check()


def test_greso_prompt_filter_skips_zero_variance_and_probes() -> None:
    """GRESO skips repeated zero-variance prompts pre-rollout and records probe/skip telemetry (#576)."""
    from src.train.grpo import GresoPromptFilter

    filt = GresoPromptFilter(zero_var_streak_threshold=2, probe_rate=0.0, seed=42)
    assert filt.should_skip("p_easy") is False
    filt.record("p_easy", [1.0, 1.0, 1.0, 1.0])
    assert filt.should_skip("p_easy") is False
    filt.record("p_easy", [1.0, 1.0, 1.0, 1.0])
    assert filt.should_skip("p_easy") is True
    assert filt.telemetry()["greso_skipped"] == 1

    # Non-zero variance resets streak
    filt.record("p_easy", [1.0, 0.0, 1.0, 0.0])
    assert filt.should_skip("p_easy") is False

    # probe_rate=1.0 always probes instead of skipping
    probe_filt = GresoPromptFilter(zero_var_streak_threshold=1, probe_rate=1.0, seed=0)
    probe_filt.record("p_hard", [0.0, 0.0, 0.0, 0.0])
    assert probe_filt.should_skip("p_hard") is False
    assert probe_filt.telemetry()["greso_probed"] == 1


def test_ar3po_adaptive_group_sizing_and_verified_replay_buffer() -> None:
    """AR3PO scales group size by prompt uncertainty and backfills all-fail groups from verified replay (#576)."""
    from src.train.grpo import Ar3poController, VerifiedRolloutReplayBuffer, group_advantages

    ctrl = Ar3poController(k_min=4, k_max=16, default_k=8)
    assert ctrl.group_size_for("unseen") == 8
    ctrl.record("p_certain", [1.0, 1.0, 1.0, 1.0])
    assert ctrl.group_size_for("p_certain") == 4
    ctrl.record("p_uncertain", [1.0, 0.0, 1.0, 0.0])
    assert ctrl.group_size_for("p_uncertain") == 16

    buf = VerifiedRolloutReplayBuffer(max_per_prompt=2)
    assert buf.add("p1", ([1, 2], [3, 4]), reward=0.0) is False
    assert buf.add("p1", ([1, 2], [9, 9]), reward=1.0, rollout_logp=-1.5) is True

    fresh_rollouts = [([1, 2], [5]), ([1, 2], [6]), ([1, 2], [7]), ([1, 2], [8])]
    fresh_rewards = np.array([0.0, 0.0, 0.0, 0.0])
    fresh_logp = np.array([-2.0, -2.1, -2.2, -2.3], dtype=np.float32)

    out_r, out_rew, out_lp, hit = buf.backfill_all_fail_group("p1", fresh_rollouts, fresh_rewards, fresh_logp)
    assert hit is True
    assert buf.telemetry()["ar3po_replay_hits"] == 1
    assert out_r[-1] == ([1, 2], [9, 9])
    assert out_rew[-1] == 1.0
    assert out_lp is not None and np.isclose(out_lp[-1], -1.5)
    # Non-zero advantage variance restored!
    adv = group_advantages([out_rew], normalize_std=False)[0]
    assert np.any(np.abs(adv) > 0.0)


def test_dr_grpo_length_unbiased_loss_and_progressive_length_curriculum() -> None:
    """Dr. GRPO normalizes by fixed max_new_tokens without std division; curriculum advances 2k->4k->8k->16k (#576)."""
    from src.train.grpo import (
        ProgressiveLengthCurriculum,
        dr_grpo_length_unbiased_loss,
        parse_progressive_length_spec,
    )

    # Two rollouts of different lengths (2 tokens vs 4 tokens) with identical per-token logp
    token_logp = np.array(
        [[-1.0, -1.0, 0.0, 0.0], [-1.0, -1.0, -1.0, -1.0]],
        dtype=np.float64,
    )
    mask = np.array([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]], dtype=np.float64)
    rewards = np.array([1.0, 0.0], dtype=np.float64)  # adv = [+0.5, -0.5] (no std div)

    loss_2k, mean_abs_adv = dr_grpo_length_unbiased_loss(
        token_logp, mask, rewards, max_new_tokens=2048
    )
    loss_4k, _ = dr_grpo_length_unbiased_loss(
        token_logp, mask, rewards, max_new_tokens=4096
    )
    assert np.isclose(mean_abs_adv, 0.5)
    # Doubling fixed denominator halves the magnitude exactly
    assert np.isclose(loss_2k, 2.0 * loss_4k, rtol=1e-12)

    stages = parse_progressive_length_spec("2048,4096,8192,16384")
    cur = ProgressiveLengthCurriculum(stages, step_boundaries=(100, 200, 300))
    assert cur.max_new_tokens_at(0) == 2048
    assert cur.max_new_tokens_at(99) == 2048
    assert cur.max_new_tokens_at(100) == 4096
    assert cur.max_new_tokens_at(200) == 8192
    assert cur.max_new_tokens_at(300) == 16384
    assert cur.max_new_tokens_at(999) == 16384

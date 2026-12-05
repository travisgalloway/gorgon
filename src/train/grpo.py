"""GRPO / GSPO / DAPO math (portable numpy — above the seam, no backend).

Group Relative Policy Optimization (Shao et al.) replaces PPO's learned value baseline with
a **group baseline**: sample K completions per prompt, score each with a verifier
(`train/verifiers/`), and standardize the rewards *within the group* to advantages.
P0.1 (#460) extends this module with:
- **GSPO** sequence-level length-normalized geometric mean importance ratios and asymmetric
  `clip-higher` clipping (`arXiv:2507.18071`).
- **DAPO** zero-variance group filtering (drop all-pass / all-fail groups) and optional
  **Dr. GRPO** std-bias removal (`arXiv:2607.00152`).
- **Execution-gated static/LSP rewards** so static penalties or bonuses never leak into
  functionally failing rollouts.

The numeric core lives here so it is unit-testable anywhere; the CUDA and MLX GRPO/GSPO
steps (`src/model/cuda_train_step.py`, `src/model/mlx_train_step.py`) mirror the same loss
on their autodiff graphs.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def group_advantages(rewards: np.ndarray, eps: float = 1e-6, *,
                     normalize_std: bool = True) -> np.ndarray:
    """Compute within-group advantages from rewards.

    `rewards` (..., K) -> advantages (..., K):
    - `normalize_std=True` (default GRPO): `(r - mean_g) / (std_g + eps)`.
      A group whose rewards are all equal (e.g. all-correct or all-wrong) yields ~0 advantage.
    - `normalize_std=False` (Dr. GRPO): `r - mean_g`, removing group-std division bias on
      variable-length code rollouts.
    """
    r = np.asarray(rewards, dtype=np.float64)
    mean = r.mean(axis=-1, keepdims=True)
    if not normalize_std:
        return r - mean
    std = r.std(axis=-1, keepdims=True)
    return (r - mean) / (std + eps)


def nonzero_variance_group_mask(rewards: np.ndarray, *, atol: float = 1e-8) -> np.ndarray:
    """Return boolean mask `(n_groups,)` identifying groups with nonzero reward spread.

    Groups where `max(r) - min(r) <= atol` (all-pass, all-fail, or identical partial credit)
    are marked `False` for DAPO dynamic sampling.
    """
    r = np.asarray(rewards, dtype=np.float64)
    if r.ndim == 1:
        r = r[None, :]
    if r.ndim != 2:
        raise ValueError(f"rewards must be 1D (K,) or 2D (n_groups, K); got shape {r.shape}")
    if r.shape[0] == 0 or r.shape[1] <= 1:
        return np.zeros((r.shape[0],), dtype=bool)
    spread = np.max(r, axis=-1) - np.min(r, axis=-1)
    return spread > atol


def is_zero_variance_group(rewards: np.ndarray, *, atol: float = 1e-8) -> bool:
    """Return True if a single rollout group has zero or non-finite reward spread."""
    r = np.asarray(rewards, dtype=np.float64).reshape(-1)
    if r.size <= 1:
        return True
    return not bool((np.max(r) - np.min(r)) > atol)


def filter_zero_variance_groups(rewards: np.ndarray, *aligned, atol: float = 1e-8) -> tuple:
    """DAPO dynamic sampling: drop zero-variance rollout groups before gradient updates.

    Accepts 2D `rewards` of shape `(n_groups, K)` (or 1D `(K,)` treated as 1 group) plus
    zero or more group-aligned arrays/sequences of length `n_groups`.
    Returns `(filtered_rewards, *filtered_aligned, stats)` where `stats` reports
    `n_total`, `n_kept`, `n_dropped`, and `drop_frac`.
    """
    r = np.asarray(rewards, dtype=np.float64)
    if r.ndim == 1:
        r = r[None, :]
    if r.ndim != 2:
        raise ValueError(f"rewards must be 1D (K,) or 2D (n_groups, K); got shape {r.shape}")
    n_total = r.shape[0]
    for idx, item in enumerate(aligned):
        if len(item) != n_total:
            raise ValueError(
                f"aligned argument {idx} has length {len(item)}, expected {n_total}"
            )
    mask = nonzero_variance_group_mask(r, atol=atol)
    filtered_r = r[mask]
    filtered_aligned = [
        item[mask] if isinstance(item, np.ndarray) else [x for x, keep in zip(item, mask) if keep]
        for item in aligned
    ]
    n_kept = int(mask.sum())
    n_dropped = n_total - n_kept
    stats = {
        "n_total": n_total,
        "n_kept": n_kept,
        "n_dropped": n_dropped,
        "drop_frac": float(n_dropped / n_total) if n_total > 0 else 0.0,
    }
    return (filtered_r, *filtered_aligned, stats)


def _validate_gspo_bounds(eps_low: float, eps_high: float) -> None:
    if not (0.0 <= eps_low < 1.0):
        raise ValueError(f"eps_low must be in [0.0, 1.0); got {eps_low}")
    if not (eps_high >= 0.0):
        raise ValueError(f"eps_high must be >= 0.0; got {eps_high}")


def gspo_sequence_ratios(logp: np.ndarray, old_logp: np.ndarray, seq_lens: np.ndarray, *,
                         max_log_ratio: float = 20.0) -> np.ndarray:
    """Compute GSPO sequence-level length-normalized geometric mean importance ratios.

    `s_i(theta) = exp((logp_i - old_logp_i) / max(|y_i|, 1))`
    with log-ratio clamped to `[-max_log_ratio, max_log_ratio]` to prevent exp overflow.
    """
    lp = np.asarray(logp, dtype=np.float64)
    old_lp = np.asarray(old_logp, dtype=np.float64)
    lens = np.maximum(np.asarray(seq_lens, dtype=np.float64), 1.0)
    log_ratio = np.clip((lp - old_lp) / lens, -max_log_ratio, max_log_ratio)
    return np.exp(log_ratio)


def gspo_clip_stats(ratios: np.ndarray, *,
                    eps_low: float = 0.2, eps_high: float = 0.28) -> dict:
    """Clipping diagnostics for GSPO sequence importance ratios."""
    _validate_gspo_bounds(eps_low, eps_high)
    r = np.asarray(ratios, dtype=np.float64)
    if r.size == 0:
        return {
            "mean_ratio": 1.0,
            "min_ratio": 1.0,
            "max_ratio": 1.0,
            "clip_low_frac": 0.0,
            "clip_high_frac": 0.0,
            "clip_frac": 0.0,
        }
    low = r < (1.0 - eps_low)
    high = r > (1.0 + eps_high)
    return {
        "mean_ratio": float(r.mean()),
        "min_ratio": float(r.min()),
        "max_ratio": float(r.max()),
        "clip_low_frac": float(np.mean(low)),
        "clip_high_frac": float(np.mean(high)),
        "clip_frac": float(np.mean(low | high)),
    }


def gspo_loss_from_logprobs(logp: np.ndarray, old_logp: np.ndarray,
                            advantages: np.ndarray, seq_lens: np.ndarray, *,
                            eps_low: float = 0.2, eps_high: float = 0.28,
                            ref_logp: Optional[np.ndarray] = None,
                            beta: float = 0.0,
                            kl_estimator: str = "schulman",
                            max_log_ratio: float = 20.0) -> Tuple[float, dict]:
    """GSPO sequence-level clipped surrogate loss with asymmetric `clip-higher` bounds.

    Computes:
        s_i = exp((logp_i - old_logp_i) / max(|y_i|, 1))
        s_clip_i = clip(s_i, 1 - eps_low, 1 + eps_high)
        L = -mean(min(s_i * adv_i, s_clip_i * adv_i)) + beta * mean(KL(logp || ref_logp))

    Returns `(loss, stats)` where `stats` includes `mean_abs_adv` and `gspo_clip_stats`.
    """
    _validate_gspo_bounds(eps_low, eps_high)
    adv = np.asarray(advantages, dtype=np.float64)
    if adv.size == 0:
        return 0.0, {"mean_abs_adv": 0.0, **gspo_clip_stats(np.empty(0), eps_low=eps_low, eps_high=eps_high)}
    ratios = gspo_sequence_ratios(logp, old_logp, seq_lens, max_log_ratio=max_log_ratio)
    clipped = np.clip(ratios, 1.0 - eps_low, 1.0 + eps_high)
    surr = np.minimum(ratios * adv, clipped * adv)
    pg_loss = float(-np.mean(surr))
    if ref_logp is not None and beta > 0.0:
        kl = compute_kl_penalty(logp, ref_logp, estimator=kl_estimator)
        loss = pg_loss + float(beta * np.mean(kl))
    else:
        loss = pg_loss
    stats = {
        "mean_abs_adv": float(np.mean(np.abs(adv))),
        **gspo_clip_stats(ratios, eps_low=eps_low, eps_high=eps_high),
    }
    return loss, stats


def execution_gated_reward(exec_reward: np.ndarray | float,
                           static_reward: np.ndarray | float, *,
                           pass_threshold: float = 1.0,
                           static_weight: float = 0.2,
                           fail_reward: Optional[float] = None) -> np.ndarray:
    """Strictly gate static/LSP/linter rewards behind functional execution pass/fail.

    - When `exec_reward >= pass_threshold`: returns `exec_reward + static_weight * static_reward`.
    - When `exec_reward < pass_threshold`: zeroes all static reward/penalty contribution and
      returns `fail_reward` (if specified) or `exec_reward`.

    Prevents static cleanliness bonuses or lint penalties from inducing short, trivial,
    lint-clean degeneration on failing solutions.
    """
    if not (static_weight >= 0.0):
        raise ValueError(f"static_weight must be >= 0.0; got {static_weight}")
    exec_arr = np.asarray(exec_reward, dtype=np.float64)
    static_arr = np.asarray(static_reward, dtype=np.float64)
    passed = exec_arr >= pass_threshold
    if fail_reward is None:
        fail_val = exec_arr
    else:
        fail_val = np.full(np.broadcast_shapes(exec_arr.shape, static_arr.shape),
                           float(fail_reward), dtype=np.float64)
    return np.where(passed, exec_arr + static_weight * static_arr, fail_val)


def compute_kl_penalty(logp: np.ndarray, ref_logp: np.ndarray,
                       estimator: str = "schulman") -> np.ndarray:
    """Compute per-sequence KL penalty D_KL(policy || ref).

    Estimators:
    - 'schulman' (default; DeepSeek-R1 / Open-R1 unbiased non-negative estimator):
        diff = ref_logp - logp
        kl = exp(diff) - diff - 1
    - 'log_ratio' / 'k1':
        kl = logp - ref_logp
    """
    lp = np.asarray(logp, dtype=np.float64)
    ref_lp = np.asarray(ref_logp, dtype=np.float64)
    diff = ref_lp - lp
    if estimator == "schulman":
        # exp(ref - pol) - (ref - pol) - 1 >= 0
        clipped = np.clip(diff, -50.0, 50.0)
        return np.exp(clipped) - diff - 1.0
    elif estimator in ("log_ratio", "k1"):
        return -diff
    else:
        raise ValueError(f"unknown KL estimator {estimator!r}; expected 'schulman' or 'log_ratio'")


def grpo_loss_from_logprobs(logp: np.ndarray, advantages: np.ndarray,
                            ref_logp: Optional[np.ndarray] = None,
                            beta: float = 0.0,
                            *,
                            kl_estimator: str = "schulman") -> Tuple[float, float]:
    """GRPO policy-gradient loss `-mean(advantage * logp) + beta * kl` + the mean |advantage| diagnostic.

    `logp` and `advantages` are the same shape (per-sample sequence log-prob and its
    group-standardized advantage). If `ref_logp` is provided and `beta > 0.0`, regularizes policy
    drift away from the reference model via KL penalty. Returns `(loss, mean_abs_advantage)`.
    """
    logp = np.asarray(logp, dtype=np.float64)
    adv = np.asarray(advantages, dtype=np.float64)
    pg_loss = float(-np.mean(adv * logp))
    if ref_logp is not None and beta > 0.0:
        kl = compute_kl_penalty(logp, ref_logp, estimator=kl_estimator)
        loss = pg_loss + float(beta * np.mean(kl))
    else:
        loss = pg_loss
    return loss, float(np.mean(np.abs(adv)))


def advantage_stats(advantages: np.ndarray) -> dict:
    """Group advantage diagnostics for logging and stability monitoring.

    Reports mean advantage (centered near 0), mean absolute advantage,
    standard deviation, and min/max bounds.
    """
    adv = np.asarray(advantages, dtype=np.float64)
    if adv.size == 0:
        return {"mean_adv": 0.0, "mean_abs_adv": 0.0, "std_adv": 0.0, "min_adv": 0.0, "max_adv": 0.0}
    return {
        "mean_adv": float(adv.mean()),
        "mean_abs_adv": float(np.mean(np.abs(adv))),
        "std_adv": float(adv.std()),
        "min_adv": float(adv.min()),
        "max_adv": float(adv.max()),
    }


def kl_stats(logp: np.ndarray, ref_logp: np.ndarray,
             estimator: str = "schulman") -> dict:
    """KL penalty diagnostics for monitoring policy drift against the reference model."""
    kl = compute_kl_penalty(logp, ref_logp, estimator=estimator)
    if kl.size == 0:
        return {"mean_kl": 0.0, "max_kl": 0.0, "min_kl": 0.0}
    return {
        "mean_kl": float(kl.mean()),
        "max_kl": float(kl.max()),
        "min_kl": float(kl.min()),
    }


def reward_stats(rewards: np.ndarray) -> dict:
    """Run diagnostics for logging: mean reward and fraction *fully solved* (reward >= 1.0,
    i.e. a perfect score — not merely the group max, so partial-credit groups with no
    perfect solution report 0, not 1). Empty input yields zeros, not NaN."""
    r = np.asarray(rewards, dtype=np.float64)
    if r.size == 0:
        return {"mean_reward": 0.0, "frac_solved": 0.0}
    return {"mean_reward": float(r.mean()), "frac_solved": float(np.mean(r >= 1.0))}

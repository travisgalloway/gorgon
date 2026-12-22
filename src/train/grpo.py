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

from typing import Optional, Sequence, Tuple

import numpy as np

DEFAULT_GSPO_EPS_LOW: float = 3e-4
DEFAULT_GSPO_EPS_HIGH: float = 4e-4
DEFAULT_SAPO_TAU_POS: float = 1.0
DEFAULT_SAPO_TAU_NEG: float = 1.05
DEFAULT_TIS_CAP: float = 2.0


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
    if not (np.isfinite(eps_low) and 0.0 <= eps_low < 1.0):
        raise ValueError(f"eps_low must be finite and in [0.0, 1.0); got {eps_low}")
    if not (np.isfinite(eps_high) and eps_high >= 0.0):
        raise ValueError(f"eps_high must be finite and >= 0.0; got {eps_high}")


def _validate_sapo_temps(tau_pos: float, tau_neg: float) -> None:
    if not (np.isfinite(tau_pos) and tau_pos > 0.0):
        raise ValueError(f"tau_pos must be finite and > 0.0; got {tau_pos}")
    if not (np.isfinite(tau_neg) and tau_neg > 0.0):
        raise ValueError(f"tau_neg must be finite and > 0.0; got {tau_neg}")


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
                    eps_low: float = DEFAULT_GSPO_EPS_LOW,
                    eps_high: float = DEFAULT_GSPO_EPS_HIGH) -> dict:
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
                            eps_low: float = DEFAULT_GSPO_EPS_LOW,
                            eps_high: float = DEFAULT_GSPO_EPS_HIGH,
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


def sapo_soft_gate(ratios: np.ndarray, advantages: np.ndarray, *,
                   tau_pos: float = DEFAULT_SAPO_TAU_POS,
                   tau_neg: float = DEFAULT_SAPO_TAU_NEG) -> np.ndarray:
    """Compute SAPO smooth asymmetric soft gate f(s_i; tau_i) = (4 / tau_i) * sigmoid(tau_i * (s_i - 1)).

    Uses `tau_pos` when `advantage > 0` and `tau_neg` when `advantage <= 0` (arXiv:2511.20347).
    Its derivative df/ds = 4 * sigmoid(u) * (1 - sigmoid(u)) equals 1.0 at s=1 and decays
    smoothly into (0, 1) off-policy without hard zeroing.
    """
    _validate_sapo_temps(tau_pos, tau_neg)
    r = np.asarray(ratios, dtype=np.float64)
    adv = np.asarray(advantages, dtype=np.float64)
    tau = np.where(adv > 0.0, float(tau_pos), float(tau_neg))
    u = np.clip(tau * (r - 1.0), -60.0, 60.0)
    sig = 1.0 / (1.0 + np.exp(-u))
    return (4.0 / tau) * sig


def sapo_loss_from_logprobs(logp: np.ndarray, old_logp: np.ndarray,
                            advantages: np.ndarray, seq_lens: np.ndarray, *,
                            tau_pos: float = DEFAULT_SAPO_TAU_POS,
                            tau_neg: float = DEFAULT_SAPO_TAU_NEG,
                            ref_logp: Optional[np.ndarray] = None,
                            beta: float = 0.0,
                            kl_estimator: str = "schulman",
                            max_log_ratio: float = 20.0) -> Tuple[float, dict]:
    """SAPO smooth asymmetric soft-gated sequence-level policy loss (arXiv:2511.20347).

    Computes:
        s_i = exp((logp_i - old_logp_i) / max(|y_i|, 1))
        f_i = (4 / tau_i) * sigmoid(tau_i * (s_i - 1))
        L = -mean(f_i * adv_i) + beta * mean(KL(logp || ref_logp))
    """
    _validate_sapo_temps(tau_pos, tau_neg)
    adv = np.asarray(advantages, dtype=np.float64)
    if adv.size == 0:
        return 0.0, {
            "mean_abs_adv": 0.0,
            "mean_ratio": 1.0,
            "min_ratio": 1.0,
            "max_ratio": 1.0,
            "mean_gate_weight": 1.0,
        }
    ratios = gspo_sequence_ratios(logp, old_logp, seq_lens, max_log_ratio=max_log_ratio)
    gate = sapo_soft_gate(ratios, adv, tau_pos=tau_pos, tau_neg=tau_neg)
    pg_loss = float(-np.mean(gate * adv))
    if ref_logp is not None and beta > 0.0:
        kl = compute_kl_penalty(logp, ref_logp, estimator=kl_estimator)
        loss = pg_loss + float(beta * np.mean(kl))
    else:
        loss = pg_loss
    tau = np.where(adv > 0.0, float(tau_pos), float(tau_neg))
    u = np.clip(tau * (ratios - 1.0), -60.0, 60.0)
    sig = 1.0 / (1.0 + np.exp(-u))
    gate_weight = 4.0 * sig * (1.0 - sig)
    stats = {
        "mean_abs_adv": float(np.mean(np.abs(adv))),
        "mean_ratio": float(ratios.mean()),
        "min_ratio": float(ratios.min()),
        "max_ratio": float(ratios.max()),
        "mean_gate_weight": float(gate_weight.mean()),
    }
    return loss, stats


def align_rollout_routing_for_training(
    layer_recordings: Sequence[Sequence[np.ndarray]],
    seq_len: int,
    top_k: int,
) -> list[np.ndarray]:
    """Stitch per-layer rollout routing chunks (`prefill` + `step`s) into `(B, seq_len, top_k)`.

    Each entry in `layer_recordings` corresponds to one MoE layer and contains a sequence of
    recorded `topk_ids` arrays with shape `(B, L_chunk, top_k)` (prefill/forward) or
    `(B, top_k)` (single-token decode step). Shorter recordings are right-padded with valid
    expert indices `0..top_k-1` on masked-out padding positions; longer recordings are sliced
    to `seq_len`.
    """
    if seq_len <= 0:
        raise ValueError(f"seq_len must be > 0; got {seq_len}")
    if top_k <= 0:
        raise ValueError(f"top_k must be > 0; got {top_k}")
    aligned_layers: list[np.ndarray] = []
    for layer_idx, recs in enumerate(layer_recordings):
        if not recs:
            raise ValueError(f"layer {layer_idx} has no recorded routing chunks")
        chunks: list[np.ndarray] = []
        batch_size: Optional[int] = None
        for chunk_idx, rec in enumerate(recs):
            arr = np.asarray(rec, dtype=np.int32)
            if arr.ndim == 2:
                arr = arr[:, None, :]
            elif arr.ndim != 3:
                raise ValueError(
                    f"layer {layer_idx} chunk {chunk_idx} must be 2D (B, k) or 3D (B, L, k); "
                    f"got shape {arr.shape}"
                )
            if arr.shape[-1] != top_k:
                raise ValueError(
                    f"layer {layer_idx} chunk {chunk_idx} top_k={arr.shape[-1]}, expected {top_k}"
                )
            if batch_size is None:
                batch_size = int(arr.shape[0])
            elif arr.shape[0] != batch_size:
                raise ValueError(
                    f"layer {layer_idx} chunk {chunk_idx} batch_size={arr.shape[0]}, "
                    f"expected {batch_size}"
                )
            chunks.append(arr)
        stitched = np.concatenate(chunks, axis=1)
        cur_len = stitched.shape[1]
        if cur_len >= seq_len:
            aligned = stitched[:, :seq_len, :]
        else:
            pad_len = seq_len - cur_len
            pad_row = np.arange(top_k, dtype=np.int32)[None, None, :]
            pad = np.broadcast_to(pad_row, (batch_size, pad_len, top_k)).copy()
            aligned = np.concatenate([stitched, pad], axis=1)
        aligned_layers.append(np.ascontiguousarray(aligned, dtype=np.int32))
    return aligned_layers


def train_rollout_kl_stats(train_logp: np.ndarray, rollout_logp: np.ndarray, *,
                           estimator: str = "schulman") -> dict:
    """Compute train-vs-rollout KL divergence telemetry for off-policy / R3 stability tracking."""
    t_lp = np.asarray(train_logp, dtype=np.float64)
    r_lp = np.asarray(rollout_logp, dtype=np.float64)
    kl = compute_kl_penalty(t_lp, r_lp, estimator=estimator)
    if kl.size == 0:
        return {
            "train_rollout_kl_mean": 0.0,
            "train_rollout_kl_max": 0.0,
            "train_rollout_log_ratio_abs_mean": 0.0,
        }
    return {
        "train_rollout_kl_mean": float(kl.mean()),
        "train_rollout_kl_max": float(kl.max()),
        "train_rollout_log_ratio_abs_mean": float(np.mean(np.abs(t_lp - r_lp))),
    }


def _validate_tis_cap(tis_cap: float) -> None:
    if (
        isinstance(tis_cap, bool)
        or not isinstance(tis_cap, (int, float))
        or not np.isfinite(tis_cap)
        or float(tis_cap) <= 0.0
    ):
        raise ValueError(f"tis_cap must be finite and > 0.0; got {tis_cap!r}")


def tis_importance_weights(
    logp: np.ndarray,
    old_logp: np.ndarray,
    seq_lens: np.ndarray,
    *,
    tis_cap: float = DEFAULT_TIS_CAP,
    max_log_ratio: float = 20.0,
) -> np.ndarray:
    """Compute Truncated Importance Sampling (TIS) sequence weights (#533).

    `w_i = min(exp(clip((logp_i - old_logp_i) / max(|y_i|, 1), -max_log_ratio, max_log_ratio)), tis_cap)`
    Used as a detached / stop-gradient off-policy weight to bound variance under async
    rollout staleness (`verl`/`AReaL` pattern).
    """
    _validate_tis_cap(tis_cap)
    ratios = gspo_sequence_ratios(logp, old_logp, seq_lens, max_log_ratio=max_log_ratio)
    return np.minimum(ratios, float(tis_cap))


def tis_stats(
    logp: np.ndarray,
    old_logp: np.ndarray,
    seq_lens: np.ndarray,
    *,
    tis_cap: float = DEFAULT_TIS_CAP,
    max_log_ratio: float = 20.0,
) -> dict:
    """Compute Truncated Importance Sampling (TIS) diagnostics including Kish ESS (#533)."""
    _validate_tis_cap(tis_cap)
    ratios = gspo_sequence_ratios(logp, old_logp, seq_lens, max_log_ratio=max_log_ratio)
    if ratios.size == 0:
        return {
            "tis_mean_weight": 1.0,
            "tis_max_weight": 1.0,
            "tis_trunc_frac": 0.0,
            "tis_ess": 0.0,
        }
    cap = float(tis_cap)
    weights = np.minimum(ratios, cap)
    w_max = float(np.max(weights))
    if w_max > 0.0:
        scaled = weights / w_max
        sum_w = float(np.sum(scaled))
        sum_w2 = float(np.sum(scaled * scaled))
        ess = float(min(max((sum_w * sum_w) / sum_w2, 1.0), float(weights.size)))
    else:
        ess = 0.0
    return {
        "tis_mean_weight": float(weights.mean()),
        "tis_max_weight": float(weights.max()),
        "tis_trunc_frac": float(np.mean(ratios > cap)),
        "tis_ess": ess,
    }


def tis_weighted_loss_from_logprobs(
    logp: np.ndarray,
    old_logp: np.ndarray,
    advantages: np.ndarray,
    seq_lens: np.ndarray,
    *,
    tis_cap: float = DEFAULT_TIS_CAP,
    mode: str = "grpo",
    eps_low: float = DEFAULT_GSPO_EPS_LOW,
    eps_high: float = DEFAULT_GSPO_EPS_HIGH,
    tau_pos: float = DEFAULT_SAPO_TAU_POS,
    tau_neg: float = DEFAULT_SAPO_TAU_NEG,
    ref_logp: Optional[np.ndarray] = None,
    beta: float = 0.0,
    kl_estimator: str = "schulman",
    max_log_ratio: float = 20.0,
) -> Tuple[float, dict]:
    """Portable reference for TIS-weighted GRPO / GSPO / SAPO loss (#533).

    Multiplies per-sequence policy-gradient terms by detached TIS weights
    `w_i = min(s_i, tis_cap)` so off-policy rollouts remain variance-bounded while
    on-policy rollouts (`logp == old_logp`) produce `w_i == 1.0` identically.
    """
    _validate_tis_cap(tis_cap)
    if mode not in ("grpo", "gspo", "sapo"):
        raise ValueError(f"unknown TIS mode {mode!r}; expected 'grpo', 'gspo', or 'sapo'")
    if mode == "gspo":
        _validate_gspo_bounds(eps_low, eps_high)
    elif mode == "sapo":
        _validate_sapo_temps(tau_pos, tau_neg)

    lp = np.asarray(logp, dtype=np.float64)
    adv = np.asarray(advantages, dtype=np.float64)
    if adv.size == 0:
        return 0.0, {
            "mean_abs_adv": 0.0,
            **tis_stats(np.empty(0), np.empty(0), np.empty(0), tis_cap=tis_cap),
        }

    ratios = gspo_sequence_ratios(lp, old_logp, seq_lens, max_log_ratio=max_log_ratio)
    weights = np.minimum(ratios, float(tis_cap))
    if mode == "grpo":
        pg_loss = float(-np.mean(weights * adv * lp))
    elif mode == "gspo":
        clipped = np.clip(ratios, 1.0 - eps_low, 1.0 + eps_high)
        surr = np.minimum(ratios * adv, clipped * adv)
        pg_loss = float(-np.mean(weights * surr))
    else:
        gate = sapo_soft_gate(ratios, adv, tau_pos=tau_pos, tau_neg=tau_neg)
        pg_loss = float(-np.mean(weights * gate * adv))

    if ref_logp is not None and beta > 0.0:
        kl = compute_kl_penalty(lp, ref_logp, estimator=kl_estimator)
        loss = pg_loss + float(beta * np.mean(kl))
    else:
        loss = pg_loss

    stats = {
        "mean_abs_adv": float(np.mean(np.abs(adv))),
        **tis_stats(lp, old_logp, seq_lens, tis_cap=tis_cap, max_log_ratio=max_log_ratio),
    }
    if mode == "gspo":
        stats.update(gspo_clip_stats(ratios, eps_low=eps_low, eps_high=eps_high))
    return loss, stats


def router_agreement_stats(
    rollout_routing: Sequence[np.ndarray],
    train_routing: Sequence[np.ndarray],
    mask: Optional[np.ndarray] = None,
) -> dict:
    """Measure rollout-vs-train MoE top-k expert set overlap over active tokens (#533).

    Compares per-layer `rollout_routing[l]` and `train_routing[l]` (each `(..., k)` int
    expert indices) over positions where `mask > 0` (or all positions if `mask is None`).
    Set overlap `|S_rollout ∩ S_train| / k * 100` is invariant to within-top-k ordering.
    """
    if len(rollout_routing) != len(train_routing):
        raise ValueError(
            f"rollout_routing has {len(rollout_routing)} layers, "
            f"but train_routing has {len(train_routing)}"
        )
    if len(rollout_routing) == 0:
        return {
            "router_agreement_pct": 100.0,
            "router_exact_match_pct": 100.0,
            "router_agreement_per_layer": [],
            "router_n_tokens": 0,
        }

    active_mask = None if mask is None else (np.asarray(mask) > 0)
    per_layer_agree: list[float] = []
    per_layer_exact: list[float] = []
    n_tokens = 0

    for layer_idx, (r_raw, t_raw) in enumerate(zip(rollout_routing, train_routing)):
        r_arr = np.asarray(r_raw, dtype=np.int32)
        t_arr = np.asarray(t_raw, dtype=np.int32)
        if r_arr.shape != t_arr.shape:
            raise ValueError(
                f"layer {layer_idx} routing shape mismatch: "
                f"rollout {r_arr.shape} vs train {t_arr.shape}"
            )
        if r_arr.ndim < 2 or r_arr.shape[-1] <= 0:
            raise ValueError(
                f"layer {layer_idx} routing must have shape (..., k) with k > 0; got {r_arr.shape}"
            )
        k = int(r_arr.shape[-1])
        if active_mask is not None:
            if active_mask.shape != r_arr.shape[:-1]:
                raise ValueError(
                    f"layer {layer_idx} mask shape {active_mask.shape} does not match "
                    f"routing leading shape {r_arr.shape[:-1]}"
                )
            r_active = r_arr[active_mask]
            t_active = t_arr[active_mask]
        else:
            r_active = r_arr.reshape(-1, k)
            t_active = t_arr.reshape(-1, k)

        n_tokens = int(r_active.shape[0])
        if n_tokens == 0:
            per_layer_agree.append(0.0)
            per_layer_exact.append(0.0)
            continue

        # Pairwise set membership per token: (N_active, k, k) -> (N_active, k)
        matches = np.any(r_active[:, :, None] == t_active[:, None, :], axis=-1)
        overlap = matches.sum(axis=-1)
        per_layer_agree.append(float(np.mean(overlap / float(k)) * 100.0))
        per_layer_exact.append(float(np.mean(overlap == k) * 100.0))

    return {
        "router_agreement_pct": float(np.mean(per_layer_agree)),
        "router_exact_match_pct": float(np.mean(per_layer_exact)),
        "router_agreement_per_layer": per_layer_agree,
        "router_n_tokens": n_tokens,
    }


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


# ─────────────────────────────────────────────────────────────────────────────
# Wave 0 RLVR Compute-Cost Optimizations (#576):
#   - GRESO pre-rollout zero-variance prompt filtering
#   - AR3PO adaptive group sizing + bounded verified-rollout replay buffer
#   - Dr. GRPO length-unbiased loss (fixed max_new_tokens denominator, no std div)
#   - Progressive max-length curriculum (2k -> 4k -> 8k -> 16k)
# ─────────────────────────────────────────────────────────────────────────────


class GresoPromptFilter:
    """GRESO pre-rollout zero-variance prompt filter (#576).

    Tracks per-prompt consecutive zero-variance (all-pass or all-fail) outcomes and skips
    rollout generation with probability `1 - probe_rate` once the streak reaches
    `zero_var_streak_threshold`, while retaining periodic exploration probes.
    """

    def __init__(
        self,
        *,
        zero_var_streak_threshold: int = 2,
        probe_rate: float = 0.1,
        seed: int = 0,
    ) -> None:
        if zero_var_streak_threshold < 1:
            raise ValueError(f"zero_var_streak_threshold must be >= 1, got {zero_var_streak_threshold}")
        if not (0.0 <= probe_rate <= 1.0):
            raise ValueError(f"probe_rate must be in [0, 1], got {probe_rate}")
        self.zero_var_streak_threshold = int(zero_var_streak_threshold)
        self.probe_rate = float(probe_rate)
        self._rng = np.random.default_rng(seed)
        self._stats: dict[str, dict[str, int]] = {}
        self.n_skipped: int = 0
        self.n_probed: int = 0

    def record(self, prompt_id: str, rewards: Sequence[float]) -> None:
        key = str(prompt_id)
        entry = self._stats.setdefault(key, {"epochs": 0, "zero_var_streak": 0})
        entry["epochs"] += 1
        if is_zero_variance_group(rewards):
            entry["zero_var_streak"] += 1
        else:
            entry["zero_var_streak"] = 0

    def should_skip(self, prompt_id: str) -> bool:
        entry = self._stats.get(str(prompt_id))
        if entry is None or entry["zero_var_streak"] < self.zero_var_streak_threshold:
            return False
        if self.probe_rate > 0.0 and float(self._rng.random()) < self.probe_rate:
            self.n_probed += 1
            return False
        self.n_skipped += 1
        return True

    def telemetry(self) -> dict[str, int]:
        return {
            "greso_skipped": int(self.n_skipped),
            "greso_probed": int(self.n_probed),
            "greso_tracked_prompts": len(self._stats),
        }


class VerifiedRolloutReplayBuffer:
    """Bounded per-prompt verified-rollout replay buffer for AR3PO (#576)."""

    def __init__(
        self,
        *,
        max_per_prompt: int = 4,
        max_total_prompts: int = 10_000,
        pass_threshold: float = 1.0,
    ) -> None:
        if max_per_prompt < 1:
            raise ValueError(f"max_per_prompt must be >= 1, got {max_per_prompt}")
        if max_total_prompts < 1:
            raise ValueError(f"max_total_prompts must be >= 1, got {max_total_prompts}")
        self.max_per_prompt = int(max_per_prompt)
        self.max_total_prompts = int(max_total_prompts)
        self.pass_threshold = float(pass_threshold)
        self._buf: dict[str, list[dict]] = {}
        self.n_replay_hits: int = 0

    def add(
        self,
        prompt_id: str,
        rollout: object,
        reward: float,
        *,
        rollout_logp: Optional[float] = None,
    ) -> bool:
        if float(reward) < self.pass_threshold:
            return False
        key = str(prompt_id)
        if key not in self._buf and len(self._buf) >= self.max_total_prompts:
            oldest_key = next(iter(self._buf))
            self._buf.pop(oldest_key, None)
        entries = self._buf.setdefault(key, [])
        entries.append(
            {
                "rollout": rollout,
                "reward": float(reward),
                "rollout_logp": None if rollout_logp is None else float(rollout_logp),
            }
        )
        if len(entries) > self.max_per_prompt:
            del entries[0]
        return True

    def sample(
        self,
        prompt_id: str,
        rng: Optional[np.random.Generator] = None,
    ) -> Optional[dict]:
        entries = self._buf.get(str(prompt_id))
        if not entries:
            return None
        idx = int(rng.integers(0, len(entries))) if rng is not None else (len(entries) - 1)
        return dict(entries[idx])

    def backfill_all_fail_group(
        self,
        prompt_id: str,
        rollouts: list,
        rewards: np.ndarray,
        rollout_logp: Optional[np.ndarray] = None,
        *,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[list, np.ndarray, Optional[np.ndarray], bool]:
        """Inject a buffered verified rollout when all fresh rollouts failed."""
        r_arr = np.asarray(rewards, dtype=np.float64).copy()
        if r_arr.size == 0 or np.any(r_arr >= self.pass_threshold):
            return list(rollouts), r_arr, rollout_logp, False
        cached = self.sample(prompt_id, rng=rng)
        if cached is None:
            return list(rollouts), r_arr, rollout_logp, False
        out_rollouts = list(rollouts)
        out_rollouts[-1] = cached["rollout"]
        r_arr[-1] = float(cached["reward"])
        out_logp = None
        if rollout_logp is not None:
            out_logp = np.asarray(rollout_logp, dtype=np.float32).copy()
            if cached["rollout_logp"] is not None:
                out_logp[-1] = float(cached["rollout_logp"])
        self.n_replay_hits += 1
        return out_rollouts, r_arr, out_logp, True

    def telemetry(self) -> dict[str, int]:
        return {
            "ar3po_replay_hits": int(self.n_replay_hits),
            "ar3po_buffered_prompts": len(self._buf),
            "ar3po_buffered_rollouts": sum(len(v) for v in self._buf.values()),
        }


class Ar3poController:
    """AR3PO adaptive rollout group sizing controller (#576).

    Allocates smaller groups (`k_min`) to high-confidence prompts (`p ~ 0` or `p ~ 1`)
    and larger groups (up to `k_max`) to uncertain prompts (`p ~ 0.5`) via Bernoulli
    variance `4 * p * (1 - p)`.
    """

    def __init__(
        self,
        *,
        k_min: int = 4,
        k_max: int = 16,
        default_k: int = 8,
        pass_threshold: float = 1.0,
    ) -> None:
        if k_min < 2:
            raise ValueError(f"k_min must be >= 2, got {k_min}")
        if k_max < k_min:
            raise ValueError(f"k_max ({k_max}) must be >= k_min ({k_min})")
        if not (k_min <= default_k <= k_max):
            raise ValueError(f"default_k ({default_k}) must lie in [{k_min}, {k_max}]")
        self.k_min = int(k_min)
        self.k_max = int(k_max)
        self.default_k = int(default_k)
        self.pass_threshold = float(pass_threshold)
        self._counts: dict[str, list[int]] = {}

    def record(self, prompt_id: str, rewards: Sequence[float]) -> None:
        arr = np.asarray(rewards, dtype=np.float64)
        if arr.size == 0:
            return
        n_pass = int(np.sum(arr >= self.pass_threshold))
        n_total = int(arr.size)
        rec = self._counts.setdefault(str(prompt_id), [0, 0])
        rec[0] += n_pass
        rec[1] += n_total

    def group_size_for(self, prompt_id: str) -> int:
        rec = self._counts.get(str(prompt_id))
        if rec is None or rec[1] == 0:
            return self.default_k
        p = rec[0] / rec[1]
        uncertainty = 4.0 * p * (1.0 - p)  # in [0, 1], peaks at p=0.5
        k = int(round(self.k_min + uncertainty * (self.k_max - self.k_min)))
        return max(self.k_min, min(self.k_max, k))

    select_group_size = group_size_for


def dr_grpo_length_unbiased_loss(
    token_logp: np.ndarray,
    mask: np.ndarray,
    rewards: np.ndarray,
    *,
    max_new_tokens: int,
    ref_token_logp: Optional[np.ndarray] = None,
    beta: float = 0.0,
    kl_estimator: str = "schulman",
) -> Tuple[float, float]:
    """Dr. GRPO length-unbiased policy loss (#576).

    Uses mean-centered advantages WITHOUT std division (`normalize_std=False`) and
    normalizes summed completion token log-probs by the fixed stage constant
    `max_new_tokens` instead of per-sequence length `|y_i|`, eliminating length bias.
    """
    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
    tlp = np.asarray(token_logp, dtype=np.float64)
    m = np.asarray(mask, dtype=np.float64)
    if tlp.shape != m.shape or tlp.ndim != 2:
        raise ValueError(f"token_logp and mask must be 2D with matching shapes, got {tlp.shape} vs {m.shape}")
    adv = group_advantages([rewards], normalize_std=False)[0].astype(np.float64)
    if adv.shape[0] != tlp.shape[0]:
        raise ValueError(f"rewards length {adv.shape[0]} != batch size {tlp.shape[0]}")

    seq_logp_norm = np.sum(tlp * m, axis=-1) / float(max_new_tokens)
    pg_loss = float(-np.mean(adv * seq_logp_norm))
    if ref_token_logp is not None and beta > 0.0:
        ref_arr = np.asarray(ref_token_logp, dtype=np.float64)
        ref_seq_norm = np.sum(ref_arr * m, axis=-1) / float(max_new_tokens)
        kl = compute_kl_penalty(seq_logp_norm, ref_seq_norm, estimator=kl_estimator)
        loss = pg_loss + float(beta * np.mean(kl))
    else:
        loss = pg_loss
    return loss, float(np.mean(np.abs(adv)))


def parse_progressive_length_spec(spec: str) -> Tuple[int, ...]:
    """Parse a comma-separated progressive max-length schedule (e.g. '2048,4096,8192,16384')."""
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError(f"progressive length spec must be non-empty, got {spec!r}")
    values = tuple(int(p.strip()) for p in spec.split(",") if p.strip())
    if not values or any(v < 1 for v in values):
        raise ValueError(f"progressive length spec must contain positive ints, got {spec!r}")
    for i in range(1, len(values)):
        if values[i] <= values[i - 1]:
            raise ValueError(f"progressive length stages must strictly increase, got {values!r}")
    return values


class ProgressiveLengthCurriculum:
    """Progressive RLVR max-length generation curriculum (`2k -> 4k -> 8k -> 16k`) (#576)."""

    def __init__(
        self,
        stages: Sequence[int] = (2048, 4096, 8192, 16384),
        *,
        step_boundaries: Optional[Sequence[int]] = None,
        total_steps: Optional[int] = None,
    ) -> None:
        stage_tuple = tuple(int(s) for s in stages)
        if not stage_tuple or any(s < 1 for s in stage_tuple):
            raise ValueError(f"stages must be non-empty positive ints, got {stages!r}")
        for i in range(1, len(stage_tuple)):
            if stage_tuple[i] <= stage_tuple[i - 1]:
                raise ValueError(f"stages must be strictly increasing, got {stage_tuple!r}")
        self.stages = stage_tuple

        if step_boundaries is not None:
            bounds = tuple(int(b) for b in step_boundaries)
            if len(bounds) != len(stage_tuple) - 1:
                raise ValueError(
                    f"step_boundaries length ({len(bounds)}) must equal len(stages)-1 ({len(stage_tuple) - 1})"
                )
            for i in range(1, len(bounds)):
                if bounds[i] <= bounds[i - 1]:
                    raise ValueError(f"step_boundaries must strictly increase, got {bounds!r}")
            self.step_boundaries = bounds
        elif total_steps is not None and total_steps > 0:
            n = len(stage_tuple)
            self.step_boundaries = tuple(
                max(1, int(round((i * total_steps) / n))) for i in range(1, n)
            )
        else:
            self.step_boundaries = tuple(i * 100 for i in range(1, len(stage_tuple)))

    def max_new_tokens_at(self, step: int) -> int:
        if step < 0:
            raise ValueError(f"step must be >= 0, got {step}")
        idx = 0
        for b in self.step_boundaries:
            if step >= b:
                idx += 1
            else:
                break
        return self.stages[min(idx, len(self.stages) - 1)]

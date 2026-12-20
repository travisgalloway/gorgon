"""On-policy token-level self-distillation (SDPO / GKD) & telemetry (#551).

Portable stdlib + numpy module (ABOVE THE SEAM — zero `mlx`, `torch`, or `bitsandbytes`
imports; registered in `tests/test_import_guard.py::PORTABLE_MODULES`).

Implements:
1. Post-SFT provenance guard (`verify_sdpo_post_sft`) enforcing that both student and
   frozen Gorgon self-teacher checkpoints completed SFT (zero-SFT rejected, zero external
   proprietary teachers allowed).
2. Portable fp32/fp64 reference token-level KL/JSD distillation math (`sdpo_token_kl`)
   supporting `reverse_kl`, `forward_kl`, and `jsd` with optional masked CE anchor.
   Mirrored by `make_sdpo_train_step` in `src/model/mlx_train_step.py` and
   `src/model/cuda_train_step.py` for CUDA/MLX fp32 parity.
3. Exact unbiased `pass@k` coverage estimator (`compute_pass_at_k`) and token-level
   Shannon entropy + collapse detection (`token_entropy_from_logits`,
   `evaluate_coverage_and_entropy`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .post_sft_guard import verify_post_sft_checkpoint

SDPO_KL_MODES = frozenset({"reverse_kl", "forward_kl", "jsd"})


def validate_sdpo_params(
    *,
    kl_mode: str = "reverse_kl",
    temperature: float = 1.0,
    jsd_beta: float = 0.5,
    ce_weight: float = 0.0,
) -> None:
    """Validate SDPO objective hyperparameters (shared by portable math and backend steps)."""
    if kl_mode not in SDPO_KL_MODES:
        raise ValueError(
            f"unsupported kl_mode {kl_mode!r}; expected one of {sorted(SDPO_KL_MODES)}"
        )
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature <= 0.0
    ):
        raise ValueError(f"temperature must be finite and > 0.0, got {temperature!r}")
    if (
        isinstance(jsd_beta, bool)
        or not isinstance(jsd_beta, (int, float))
        or not math.isfinite(jsd_beta)
        or not (0.0 < jsd_beta < 1.0)
    ):
        raise ValueError(f"jsd_beta must be finite and in (0.0, 1.0), got {jsd_beta!r}")
    if (
        isinstance(ce_weight, bool)
        or not isinstance(ce_weight, (int, float))
        or not math.isfinite(ce_weight)
        or ce_weight < 0.0
    ):
        raise ValueError(f"ce_weight must be finite and >= 0.0, got {ce_weight!r}")


@dataclass(frozen=True)
class SDPOConfig:
    """Validated configuration for Stage 4 on-policy SDPO/GKD self-distillation (#551)."""

    kl_mode: str = "reverse_kl"
    temperature: float = 1.0
    jsd_beta: float = 0.5
    ce_weight: float = 0.0
    min_entropy_threshold: float = 0.05
    pass_k_values: Tuple[int, ...] = (1, 4, 8)
    require_multi_turn_sft: bool = False

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        validate_sdpo_params(
            kl_mode=self.kl_mode,
            temperature=self.temperature,
            jsd_beta=self.jsd_beta,
            ce_weight=self.ce_weight,
        )
        if (
            isinstance(self.min_entropy_threshold, bool)
            or not isinstance(self.min_entropy_threshold, (int, float))
            or not math.isfinite(self.min_entropy_threshold)
            or self.min_entropy_threshold < 0.0
        ):
            raise ValueError(
                f"min_entropy_threshold must be finite and >= 0.0, got {self.min_entropy_threshold!r}"
            )
        if not self.pass_k_values:
            raise ValueError("pass_k_values must be non-empty")
        for k in self.pass_k_values:
            if isinstance(k, bool) or not isinstance(k, int) or k < 1:
                raise ValueError(f"pass_k_values entries must be positive ints, got {k!r}")


def verify_sdpo_post_sft(
    student_checkpoint: Union[str, Path],
    teacher_checkpoint: Optional[Union[str, Path]] = None,
    *,
    require_multi_turn: bool = False,
    explicit_student_provenance: Optional[Mapping[str, Any]] = None,
    explicit_teacher_provenance: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Verify post-SFT provenance for student (and frozen Gorgon teacher) checkpoints."""
    student_prov = verify_post_sft_checkpoint(
        student_checkpoint,
        require_multi_turn=require_multi_turn,
        explicit_provenance=explicit_student_provenance,
    )
    if teacher_checkpoint is not None:
        verify_post_sft_checkpoint(
            teacher_checkpoint,
            require_multi_turn=require_multi_turn,
            explicit_provenance=explicit_teacher_provenance,
        )
    return student_prov


def _log_softmax_fp32(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float32)
    m = np.max(x, axis=-1, keepdims=True)
    shifted = x - m
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - lse


def sdpo_token_kl(
    student_logits: np.ndarray,
    teacher_logits: np.ndarray,
    mask: np.ndarray,
    *,
    kl_mode: str = "reverse_kl",
    temperature: float = 1.0,
    jsd_beta: float = 0.5,
    targets: Optional[np.ndarray] = None,
    ce_weight: float = 0.0,
) -> Tuple[float, Dict[str, float]]:
    """Portable fp32 reference for masked token-level SDPO/GKD divergence + optional CE.

    Args:
        student_logits: `(..., V)` unnormalized student logits.
        teacher_logits: `(..., V)` unnormalized frozen-Gorgon-teacher logits.
        mask: `(...)` float/bool response-token mask (`> 0` positions contribute).
        kl_mode: `"reverse_kl"` (default, mode-seeking GKD/SDPO), `"forward_kl"`, or `"jsd"`.
        temperature: Positive distillation temperature `T` (KL scaled by `T**2`).
        jsd_beta: Mixing weight in `(0, 1)` for `jsd`.
        targets: Optional `(...)` integer token IDs for masked CE anchor when `ce_weight > 0`.
        ce_weight: Non-negative weight on masked cross-entropy anchor (`loss = kl + ce_weight * ce`).

    Returns:
        `(total_loss, stats)` where `stats` contains `kl_loss`, `ce_loss`, and `n_tokens`.
    """
    validate_sdpo_params(
        kl_mode=kl_mode,
        temperature=temperature,
        jsd_beta=jsd_beta,
        ce_weight=ce_weight,
    )
    s_logits = np.asarray(student_logits, dtype=np.float32)
    t_logits = np.asarray(teacher_logits, dtype=np.float32)
    if s_logits.shape != t_logits.shape:
        raise ValueError(
            f"student_logits shape {s_logits.shape} != teacher_logits shape {t_logits.shape}"
        )
    m = np.asarray(mask, dtype=np.float32)
    if m.shape != s_logits.shape[:-1]:
        raise ValueError(
            f"mask shape {m.shape} does not match logits leading shape {s_logits.shape[:-1]}"
        )

    inv_t = np.float32(1.0 / float(temperature))
    log_p_s = _log_softmax_fp32(s_logits * inv_t)
    log_p_t = _log_softmax_fp32(t_logits * inv_t)
    p_s = np.exp(log_p_s)
    p_t = np.exp(log_p_t)

    if kl_mode == "reverse_kl":
        tok_div = np.sum(p_s * (log_p_s - log_p_t), axis=-1)
    elif kl_mode == "forward_kl":
        tok_div = np.sum(p_t * (log_p_t - log_p_s), axis=-1)
    else:
        beta = np.float32(jsd_beta)
        one_minus_beta = np.float32(1.0 - float(jsd_beta))
        log_mix = np.logaddexp(
            np.log(beta) + log_p_t,
            np.log(one_minus_beta) + log_p_s,
        )
        kl_t_m = np.sum(p_t * (log_p_t - log_mix), axis=-1)
        kl_s_m = np.sum(p_s * (log_p_s - log_mix), axis=-1)
        tok_div = beta * kl_t_m + one_minus_beta * kl_s_m

    # Guard against tiny negative numerical noise (~-1e-7) when distributions are identical
    tok_div = np.maximum(tok_div, np.float32(0.0))
    mask_sum = float(np.sum(m))
    denom = max(mask_sum, 1.0)
    kl_loss = float((float(temperature) ** 2) * (float(np.sum(tok_div * m)) / denom))

    ce_loss = 0.0
    if ce_weight > 0.0:
        if targets is None:
            raise ValueError("targets must be provided when ce_weight > 0.0")
        tgt = np.asarray(targets, dtype=np.int64)
        if tgt.shape != m.shape:
            raise ValueError(f"targets shape {tgt.shape} != mask shape {m.shape}")
        log_p_s_raw = _log_softmax_fp32(s_logits)
        chosen = np.take_along_axis(log_p_s_raw, tgt[..., None], axis=-1)[..., 0]
        ce_tok = -chosen
        ce_loss = float(np.sum(ce_tok * m) / denom)

    total_loss = float(kl_loss + float(ce_weight) * ce_loss)
    return total_loss, {
        "kl_loss": kl_loss,
        "ce_loss": ce_loss,
        "n_tokens": mask_sum,
    }


def compute_pass_at_k(n_total: int, n_correct: int, k: int) -> float:
    """Exact overflow-safe unbiased pass@k estimator: 1 - C(n - c, k) / C(n, k)."""
    if isinstance(n_total, bool) or not isinstance(n_total, int) or n_total < 1:
        raise ValueError(f"n_total must be an integer >= 1, got {n_total!r}")
    if isinstance(n_correct, bool) or not isinstance(n_correct, int) or not (0 <= n_correct <= n_total):
        raise ValueError(f"n_correct must be an integer in [0, {n_total}], got {n_correct!r}")
    if isinstance(k, bool) or not isinstance(k, int) or not (1 <= k <= n_total):
        raise ValueError(f"k must be an integer in [1, {n_total}], got {k!r}")
    if n_total - n_correct < k:
        return 1.0
    fail_prob = 1.0
    for i in range(k):
        fail_prob *= float(n_total - n_correct - i) / float(n_total - i)
    return float(max(0.0, min(1.0, 1.0 - fail_prob)))


def token_entropy_from_logits(
    logits: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> float:
    """Compute mean masked token-level Shannon entropy H = -sum_v p_v log(p_v) in fp32."""
    log_p = _log_softmax_fp32(logits)
    p = np.exp(log_p)
    ent = -np.sum(p * log_p, axis=-1)
    ent = np.maximum(ent, np.float32(0.0))
    if mask is None:
        return float(np.mean(ent)) if ent.size > 0 else 0.0
    m = np.asarray(mask, dtype=np.float32)
    if m.shape != ent.shape:
        raise ValueError(f"mask shape {m.shape} does not match entropy shape {ent.shape}")
    denom = float(np.sum(m))
    if denom <= 0.0:
        return 0.0
    return float(np.sum(ent * m) / denom)


def evaluate_coverage_and_entropy(
    problem_outcomes: Sequence[Tuple[int, int]],
    *,
    logits: Optional[np.ndarray] = None,
    mask: Optional[np.ndarray] = None,
    k_values: Sequence[int] = (1, 4, 8),
    min_entropy_threshold: float = 0.05,
) -> Dict[str, Any]:
    """Compute unbiased pass@k coverage across problems plus token entropy & collapse flag."""
    pass_at_k: Dict[str, float] = {}
    for k in k_values:
        vals = [
            compute_pass_at_k(n, c, k)
            for (n, c) in problem_outcomes
            if n >= k
        ]
        if vals:
            pass_at_k[f"pass@{k}"] = float(np.mean(vals))

    mean_entropy: Optional[float] = None
    entropy_collapsed = False
    if logits is not None:
        mean_entropy = token_entropy_from_logits(logits, mask=mask)
        entropy_collapsed = bool(mean_entropy < float(min_entropy_threshold))

    return {
        "n_problems": len(problem_outcomes),
        "pass_at_k": pass_at_k,
        "mean_token_entropy": mean_entropy,
        "min_entropy_threshold": float(min_entropy_threshold),
        "entropy_collapsed": entropy_collapsed,
    }

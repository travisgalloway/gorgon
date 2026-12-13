"""Offline Quamba2 / MambaQuant outlier rotations & expert-balanced calibration (#462).

ABOVE THE SEAM — pure NumPy and Python stdlib only, zero hardware backend
(`mlx`, `torch`, `bitsandbytes`) imports (enforced by
`tests/test_import_guard.py::PORTABLE_MODULES`).

Implements mathematically invariant offline outlier-suppression transforms folded
directly into existing checkpoint weights and adjacent `RMSNorm` layers with
**zero runtime rotation overhead** and identical parameter keys/shapes:

- `"smooth_klt"` (MambaQuant, arXiv:2501.13484):
  1. Residual-stream KLT orthogonal rotation (`Q_d`) when embeddings are untied
     (or `norm_f.weight` is uniform), with automatic exact fallback to
     permutation-equivariant `d_model` channel sorting when `tie_embeddings=True`
     and `norm_f.weight` is non-uniform.
  2. Pre-Norm Smooth-Fused per-channel scaling (`RMSNorm` <-> downstream linears).
  3. SwiGLU `up` <-> `down` Smooth-Fused scaling for MoE routed/shared experts.
  4. Mamba-2 SSM `B`/`C` state-space KLT orthogonal rotation (`Q_N` in `x_proj`).
  5. Attention `V`/`O` per-head KLT orthogonal rotation (`Q_v`, supporting MHA,
     GQA, and MLA; skipped when `attn_output_gate=True`).
  6. Mamba-2 intra-head channel sorting and MoE `d_ff` channel sorting to align
     W4 group-64 quantization boundaries.

- `"quamba2"` (Quamba2, arXiv:2503.22879):
  1. Residual-stream `d_model` channel sorting.
  2. Pre-Norm Smooth-Fused per-channel scaling + SwiGLU `up` <-> `down` smoothing.
  3. Mamba-2 intra-head + head-unit compute-invariance channel sorting.
  4. MoE intermediate `d_ff` channel sorting.

Plain QuaRot-style Hadamard rotations (`"hadamard"`, `"quarot"`, `"walsh_hadamard"`,
`"plain_hadamard"`, `"wht"`) are explicitly forbidden on Mamba-2 models because
parallel-scan variance heterogeneity amplifies channel-wise quantization error
(MambaQuant, arXiv:2501.13484).
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


ALLOWED_ROTATION_METHODS: Tuple[str, ...] = ("none", "smooth_klt", "quamba2")

_FORBIDDEN_HADAMARD_ALIASES = frozenset({
    "hadamard",
    "plain_hadamard",
    "quarot",
    "walsh_hadamard",
    "wht",
})


def validate_rotation_method(method: str) -> str:
    """Validate and normalize an offline quantization rotation method name.

    Explicitly rejects plain QuaRot-style Hadamard rotations on Mamba-2 models
    with a `ValueError` citing MambaQuant (arXiv:2501.13484).
    """
    if not isinstance(method, str):
        raise ValueError(
            f"Unsupported rotation method {method!r}; expected one of {ALLOWED_ROTATION_METHODS}"
        )
    norm = method.strip().lower()
    if (
        norm in _FORBIDDEN_HADAMARD_ALIASES
        or "hadamard" in norm
        or "quarot" in norm
    ):
        raise ValueError(
            f"Rotation method {method!r} is forbidden on Mamba-2 models: plain "
            "QuaRot-style Hadamard rotations severely degrade Mamba-2 because "
            "parallel-scan variance heterogeneity amplifies channel-wise quantization "
            "error (MambaQuant, arXiv:2501.13484). Use one of "
            f"{ALLOWED_ROTATION_METHODS}."
        )
    if norm not in ALLOWED_ROTATION_METHODS:
        raise ValueError(
            f"Unsupported rotation method {method!r}; expected one of {ALLOWED_ROTATION_METHODS}"
        )
    return norm


# --------------------------------------------------------------------------- #
# Expert-balanced MoE calibration sampling
# --------------------------------------------------------------------------- #
def expert_balanced_calibration_sample(
    activations: np.ndarray,
    router_topk_ids: np.ndarray,
    n_experts: int,
    *,
    min_tokens_per_expert: int = 32,
    max_tokens_per_expert: int = 512,
    seed: int = 0,
) -> Dict[str, Any]:
    """Balance calibration activation samples across MoE routed experts.

    Ensures rare/specialized experts receive at least `min_tokens_per_expert`
    samples (via deterministic seeded upsampling with replacement) while capping
    dominant experts at `max_tokens_per_expert` (via deterministic subsampling
    without replacement). Experts with zero routed tokens fall back cleanly to
    finite identity activation scales (`ones`) without producing NaN, Inf, or
    zero scales.

    Args:
        activations: Calibration activations of shape `(N_tokens, d)` or `(B, T, d)`.
        router_topk_ids: Integer expert assignments of shape `(N_tokens, top_k)`,
            `(B, T, top_k)`, or `(N_tokens,)`.
        n_experts: Total number of routed experts `E >= 1`.
        min_tokens_per_expert: Target minimum samples for each active expert.
        max_tokens_per_expert: Maximum samples retained per expert.
        seed: Deterministic RNG seed.

    Returns:
        Dict with `per_expert_indices`, `per_expert_activations`,
        `per_expert_absmax` (always finite > 0), `raw_counts`,
        `balanced_counts`, `min_count`, `max_count`, `zero_traffic_experts`.
    """
    if isinstance(n_experts, bool) or not isinstance(n_experts, int) or n_experts < 1:
        raise ValueError(f"n_experts must be an integer >= 1, got {n_experts!r}")
    if (
        isinstance(min_tokens_per_expert, bool)
        or not isinstance(min_tokens_per_expert, int)
        or min_tokens_per_expert < 1
    ):
        raise ValueError(
            f"min_tokens_per_expert must be an integer >= 1, got {min_tokens_per_expert!r}"
        )
    if (
        isinstance(max_tokens_per_expert, bool)
        or not isinstance(max_tokens_per_expert, int)
        or max_tokens_per_expert < min_tokens_per_expert
    ):
        raise ValueError(
            f"max_tokens_per_expert ({max_tokens_per_expert!r}) must be an integer "
            f">= min_tokens_per_expert ({min_tokens_per_expert!r})"
        )

    acts = np.asarray(activations, dtype=np.float32)
    if acts.ndim < 2:
        raise ValueError(f"activations must have ndim >= 2, got shape {acts.shape}")
    d = acts.shape[-1]
    acts_flat = acts.reshape(-1, d)
    n_tokens = acts_flat.shape[0]

    topk = np.asarray(router_topk_ids, dtype=np.int64)
    if topk.ndim == 1:
        topk_flat = topk.reshape(-1, 1)
    else:
        topk_flat = topk.reshape(-1, topk.shape[-1])
    if topk_flat.shape[0] != n_tokens:
        raise ValueError(
            f"router_topk_ids token count ({topk_flat.shape[0]}) does not match "
            f"activations token count ({n_tokens})"
        )

    rng = np.random.default_rng(seed)
    per_expert_indices: Dict[int, np.ndarray] = {}
    per_expert_activations: Dict[int, np.ndarray] = {}
    per_expert_absmax: Dict[int, np.ndarray] = {}
    raw_counts: List[int] = []
    balanced_counts: List[int] = []
    zero_traffic_experts: List[int] = []

    for e in range(n_experts):
        idx = np.flatnonzero(np.any(topk_flat == e, axis=-1))
        raw_count = int(idx.size)
        raw_counts.append(raw_count)

        if raw_count == 0:
            zero_traffic_experts.append(e)
            per_expert_indices[e] = np.empty((0,), dtype=np.int64)
            per_expert_activations[e] = np.empty((0, d), dtype=np.float32)
            per_expert_absmax[e] = np.ones((d,), dtype=np.float32)
            balanced_counts.append(0)
            continue

        if raw_count < min_tokens_per_expert:
            extra = rng.choice(idx, size=min_tokens_per_expert - raw_count, replace=True)
            chosen = np.concatenate([idx, extra]).astype(np.int64, copy=False)
        elif raw_count > max_tokens_per_expert:
            chosen = rng.choice(idx, size=max_tokens_per_expert, replace=False).astype(
                np.int64, copy=False
            )
        else:
            chosen = idx.astype(np.int64, copy=False)

        expert_acts = acts_flat[chosen]
        absmax = np.max(np.abs(expert_acts), axis=0).astype(np.float32)
        absmax = np.where(np.isfinite(absmax) & (absmax > 1e-6), absmax, 1.0).astype(
            np.float32
        )

        per_expert_indices[e] = chosen
        per_expert_activations[e] = expert_acts
        per_expert_absmax[e] = absmax
        balanced_counts.append(int(chosen.size))

    return {
        "per_expert_indices": per_expert_indices,
        "per_expert_activations": per_expert_activations,
        "per_expert_absmax": per_expert_absmax,
        "raw_counts": raw_counts,
        "balanced_counts": balanced_counts,
        "min_count": min(balanced_counts) if balanced_counts else 0,
        "max_count": max(balanced_counts) if balanced_counts else 0,
        "zero_traffic_experts": zero_traffic_experts,
    }


# --------------------------------------------------------------------------- #
# Numeric helpers (all fp64 internally for exact orthogonal/scaling invariance)
# --------------------------------------------------------------------------- #
def _safe_absmax_vector(
    arr: Optional[np.ndarray], size: int, floor: float = 1e-6
) -> np.ndarray:
    """Return a finite positive 1-D float64 vector of length `size`."""
    if arr is None:
        return np.ones((size,), dtype=np.float64)
    v = np.asarray(arr, dtype=np.float64).reshape(-1)
    if v.size != size:
        return np.ones((size,), dtype=np.float64)
    v = np.abs(v)
    return np.where(np.isfinite(v) & (v > floor), v, 1.0)


def _compute_smooth_scale(
    act_absmax: np.ndarray,
    weight_absmax: np.ndarray,
    *,
    alpha: float,
    min_scale: float = 1e-3,
    max_scale: float = 1e3,
    eps: float = 1e-6,
) -> np.ndarray:
    """Compute per-channel Smooth-Fused scale `s_j = act_j^alpha / weight_j^(1-alpha)`."""
    a = np.maximum(np.asarray(act_absmax, dtype=np.float64), eps)
    w = np.maximum(np.asarray(weight_absmax, dtype=np.float64), eps)
    # Normalize each vector by its geometric mean so overall scale remains O(1)
    a_norm = a / float(np.exp(np.mean(np.log(a))))
    w_norm = w / float(np.exp(np.mean(np.log(w))))
    s = (a_norm ** alpha) / (w_norm ** (1.0 - alpha))
    s = np.where(np.isfinite(s) & (s > 0.0), s, 1.0)
    return np.clip(s, min_scale, max_scale)


def _klt_orthogonal_matrix(
    covariance: np.ndarray, reg: float = 1e-5
) -> np.ndarray:
    """Compute deterministic orthogonal KLT eigenvector matrix `Q` (`Q.T @ Q = I`)."""
    cov = np.asarray(covariance, dtype=np.float64)
    d = cov.shape[0]
    sym = 0.5 * (cov + cov.T) + reg * np.eye(d, dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(sym)
    # Descending eigenvalue order with deterministic column sign convention
    order = np.argsort(-eigvals)
    q = eigvecs[:, order]
    # Canonicalize column signs (largest-magnitude entry positive) for determinism
    max_idx = np.argmax(np.abs(q), axis=0)
    signs = np.sign(q[max_idx, np.arange(d)])
    signs = np.where(signs == 0.0, 1.0, signs)
    q = q * signs[None, :]
    return q


def _weight_cov(weights: Sequence[np.ndarray], *, row_space: bool = False) -> np.ndarray:
    """Compute symmetric second-moment matrix from a sequence of 2-D weights."""
    acc: Optional[np.ndarray] = None
    for w in weights:
        w64 = np.asarray(w, dtype=np.float64)
        c = (w64 @ w64.T) if row_space else (w64.T @ w64)
        acc = c if acc is None else (acc + c)
    assert acc is not None
    return acc / max(1, len(weights))


def _lookup_cal_vec(
    calibration: Optional[Mapping[str, Any]], key: str, size: int
) -> Optional[np.ndarray]:
    if not calibration:
        return None
    val = calibration.get(key)
    if val is None:
        return None
    arr = np.asarray(val, dtype=np.float64)
    if arr.ndim == 1 and arr.size == size and np.all(np.isfinite(arr)):
        return arr
    if arr.ndim >= 2 and arr.shape[-1] == size:
        flat = arr.reshape(-1, size)
        if flat.shape[0] == 0:
            return None
        v = np.max(np.abs(flat), axis=0)
        return v if np.all(np.isfinite(v)) else None
    return None


def _lookup_cal_cov(
    calibration: Optional[Mapping[str, Any]], key: str, size: int
) -> Optional[np.ndarray]:
    if not calibration:
        return None
    val = calibration.get(key)
    if val is None:
        return None
    arr = np.asarray(val, dtype=np.float64)
    if arr.ndim == 2 and arr.shape == (size, size) and np.all(np.isfinite(arr)):
        return arr
    if arr.ndim >= 2 and arr.shape[-1] == size:
        flat = arr.reshape(-1, size)
        if flat.shape[0] == 0:
            return None
        cov = (flat.T @ flat) / float(flat.shape[0])
        return cov if np.all(np.isfinite(cov)) else None
    return None


# --------------------------------------------------------------------------- #
# Block topology discovery from portable state_dict + config
# --------------------------------------------------------------------------- #
def _sublayer_prefixes(config: Any) -> List[Tuple[str, str]]:
    """Return `[(prefix, kind), ...]` for every sublayer in the model.

    `kind` is one of `"mamba"`, `"gdn2"`, `"attention"`, `"moe"`.
    Handles both `block_mode="sequential"` and `block_mode="paired"`.
    """
    n_layers = int(config.n_layers)
    block_mode = getattr(config, "block_mode", "sequential")
    recurrent_kind = "gdn2" if getattr(config, "recurrent_mixer", "mamba2") == "gdn2" else "mamba"
    out: List[Tuple[str, str]] = []
    for i in range(n_layers):
        if block_mode == "paired":
            mixer_kind = "attention" if config.is_attention_layer(i) else recurrent_kind
            out.append((f"layers.{i}.mixer", mixer_kind))
            out.append((f"layers.{i}.moe", "moe"))
        else:
            if config.is_attention_layer(i):
                out.append((f"layers.{i}", "attention"))
            elif config.is_moe_layer(i):
                out.append((f"layers.{i}", "moe"))
            else:
                out.append((f"layers.{i}", recurrent_kind))
    return out


def _block_input_weight_keys(
    sd: Mapping[str, np.ndarray], prefix: str, kind: str
) -> List[str]:
    """Return all 2-D weight keys directly consuming `{prefix}.norm(x)`."""
    keys: List[str] = []
    if kind == "mamba":
        candidates = (f"{prefix}.in_proj.weight",)
    elif kind == "attention":
        candidates = (
            f"{prefix}.qkv_proj.weight",
            f"{prefix}.w_dkv.weight",
            f"{prefix}.w_kr.weight",
            f"{prefix}.q_proj.weight",
            f"{prefix}.q_rope_proj.weight",
            f"{prefix}.g_proj.weight",
        )
    elif kind == "gdn2":
        candidates = (
            f"{prefix}.qkv_proj.weight",
            f"{prefix}.g_proj.weight",
            f"{prefix}.alpha_proj.weight",
            f"{prefix}.b_proj.weight",
            f"{prefix}.w_proj.weight",
            f"{prefix}.gamma_proj.weight",
        )
    elif kind == "moe":
        if f"{prefix}.router.weight" in sd:
            keys.append(f"{prefix}.router.weight")
        for k in sorted(sd.keys()):
            if k.startswith(f"{prefix}.experts.") or k.startswith(f"{prefix}.shared_experts."):
                if k.endswith(".gate.weight") or k.endswith(".up.weight"):
                    keys.append(k)
        return keys
    else:
        candidates = ()
    for k in candidates:
        if k in sd:
            keys.append(k)
    return keys


def _block_output_weight_keys(
    sd: Mapping[str, np.ndarray], prefix: str, kind: str
) -> List[str]:
    """Return all 2-D weight keys projecting back into the `d_model` residual stream."""
    keys: List[str] = []
    if kind in ("mamba", "gdn2"):
        k = f"{prefix}.out_proj.weight"
        if k in sd:
            keys.append(k)
    elif kind == "attention":
        k = f"{prefix}.o_proj.weight"
        if k in sd:
            keys.append(k)
    elif kind == "moe":
        for k in sorted(sd.keys()):
            if k.startswith(f"{prefix}.experts.") or k.startswith(f"{prefix}.shared_experts."):
                if k.endswith(".down.weight"):
                    keys.append(k)
    return keys


def _expert_prefixes(sd: Mapping[str, np.ndarray], moe_prefix: str) -> List[str]:
    """Return sorted prefixes for all routed + shared experts under `moe_prefix`."""
    found: List[str] = []
    for k in sorted(sd.keys()):
        if (
            k.startswith(f"{moe_prefix}.experts.")
            or k.startswith(f"{moe_prefix}.shared_experts.")
        ) and k.endswith(".gate.weight"):
            found.append(k[: -len(".gate.weight")])
    return found


def _has_auxiliary_residual_consumers(config: Any, sd: Mapping[str, np.ndarray]) -> bool:
    """True when Engram, MTP, or critic heads attach to the residual stream."""
    if getattr(config, "use_engram", False):
        return True
    if getattr(config, "mtp_depth", 0) > 0:
        return True
    if getattr(config, "critic_heads", None):
        return True
    for k in sd:
        if k.startswith(("engram", "mtp", "critic")):
            return True
    return False


# --------------------------------------------------------------------------- #
# Individual exact-invariance offline transforms
# --------------------------------------------------------------------------- #
def _apply_residual_permutation(
    sd: Dict[str, np.ndarray],
    sublayers: Sequence[Tuple[str, str]],
    perm: np.ndarray,
) -> None:
    """Apply an exact residual-stream channel permutation `perm` across the model."""
    if "embedding.weight" in sd:
        sd["embedding.weight"] = sd["embedding.weight"][:, perm].copy()
    if "lm_head.weight" in sd:
        sd["lm_head.weight"] = sd["lm_head.weight"][:, perm].copy()
    if "norm_f.weight" in sd and sd["norm_f.weight"].size == perm.size:
        sd["norm_f.weight"] = sd["norm_f.weight"][perm].copy()

    for prefix, kind in sublayers:
        norm_k = f"{prefix}.norm.weight"
        if norm_k in sd:
            sd[norm_k] = sd[norm_k][perm].copy()
        for k in _block_input_weight_keys(sd, prefix, kind):
            sd[k] = sd[k][:, perm].copy()
        for k in _block_output_weight_keys(sd, prefix, kind):
            sd[k] = sd[k][perm, :].copy()


def _clamp_scale_for_fp16(
    scale: np.ndarray,
    div_arr: np.ndarray,
    div_is_fp16: bool,
    mul_arrs: Sequence[Tuple[np.ndarray, bool]],
    *,
    div_axis: Optional[int] = None,
) -> np.ndarray:
    """Dynamically clamp per-channel smooth scales so float16 casts never overflow."""
    if not div_is_fp16 and not any(is_fp16 for _, is_fp16 in mul_arrs):
        return scale
    fp16_safe = 0.5 * float(np.finfo(np.float16).max)
    lo = np.zeros_like(scale, dtype=np.float64)
    hi = np.full_like(scale, np.inf, dtype=np.float64)
    if div_is_fp16:
        div_max = (
            np.abs(div_arr)
            if div_axis is None
            else np.max(np.abs(div_arr), axis=div_axis)
        )
        lo = np.maximum(lo, div_max / fp16_safe)
    for arr, is_fp16 in mul_arrs:
        if is_fp16:
            col_max = np.max(np.abs(arr), axis=0)
            with np.errstate(divide="ignore"):
                bound = np.where(col_max > 0.0, fp16_safe / col_max, np.inf)
            hi = np.minimum(hi, bound)
    return np.where(lo <= hi, np.clip(scale, lo, hi), 1.0)


def _apply_residual_klt(
    sd: Dict[str, np.ndarray],
    sublayers: Sequence[Tuple[str, str]],
    d_model: int,
    calibration: Optional[Mapping[str, Any]],
) -> Optional[np.ndarray]:
    """Fold block norms + apply orthogonal residual KLT `Q_d` (untied or uniform `norm_f`).

    Returns `q_d` (`(d_model, d_model)` float64 orthogonal matrix) when applied, or `None`
    if no input weights were found.
    """
    # Step 1: fold every block's pre-norm weight into its downstream input linears
    # so RMSNorm becomes strictly orthogonal-equivariant (gamma == 1).
    for prefix, kind in sublayers:
        norm_k = f"{prefix}.norm.weight"
        if norm_k not in sd:
            continue
        gamma = np.asarray(sd[norm_k], dtype=np.float64)
        for k in _block_input_weight_keys(sd, prefix, kind):
            w64 = np.asarray(sd[k], dtype=np.float64)
            sd[k] = (w64 * gamma[None, :]).astype(sd[k].dtype)
        sd[norm_k] = np.ones((d_model,), dtype=sd[norm_k].dtype)

    # Step 2: fold norm_f into untied lm_head (if tied, caller already verified uniform norm_f).
    if "lm_head.weight" in sd and "norm_f.weight" in sd:
        gamma_f = np.asarray(sd["norm_f.weight"], dtype=np.float64)
        lm64 = np.asarray(sd["lm_head.weight"], dtype=np.float64)
        sd["lm_head.weight"] = (lm64 * gamma_f[None, :]).astype(sd["lm_head.weight"].dtype)
        sd["norm_f.weight"] = np.ones((d_model,), dtype=sd["norm_f.weight"].dtype)

    # Step 3: compute orthogonal Q_d via KLT of residual calibration or input weights
    cov = _lookup_cal_cov(calibration, "residual", d_model)
    if cov is None:
        in_weights = [
            sd[k]
            for prefix, kind in sublayers
            for k in _block_input_weight_keys(sd, prefix, kind)
        ]
        if not in_weights:
            return None
        cov = _weight_cov(in_weights, row_space=False)
    q_d = _klt_orthogonal_matrix(cov)

    # Step 4: fold Q_d into embedding, lm_head, all input projections, and all output projections
    if "embedding.weight" in sd:
        emb64 = np.asarray(sd["embedding.weight"], dtype=np.float64)
        sd["embedding.weight"] = (emb64 @ q_d).astype(sd["embedding.weight"].dtype)
    if "lm_head.weight" in sd:
        lm64 = np.asarray(sd["lm_head.weight"], dtype=np.float64)
        sd["lm_head.weight"] = (lm64 @ q_d).astype(sd["lm_head.weight"].dtype)
    for prefix, kind in sublayers:
        for k in _block_input_weight_keys(sd, prefix, kind):
            w64 = np.asarray(sd[k], dtype=np.float64)
            sd[k] = (w64 @ q_d).astype(sd[k].dtype)
        for k in _block_output_weight_keys(sd, prefix, kind):
            w64 = np.asarray(sd[k], dtype=np.float64)
            sd[k] = (q_d.T @ w64).astype(sd[k].dtype)
    return q_d


def _rotated_cal_absmax(
    val: Any, q_d: np.ndarray, size: int
) -> Optional[np.ndarray]:
    """Rotate 2-D (or higher-D) calibration activations into `q_d` basis and return absmax."""
    if val is None:
        return None
    arr = np.asarray(val, dtype=np.float64)
    if arr.ndim < 2 or arr.shape[-1] != size:
        return None
    flat = arr.reshape(-1, size)
    if flat.shape[0] == 0 or not np.all(np.isfinite(flat)):
        return None
    v = np.max(np.abs(flat @ q_d), axis=0)
    return v if np.all(np.isfinite(v)) else None


def _apply_prenorm_smooth(
    sd: Dict[str, np.ndarray],
    sublayers: Sequence[Tuple[str, str]],
    d_model: int,
    *,
    calibration: Optional[Mapping[str, Any]],
    alpha: float,
    residual_perm: Optional[np.ndarray] = None,
    residual_q: Optional[np.ndarray] = None,
) -> None:
    """Fold per-channel Smooth-Fused scales between each block's `norm` and its input linears."""
    for prefix, kind in sublayers:
        norm_k = f"{prefix}.norm.weight"
        if norm_k not in sd:
            continue
        in_keys = _block_input_weight_keys(sd, prefix, kind)
        if not in_keys:
            continue

        # Exclude router from driving the weight max when expert weights exist
        # (router stays FP16/FP32, whereas expert linears are W4 quantized).
        quant_keys = [k for k in in_keys if not k.endswith(".router.weight")] or in_keys
        w_absmax = np.zeros((d_model,), dtype=np.float64)
        for k in quant_keys:
            w_absmax = np.maximum(w_absmax, np.max(np.abs(np.asarray(sd[k], dtype=np.float64)), axis=0))

        act_vec: Optional[np.ndarray] = None
        if residual_q is not None:
            # Residual stream was orthogonally rotated by Q_d: only 2-D+ calibration
            # activations can be rotated into the Q_d basis (`acts @ Q_d`); 1-D unrotated
            # absmax vectors cannot be rotated and fall back to weight-only scaling.
            if calibration:
                act_vec = _rotated_cal_absmax(calibration.get(f"{prefix}.norm"), residual_q, d_model)
                if act_vec is None and kind == "moe":
                    bal = calibration.get(f"{prefix}.moe_balanced")
                    if isinstance(bal, Mapping) and isinstance(
                        bal.get("per_expert_activations"), Mapping
                    ):
                        per_exp = []
                        for ea in bal["per_expert_activations"].values():
                            v = _rotated_cal_absmax(ea, residual_q, d_model)
                            if v is not None:
                                per_exp.append(v)
                        if per_exp:
                            act_vec = np.max(np.stack(per_exp, axis=0), axis=0)
        else:
            act_vec = _lookup_cal_vec(calibration, f"{prefix}.norm", d_model)
            if act_vec is None and kind == "moe":
                # Support expert-balanced calibration dict keyed by `{prefix}.moe_balanced`
                bal = (calibration or {}).get(f"{prefix}.moe_balanced")
                if isinstance(bal, Mapping) and "per_expert_absmax" in bal:
                    per_exp = [
                        np.asarray(v, dtype=np.float64)
                        for v in bal["per_expert_absmax"].values()
                        if v is not None and np.asarray(v).size == d_model
                    ]
                    if per_exp:
                        act_vec = np.max(np.stack(per_exp, axis=0), axis=0)
            if act_vec is not None and residual_perm is not None:
                act_vec = act_vec[residual_perm]
        act_absmax = _safe_absmax_vector(act_vec, d_model)
        # In weight-only W4+KV8, RMSNorm stays FP16/FP32. When no activation outlier
        # vector is supplied, migrate weight column outliers fully into RMSNorm (alpha=0).
        eff_alpha = float(alpha) if act_vec is not None else 0.0
        scale = _compute_smooth_scale(act_absmax, w_absmax, alpha=eff_alpha)
        gamma64 = np.asarray(sd[norm_k], dtype=np.float64)
        in_arrs = [(np.asarray(sd[k], dtype=np.float64), sd[k].dtype == np.float16) for k in in_keys]
        scale = _clamp_scale_for_fp16(
            scale,
            gamma64,
            sd[norm_k].dtype == np.float16,
            in_arrs,
            div_axis=None,
        )
        sd[norm_k] = (gamma64 / scale).astype(sd[norm_k].dtype)
        for k, (w64, _) in zip(in_keys, in_arrs):
            sd[k] = (w64 * scale[None, :]).astype(sd[k].dtype)


def _apply_swiglu_smooth(
    sd: Dict[str, np.ndarray],
    sublayers: Sequence[Tuple[str, str]],
    *,
    calibration: Optional[Mapping[str, Any]],
    alpha: float,
) -> None:
    """Fold positive `up` <-> `down` Smooth-Fused scales in every MoE SwiGLU expert."""
    for prefix, kind in sublayers:
        if kind != "moe":
            continue
        for exp_prefix in _expert_prefixes(sd, prefix):
            up_k = f"{exp_prefix}.up.weight"
            down_k = f"{exp_prefix}.down.weight"
            if up_k not in sd or down_k not in sd:
                continue
            w_up = np.asarray(sd[up_k], dtype=np.float64)      # (d_ff, d_model)
            w_down = np.asarray(sd[down_k], dtype=np.float64)  # (d_model, d_ff)
            d_ff = w_up.shape[0]

            up_mag = _lookup_cal_vec(calibration, f"{exp_prefix}.up", d_ff)
            if up_mag is None:
                up_mag = np.max(np.abs(w_up), axis=1)
            down_mag = np.max(np.abs(w_down), axis=0)

            scale = _compute_smooth_scale(up_mag, down_mag, alpha=alpha)
            scale = _clamp_scale_for_fp16(
                scale,
                w_up,
                sd[up_k].dtype == np.float16,
                [(w_down, sd[down_k].dtype == np.float16)],
                div_axis=1,
            )
            sd[up_k] = (w_up / scale[:, None]).astype(sd[up_k].dtype)
            sd[down_k] = (w_down * scale[None, :]).astype(sd[down_k].dtype)


def _apply_ssm_bc_klt(
    sd: Dict[str, np.ndarray],
    sublayers: Sequence[Tuple[str, str]],
    config: Any,
    *,
    calibration: Optional[Mapping[str, Any]],
) -> None:
    """Apply MambaQuant KLT orthogonal rotation `Q_N` to SSM `B` and `C` projections."""
    dt_rank = int(config.dt_rank_resolved)
    d_state = int(config.d_state)
    for prefix, kind in sublayers:
        if kind != "mamba":
            continue
        x_proj_k = f"{prefix}.ssm.x_proj.weight"
        if x_proj_k not in sd:
            continue
        w_x = np.asarray(sd[x_proj_k], dtype=np.float64)
        if w_x.shape[0] != dt_rank + 2 * d_state:
            continue
        w_b = w_x[dt_rank : dt_rank + d_state, :]
        w_c = w_x[dt_rank + d_state : dt_rank + 2 * d_state, :]

        cov = _lookup_cal_cov(calibration, f"{prefix}.ssm.bc", d_state)
        if cov is None:
            cov = _weight_cov([w_b, w_c], row_space=True)
        q_n = _klt_orthogonal_matrix(cov)

        w_x_new = w_x.copy()
        w_x_new[dt_rank : dt_rank + d_state, :] = q_n.T @ w_b
        w_x_new[dt_rank + d_state : dt_rank + 2 * d_state, :] = q_n.T @ w_c
        sd[x_proj_k] = w_x_new.astype(sd[x_proj_k].dtype)


def _apply_attention_vo_klt(
    sd: Dict[str, np.ndarray],
    sublayers: Sequence[Tuple[str, str]],
    config: Any,
    *,
    calibration: Optional[Mapping[str, Any]],
) -> None:
    """Apply per-head KLT orthogonal rotation `Q_v` to Attention `V` and `O` projections.

    Skipped when `attn_output_gate=True` because the elementwise sigmoid output gate
    does not commute with an arbitrary orthogonal rotation.
    """
    if getattr(config, "attn_output_gate", False):
        return
    n_heads = int(config.n_attn_heads_resolved)
    n_kv_heads = int(config.n_kv_heads_resolved)
    head_dim = int(config.attn_head_dim)
    n_rep = n_heads // n_kv_heads
    d_attn = n_heads * head_dim
    d_kv = n_kv_heads * head_dim
    use_mla = bool(getattr(config, "use_mla", False))

    for prefix, kind in sublayers:
        if kind != "attention":
            continue
        o_k = f"{prefix}.o_proj.weight"
        if o_k not in sd:
            continue
        w_o = np.asarray(sd[o_k], dtype=np.float64).copy()  # (d_model, d_attn)

        if use_mla:
            uv_k = f"{prefix}.w_uv.weight"
            if uv_k not in sd:
                continue
            w_uv = np.asarray(sd[uv_k], dtype=np.float64).copy()  # (d_attn, dc)
            for h in range(n_heads):
                sl = slice(h * head_dim, (h + 1) * head_dim)
                v_h = w_uv[sl, :]
                o_h = w_o[:, sl]
                cov = _lookup_cal_cov(calibration, f"{prefix}.v_head.{h}", head_dim)
                if cov is None:
                    cov = 0.5 * (v_h @ v_h.T + o_h.T @ o_h)
                q_v = _klt_orthogonal_matrix(cov)
                w_uv[sl, :] = q_v.T @ v_h
                w_o[:, sl] = o_h @ q_v
            sd[uv_k] = w_uv.astype(sd[uv_k].dtype)
            sd[o_k] = w_o.astype(sd[o_k].dtype)
        else:
            qkv_k = f"{prefix}.qkv_proj.weight"
            if qkv_k not in sd:
                continue
            w_qkv = np.asarray(sd[qkv_k], dtype=np.float64).copy()
            v_offset = d_attn + d_kv
            for h_kv in range(n_kv_heads):
                v_sl = slice(v_offset + h_kv * head_dim, v_offset + (h_kv + 1) * head_dim)
                v_h = w_qkv[v_sl, :]
                o_group = [
                    w_o[:, (h_kv * n_rep + r) * head_dim : (h_kv * n_rep + r + 1) * head_dim]
                    for r in range(n_rep)
                ]
                cov = _lookup_cal_cov(calibration, f"{prefix}.v_head.{h_kv}", head_dim)
                if cov is None:
                    o_cov = sum(oh.T @ oh for oh in o_group) / float(n_rep)
                    cov = 0.5 * (v_h @ v_h.T + o_cov)
                q_v = _klt_orthogonal_matrix(cov)
                w_qkv[v_sl, :] = q_v.T @ v_h
                for r in range(n_rep):
                    o_sl = slice(
                        (h_kv * n_rep + r) * head_dim,
                        (h_kv * n_rep + r + 1) * head_dim,
                    )
                    w_o[:, o_sl] = w_o[:, o_sl] @ q_v
            sd[qkv_k] = w_qkv.astype(sd[qkv_k].dtype)
            sd[o_k] = w_o.astype(sd[o_k].dtype)


def _apply_mamba_channel_sorting(
    sd: Dict[str, np.ndarray],
    sublayers: Sequence[Tuple[str, str]],
    config: Any,
    *,
    calibration: Optional[Mapping[str, Any]],
    sort_heads: bool,
) -> None:
    """Quamba2 intra-head (and optional head-unit) channel sorting for Mamba-2 blocks."""
    n_heads = int(config.n_heads)
    head_dim = int(config.head_dim)
    d_inner = int(config.d_inner)

    for prefix, kind in sublayers:
        if kind != "mamba":
            continue
        in_k = f"{prefix}.in_proj.weight"
        out_k = f"{prefix}.out_proj.weight"
        conv_w_k = f"{prefix}.conv.weight"
        conv_b_k = f"{prefix}.conv.bias"
        x_proj_k = f"{prefix}.ssm.x_proj.weight"
        if in_k not in sd or out_k not in sd or x_proj_k not in sd:
            continue

        w_out = np.asarray(sd[out_k], dtype=np.float64)
        act_vec = _lookup_cal_vec(calibration, f"{prefix}.out_proj", d_inner)
        act_scale = _safe_absmax_vector(act_vec, d_inner)
        # Cluster channels with similar combined outlier magnitude into the same W4 group
        ch_score = np.max(np.abs(w_out), axis=0) * act_scale

        if sort_heads and all(
            k in sd
            for k in (
                f"{prefix}.ssm.A_log",
                f"{prefix}.ssm.D",
                f"{prefix}.ssm.dt_proj.weight",
                f"{prefix}.ssm.dt_proj.bias",
            )
        ):
            head_scores = np.array(
                [float(np.max(ch_score[h * head_dim : (h + 1) * head_dim])) for h in range(n_heads)]
            )
            head_perm = np.argsort(-head_scores, kind="stable")
            for hk in (f"{prefix}.ssm.A_log", f"{prefix}.ssm.D", f"{prefix}.ssm.dt_proj.bias"):
                sd[hk] = sd[hk][head_perm].copy()
            dt_w_k = f"{prefix}.ssm.dt_proj.weight"
            sd[dt_w_k] = sd[dt_w_k][head_perm, :].copy()
        else:
            head_perm = np.arange(n_heads, dtype=np.int64)

        perm_parts: List[np.ndarray] = []
        for h in head_perm:
            start = int(h) * head_dim
            end = start + head_dim
            local_order = np.argsort(-ch_score[start:end], kind="stable")
            perm_parts.append(start + local_order)
        perm = np.concatenate(perm_parts).astype(np.int64)

        w_in_new = np.empty_like(sd[in_k])
        w_in_new[:d_inner, :] = sd[in_k][:d_inner, :][perm, :]
        w_in_new[d_inner:, :] = sd[in_k][d_inner:, :][perm, :]
        sd[in_k] = w_in_new
        if conv_w_k in sd:
            sd[conv_w_k] = sd[conv_w_k][perm, ...].copy()
        if conv_b_k in sd:
            sd[conv_b_k] = sd[conv_b_k][perm].copy()
        sd[x_proj_k] = sd[x_proj_k][:, perm].copy()
        sd[out_k] = sd[out_k][:, perm].copy()


def _apply_moe_dff_sorting(
    sd: Dict[str, np.ndarray],
    sublayers: Sequence[Tuple[str, str]],
    *,
    calibration: Optional[Mapping[str, Any]],
) -> None:
    """Sort each MoE expert's intermediate `d_ff` channels by outlier magnitude."""
    for prefix, kind in sublayers:
        if kind != "moe":
            continue
        for exp_prefix in _expert_prefixes(sd, prefix):
            gate_k = f"{exp_prefix}.gate.weight"
            up_k = f"{exp_prefix}.up.weight"
            down_k = f"{exp_prefix}.down.weight"
            if gate_k not in sd or up_k not in sd or down_k not in sd:
                continue
            w_down = np.asarray(sd[down_k], dtype=np.float64)
            d_ff = w_down.shape[1]
            act_vec = _lookup_cal_vec(calibration, f"{exp_prefix}.down", d_ff)
            act_scale = _safe_absmax_vector(act_vec, d_ff)
            score = np.max(np.abs(w_down), axis=0) * act_scale
            perm = np.argsort(-score, kind="stable")
            sd[gate_k] = sd[gate_k][perm, :].copy()
            sd[up_k] = sd[up_k][perm, :].copy()
            sd[down_k] = sd[down_k][:, perm].copy()


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def apply_offline_rotations(
    state_dict: Mapping[str, np.ndarray],
    config: Any,
    *,
    method: str = "smooth_klt",
    calibration: Optional[Mapping[str, Any]] = None,
    alpha: float = 0.5,
) -> Dict[str, np.ndarray]:
    """Apply offline Quamba2 / MambaQuant outlier suppression to a portable state dict.

    All transforms fold strictly into existing weights and `RMSNorm` parameters,
    preserving identical keys, shapes, and FP32 forward equivalence (`rtol=1e-4,
    atol=1e-4` before quantization) with zero runtime rotation overhead.

    Args:
        state_dict: Portable `{name: np.ndarray}` weight dict.
        config: `MambaConfig` describing the checkpoint topology.
        method: One of `"none"`, `"smooth_klt"`, `"quamba2"`. Passing plain
            Hadamard aliases (`"hadamard"`, `"quarot"`, `"walsh_hadamard"`,
            `"plain_hadamard"`, `"wht"`) raises `ValueError`.
        calibration: Optional dict of per-layer calibration activation statistics
            (1-D channel absmax vectors, 2-D covariance/activation matrices, or
            `{prefix}.moe_balanced` outputs from `expert_balanced_calibration_sample`).
        alpha: Smooth-Fused migration strength in `[0.0, 1.0]` (default `0.5`).

    Returns:
        New `{name: np.ndarray}` state dict with identical keys and shapes.
    """
    norm_method = validate_rotation_method(method)
    if not (0.0 <= float(alpha) <= 1.0):
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha!r}")

    out: Dict[str, np.ndarray] = {k: np.array(v, copy=True) for k, v in state_dict.items()}
    if norm_method == "none":
        return out

    d_model = int(config.d_model)
    sublayers = _sublayer_prefixes(config)

    # 1. Residual-stream transform (only when no auxiliary Engram/MTP/critic consumers attach)
    residual_perm: Optional[np.ndarray] = None
    residual_q: Optional[np.ndarray] = None
    if not _has_auxiliary_residual_consumers(config, out):
        tie_embeddings = bool(getattr(config, "tie_embeddings", True))
        norm_f = out.get("norm_f.weight")
        norm_f_uniform = (
            norm_f is None
            or norm_f.size == 0
            or float(np.max(np.abs(np.asarray(norm_f, dtype=np.float64) - float(norm_f.flat[0]))))
            < 1e-7
        )
        can_use_residual_klt = (
            norm_method == "smooth_klt"
            and ((not tie_embeddings and "lm_head.weight" in out) or norm_f_uniform)
        )
        if can_use_residual_klt:
            residual_q = _apply_residual_klt(out, sublayers, d_model, calibration)
        else:
            # Exact permutation-equivariant residual channel sorting (invariant even
            # with tied embeddings + non-uniform norm_f.weight).
            res_score = np.zeros((d_model,), dtype=np.float64)
            for prefix, kind in sublayers:
                for k in _block_input_weight_keys(out, prefix, kind):
                    if not k.endswith(".router.weight"):
                        res_score = np.maximum(
                            res_score,
                            np.max(np.abs(np.asarray(out[k], dtype=np.float64)), axis=0),
                        )
            act_res = _lookup_cal_vec(calibration, "residual", d_model)
            if act_res is not None:
                res_score = res_score * _safe_absmax_vector(act_res, d_model)
            if float(np.max(res_score)) > 0.0:
                residual_perm = np.argsort(-res_score, kind="stable")
                _apply_residual_permutation(out, sublayers, residual_perm)

    # 2. Pre-Norm Smooth-Fused scaling (exact for all block types)
    _apply_prenorm_smooth(
        out,
        sublayers,
        d_model,
        calibration=calibration,
        alpha=float(alpha),
        residual_perm=residual_perm,
        residual_q=residual_q,
    )

    # 3. SwiGLU up <-> down Smooth-Fused scaling for MoE experts
    _apply_swiglu_smooth(out, sublayers, calibration=calibration, alpha=float(alpha))

    # 4. Orthogonal KLT rotations (MambaQuant smooth_klt only)
    if norm_method == "smooth_klt":
        _apply_ssm_bc_klt(out, sublayers, config, calibration=calibration)
        _apply_attention_vo_klt(out, sublayers, config, calibration=calibration)

    # 5. Quamba2 / MambaQuant channel sorting (aligns W4 group-64 boundaries)
    _apply_mamba_channel_sorting(
        out,
        sublayers,
        config,
        calibration=calibration,
        sort_heads=(norm_method == "quamba2"),
    )
    _apply_moe_dff_sorting(out, sublayers, calibration=calibration)

    return out

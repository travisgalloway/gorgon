"""Portable annealing checkpoint souping (OLMo-2 style, arXiv:2501.00656, #490).

ABOVE THE SEAM — pure numpy + safetensors + stdlib at module load; never imports
``mlx``, ``torch``, or ``bitsandbytes``. Optional backend loadability and finite
validation-loss checks resolve backends lazily inside ``verify_soup_val_loss``.
"""

from __future__ import annotations

import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..data.r2_sync import sha256_file
from ..model.blocks import MambaConfig, load_config
from .checkpoint import (
    _atomic_write_text,
    check_weight_keys,
    load_config_sidecar,
    load_quant_sidecar,
    load_weights_dict,
    save_weights,
)
from .consolidate import (
    _check_finite_weights,
    available_backends,
    resolve_source_weights,
)

_ARCH_COMPAT_FIELDS = (
    "d_model",
    "n_layers",
    "d_state",
    "expand",
    "d_conv",
    "head_dim",
    "vocab_size",
    "tie_embeddings",
    "attn_every",
    "attn_layers",
    "n_attn_heads",
    "n_kv_heads",
    "attn_qk_norm",
    "attn_output_gate",
    "rope_base",
    "block_mode",
    "use_mla",
    "mla_latent_dim",
    "mla_rope_dim",
    "moe_every",
    "n_experts",
    "top_k",
    "moe_d_ff",
    "n_shared_experts",
    "use_engram",
    "engram_layers",
    "engram_orders",
    "engram_n_heads",
    "engram_head_dim",
    "engram_table_size",
    "mtp_depth",
)


def validate_soup_weights(
    n_sources: int,
    weights: Optional[Sequence[float]] = None,
    *,
    normalize: bool = False,
) -> List[float]:
    """Validate and resolve per-checkpoint averaging weights."""
    if n_sources < 2:
        raise ValueError(f"checkpoint souping requires at least 2 sources, got {n_sources}")

    if weights is None:
        return [1.0 / float(n_sources)] * n_sources

    if len(weights) != n_sources:
        raise ValueError(
            f"weights length ({len(weights)}) must match number of sources ({n_sources})"
        )

    vals: List[float] = []
    for i, w in enumerate(weights):
        if isinstance(w, bool) or not isinstance(w, (int, float)):
            raise ValueError(f"weight[{i}] must be numeric, got {w!r}")
        fw = float(w)
        if not math.isfinite(fw) or fw <= 0.0:
            raise ValueError(f"weight[{i}] must be finite and > 0, got {fw!r}")
        vals.append(fw)

    total = sum(vals)
    if normalize:
        return [v / total for v in vals]

    if abs(total - 1.0) > 1e-6:
        raise ValueError(
            f"soup weights must sum to 1.0 within 1e-6 (got {total:.8f}; pass normalize_weights=True to normalize)"
        )
    return vals


def _check_compatible_configs(configs: Sequence[MambaConfig]) -> None:
    if len(configs) < 2:
        return
    ref = configs[0]
    for idx, cfg in enumerate(configs[1:], start=1):
        mismatches: List[str] = []
        for field_name in _ARCH_COMPAT_FIELDS:
            v0 = getattr(ref, field_name, None)
            vi = getattr(cfg, field_name, None)
            if v0 != vi:
                mismatches.append(f"{field_name}: {v0!r} != {vi!r}")
        if mismatches:
            raise ValueError(
                f"checkpoint {idx} config is incompatible with checkpoint 0: "
                + ", ".join(mismatches)
            )


def average_weight_dicts(
    weight_dicts: Sequence[Dict[str, np.ndarray]],
    weights: Optional[Sequence[float]] = None,
    *,
    normalize_weights: bool = False,
) -> Dict[str, np.ndarray]:
    """Compute the fp32-accumulated weighted average of 2+ portable weight dicts.

    Validates identical keys, shapes, dtypes, and finite values across all inputs,
    accumulates floating-point tensors in ``np.float32``, and casts each tensor back
    to its original dtype.
    """
    n_sources = len(weight_dicts)
    resolved_weights = validate_soup_weights(n_sources, weights, normalize=normalize_weights)

    ref = weight_dicts[0]
    _check_finite_weights(ref)
    for idx, wd in enumerate(weight_dicts[1:], start=1):
        _check_finite_weights(wd)
        check_weight_keys(wd, ref, where=f"checkpoint_soup[source_{idx}]")
        for key, ref_arr in ref.items():
            cur_arr = np.asarray(wd[key])
            ref_np = np.asarray(ref_arr)
            if cur_arr.dtype != ref_np.dtype:
                raise ValueError(
                    f"dtype mismatch for tensor {key!r} in source {idx}: "
                    f"expected {ref_np.dtype}, got {cur_arr.dtype}"
                )

    averaged: Dict[str, np.ndarray] = {}
    for key, ref_val in ref.items():
        ref_arr = np.asarray(ref_val)
        orig_dtype = ref_arr.dtype
        if np.issubdtype(orig_dtype, np.floating):
            acc = np.zeros(ref_arr.shape, dtype=np.float64)
            for w_i, wd in zip(resolved_weights, weight_dicts):
                acc += float(w_i) * np.asarray(wd[key], dtype=np.float64)
            averaged[key] = acc.astype(np.float32).astype(orig_dtype)
        else:
            averaged[key] = ref_arr.copy()

    _check_finite_weights(averaged)
    return averaged


def _cross_entropy_from_logits_np(logits: np.ndarray, targets: np.ndarray) -> float:
    """Compute mean scalar cross-entropy loss in fp32 from logits ``(B, T, V)`` and targets ``(B, T)``."""
    logits_f32 = np.asarray(logits, dtype=np.float32)
    targets_i64 = np.asarray(targets, dtype=np.int64)
    if logits_f32.ndim != 3:
        raise ValueError(f"expected 3D logits (B, T, V), got shape {logits_f32.shape}")
    if targets_i64.shape != logits_f32.shape[:2]:
        raise ValueError(
            f"target shape {targets_i64.shape} does not match logits prefix {logits_f32.shape[:2]}"
        )
    if not np.all(np.isfinite(logits_f32)):
        raise ValueError("forward pass produced non-finite logits")

    shifted = logits_f32 - np.max(logits_f32, axis=-1, keepdims=True)
    log_denom = np.log(np.sum(np.exp(shifted), axis=-1))
    b_idx, t_idx = np.indices(targets_i64.shape)
    gold_logits = shifted[b_idx, t_idx, targets_i64]
    nll = log_denom - gold_logits
    loss = float(np.mean(nll))
    if not math.isfinite(loss):
        raise ValueError(f"validation loss is non-finite: {loss!r}")
    return loss


def verify_soup_val_loss(
    weights_path: Path | str,
    cfg: MambaConfig,
    tokens: Optional[np.ndarray] = None,
    backend_name: str = "cuda",
    *,
    model_factory: Optional[Callable[[MambaConfig], Any]] = None,
) -> dict:
    """Strictly load souped weights into a backend and assert finite logits + finite val loss."""
    if model_factory is not None:
        model = model_factory(cfg)
        backend_label = backend_name
        to_numpy = lambda x: np.asarray(x)
    else:
        from ..model.backend import get_backend

        backend = get_backend(backend_name)
        model = backend.model_cls(cfg)
        backend_label = backend.name
        to_numpy = backend.to_numpy

    weights = load_weights_dict(str(weights_path))
    check_weight_keys(
        weights,
        model._portable_state_dict(),
        where=f"checkpoint_soup[{backend_label}]:{weights_path}",
    )
    model._load_portable(weights)

    if tokens is None:
        seq = max(2, min(9, int(cfg.seq_len)))
        tok_arr = (np.arange(seq, dtype=np.int64) % int(cfg.vocab_size))[None, :]
    else:
        tok_arr = np.asarray(tokens, dtype=np.int64)
        if tok_arr.ndim == 1:
            tok_arr = tok_arr[None, :]
        if tok_arr.ndim != 2 or tok_arr.shape[1] < 2:
            raise ValueError(
                f"val_tokens must be 1D (T>=2) or 2D (B, T>=2), got shape {tok_arr.shape}"
            )

    inp = tok_arr[:, :-1]
    tgt = tok_arr[:, 1:]
    logits = model.forward(inp)
    logits_np = to_numpy(logits)
    expected_shape = (int(inp.shape[0]), int(inp.shape[1]), int(cfg.vocab_size))
    if tuple(logits_np.shape) != expected_shape:
        raise ValueError(
            f"Backend {backend_label} forward shape mismatch: "
            f"expected {expected_shape}, got {tuple(logits_np.shape)}"
        )
    val_loss = _cross_entropy_from_logits_np(logits_np, tgt)
    return {
        "backend": backend_label,
        "status": "passed",
        "val_loss": val_loss,
        "n_tokens": int(tgt.size),
        "logits_shape": list(logits_np.shape),
    }


def soup_checkpoints(
    sources: Sequence[Path | str],
    out_dir: Path | str,
    *,
    weights: Optional[Sequence[float]] = None,
    normalize_weights: bool = False,
    config_path: Optional[Path | str] = None,
    verify_backends: Sequence[str] = ("auto",),
    val_tokens: Optional[np.ndarray] = None,
    model_factory: Optional[Callable[[MambaConfig], Any]] = None,
) -> dict:
    """Average 2+ checkpoints into canonical ``weights.safetensors`` + ``soup_manifest.json``.

    All validation and optional backend/val-loss checks complete inside a temporary
    staging directory before any artifact is written to ``out_dir``, so errors never
    leave behind a partial output checkpoint.
    """
    resolved_weights = validate_soup_weights(
        len(sources), weights, normalize=normalize_weights
    )

    with tempfile.TemporaryDirectory(prefix="gorgon-soup-") as tmp_str:
        tmp_root = Path(tmp_str)
        weight_dicts: List[Dict[str, np.ndarray]] = []
        source_records: List[Dict[str, Any]] = []
        sidecar_configs: List[MambaConfig] = []
        quant_blocks: List[Optional[dict]] = []

        for idx, src in enumerate(sources):
            src_work = tmp_root / f"src_{idx}"
            src_work.mkdir(parents=True, exist_ok=True)
            w_path, s_meta = resolve_source_weights(src, work_dir=src_work)
            wd = load_weights_dict(str(w_path))
            weight_dicts.append(wd)

            sidecar_cfg = load_config_sidecar(str(w_path))
            if sidecar_cfg is not None:
                sidecar_configs.append(sidecar_cfg)
            quant_blocks.append(load_quant_sidecar(str(w_path)))

            source_records.append({
                **s_meta,
                "resolved_path": str(w_path),
                "weight": float(resolved_weights[idx]),
                "sha256": sha256_file(w_path),
            })

        if any(qb is not None for qb in quant_blocks):
            raise ValueError("checkpoint souping does not support pre-quantized checkpoints")

        if config_path is not None:
            cfg = load_config(str(config_path))
            cfg.validate()
            if sidecar_configs:
                _check_compatible_configs([cfg, *sidecar_configs])
        else:
            if not sidecar_configs:
                raise ValueError(
                    "No config sidecar found for any source checkpoint and no --config was supplied"
                )
            _check_compatible_configs(sidecar_configs)
            cfg = sidecar_configs[0]
            cfg.validate()

        souped_weights = average_weight_dicts(
            weight_dicts,
            resolved_weights,
            normalize_weights=False,
        )

        # Stage weights and verify BEFORE creating/modifying out_dir.
        staged_dir = tmp_root / "staged"
        staged_dir.mkdir(parents=True, exist_ok=True)
        staged_weights = staged_dir / "weights.safetensors"
        save_weights(souped_weights, str(staged_weights), config=cfg)

        if model_factory is not None:
            target_backends = list(verify_backends) if verify_backends else ["custom"]
        elif len(verify_backends) == 1 and verify_backends[0] == "auto":
            target_backends = available_backends()
        else:
            target_backends = list(verify_backends)

        backend_checks: List[dict] = []
        for bname in target_backends:
            backend_checks.append(
                verify_soup_val_loss(
                    staged_weights,
                    cfg,
                    tokens=val_tokens,
                    backend_name=bname,
                    model_factory=model_factory,
                )
            )

        out_root = Path(out_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        out_weights = out_root / "weights.safetensors"
        save_weights(souped_weights, str(out_weights), config=cfg)
        out_sidecar = Path(str(out_weights) + ".config.json")

        total_params = sum(
            int(np.asarray(v).size)
            for k, v in souped_weights.items()
            if not k.startswith("moe_route_bias.")
        )
        manifest: Dict[str, Any] = {
            "schema_version": 1,
            "created_at": time.time(),
            "n_sources": len(sources),
            "sources": source_records,
            "weights_file": out_weights.name,
            "weights_sha256": sha256_file(out_weights),
            "weights_bytes": out_weights.stat().st_size,
            "config_file": out_sidecar.name,
            "config_sha256": sha256_file(out_sidecar),
            "n_tensors": len(souped_weights),
            "total_parameters": total_params,
            "verified_backends": backend_checks,
        }
        manifest_path = out_root / "soup_manifest.json"
        _atomic_write_text(str(manifest_path), json.dumps(manifest, indent=2))
        return manifest

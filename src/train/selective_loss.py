"""Portable selective token loss weighting (#549, Rho-1 / online ESLM).

ABOVE THE SEAM — pure NumPy + stdlib only (MUST NEVER import `mlx`, `torch`, or
`bitsandbytes`; guarded by `tests/test_import_guard.py::PORTABLE_MODULES`).

Concentrates pretraining cross-entropy loss on high-excess-loss tokens without
skipping Mamba-2 forward SSM recurrence:
  - `mode="off"` (default): disabled; byte-identical pass-through.
  - `mode="rho1"`: reference-scored excess loss `L_train - L_ref` (Lin et al., 2024).
  - `mode="eslm"`: online reference-free excess loss `L_train - EMA_baseline`.

Supports both hard top-k masking (`weighting="hard"`) and smooth sigmoid down-weighting
(`weighting="soft"`), optional warmup steps, zero-NaN guards, and JSON-serializable
`state_dict()` / `load_state_dict()` for exact checkpoint resume.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

ALLOWED_SELECTIVE_LOSS_MODES = ("off", "rho1", "eslm")
ALLOWED_SELECTIVE_WEIGHTINGS = ("hard", "soft")


@dataclass
class SelectiveLossConfig:
    """Configuration for portable selective token loss weighting (#549)."""

    mode: str = "off"
    keep_ratio: float = 0.6
    min_weight: float = 0.0
    weighting: str = "hard"
    temperature: float = 1.0
    ema_decay: float = 0.99
    warmup_steps: int = 0

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.mode not in ALLOWED_SELECTIVE_LOSS_MODES:
            raise ValueError(
                f"selective_loss mode must be one of {ALLOWED_SELECTIVE_LOSS_MODES}, "
                f"got {self.mode!r}"
            )
        if not (
            isinstance(self.keep_ratio, (int, float))
            and not isinstance(self.keep_ratio, bool)
            and math.isfinite(self.keep_ratio)
            and 0.0 < float(self.keep_ratio) <= 1.0
        ):
            raise ValueError(
                f"keep_ratio must be finite and in (0.0, 1.0], got {self.keep_ratio!r}"
            )
        if not (
            isinstance(self.min_weight, (int, float))
            and not isinstance(self.min_weight, bool)
            and math.isfinite(self.min_weight)
            and 0.0 <= float(self.min_weight) <= 1.0
        ):
            raise ValueError(
                f"min_weight must be finite and in [0.0, 1.0], got {self.min_weight!r}"
            )
        if self.weighting not in ALLOWED_SELECTIVE_WEIGHTINGS:
            raise ValueError(
                f"weighting must be one of {ALLOWED_SELECTIVE_WEIGHTINGS}, "
                f"got {self.weighting!r}"
            )
        if not (
            isinstance(self.temperature, (int, float))
            and not isinstance(self.temperature, bool)
            and math.isfinite(self.temperature)
            and float(self.temperature) > 0.0
        ):
            raise ValueError(
                f"temperature must be finite and > 0.0, got {self.temperature!r}"
            )
        if not (
            isinstance(self.ema_decay, (int, float))
            and not isinstance(self.ema_decay, bool)
            and math.isfinite(self.ema_decay)
            and 0.0 <= float(self.ema_decay) < 1.0
        ):
            raise ValueError(
                f"ema_decay must be finite and in [0.0, 1.0), got {self.ema_decay!r}"
            )
        if not (
            isinstance(self.warmup_steps, int)
            and not isinstance(self.warmup_steps, bool)
            and self.warmup_steps >= 0
        ):
            raise ValueError(
                f"warmup_steps must be an int >= 0, got {self.warmup_steps!r}"
            )


class SelectiveLossController:
    """Stateful portable controller computing `(B, L)` per-token loss weights."""

    def __init__(self, config: SelectiveLossConfig):
        config.validate()
        self.config = config
        self.ema_loss: Optional[float] = None
        self.ema_var: Optional[float] = None
        self.num_updates: int = 0

    def compute_weights(
        self,
        train_ce: np.ndarray,
        *,
        ref_ce: Optional[np.ndarray] = None,
        step: int = 0,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Compute `(B, L)` non-negative float32 token weights and summary metrics.

        Args:
            train_ce: `(B, L)` per-token cross-entropy under the current model.
            ref_ce: `(B, L)` per-token cross-entropy under a frozen reference model
                (required when `config.mode == "rho1"`).
            step: Current global optimizer step (used for `warmup_steps`).

        Returns:
            `(weights, metrics)` where `weights` has shape `(B, L)` and dtype `float32`.
        """
        ce = np.asarray(train_ce, dtype=np.float64)
        if ce.ndim != 2:
            raise ValueError(f"train_ce must be 2D (B, L), got shape {ce.shape}")
        B, L = ce.shape
        n_tokens = B * L
        if n_tokens == 0:
            raise ValueError(f"train_ce must be non-empty, got shape {ce.shape}")

        cfg = self.config
        if cfg.mode == "off":
            w = np.ones((B, L), dtype=np.float32)
            return w, {
                "selective_kept_frac": 1.0,
                "selective_mean_weight": 1.0,
                "selective_excess_mean": 0.0,
            }

        if cfg.mode == "rho1":
            if ref_ce is None:
                raise ValueError(
                    "selective_loss mode='rho1' requires ref_ce of shape (B, L)"
                )
            ref = np.asarray(ref_ce, dtype=np.float64)
            if ref.shape != ce.shape:
                raise ValueError(
                    f"ref_ce shape {ref.shape} does not match train_ce shape {ce.shape}"
                )
            excess = ce - ref
        else:
            # mode == "eslm": online reference-free excess loss over causal EMA baseline.
            finite_mask = np.isfinite(ce)
            finite_vals = ce[finite_mask]
            batch_mean = float(np.mean(finite_vals)) if finite_vals.size > 0 else 0.0
            baseline = batch_mean if self.ema_loss is None else self.ema_loss
            excess = ce - baseline

            if finite_vals.size > 0:
                if self.ema_loss is None:
                    self.ema_loss = batch_mean
                    self.ema_var = float(np.mean((finite_vals - batch_mean) ** 2))
                else:
                    d = float(cfg.ema_decay)
                    self.ema_loss = d * self.ema_loss + (1.0 - d) * batch_mean
                    batch_var = float(np.mean((finite_vals - self.ema_loss) ** 2))
                    prev_var = 0.0 if self.ema_var is None else self.ema_var
                    self.ema_var = d * prev_var + (1.0 - d) * batch_var
                self.num_updates += 1

        finite_excess = excess[np.isfinite(excess)]
        excess_mean = float(np.mean(finite_excess)) if finite_excess.size > 0 else 0.0

        if step < cfg.warmup_steps:
            w = np.ones((B, L), dtype=np.float32)
            stats: Dict[str, Any] = {
                "selective_kept_frac": 1.0,
                "selective_mean_weight": 1.0,
                "selective_excess_mean": excess_mean,
                "selective_warmup_active": True,
            }
            if cfg.mode == "eslm" and self.ema_loss is not None:
                stats["selective_ema_loss"] = float(self.ema_loss)
            return w, stats

        if cfg.weighting == "hard":
            flat_excess = np.where(np.isfinite(excess), excess, -np.inf).reshape(-1)
            k = max(1, min(n_tokens, int(math.ceil(float(cfg.keep_ratio) * n_tokens))))
            # Deterministic stable tie-breaking by token index.
            order = np.argsort(-flat_excess, kind="stable")
            w_flat = np.full(n_tokens, float(cfg.min_weight), dtype=np.float32)
            w_flat[order[:k]] = 1.0
            weights = w_flat.reshape(B, L)
            kept_frac = float(k / n_tokens)
        else:
            safe_excess = np.where(np.isfinite(excess), excess, 0.0)
            z = np.clip(safe_excess / float(cfg.temperature), -60.0, 60.0)
            sig = 1.0 / (1.0 + np.exp(-z))
            min_w = float(cfg.min_weight)
            weights = (min_w + (1.0 - min_w) * sig).astype(np.float32)
            if float(weights.sum()) <= 0.0:
                best_idx = int(np.argmax(safe_excess.reshape(-1)))
                w_flat = weights.reshape(-1)
                w_flat[best_idx] = 1.0
                weights = w_flat.reshape(B, L)
            kept_frac = float(np.mean(weights))

        stats = {
            "selective_kept_frac": kept_frac,
            "selective_mean_weight": float(np.mean(weights)),
            "selective_excess_mean": excess_mean,
        }
        if cfg.mode == "eslm" and self.ema_loss is not None:
            stats["selective_ema_loss"] = float(self.ema_loss)
        return weights, stats

    def state_dict(self) -> Dict[str, Any]:
        """Return JSON-serializable state for exact checkpoint resume."""
        return {
            "mode": self.config.mode,
            "ema_loss": None if self.ema_loss is None else float(self.ema_loss),
            "ema_var": None if self.ema_var is None else float(self.ema_var),
            "num_updates": int(self.num_updates),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore state previously produced by `state_dict()`."""
        if not isinstance(state, dict):
            raise ValueError(f"selective_loss state must be a dict, got {type(state).__name__}")
        saved_mode = state.get("mode")
        if saved_mode is not None and saved_mode != self.config.mode:
            raise ValueError(
                f"selective_loss state mode {saved_mode!r} does not match "
                f"controller mode {self.config.mode!r}"
            )
        ema_loss = state.get("ema_loss")
        ema_var = state.get("ema_var")
        num_updates = state.get("num_updates", 0)
        self.ema_loss = None if ema_loss is None else float(ema_loss)
        self.ema_var = None if ema_var is None else float(ema_var)
        self.num_updates = int(num_updates)

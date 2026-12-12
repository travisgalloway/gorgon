#!/usr/bin/env python3
"""μP / CompleteP Coordinate-Check & Wortsman LR-Sensitivity Sweep (#483).

Implements Stage 2 scaling & stability diagnostics (`docs/design/23-model-verification-strategy.md`):
  1. Width-sweep coordinate check: logs per-module activation RMS (`embedding`,
     `layer_0..N-1`, `norm_f`, `logits`) and step-0 / final loss across model widths.
  2. Wortsman high-LR sensitivity sweep: logs final loss, divergence status,
     attention max pre-softmax logit S_max^h, OLMo 2 grad-norm spike score, and
     MoE load CV across learning rates.

Examples:
    .venv/bin/python scripts/coord_check.py --config config/toy-hybrid.yaml \
        --widths 32,64 --lrs 1e-4,1e-3 --steps 4
    .venv/bin/python scripts/coord_check.py --config config/toy-moe.yaml \
        --backend cuda --mode lr --lrs 1e-4,1e-3,1e-2 --json-out /tmp/coord.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

# Allow direct execution via `python scripts/coord_check.py` without PYTHONPATH=.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.conformance.init_health import (
    compute_grad_spike_score,
    compute_moe_load_cv,
    format_lr_sweep_table,
    format_width_sweep_table,
)
from src.model.backend import get_backend
from src.model.blocks import MambaConfig, load_config


def _largest_pow2_divisor(n: int, cap: int) -> int:
    """Largest power of two <= cap that divides n (at least 1)."""
    best = 1
    p = 1
    while p <= cap and p <= n:
        if n % p == 0:
            best = p
        p *= 2
    return best


def _largest_divisor_le(n: int, cap: int) -> int:
    """Largest positive integer <= cap that divides n."""
    for d in range(min(n, max(1, cap)), 0, -1):
        if n % d == 0:
            return d
    return 1


def scale_config_width(cfg: MambaConfig, width: int) -> MambaConfig:
    """Return a validated copy of `cfg` scaled to `d_model=width`.

    Adjusts dependent head / latent dimensions only when required to preserve
    `MambaConfig.validate()` divisibility invariants.
    """
    if not isinstance(width, int) or isinstance(width, bool) or width <= 0:
        raise ValueError(f"width must be a positive integer, got {width!r}")

    updates: dict[str, Any] = {"d_model": width}
    d_inner = width * cfg.expand

    # 1. Mamba-2 SSM head_dim must divide d_inner = expand * width.
    if d_inner % cfg.head_dim != 0 or cfg.head_dim > d_inner:
        hd = _largest_pow2_divisor(d_inner, cfg.head_dim)
        if hd == 1 and d_inner > 1:
            hd = _largest_divisor_le(d_inner, cfg.head_dim)
        updates["head_dim"] = hd

    # 2. Hybrid attention heads & GQA / MLA dimensions.
    has_attn = cfg.attn_every is not None or bool(cfg.attn_layers)
    if has_attn or cfg.use_mla:
        base_nah = cfg.n_attn_heads_resolved
        nah = base_nah if width % base_nah == 0 else _largest_divisor_le(width, base_nah)
        updates["n_attn_heads"] = nah
        attn_head_dim = width // nah

        if cfg.n_kv_heads is not None:
            if cfg.use_mla:
                updates["n_kv_heads"] = nah
            elif cfg.n_kv_heads > nah or nah % cfg.n_kv_heads != 0:
                updates["n_kv_heads"] = math.gcd(cfg.n_kv_heads, nah)

        if cfg.use_mla:
            dr = cfg.mla_rope_dim_resolved
            max_dr = min(dr, width, max(8, attn_head_dim))
            dr_scaled = max(8, (max_dr // 8) * 8)
            if dr_scaled > width:
                dr_scaled = (width // 8) * 8
            updates["mla_rope_dim"] = dr_scaled

            dc = cfg.mla_latent_dim_resolved
            if cfg.mla_latent_dim is None:
                dc_target = min(256, width // 2) if width >= 32 else 16
            else:
                dc_target = dc
            dc_scaled = max(8, (dc_target // 8) * 8)
            updates["mla_latent_dim"] = dc_scaled

    # 3. GDN-2 recurrent mixer head dimensions.
    if cfg.recurrent_mixer == "gdn2":
        gdn_hd = cfg.gdn_head_dim
        if gdn_hd > width or width % gdn_hd != 0:
            # Prefer largest even divisor of width <= gdn_head_dim when RoPE phase is on.
            candidate = gdn_hd
            if width % 2 == 0:
                for d in range(min(width, gdn_hd), 1, -2):
                    if width % d == 0:
                        candidate = d
                        break
                else:
                    candidate = 2
            else:
                candidate = max(2, (min(width, gdn_hd) // 2) * 2) if cfg.gdn_use_rope_phase else 1
            updates["gdn_head_dim"] = candidate
        else:
            candidate = gdn_hd
        if cfg.gdn_n_heads is not None:
            updates["gdn_n_heads"] = max(1, width // candidate)

    # 4. Critic heads (if present) must match d_model and divide it.
    if cfg.critic_heads is not None:
        scaled_critics = {}
        for name, head in cfg.critic_heads.items():
            hdim = head.hidden_dim if (head.hidden_dim and width % head.hidden_dim == 0) else _largest_divisor_le(width, head.hidden_dim or width)
            scaled_critics[name] = dataclasses.replace(head, d_model=width, hidden_dim=hdim)
        updates["critic_heads"] = scaled_critics

    scaled = dataclasses.replace(cfg, **updates)
    scaled.validate()
    return scaled


def _make_synthetic_batch(
    vocab_size: int, batch_size: int, seq_len: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    tokens = rng.integers(0, vocab_size, size=(batch_size, seq_len + 1), dtype=np.int32)
    return tokens[:, :-1].copy(), tokens[:, 1:].copy()


def collect_layer_activation_rms(
    model: Any,
    token_batch: np.ndarray,
    backend_name: str,
) -> dict[str, float]:
    """Collect per-module activation RMS (`embedding`, `layer_i`, `norm_f`, `logits`).

    Zero overhead when unused: PyTorch uses temporary forward hooks removed in a
    `finally` block; MLX runs a no-grad layer-by-layer trace.
    """
    if backend_name == "cuda":
        import torch

        rms: dict[str, float] = {}
        handles = []

        def _hook(name: str):
            def _fn(_mod, _inp, output):
                t = output[0] if isinstance(output, tuple) else output
                val = torch.sqrt(torch.mean(t.detach().float() ** 2))
                rms[name] = float(val.item())
            return _fn

        handles.append(model.embedding.register_forward_hook(_hook("embedding")))
        for i, layer in enumerate(model.layers):
            handles.append(layer.register_forward_hook(_hook(f"layer_{i}")))
        handles.append(model.norm_f.register_forward_hook(_hook("norm_f")))

        was_training = model.training
        try:
            model.eval()
            with torch.no_grad():
                logits = model.forward(token_batch)
                rms["logits"] = float(
                    torch.sqrt(torch.mean(logits.detach().float() ** 2)).item()
                )
        finally:
            for h in handles:
                h.remove()
            if was_training:
                model.train()
        return rms

    if backend_name == "mlx":
        import mlx.core as mx

        def _rms(x) -> float:
            xf = x.astype(mx.float32)
            return float(mx.sqrt(mx.mean(xf * xf)).item())

        ids = mx.array(token_batch)
        rms = {}
        emb = model.embedding(ids)
        rms["embedding"] = _rms(emb)

        h = emb.astype(model._cd)
        engram_indices = None
        if getattr(model, "_use_engram", False):
            engram_indices = model._engram_indices_seq(ids, None)

        for i, layer in enumerate(model.layers):
            if engram_indices is not None:
                e_idx = model._engram_layer_map.get(i)
                if e_idx is not None:
                    h = model.engram_blocks[e_idx].forward_seq(h, engram_indices)
            h = layer.forward_seq(h)
            rms[f"layer_{i}"] = _rms(h)

        h_norm = model.norm_f(h)
        rms["norm_f"] = _rms(h_norm)
        logits = model._head(h_norm)
        rms["logits"] = _rms(logits)
        return rms

    raise ValueError(f"unsupported backend_name {backend_name!r}; expected 'cuda' or 'mlx'")


def run_width_sweep(
    cfg: MambaConfig,
    *,
    backend_name: str = "auto",
    widths: Sequence[int] = (32, 64),
    steps: int = 4,
    lr: float = 1e-3,
    batch_size: int = 2,
    seq_len: Optional[int] = None,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Run a short-run μP / CompleteP width-sweep coordinate check."""
    backend = get_backend(backend_name)
    eff_seq_len = int(seq_len) if seq_len is not None else min(cfg.seq_len, 32)
    rows: list[dict[str, Any]] = []

    for w in widths:
        w_cfg = scale_config_width(cfg, int(w))
        backend.seed(seed)
        model = backend.model_cls(w_cfg)
        inp, tgt = _make_synthetic_batch(w_cfg.vocab_size, batch_size, eff_seq_len, seed)
        opt = backend.make_optimizer(model, lr)
        train_step = backend.make_train_step(model, opt, grad_clip=1.0, scaler=None)

        step0_loss: Optional[float] = None
        final_loss: Optional[float] = None
        diverged = False

        for s in range(steps):
            try:
                res = train_step(model, [(inp, tgt)], lr)
                loss = float(res["loss"])
            except (RuntimeError, ValueError, FloatingPointError):
                loss = float("nan")
            if s == 0:
                step0_loss = loss
            final_loss = loss
            if not math.isfinite(loss):
                diverged = True
                break

        layer_rms = collect_layer_activation_rms(model, inp, backend.name)
        rows.append({
            "width": int(w),
            "step0_loss": step0_loss,
            "final_loss": final_loss,
            "diverged": diverged,
            "layer_rms": layer_rms,
        })
    return rows


def _extract_max_qk_logit(model: Any, res: dict[str, Any], backend: Any) -> Optional[float]:
    """Read and clear per-head max pre-softmax attention logits after a step."""
    best: Optional[float] = None
    for key in ("qk_clip_max_logit", "qk_max_logit"):
        val_raw = res.get(key)
        if val_raw is not None:
            val = float(val_raw)
            best = val if best is None else max(best, val)
    pop_qk = getattr(model, "pop_attention_max_logits", None)
    if pop_qk is not None:
        for t in pop_qk():
            if t is not None:
                arr = np.asarray(backend.to_numpy(t), dtype=np.float64)
                if arr.size > 0:
                    val = float(np.max(arr))
                    best = val if best is None else max(best, val)
    return best


def run_lr_sweep(
    cfg: MambaConfig,
    *,
    backend_name: str = "auto",
    lrs: Sequence[float] = (1e-4, 1e-3, 1e-2),
    steps: int = 4,
    batch_size: int = 2,
    seq_len: Optional[int] = None,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Run a Wortsman high-LR sensitivity sweep logging S_max^h, grad spike, and MoE load CV."""
    backend = get_backend(backend_name)
    eff_seq_len = int(seq_len) if seq_len is not None else min(cfg.seq_len, 32)
    rows: list[dict[str, Any]] = []

    for lr in lrs:
        lr_val = float(lr)
        backend.seed(seed)
        model = backend.model_cls(cfg)
        inp, tgt = _make_synthetic_batch(cfg.vocab_size, batch_size, eff_seq_len, seed)

        has_attn = bool(getattr(model, "attention_blocks", lambda: [])())
        has_moe = cfg.n_moe_layers > 0
        if has_attn and hasattr(model, "set_qk_clip_tracking"):
            model.set_qk_clip_tracking(True)
        if has_moe and hasattr(model, "set_moe_load_counting"):
            model.set_moe_load_counting(True)

        opt = backend.make_optimizer(model, lr_val)
        train_step = backend.make_train_step(model, opt, grad_clip=1.0, scaler=None)

        step0_loss: Optional[float] = None
        final_loss: Optional[float] = None
        grad_norms: list[float] = []
        max_qk_logit: Optional[float] = None
        diverged = False

        try:
            for s in range(steps):
                try:
                    res = train_step(model, [(inp, tgt)], lr_val)
                    loss = float(res["loss"])
                    gnorm = float(res.get("grad_norm", float("nan")))
                except (RuntimeError, ValueError, FloatingPointError):
                    loss = float("nan")
                    gnorm = float("nan")
                    res = {}

                if s == 0:
                    step0_loss = loss
                final_loss = loss
                grad_norms.append(gnorm)

                step_qk = _extract_max_qk_logit(model, res, backend)
                if step_qk is not None:
                    max_qk_logit = step_qk if max_qk_logit is None else max(max_qk_logit, step_qk)

                if not math.isfinite(loss) or not math.isfinite(gnorm):
                    diverged = True
                    break

            moe_load_cv: Optional[float] = None
            if has_moe and not diverged and hasattr(model, "pop_moe_routing_stats"):
                # Run a clean probe forward pass so MoE loads reflect post-step routing
                # (train_step already popped the in-step counters).
                if backend.name == "cuda":
                    import torch
                    with torch.no_grad():
                        model.forward(inp)
                else:
                    import mlx.core as mx
                    logits = model.forward(inp)
                    mx.eval(logits)
                stats = model.pop_moe_routing_stats()
                loads = [s["load"] for s in stats]
                moe_load_cv = compute_moe_load_cv(loads)
        finally:
            if has_attn and hasattr(model, "set_qk_clip_tracking"):
                model.set_qk_clip_tracking(False)
            if has_moe and hasattr(model, "set_moe_load_counting"):
                model.set_moe_load_counting(False)

        grad_spike_score = float("inf") if diverged else compute_grad_spike_score(grad_norms)
        rows.append({
            "lr": lr_val,
            "step0_loss": step0_loss,
            "final_loss": final_loss,
            "diverged": diverged,
            "max_qk_logit": max_qk_logit,
            "grad_spike_score": grad_spike_score,
            "moe_load_cv": moe_load_cv,
        })
    return rows


def _sanitize_json(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with None for RFC-8259 JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _parse_int_list(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_float_list(raw: str) -> list[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 2 μP/CompleteP width-sweep coordinate check and Wortsman LR-sensitivity sweep."
    )
    parser.add_argument("--config", type=str, default="config/toy.yaml", help="Path to model YAML config.")
    parser.add_argument("--backend", type=str, choices=("auto", "cuda", "mlx"), default="auto")
    parser.add_argument("--mode", type=str, choices=("all", "width", "lr"), default="all")
    parser.add_argument("--widths", type=str, default="32,64", help="Comma-separated d_model widths.")
    parser.add_argument("--lrs", type=str, default="1e-4,1e-3,1e-2", help="Comma-separated learning rates.")
    parser.add_argument("--steps", type=int, default=4, help="Training steps per trial.")
    parser.add_argument("--batch-size", type=int, default=2, help="Synthetic batch size.")
    parser.add_argument("--seq-len", type=int, default=None, help="Override sequence length (default: min(cfg.seq_len, 32)).")
    parser.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed.")
    parser.add_argument("--json-out", type=str, default=None, help="Optional path to write JSON telemetry artifact.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    backend = get_backend(args.backend)

    payload: dict[str, Any] = {
        "config": str(args.config),
        "backend": backend.name,
        "mode": args.mode,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len if args.seq_len is not None else min(cfg.seq_len, 32),
        "seed": args.seed,
    }

    if args.mode in ("all", "width"):
        widths = _parse_int_list(args.widths)
        width_rows = run_width_sweep(
            cfg,
            backend_name=backend.name,
            widths=widths,
            steps=args.steps,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            seed=args.seed,
        )
        payload["width_sweep"] = width_rows
        print(f"\n=== Width-Sweep Coordinate Check ({args.config}, backend={backend.name}) ===")
        print(format_width_sweep_table(width_rows))

    if args.mode in ("all", "lr"):
        lrs = _parse_float_list(args.lrs)
        lr_rows = run_lr_sweep(
            cfg,
            backend_name=backend.name,
            lrs=lrs,
            steps=args.steps,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            seed=args.seed,
        )
        payload["lr_sweep"] = lr_rows
        print(f"\n=== Wortsman LR-Sensitivity Sweep ({args.config}, backend={backend.name}) ===")
        print(format_lr_sweep_table(lr_rows))

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(_sanitize_json(payload), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

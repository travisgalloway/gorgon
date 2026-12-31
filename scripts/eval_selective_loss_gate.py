#!/usr/bin/env python3
"""Stage 2 small-rung selective token loss stability gate (#549).

Compares three matched-budget arms on a paired `[Mamba-2 + MoE]` small-rung model
with ID Balancing (`moe_balance_mode="id"`) and Muon (when CUDA is active; AdamW on MLX):
  1. `off`:  Baseline unweighted pretraining CE (default).
  2. `eslm`: Online reference-free excess-loss masking (`mode="eslm"`).
  3. `rho1`: Reference-scored excess-loss masking (`mode="rho1"`).

Measures held-out TypeScript validation BPB, `src/eval/code_recall.py` MRR, gradient-norm
stability, finite-loss check, effective kept-token fraction, and wall-clock overhead,
emitting a structured JSON promote/reject verdict without modifying `config/code-large-v2.yaml`.

Usage:
  .venv/bin/python scripts/eval_selective_loss_gate.py --steps 30
  .venv/bin/python scripts/eval_selective_loss_gate.py --steps 10 --out /tmp/sl_gate.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.tokenize import ByteTokenizer
from src.eval.code_recall import build_recall_instances, evaluate_code_recall
from src.model.backend import get_backend
from src.model.blocks import MambaConfig, load_config
from src.train.loop import TrainConfig, train
from src.train.moe_balance import MoEBalancer

DEFAULT_CONFIG = "config/ablations/ablation-v2-attnres-baseline.yaml"

_TS_TRAIN_MODULES: List[dict] = [
    {
        "path": "src/math/geometry.ts",
        "text": (
            "export function computeCircleArea(radius: number): number {\n"
            "  return Math.PI * radius * radius;\n"
            "}\n"
            "export function computeRectArea(width: number, height: number): number {\n"
            "  return width * height;\n"
            "}\n"
            "export function computeTriangleArea(base: number, height: number): number {\n"
            "  return 0.5 * base * height;\n"
            "}\n"
        ),
    },
    {
        "path": "src/math/stats.ts",
        "text": (
            "export function computeMeanValue(values: readonly number[]): number {\n"
            "  return values.reduce((a, b) => a + b, 0) / Math.max(1, values.length);\n"
            "}\n"
            "export function computeMaxValue(values: readonly number[]): number {\n"
            "  return Math.max(...values);\n"
            "}\n"
            "export function computeMinValue(values: readonly number[]): number {\n"
            "  return Math.min(...values);\n"
            "}\n"
        ),
    },
    {
        "path": "src/app/renderer.ts",
        "text": (
            "import { computeCircleArea } from '../math/geometry';\n"
            "export function renderDisk(r: number): string {\n"
            "  const area = computeCircleArea(r);\n"
            "  return `disk:${area.toFixed(2)}`;\n"
            "}\n"
        ),
    },
    {
        "path": "src/app/dashboard.ts",
        "text": (
            "import { computeMeanValue } from '../math/stats';\n"
            "export function formatAverage(xs: number[]): string {\n"
            "  const avg = computeMeanValue(xs);\n"
            "  return `avg:${avg.toFixed(3)}`;\n"
            "}\n"
        ),
    },
]

_TS_VAL_MODULES: List[dict] = [
    {
        "path": "src/math/shapes.ts",
        "text": (
            "export function computeEllipseArea(rx: number, ry: number): number {\n"
            "  return Math.PI * rx * ry;\n"
            "}\n"
            "export function computeTrapezoidArea(a: number, b: number, h: number): number {\n"
            "  return 0.5 * (a + b) * h;\n"
            "}\n"
        ),
    },
    {
        "path": "src/app/metrics.ts",
        "text": (
            "import { computeMaxValue } from '../math/stats';\n"
            "export function formatPeak(xs: readonly number[]): string {\n"
            "  const peak = computeMaxValue(xs);\n"
            "  return `peak:${peak.toFixed(2)}`;\n"
            "}\n"
        ),
    },
]


class _CodeBatchLoader:
    """In-memory deterministic loader for small-rung Stage 2 gates."""

    def __init__(self, tokens: np.ndarray, seq_len: int, batch_size: int):
        self.tokens = np.asarray(tokens, dtype=np.int32)
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.n_chunks = max(batch_size, (len(self.tokens) - 1) // seq_len)
        self.n_batches = max(1, self.n_chunks // batch_size)
        self.n_bytes = int(self.tokens.size)
        self.n_tokens = int(self.tokens.size)

    def __len__(self) -> int:
        return self.n_batches

    def epoch(self, reseed: int = 0, skip_batches: int = 0):
        rng = np.random.default_rng(reseed)
        max_start = max(1, len(self.tokens) - self.seq_len - 1)
        starts = rng.integers(0, max_start, size=self.n_batches * self.batch_size)
        for bi in range(skip_batches, self.n_batches):
            sl = starts[bi * self.batch_size : (bi + 1) * self.batch_size]
            xs = np.stack([self.tokens[s : s + self.seq_len] for s in sl])
            ys = np.stack([self.tokens[s + 1 : s + self.seq_len + 1] for s in sl])
            yield xs, ys


def _build_tokens_and_val(
    tok: ByteTokenizer, seq_len: int, batch_size: int
) -> Tuple[np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]:
    train_text = "\n\n".join(f"// {m['path']}\n{m['text']}" for m in _TS_TRAIN_MODULES)
    val_text = "\n\n".join(f"// {m['path']}\n{m['text']}" for m in _TS_VAL_MODULES)
    train_ids = np.asarray(tok.encode(train_text), dtype=np.int32)
    val_ids = np.asarray(tok.encode(val_text), dtype=np.int32)

    def _tile(arr: np.ndarray, min_len: int) -> np.ndarray:
        reps = max(1, (min_len + arr.size - 1) // max(1, arr.size))
        return np.tile(arr, reps)

    train_tiled = _tile(train_ids, seq_len * batch_size * 8 + seq_len + 1)
    val_tiled = _tile(val_ids, seq_len * batch_size * 4 + seq_len + 1)

    val_batches = []
    stride = max(1, (val_tiled.size - seq_len - 1) // max(1, 4 * batch_size))
    for b in range(4):
        xs, ys = [], []
        for r in range(batch_size):
            s = ((b * batch_size + r) * stride) % max(1, val_tiled.size - seq_len - 1)
            xs.append(val_tiled[s : s + seq_len])
            ys.append(val_tiled[s + 1 : s + seq_len + 1])
        val_batches.append((np.stack(xs), np.stack(ys)))
    return train_tiled, val_batches


def _make_optimizer(backend, model, lr: float) -> Tuple[object, str]:
    if backend.name == "cuda":
        try:
            from src.model.cuda_muon import make_muon_optimizer
            return make_muon_optimizer(model, lr=lr, weight_decay=0.01), "muon+adamw"
        except Exception:
            pass
    return backend.make_optimizer(model, lr), "adamw"


def _eval_val_bpb(model, val_batches: Sequence[Tuple[np.ndarray, np.ndarray]]) -> float:
    ces = [model.eval_batch_ce(x, y) for x, y in val_batches]
    return float(np.mean(ces)) / math.log(2.0)


def _run_arm(
    *,
    arm_name: str,
    mode: str,
    backend,
    cfg: MambaConfig,
    init_weights: str,
    train_tokens: np.ndarray,
    val_batches: Sequence[Tuple[np.ndarray, np.ndarray]],
    recall_instances,
    tok: ByteTokenizer,
    steps: int,
    batch_size: int,
    seq_len: int,
    lr: float,
    keep_ratio: float,
    warmup_steps: int,
    ema_decay: float,
    seed: int,
    ref_scorer=None,
) -> dict:
    backend.seed(seed)
    model = backend.model_cls(cfg)
    model.load(init_weights)
    opt, opt_name = _make_optimizer(backend, model, lr)
    balancer = MoEBalancer(
        n_layers=cfg.n_moe_layers,
        n_experts=cfg.n_experts,
        rate=float(cfg.moe_balance_rate or 0.001),
        mode=cfg.moe_balance_mode,
    )
    train_step = backend.make_train_step(model, opt, grad_clip=1.0, balancer=balancer)
    loader = _CodeBatchLoader(train_tokens, seq_len=seq_len, batch_size=batch_size)
    tcfg = TrainConfig(
        total_steps=steps,
        base_lr=lr,
        warmup_steps=min(5, max(1, steps // 5)),
        grad_accum=1,
        grad_clip=1.0,
        log_every=1,
        eval_every=steps + 1,
        ckpt_every=steps + 1,
        seed=seed,
        selective_loss_mode=mode,
        selective_loss_keep_ratio=keep_ratio,
        selective_loss_min_weight=0.0,
        selective_loss_weighting="hard",
        selective_loss_ema_decay=ema_decay,
        selective_loss_warmup_steps=warmup_steps if mode != "off" else 0,
    )

    logs: List[dict] = []
    t0 = time.perf_counter()
    train(
        model,
        loader,
        tcfg,
        train_step,
        logger=logs.append,
        balancer=balancer,
        ref_scorer=ref_scorer,
    )
    elapsed_s = time.perf_counter() - t0

    losses = [float(r["loss"]) for r in logs]
    grad_norms = [float(r["grad_norm"]) for r in logs]
    kept_fracs = [float(r.get("selective_kept_frac", 1.0)) for r in logs]
    all_finite = all(math.isfinite(x) for x in losses) and all(math.isfinite(g) for g in grad_norms)

    val_bpb = _eval_val_bpb(model, val_batches)
    recall = evaluate_code_recall(
        model,
        recall_instances,
        batch_size=4,
        to_numpy=backend.to_numpy,
    )["overall"]
    return {
        "arm": arm_name,
        "mode": mode,
        "optimizer": opt_name,
        "moe_balance_mode": cfg.moe_balance_mode,
        "steps": len(logs),
        "final_loss": losses[-1] if losses else float("nan"),
        "val_bpb": val_bpb,
        "recall_mrr": float(recall.get("mrr", 0.0)),
        "recall_top1": float(recall.get("top1", recall.get("top1_acc", 0.0))),
        "max_grad_norm": max(grad_norms) if grad_norms else 0.0,
        "median_grad_norm": statistics.median(grad_norms) if grad_norms else 0.0,
        "all_finite": all_finite,
        "mean_kept_frac": float(np.mean(kept_fracs)) if kept_fracs else 1.0,
        "elapsed_s": elapsed_s,
        "mean_step_ms": (elapsed_s / max(1, len(logs))) * 1000.0,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=str, default=DEFAULT_CONFIG)
    ap.add_argument("--backend", type=str, default="auto", choices=("auto", "mlx", "cuda"))
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--keep-ratio", type=float, default=0.6)
    ap.add_argument("--warmup-steps", type=int, default=3)
    ap.add_argument("--ema-decay", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    backend = get_backend(args.backend)
    tok = ByteTokenizer()
    train_tokens, val_batches = _build_tokens_and_val(tok, args.seq_len, args.batch_size)
    recall_instances = build_recall_instances(
        _TS_TRAIN_MODULES + _TS_VAL_MODULES, tok.encode, np.random.default_rng(args.seed)
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        init_path = str(Path(tmpdir) / "init.safetensors")
        backend.seed(args.seed)
        init_model = backend.model_cls(cfg)
        init_model.save(init_path)

        # Build a lightweight frozen reference model for Rho-1 by training half budget.
        ref_model = backend.model_cls(cfg)
        ref_model.load(init_path)
        ref_opt, _ = _make_optimizer(backend, ref_model, args.lr)
        ref_loader = _CodeBatchLoader(train_tokens, seq_len=args.seq_len, batch_size=args.batch_size)
        ref_steps = max(3, args.steps // 2)
        train(
            ref_model,
            ref_loader,
            TrainConfig(
                total_steps=ref_steps,
                base_lr=args.lr,
                warmup_steps=max(1, ref_steps // 3),
                grad_accum=1,
                grad_clip=1.0,
                log_every=ref_steps + 1,
                eval_every=ref_steps + 1,
                ckpt_every=ref_steps + 1,
                seed=args.seed + 101,
            ),
            backend.make_train_step(ref_model, ref_opt, grad_clip=1.0),
            logger=lambda _: None,
        )

        common = dict(
            backend=backend,
            cfg=cfg,
            init_weights=init_path,
            train_tokens=train_tokens,
            val_batches=val_batches,
            recall_instances=recall_instances,
            tok=tok,
            steps=args.steps,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            lr=args.lr,
            keep_ratio=args.keep_ratio,
            warmup_steps=args.warmup_steps,
            ema_decay=args.ema_decay,
            seed=args.seed,
        )
        arm_off = _run_arm(arm_name="off", mode="off", **common)
        arm_eslm = _run_arm(arm_name="eslm", mode="eslm", **common)
        arm_rho1 = _run_arm(
            arm_name="rho1", mode="rho1", ref_scorer=ref_model.eval_token_ce, **common
        )

    arms = {"off": arm_off, "eslm": arm_eslm, "rho1": arm_rho1}
    base_bpb = arm_off["val_bpb"]
    base_mrr = arm_off["recall_mrr"]
    base_gn = max(arm_off["max_grad_norm"], 1e-6)
    base_ms = max(arm_off["mean_step_ms"], 1e-6)

    comparisons: Dict[str, dict] = {}
    best_promote: Optional[str] = None
    best_bpb_delta = 0.0
    for name in ("eslm", "rho1"):
        a = arms[name]
        val_bpb_delta = a["val_bpb"] - base_bpb
        recall_mrr_delta = a["recall_mrr"] - base_mrr
        grad_norm_ratio = a["max_grad_norm"] / base_gn
        overhead_pct = ((a["mean_step_ms"] - base_ms) / base_ms) * 100.0
        quality_ok = (val_bpb_delta < 0.0) or (
            val_bpb_delta == 0.0 and recall_mrr_delta > 0.0
        )
        stability_ok = bool(a["all_finite"]) and grad_norm_ratio <= 10.0
        promote = bool(quality_ok and stability_ok)
        comparisons[name] = {
            "val_bpb_delta": val_bpb_delta,
            "recall_mrr_delta": recall_mrr_delta,
            "grad_norm_ratio": grad_norm_ratio,
            "train_overhead_pct": overhead_pct,
            "quality_ok": quality_ok,
            "stability_ok": stability_ok,
            "promote": promote,
        }
        if promote and (best_promote is None or val_bpb_delta < best_bpb_delta):
            best_promote = name
            best_bpb_delta = val_bpb_delta

    report = {
        "gate": "selective_token_loss_stage2",
        "issue": "#549",
        "backend": backend.name,
        "config": args.config,
        "production_config_unchanged": True,
        "steps": args.steps,
        "keep_ratio": args.keep_ratio,
        "arms": arms,
        "comparisons": comparisons,
        "decision": f"promote:{best_promote}" if best_promote else "reject:keep_off",
    }
    payload = json.dumps(report, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()

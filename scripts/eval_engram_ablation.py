#!/usr/bin/env python3
"""Matched-budget Engram A/B ablation & Apple Silicon decode benchmark (#461).

Evaluates `use_engram: false` (baseline) vs `use_engram: true` (Engram) per
`docs/design/19-engram-conditional-memory.md` §7:
  1. Batch-1 decode throughput on `config/code-small-dense.yaml` (target: < 2% regression).
  2. Matched-budget training + held-out code validation BPB + `src/eval/code_recall.py`.

Usage:
  # Fast Apple Silicon batch-1 decode overhead check on config/code-small-dense.yaml:
  .venv/bin/python scripts/eval_engram_ablation.py --mode decode-bench

  # Matched-budget training + BPB + code_recall ablation (customizable config/steps):
  .venv/bin/python scripts/eval_engram_ablation.py --mode train-ablation --steps 60
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.tokenize import ByteTokenizer
from src.eval.code_recall import build_recall_instances, evaluate_code_recall
from src.model.backend import get_backend
from src.model.blocks import MambaConfig, load_config


# Default Engram sizing for config/code-small-dense.yaml (docs/design/19 §4).
CODE_SMALL_DENSE_ENGRAM = dict(
    use_engram=True,
    engram_layers=[1, 13],
    engram_orders=[2, 3],
    engram_n_heads=4,
    engram_head_dim=32,
    engram_table_size=131071,
    engram_conv_width=4,
    engram_lr_scale=4.0,
)

# Clean synthetic TypeScript corpus for reproducible offline code-BPB + code_recall ablation.
_TS_MODULES: List[dict] = [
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
        "path": "src/math/vectors.ts",
        "text": (
            "export function dotProduct2D(ax: number, ay: number, bx: number, by: number): number {\n"
            "  return ax * bx + ay * by;\n"
            "}\n"
            "export function norm2D(ax: number, ay: number): number {\n"
            "  return Math.sqrt(ax * ax + ay * ay);\n"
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
    {
        "path": "src/app/physics.ts",
        "text": (
            "import { dotProduct2D } from '../math/vectors';\n"
            "export function projectForce(fx: number, fy: number, dx: number, dy: number): number {\n"
            "  return dotProduct2D(fx, fy, dx, dy);\n"
            "}\n"
        ),
    },
]


# Held-out TypeScript modules (never seen during training) for honest validation BPB.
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


def _make_engram_cfg(base: MambaConfig) -> MambaConfig:
    layers = [l for l in CODE_SMALL_DENSE_ENGRAM["engram_layers"] if l < base.n_layers]
    if not layers:
        layers = [min(1, base.n_layers - 1)]
    table_size = CODE_SMALL_DENSE_ENGRAM["engram_table_size"] if base.d_model >= 512 else 2053
    head_dim = CODE_SMALL_DENSE_ENGRAM["engram_head_dim"] if base.d_model >= 512 else 16
    cfg = dataclasses.replace(
        base,
        use_engram=True,
        engram_layers=layers,
        engram_orders=list(CODE_SMALL_DENSE_ENGRAM["engram_orders"]),
        engram_n_heads=CODE_SMALL_DENSE_ENGRAM["engram_n_heads"],
        engram_head_dim=head_dim,
        engram_table_size=table_size,
        engram_conv_width=CODE_SMALL_DENSE_ENGRAM["engram_conv_width"],
        engram_lr_scale=CODE_SMALL_DENSE_ENGRAM["engram_lr_scale"],
    )
    cfg.validate()
    return cfg


def _bench_decode_once(
    backend, cfg: MambaConfig, *, warmup: int = 8, steps: int = 32, seed: int = 0
) -> float:
    backend.seed(seed)
    model = backend.model_cls(cfg)
    state = model.init_state(1)
    rng = np.random.default_rng(seed)
    toks = rng.integers(1, min(cfg.vocab_size, 1024), size=(warmup + steps, 1)).astype(np.int32)

    for i in range(warmup):
        logits, state = model.step(toks[i], state)
        _ = backend.to_numpy(logits)

    t0 = time.perf_counter()
    for i in range(warmup, warmup + steps):
        logits, state = model.step(toks[i], state)
        _ = backend.to_numpy(logits)
    dt = time.perf_counter() - t0
    return steps / dt


def run_decode_bench(
    config_path: str,
    *,
    backend_name: str = "auto",
    precision: str = "bf16",
    warmup: int = 8,
    steps: int = 32,
    trials: int = 3,
) -> dict:
    backend = get_backend(backend_name)
    base_cfg = dataclasses.replace(load_config(config_path), precision=precision)
    base_cfg.validate()
    eng_cfg = _make_engram_cfg(base_cfg)

    base_runs: List[float] = []
    eng_runs: List[float] = []
    # Interleave A/B trials to reduce thermal drift bias on Apple Silicon.
    for t in range(trials):
        base_runs.append(_bench_decode_once(backend, base_cfg, warmup=warmup, steps=steps, seed=t))
        eng_runs.append(_bench_decode_once(backend, eng_cfg, warmup=warmup, steps=steps, seed=t))

    base_med = statistics.median(base_runs)
    eng_med = statistics.median(eng_runs)
    regression_pct = ((base_med - eng_med) / base_med) * 100.0
    return {
        "config": config_path,
        "backend": backend.name,
        "precision": precision,
        "base_params": base_cfg.num_parameters(),
        "engram_params": eng_cfg.num_parameters(),
        "engram_active_params": eng_cfg.active_num_parameters(),
        "base_tok_s": round(base_med, 2),
        "engram_tok_s": round(eng_med, 2),
        "regression_pct": round(regression_pct, 2),
        "pass_under_2pct": regression_pct < 2.0,
    }


def _build_code_batches(
    tok: ByteTokenizer, seq_len: int, batch_size: int
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], List[Tuple[np.ndarray, np.ndarray]]]:
    train_text = "\n\n".join(f"// {m['path']}\n{m['text']}" for m in _TS_MODULES)
    val_text = "\n\n".join(f"// {m['path']}\n{m['text']}" for m in _TS_VAL_MODULES)
    train_ids = np.asarray(tok.encode(train_text), dtype=np.int32)
    val_ids = np.asarray(tok.encode(val_text), dtype=np.int32)

    def _tile_min(arr: np.ndarray, min_len: int) -> np.ndarray:
        reps = max(1, (min_len + arr.size - 1) // max(1, arr.size))
        return np.tile(arr, reps)

    train_s = _tile_min(train_ids, seq_len * batch_size * 4 + seq_len + 1)
    val_s = _tile_min(val_ids, seq_len * batch_size + seq_len + 1)

    def _chunks(arr: np.ndarray, n_batches: int):
        out = []
        stride = max(1, (arr.size - seq_len - 1) // max(1, n_batches * batch_size))
        for b in range(n_batches):
            xs, ys = [], []
            for r in range(batch_size):
                start = ((b * batch_size + r) * stride) % max(1, arr.size - seq_len - 1)
                xs.append(arr[start : start + seq_len])
                ys.append(arr[start + 1 : start + seq_len + 1])
            out.append((np.stack(xs), np.stack(ys)))
        return out

    return _chunks(train_s, 32), _chunks(val_s, 4)


def _eval_bpb(model, batches: Sequence[Tuple[np.ndarray, np.ndarray]]) -> float:
    ces = [model.eval_batch_ce(x, y) for x, y in batches]
    mean_ce_nats = float(np.mean(ces))
    # ByteTokenizer: 1 token == 1 byte, so BPB == CE_nats / ln(2).
    return mean_ce_nats / math.log(2.0)


def run_train_ablation(
    config_path: str,
    *,
    backend_name: str = "auto",
    steps: int = 40,
    batch_size: int = 2,
    seq_len: int = 128,
    lr: float = 3e-3,
    seed: int = 7,
) -> dict:
    backend = get_backend(backend_name)
    tok = ByteTokenizer()
    base_raw = load_config(config_path)
    base_cfg = dataclasses.replace(base_raw, vocab_size=max(256, min(base_raw.vocab_size, 256)), seq_len=seq_len)
    base_cfg.validate()
    eng_cfg = _make_engram_cfg(base_cfg)

    train_batches, val_batches = _build_code_batches(tok, seq_len=seq_len, batch_size=batch_size)
    recall_buckets = (("short", 0, 512),)
    recall_instances = build_recall_instances(
        _TS_MODULES,
        encode=tok.encode,
        rng=np.random.default_rng(seed),
        buckets=recall_buckets,
        n_candidates=4,
        max_instances=12,
    )

    results: Dict[str, dict] = {}
    for label, cfg in (("baseline", base_cfg), ("engram", eng_cfg)):
        backend.seed(seed)
        model = backend.model_cls(cfg)
        opt = backend.make_optimizer(model, base_lr=lr)
        step_fn = backend.make_train_step(model, opt, grad_clip=1.0)
        for s in range(steps):
            mb = train_batches[s % len(train_batches)]
            step_fn(model, [mb], lr=lr)
        val_bpb = _eval_bpb(model, val_batches)
        recall = evaluate_code_recall(
            model,
            recall_instances,
            batch_size=4,
            to_numpy=backend.to_numpy,
            buckets=recall_buckets,
        )["overall"]
        results[label] = {
            "val_bpb": round(val_bpb, 4),
            "code_recall_rank_top1": round(float(recall["rank_top1_rate"]), 4),
            "code_recall_mrr": round(float(recall["mrr"]), 4),
            "code_recall_token_acc": round(float(recall["token_accuracy"]), 4),
        }

    return {
        "config": config_path,
        "backend": backend.name,
        "steps": steps,
        "baseline": results["baseline"],
        "engram": results["engram"],
        "bpb_delta": round(results["engram"]["val_bpb"] - results["baseline"]["val_bpb"], 4),
        "recall_mrr_delta": round(
            results["engram"]["code_recall_mrr"] - results["baseline"]["code_recall_mrr"], 4
        ),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Engram A/B ablation & decode benchmark (#461)")
    p.add_argument("--mode", choices=("decode-bench", "train-ablation", "all"), default="all")
    p.add_argument("--config", default="config/code-small-dense.yaml")
    p.add_argument("--train-config", default="config/toy-hybrid.yaml")
    p.add_argument("--backend", default="auto", choices=("auto", "mlx", "cuda"))
    p.add_argument("--precision", default="bf16", choices=("fp32", "fp16", "bf16"))
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--decode-steps", type=int, default=32)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    report: Dict[str, object] = {}
    if args.mode in ("decode-bench", "all"):
        report["decode_bench"] = run_decode_bench(
            args.config,
            backend_name=args.backend,
            precision=args.precision,
            steps=args.decode_steps,
            trials=args.trials,
        )
    if args.mode in ("train-ablation", "all"):
        report["train_ablation"] = run_train_ablation(
            args.train_config,
            backend_name=args.backend,
            steps=args.steps,
        )

    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()

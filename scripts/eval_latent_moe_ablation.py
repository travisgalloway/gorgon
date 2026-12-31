#!/usr/bin/env python3
"""Stage 2 small-rung Stable LatentMoE A/B gate (#548).

Compares two matched-budget small-rung arms locally:
  1. `baseline_32top4`: 32 routed experts, top-4, full width d_model (`config/ablations/ablation-v2-latent-moe-baseline.yaml`)
  2. `latent_64top8`: 64 routed experts, top-8, `moe_latent_dim = d_model // 2` (`config/ablations/ablation-v2-latent-moe-64top8.yaml`)

Evaluates held-out TypeScript validation BPB, `src/eval/code_recall.py`, and Apple Silicon
Metal `M=1` decode tok/s (with CPU fallback when MLX is absent), emitting a structured
JSON go/no-go report without modifying `config/code-large-v2.yaml`.

Usage:
  .venv/bin/python scripts/eval_latent_moe_ablation.py --steps 30
  .venv/bin/python scripts/eval_latent_moe_ablation.py --steps 5 --out /tmp/latent_moe_gate.json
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

    return _chunks(train_s, 16), _chunks(val_s, 4)


def _eval_bpb(model, batches: Sequence[Tuple[np.ndarray, np.ndarray]]) -> float:
    ces = [model.eval_batch_ce(x, y) for x, y in batches]
    return float(np.mean(ces)) / math.log(2.0)


def _bench_decode_m1(
    backend,
    model,
    cfg: MambaConfig,
    *,
    prompt_len: int,
    decode_tokens: int,
    warmup: int = 3,
    trials: int = 2,
    seed: int = 0,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    prompt = rng.integers(1, min(cfg.vocab_size, 256), size=(1, prompt_len), dtype=np.int32)
    dec_toks = rng.integers(1, min(cfg.vocab_size, 256), size=(warmup + decode_tokens, 1), dtype=np.int32)

    dec_rates = []
    for _ in range(trials):
        logits, state = model.prefill(prompt, last_only=True)
        _ = backend.to_numpy(logits)
        for i in range(warmup):
            logits, state = model.step(dec_toks[i], state)
            _ = backend.to_numpy(logits)
        t1 = time.perf_counter()
        for i in range(warmup, warmup + decode_tokens):
            logits, state = model.step(dec_toks[i], state)
            _ = backend.to_numpy(logits)
        dt_dec = time.perf_counter() - t1
        dec_rates.append(decode_tokens / max(dt_dec, 1e-9))

    return {
        "decode_m1_tok_s": round(statistics.median(dec_rates), 2),
        "decode_surface": "apple_silicon_metal_mlx" if backend.name == "mlx" else f"{backend.name}_fallback",
    }


def _train_arm(
    backend,
    cfg: MambaConfig,
    train_batches: Sequence[Tuple[np.ndarray, np.ndarray]],
    *,
    steps: int,
    lr: float,
    seed: int,
):
    backend.seed(seed)
    model = backend.model_cls(cfg)
    opt = backend.make_optimizer(model, base_lr=lr)
    step_fn = backend.make_train_step(model, opt, grad_clip=1.0)
    t0 = time.perf_counter()
    for s in range(steps):
        mb = train_batches[s % len(train_batches)]
        step_fn(model, [mb], lr=lr)
    return model, time.perf_counter() - t0


def run_ablation(
    *,
    backend_name: str = "auto",
    steps: int = 30,
    batch_size: int = 2,
    seq_len: int = 128,
    lr: float = 3e-3,
    prompt_len: int = 128,
    decode_tokens: int = 16,
    trials: int = 2,
    seed: int = 7,
    config_dir: str | Path = "config",
) -> dict:
    backend = get_backend(backend_name)
    tok = ByteTokenizer()
    cfg_dir = Path(config_dir)

    arm_specs = [
        ("baseline_32top4", cfg_dir / "ablations" / "ablation-v2-latent-moe-baseline.yaml"),
        ("latent_64top8", cfg_dir / "ablations" / "ablation-v2-latent-moe-64top8.yaml"),
    ]

    train_batches, val_batches = _build_code_batches(tok, seq_len=seq_len, batch_size=batch_size)
    recall_buckets = (("short", 0, 512),)
    recall_instances = build_recall_instances(
        _TS_MODULES,
        encode=tok.encode,
        rng=np.random.default_rng(seed),
        buckets=recall_buckets,
        n_candidates=4,
        max_instances=8,
    )

    arms: Dict[str, dict] = {}
    for label, cfg_path in arm_specs:
        cfg = dataclasses.replace(load_config(cfg_path), vocab_size=256, seq_len=seq_len, precision="fp32")
        cfg.validate()
        model, train_sec = _train_arm(
            backend, cfg, train_batches, steps=steps, lr=lr, seed=seed
        )
        val_bpb = _eval_bpb(model, val_batches)
        recall = evaluate_code_recall(
            model,
            recall_instances,
            batch_size=4,
            to_numpy=backend.to_numpy,
            buckets=recall_buckets,
        )["overall"]
        bench = _bench_decode_m1(
            backend,
            model,
            cfg,
            prompt_len=prompt_len,
            decode_tokens=decode_tokens,
            trials=trials,
            seed=seed,
        )
        arms[label] = {
            "config": str(cfg_path),
            "n_experts": cfg.n_experts,
            "top_k": cfg.top_k,
            "moe_latent_dim": cfg.moe_latent_dim,
            "n_shared_experts": cfg.n_shared_experts,
            "total_params": cfg.num_parameters(),
            "active_params": cfg.active_num_parameters(),
            "train_sec": round(train_sec, 3),
            "val_bpb": round(val_bpb, 4),
            "code_recall_rank_top1": round(float(recall["rank_top1_rate"]), 4),
            "code_recall_mrr": round(float(recall["mrr"]), 4),
            "code_recall_token_acc": round(float(recall["token_accuracy"]), 4),
            "decode_m1_tok_s": bench["decode_m1_tok_s"],
            "decode_surface": bench["decode_surface"],
        }

    base = arms["baseline_32top4"]
    cand = arms["latent_64top8"]
    val_bpb_delta = round(cand["val_bpb"] - base["val_bpb"], 4)
    recall_mrr_delta = round(cand["code_recall_mrr"] - base["code_recall_mrr"], 4)
    decode_ratio = round(cand["decode_m1_tok_s"] / max(base["decode_m1_tok_s"], 1e-9), 3)

    quality_ok = (val_bpb_delta < 0.0) or (val_bpb_delta == 0.0 and recall_mrr_delta > 0.0)
    decode_ok = decode_ratio >= 0.90  # guard against severe local decode regression
    decision = "go" if (quality_ok and decode_ok) else "no_go"

    return {
        "gate": "stage2_stable_latent_moe",
        "issue": "#548",
        "backend": backend.name,
        "steps": steps,
        "seq_len": seq_len,
        "prompt_len": prompt_len,
        "decode_tokens": decode_tokens,
        "seed": seed,
        "arms": arms,
        "deltas_vs_baseline": {
            "val_bpb_delta": val_bpb_delta,
            "recall_mrr_delta": recall_mrr_delta,
            "decode_m1_speedup_x": decode_ratio,
        },
        "checks": {
            "quality_gate_pass": quality_ok,
            "decode_m1_gate_pass": decode_ok,
        },
        "decision": decision,
        "production_config_modified": False,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 2 small-rung Stable LatentMoE A/B gate (#548)")
    p.add_argument("--backend", default="auto", choices=("auto", "mlx", "cuda"))
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--prompt-len", type=int, default=128)
    p.add_argument("--decode-tokens", type=int, default=16)
    p.add_argument("--trials", type=int, default=2)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    report = run_ablation(
        backend_name=args.backend,
        steps=args.steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        lr=args.lr,
        prompt_len=args.prompt_len,
        decode_tokens=args.decode_tokens,
        trials=args.trials,
        seed=args.seed,
    )
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()

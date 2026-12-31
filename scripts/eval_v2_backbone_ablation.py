#!/usr/bin/env python3
"""Small-rung v2 backbone A/B ablation & Apple Silicon MLX benchmark (#489).

Compares three matched-budget (~9.1M-9.5M total, ~4.1M-4.7M active) arms locally:
  1. `paired_mamba2`: From-scratch paired [Mamba-2 (d_state=128) + MoE] with 6:1 Gated GQA
     (`config/ablations/ablation-v2-paired-mamba2.yaml`).
  2. `paired_gdn2`: From-scratch paired [Phase-GDN-2 + MoE] with 3:1 Gated GQA
     (`config/ablations/ablation-v2-paired-gdn2.yaml`).
  3. `seq_upcycle`: Sequential Mamba-2 (d_state=16, 7:1 MHA, moe_every=3) Drop-Upcycled
     (`r=0.5`) from a matched dense `n_experts=1` checkpoint
     (`config/ablations/ablation-v2-seq-upcycle.yaml`).

Evaluates held-out TypeScript validation BPB, `src/eval/code_recall.py`,
`src/eval/code_needle.py`, and batch-1 decode / parallel prefill tok/s on MLX/CPU,
emitting structured JSON.

Usage:
  .venv/bin/python scripts/eval_v2_backbone_ablation.py --steps 45
  .venv/bin/python scripts/eval_v2_backbone_ablation.py --steps 45 --out /tmp/v2_ablation.json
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
from src.eval.code_needle import build_needle_instances, evaluate_code_needle
from src.eval.code_recall import build_recall_instances, evaluate_code_recall
from src.model.backend import get_backend
from src.model.blocks import MambaConfig, load_config
from src.serve.sessions import kv_cache_memory_bytes, per_session_state_bytes
from src.train.upcycle import upcycle_dense_to_moe

# Clean synthetic TypeScript corpus (mirrors scripts/eval_gdn2_ablation.py).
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

    return _chunks(train_s, 32), _chunks(val_s, 4)


def _eval_bpb(model, batches: Sequence[Tuple[np.ndarray, np.ndarray]]) -> float:
    ces = [model.eval_batch_ce(x, y) for x, y in batches]
    return float(np.mean(ces)) / math.log(2.0)


def _bench_decode(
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

    pre_rates, dec_rates = [], []
    for _ in range(trials):
        logits, state = model.prefill(prompt, last_only=True)
        _ = backend.to_numpy(logits)

        t0 = time.perf_counter()
        logits, state = model.prefill(prompt, last_only=True)
        _ = backend.to_numpy(logits)
        dt_pre = time.perf_counter() - t0
        pre_rates.append(prompt_len / max(dt_pre, 1e-9))

        for i in range(warmup):
            logits, state = model.step(dec_toks[i], state)
            _ = backend.to_numpy(logits)

        t1 = time.perf_counter()
        for i in range(warmup, warmup + decode_tokens):
            logits, state = model.step(dec_toks[i], state)
            _ = backend.to_numpy(logits)
        dt_dec = time.perf_counter() - t1
        dec_rates.append(decode_tokens / max(dt_dec, 1e-9))

    state_mb = (
        per_session_state_bytes(cfg, conservative_fp32=True)
        + kv_cache_memory_bytes(cfg, prompt_len, precision=cfg.precision)
    ) / (1024.0 * 1024.0)
    return {
        "prefill_tok_s": round(statistics.median(pre_rates), 2),
        "decode_tok_s": round(statistics.median(dec_rates), 2),
        "state_mb": round(state_mb, 3),
    }


def _train_arm(
    backend,
    cfg: MambaConfig,
    train_batches: Sequence[Tuple[np.ndarray, np.ndarray]],
    *,
    steps: int,
    lr: float,
    seed: int,
    drop_upcycle_frac: float | None = None,
):
    backend.seed(seed)
    t0 = time.perf_counter()
    if drop_upcycle_frac is not None:
        dense_steps = max(1, steps // 3)
        sparse_steps = max(1, steps - dense_steps)
        src_cfg = dataclasses.replace(
            cfg,
            n_experts=1,
            top_k=1,
            n_shared_experts=0,
            moe_balance_rate=None,
        )
        src_cfg.validate()
        src_model = backend.model_cls(src_cfg)
        src_opt = backend.make_optimizer(src_model, base_lr=lr)
        src_step = backend.make_train_step(src_model, src_opt, grad_clip=1.0)
        for s in range(dense_steps):
            mb = train_batches[s % len(train_batches)]
            src_step(src_model, [mb], lr=lr)

        up_weights = upcycle_dense_to_moe(
            src_model._portable_state_dict(),
            src_cfg,
            cfg,
            drop_reinit_frac=drop_upcycle_frac,
            seed=seed,
        )
        model = backend.model_cls(cfg)
        model._load_portable(up_weights)
        opt = backend.make_optimizer(model, base_lr=lr)
        step_fn = backend.make_train_step(model, opt, grad_clip=1.0)
        for s in range(dense_steps, dense_steps + sparse_steps):
            mb = train_batches[s % len(train_batches)]
            step_fn(model, [mb], lr=lr)
    else:
        model = backend.model_cls(cfg)
        opt = backend.make_optimizer(model, base_lr=lr)
        step_fn = backend.make_train_step(model, opt, grad_clip=1.0)
        for s in range(steps):
            mb = train_batches[s % len(train_batches)]
            step_fn(model, [mb], lr=lr)
    train_sec = time.perf_counter() - t0
    return model, train_sec


def run_ablation(
    *,
    backend_name: str = "auto",
    steps: int = 45,
    batch_size: int = 2,
    seq_len: int = 128,
    lr: float = 3e-3,
    prompt_len: int = 512,
    decode_tokens: int = 24,
    trials: int = 2,
    seed: int = 7,
    config_dir: str | Path = "config",
) -> dict:
    backend = get_backend(backend_name)
    tok = ByteTokenizer()
    cfg_dir = Path(config_dir)

    arm_specs = [
        ("paired_mamba2", cfg_dir / "ablations" / "ablation-v2-paired-mamba2.yaml", None),
        ("paired_gdn2", cfg_dir / "ablations" / "ablation-v2-paired-gdn2.yaml", None),
        ("seq_upcycle", cfg_dir / "ablations" / "ablation-v2-seq-upcycle.yaml", 0.5),
    ]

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
    needle_lens = (256, 512)
    needle_depths = (0.0, 0.5, 1.0)
    needle_instances = build_needle_instances(
        _TS_MODULES,
        encode=tok.encode,
        rng=np.random.default_rng(seed),
        context_lens=needle_lens,
        depths=needle_depths,
        variants=("single", "multikey"),
        n_needles=3,
        n_per_cell=1,
    )

    arms: Dict[str, dict] = {}
    for label, cfg_path, drop_frac in arm_specs:
        cfg = dataclasses.replace(load_config(cfg_path), vocab_size=256, seq_len=seq_len, precision="fp32")
        cfg.validate()
        model, train_sec = _train_arm(
            backend,
            cfg,
            train_batches,
            steps=steps,
            lr=lr,
            seed=seed,
            drop_upcycle_frac=drop_frac,
        )
        val_bpb = _eval_bpb(model, val_batches)
        recall = evaluate_code_recall(
            model,
            recall_instances,
            batch_size=4,
            to_numpy=backend.to_numpy,
            buckets=recall_buckets,
        )["overall"]
        needle = evaluate_code_needle(
            model,
            needle_instances,
            batch_size=4,
            to_numpy=backend.to_numpy,
            context_lens=needle_lens,
            depths=needle_depths,
        )["overall"]
        bench = _bench_decode(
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
            "block_mode": cfg.block_mode,
            "recurrent_mixer": cfg.recurrent_mixer,
            "total_params": cfg.num_parameters(),
            "active_params": cfg.active_num_parameters(),
            "train_sec": round(train_sec, 2),
            "val_bpb": round(val_bpb, 4),
            "code_recall_rank_top1": round(float(recall["rank_top1_rate"]), 4),
            "code_recall_mrr": round(float(recall["mrr"]), 4),
            "code_recall_token_acc": round(float(recall["token_accuracy"]), 4),
            "code_needle_token_acc": round(float(needle["token_accuracy"]), 4),
            "code_needle_exact_match": round(float(needle["exact_match_rate"]), 4),
            "code_needle_ce_nats": round(float(needle["ce"]), 4),
            "prefill_tok_s": bench["prefill_tok_s"],
            "decode_tok_s": bench["decode_tok_s"],
            "state_mb": bench["state_mb"],
        }

    # Winner by val_bpb (primary quality signal) with decode speed & needle/recall context
    best_bpb_arm = min(arms.keys(), key=lambda k: arms[k]["val_bpb"])
    best_decode_arm = max(arms.keys(), key=lambda k: arms[k]["decode_tok_s"])
    return {
        "backend": backend.name,
        "steps": steps,
        "seq_len": seq_len,
        "prompt_len": prompt_len,
        "decode_tokens": decode_tokens,
        "seed": seed,
        "arms": arms,
        "deltas_vs_seq_upcycle": {
            arm: {
                "val_bpb_delta": round(arms[arm]["val_bpb"] - arms["seq_upcycle"]["val_bpb"], 4),
                "recall_mrr_delta": round(
                    arms[arm]["code_recall_mrr"] - arms["seq_upcycle"]["code_recall_mrr"], 4
                ),
                "needle_acc_delta": round(
                    arms[arm]["code_needle_token_acc"] - arms["seq_upcycle"]["code_needle_token_acc"],
                    4,
                ),
                "decode_speedup_x": round(
                    arms[arm]["decode_tok_s"] / max(arms["seq_upcycle"]["decode_tok_s"], 1e-9), 2
                ),
            }
            for arm in ("paired_mamba2", "paired_gdn2")
        },
        "best_val_bpb_arm": best_bpb_arm,
        "best_decode_arm": best_decode_arm,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="v2 paired [Mixer + MoE] backbone A/B ablation (#489)")
    p.add_argument("--backend", default="auto", choices=("auto", "mlx", "cuda"))
    p.add_argument("--steps", type=int, default=45)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--prompt-len", type=int, default=512)
    p.add_argument("--decode-tokens", type=int, default=24)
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

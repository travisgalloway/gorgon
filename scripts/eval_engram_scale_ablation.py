#!/usr/bin/env python3
"""Stage 2 Engram sparse-share scaling (6% -> ~20%) & INT8 table serving A/B gate (#550).

Compares matched small-rung arms locally:
  1. `engram_6pct`:  Baseline 6.0% Engram sparse share (`config/ablations/ablation-v2-engram-6pct.yaml`)
  2. `engram_20pct`: Scaled 20.0% Engram sparse share (`config/ablations/ablation-v2-engram-20pct.yaml`)
  3. `engram_20pct_int8`: Same trained 20% arm exported to per-row symmetric INT8 Engram
     tables (`scripts/quantize_checkpoint.py --engram-int8-only`) and served via
     `load_weights(..., keep_engram_int8=True)`.

Measures held-out TypeScript validation BPB, `src/eval/code_recall.py`, INT8 vs FP32
quality delta (`<= 2%` rel gate), and local batch-1 decode latency overhead (`< 3.0%` gate),
plus a `1,048,573` scale-accounting check, emitting a structured JSON promote/reject verdict
without modifying `config/code-large-v2.yaml`.

Usage:
  .venv/bin/python scripts/eval_engram_scale_ablation.py --steps 30 --trials 5
  .venv/bin/python scripts/eval_engram_scale_ablation.py --steps 15 --trials 3
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.quantize_checkpoint import main as quantize_checkpoint_main
from src.data.tokenize import ByteTokenizer
from src.eval.code_recall import build_recall_instances, evaluate_code_recall
from src.model.backend import get_backend
from src.model.blocks import MambaConfig, load_config
from src.model.engram import MmapEngramTableStore
from src.train.checkpoint import load_weights, load_weights_dict

CFG_6PCT = "config/ablations/ablation-v2-engram-6pct.yaml"
CFG_20PCT = "config/ablations/ablation-v2-engram-20pct.yaml"
DECODE_OVERHEAD_GATE_PCT = 3.0
INT8_REL_BPB_GATE = 0.02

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


def _build_code_batches(
    tok: ByteTokenizer, seq_len: int, batch_size: int
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], List[Tuple[np.ndarray, np.ndarray]]]:
    train_text = "\n\n".join(f"// {m['path']}\n{m['text']}" for m in _TS_TRAIN_MODULES)
    val_text = "\n\n".join(f"// {m['path']}\n{m['text']}" for m in _TS_VAL_MODULES)
    train_ids = np.asarray(tok.encode(train_text), dtype=np.int32)
    val_ids = np.asarray(tok.encode(val_text), dtype=np.int32)

    def _tile(arr: np.ndarray, min_len: int) -> np.ndarray:
        reps = max(1, (min_len + arr.size - 1) // max(1, arr.size))
        return np.tile(arr, reps)

    train_s = _tile(train_ids, seq_len * batch_size * 4 + seq_len + 1)
    val_s = _tile(val_ids, seq_len * batch_size * 2 + seq_len + 1)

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
    opt = backend.make_optimizer(model, lr)
    step_fn = backend.make_train_step(model, opt, grad_clip=1.0)
    step_ms: List[float] = []
    t0 = time.perf_counter()
    for s in range(steps):
        mb = train_batches[s % len(train_batches)]
        ts = time.perf_counter()
        step_fn(model, [mb], lr)
        step_ms.append((time.perf_counter() - ts) * 1000.0)
    total_sec = time.perf_counter() - t0
    return model, total_sec, statistics.median(step_ms)


def _bench_decode(
    backend,
    model,
    cfg: MambaConfig,
    *,
    prompt_len: int = 32,
    decode_tokens: int = 32,
    trials: int = 3,
    seed: int = 0,
) -> dict:
    rng = np.random.default_rng(seed)
    prompt = rng.integers(0, cfg.vocab_size, size=(1, prompt_len), dtype=np.int32)
    # Warmup
    _, state = model.prefill(prompt, last_only=True)
    tok = prompt[:, -1]
    for _ in range(4):
        logits, state = model.step(tok, state)
        _ = backend.to_numpy(logits)

    ms_per_tok: List[float] = []
    for _ in range(trials):
        _, state = model.prefill(prompt, last_only=True)
        tok = prompt[:, -1]
        t0 = time.perf_counter()
        for _ in range(decode_tokens):
            logits, state = model.step(tok, state)
            _ = backend.to_numpy(logits)
        dt = time.perf_counter() - t0
        ms_per_tok.append((dt / decode_tokens) * 1000.0)
    med = statistics.median(ms_per_tok)
    return {
        "median_ms_per_tok": round(med, 4),
        "tok_per_sec": round(1000.0 / med if med > 0 else 0.0, 2),
        "trials": trials,
    }


def _v2_scale_accounting() -> dict:
    v2_base = load_config("config/code-large-v2.yaml")
    v2_scaled = dataclasses.replace(v2_base, engram_table_size=1_048_573)
    v2_scaled.validate()
    bd_base = v2_base.parameter_breakdown()
    bd_scaled = v2_scaled.parameter_breakdown()
    table_params = (
        len(v2_scaled.engram_layers)
        * len(v2_scaled.engram_orders)
        * v2_scaled.engram_n_heads
        * v2_scaled.engram_table_size
        * v2_scaled.engram_head_dim
    )
    return {
        "prod_config_table_size": v2_base.engram_table_size,
        "prod_config_unchanged": v2_base.engram_table_size == 262139,
        "scaled_table_size": 1_048_573,
        "scaled_table_params": table_params,
        "scaled_engram_total_params": bd_scaled["engram"],
        "base_engram_total_params": bd_base["engram"],
        "active_params_unchanged": v2_scaled.active_num_parameters() == v2_base.active_num_parameters(),
        "int8_bytes_per_token": MmapEngramTableStore.int8_bytes_per_token(
            len(v2_scaled.engram_orders) * v2_scaled.engram_n_heads,
            v2_scaled.engram_head_dim,
            n_layers=len(v2_scaled.engram_layers),
        ),
        "int8_total_table_bytes": table_params + (table_params // v2_scaled.engram_head_dim) * 2,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", type=str, default="auto", choices=("auto", "mlx", "cuda"))
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--decode-tokens", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    backend = get_backend(args.backend)
    tok = ByteTokenizer()
    train_batches, val_batches = _build_code_batches(tok, args.seq_len, args.batch_size)
    recall_instances = build_recall_instances(
        _TS_TRAIN_MODULES + _TS_VAL_MODULES, tok.encode, np.random.default_rng(args.seed)
    )

    cfg_6 = dataclasses.replace(load_config(CFG_6PCT), vocab_size=256, seq_len=args.seq_len, precision="fp32")
    cfg_20 = dataclasses.replace(load_config(CFG_20PCT), vocab_size=256, seq_len=args.seq_len, precision="fp32")
    cfg_6.validate()
    cfg_20.validate()

    m6, t6, ms6 = _train_arm(backend, cfg_6, train_batches, steps=args.steps, lr=args.lr, seed=args.seed)
    bpb6 = _eval_bpb(m6, val_batches)
    rec6 = evaluate_code_recall(m6, recall_instances, batch_size=4, to_numpy=backend.to_numpy)["overall"]
    dec6 = _bench_decode(backend, m6, cfg_6, decode_tokens=args.decode_tokens, trials=args.trials, seed=args.seed)

    m20, t20, ms20 = _train_arm(backend, cfg_20, train_batches, steps=args.steps, lr=args.lr, seed=args.seed)
    bpb20 = _eval_bpb(m20, val_batches)
    rec20 = evaluate_code_recall(m20, recall_instances, batch_size=4, to_numpy=backend.to_numpy)["overall"]
    dec20 = _bench_decode(backend, m20, cfg_20, decode_tokens=args.decode_tokens, trials=args.trials, seed=args.seed)

    # Export 20% arm to INT8 Engram tables and evaluate live INT8 serving
    with tempfile.TemporaryDirectory() as tmpdir:
        fp_path = Path(tmpdir) / "engram_20pct.safetensors"
        i8_path = Path(tmpdir) / "engram_20pct.engram_i8.safetensors"
        m20.save(str(fp_path))
        quantize_checkpoint_main([
            "--weights", str(fp_path),
            "--engram-int8-only",
            "--out", str(i8_path),
        ])

        fp_sd = load_weights_dict(str(fp_path))
        i8_sd = load_weights_dict(str(i8_path))
        engram_fp_bytes = sum(v.nbytes for k, v in fp_sd.items() if "engram_tables" in k)
        engram_i8_bytes = sum(v.nbytes for k, v in i8_sd.items() if "engram_tables" in k)

        m20_i8 = backend.model_cls(cfg_20)
        load_weights(m20_i8, str(i8_path), keep_engram_int8=True)
        bpb20_i8 = _eval_bpb(m20_i8, val_batches)
        rec20_i8 = evaluate_code_recall(
            m20_i8, recall_instances, batch_size=4, to_numpy=backend.to_numpy
        )["overall"]
        dec20_i8 = _bench_decode(
            backend, m20_i8, cfg_20, decode_tokens=args.decode_tokens, trials=args.trials, seed=args.seed
        )

    val_bpb_delta = bpb20 - bpb6
    recall_mrr_delta = float(rec20.get("mrr", 0.0)) - float(rec6.get("mrr", 0.0))
    int8_bpb_delta = bpb20_i8 - bpb20
    int8_bpb_rel_delta = abs(int8_bpb_delta) / max(abs(bpb20), 1e-8)
    decode_overhead_pct = (
        (dec20_i8["median_ms_per_tok"] - dec6["median_ms_per_tok"])
        / max(dec6["median_ms_per_tok"], 1e-8)
    ) * 100.0

    quality_ok = (val_bpb_delta < 0.0) or (
        val_bpb_delta == 0.0 and recall_mrr_delta > 0.0
    )
    int8_quality_ok = int8_bpb_rel_delta <= INT8_REL_BPB_GATE
    decode_overhead_ok = decode_overhead_pct < DECODE_OVERHEAD_GATE_PCT
    promote = bool(quality_ok and int8_quality_ok and decode_overhead_ok)

    report = {
        "gate": "engram_scale_and_int8_stage2",
        "issue": "#550",
        "backend": backend.name,
        "steps": args.steps,
        "v2_scale_accounting": _v2_scale_accounting(),
        "arms": {
            "engram_6pct": {
                "config": CFG_6PCT,
                "engram_table_size": cfg_6.engram_table_size,
                "total_params": cfg_6.num_parameters(),
                "active_params": cfg_6.active_num_parameters(),
                "train_sec": round(t6, 3),
                "train_step_ms": round(ms6, 3),
                "val_bpb": bpb6,
                "recall_mrr": float(rec6.get("mrr", 0.0)),
                "recall_top1": float(rec6.get("top1", rec6.get("top1_acc", 0.0))),
                "decode": dec6,
            },
            "engram_20pct": {
                "config": CFG_20PCT,
                "engram_table_size": cfg_20.engram_table_size,
                "total_params": cfg_20.num_parameters(),
                "active_params": cfg_20.active_num_parameters(),
                "train_sec": round(t20, 3),
                "train_step_ms": round(ms20, 3),
                "val_bpb": bpb20,
                "recall_mrr": float(rec20.get("mrr", 0.0)),
                "recall_top1": float(rec20.get("top1", rec20.get("top1_acc", 0.0))),
                "decode": dec20,
            },
            "engram_20pct_int8": {
                "engram_fp32_bytes": engram_fp_bytes,
                "engram_int8_bytes": engram_i8_bytes,
                "compression_vs_fp32": round(engram_fp_bytes / max(1, engram_i8_bytes), 3),
                "compression_vs_bf16": round((engram_fp_bytes / 2.0) / max(1, engram_i8_bytes), 3),
                "val_bpb": bpb20_i8,
                "recall_mrr": float(rec20_i8.get("mrr", 0.0)),
                "recall_top1": float(rec20_i8.get("top1", rec20_i8.get("top1_acc", 0.0))),
                "decode": dec20_i8,
            },
        },
        "comparison": {
            "val_bpb_delta": val_bpb_delta,
            "recall_mrr_delta": recall_mrr_delta,
            "int8_bpb_delta": int8_bpb_delta,
            "int8_bpb_rel_delta": int8_bpb_rel_delta,
            "decode_overhead_pct": decode_overhead_pct,
            "quality_ok": quality_ok,
            "int8_quality_ok": int8_quality_ok,
            "decode_overhead_ok": decode_overhead_ok,
            "promote": promote,
        },
        "decision": "promote:engram_20pct_int8" if promote else "reject:keep_6pct_baseline",
    }
    payload = json.dumps(report, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()

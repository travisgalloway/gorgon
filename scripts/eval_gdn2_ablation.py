#!/usr/bin/env python3
"""Matched-budget GDN-2 vs Mamba-2 A/B ablation & Apple Silicon benchmark (#464).

Evaluates `recurrent_mixer: "mamba2"` (baseline) vs `recurrent_mixer: "gdn2"`
(Phase-Rotated Trapezoidal GDN-2, Option C) per `docs/design/22-gdn2-phase-hybrid.md` §5:
  1. Apple Silicon parallel prefill & batch-1 decode throughput on `config/code-small-dense.yaml`
     (gate: local decode tok/s >= 85% of Mamba-2 at L=2048).
  2. Matched-budget training + held-out TypeScript validation BPB +
     `src/eval/code_needle.py` (single + multikey) + `src/eval/code_recall.py`.

Usage:
  .venv/bin/python scripts/eval_gdn2_ablation.py --mode bench
  .venv/bin/python scripts/eval_gdn2_ablation.py --mode train-ablation --steps 60
  .venv/bin/python scripts/eval_gdn2_ablation.py --mode all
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

# Clean synthetic TypeScript corpus for reproducible offline code-BPB, code_recall, and code_needle.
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


def _make_gdn2_cfg(base: MambaConfig) -> MambaConfig:
    head_dim = min(64, base.d_model)
    if head_dim % 2 != 0:
        head_dim = max(2, head_dim - 1)
    n_heads = max(1, base.d_model // head_dim)
    cfg = dataclasses.replace(
        base,
        recurrent_mixer="gdn2",
        gdn_n_heads=n_heads,
        gdn_head_dim=head_dim,
        gdn_use_rope_phase=True,
        gdn_use_trapezoidal=True,
        gdn_conv_width=4,
    )
    cfg.validate()
    return cfg


def _bench_one(
    backend,
    cfg: MambaConfig,
    *,
    prompt_len: int,
    decode_tokens: int,
    warmup: int = 4,
    seed: int = 0,
) -> Dict[str, float]:
    backend.seed(seed)
    model = backend.model_cls(cfg)
    rng = np.random.default_rng(seed)
    prompt = rng.integers(1, min(cfg.vocab_size, 1024), size=(1, prompt_len), dtype=np.int32)
    dec_toks = rng.integers(1, min(cfg.vocab_size, 1024), size=(warmup + decode_tokens, 1), dtype=np.int32)

    # Warmup prefill
    logits, state = model.prefill(prompt, last_only=True)
    _ = backend.to_numpy(logits)

    # Measured parallel prefill
    t0 = time.perf_counter()
    logits, state = model.prefill(prompt, last_only=True)
    _ = backend.to_numpy(logits)
    dt_prefill = time.perf_counter() - t0

    # Warmup decode
    for i in range(warmup):
        logits, state = model.step(dec_toks[i], state)
        _ = backend.to_numpy(logits)

    # Measured decode
    t1 = time.perf_counter()
    for i in range(warmup, warmup + decode_tokens):
        logits, state = model.step(dec_toks[i], state)
        _ = backend.to_numpy(logits)
    dt_decode = time.perf_counter() - t1

    state_mb = (
        per_session_state_bytes(cfg, conservative_fp32=True)
        + kv_cache_memory_bytes(cfg, prompt_len, precision=cfg.precision)
    ) / (1024.0 * 1024.0)
    return {
        "prefill_tok_s": prompt_len / dt_prefill,
        "decode_tok_s": decode_tokens / dt_decode,
        "state_mb": state_mb,
    }


def run_bench(
    config_path: str,
    *,
    backend_name: str = "auto",
    precision: str = "bf16",
    lengths: Sequence[int] = (512, 1024, 2048),
    decode_tokens: int = 24,
    trials: int = 2,
) -> dict:
    backend = get_backend(backend_name)
    mamba_cfg = dataclasses.replace(load_config(config_path), precision=precision)
    mamba_cfg.validate()
    gdn2_cfg = _make_gdn2_cfg(mamba_cfg)

    rows = []
    for length in lengths:
        m_pre, m_dec, g_pre, g_dec = [], [], [], []
        m_state_mb = g_state_mb = 0.0
        for t in range(trials):
            rm = _bench_one(backend, mamba_cfg, prompt_len=length, decode_tokens=decode_tokens, seed=t)
            rg = _bench_one(backend, gdn2_cfg, prompt_len=length, decode_tokens=decode_tokens, seed=t)
            m_pre.append(rm["prefill_tok_s"])
            m_dec.append(rm["decode_tok_s"])
            g_pre.append(rg["prefill_tok_s"])
            g_dec.append(rg["decode_tok_s"])
            m_state_mb = rm["state_mb"]
            g_state_mb = rg["state_mb"]

        m_dec_med = statistics.median(m_dec)
        g_dec_med = statistics.median(g_dec)
        ratio_pct = (g_dec_med / m_dec_med) * 100.0
        rows.append(
            {
                "length": int(length),
                "mamba2_prefill_tok_s": round(statistics.median(m_pre), 2),
                "gdn2_prefill_tok_s": round(statistics.median(g_pre), 2),
                "mamba2_decode_tok_s": round(m_dec_med, 2),
                "gdn2_decode_tok_s": round(g_dec_med, 2),
                "gdn2_vs_mamba2_decode_pct": round(ratio_pct, 2),
                "pass_85pct_floor": ratio_pct >= 85.0,
                "mamba2_state_mb": round(m_state_mb, 3),
                "gdn2_state_mb": round(g_state_mb, 3),
            }
        )

    return {
        "config": config_path,
        "backend": backend.name,
        "precision": precision,
        "mamba2_params": mamba_cfg.num_parameters(),
        "gdn2_params": gdn2_cfg.num_parameters(),
        "rows": rows,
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
    return float(np.mean(ces)) / math.log(2.0)


def run_train_ablation(
    config_path: str,
    *,
    backend_name: str = "auto",
    steps: int = 50,
    batch_size: int = 2,
    seq_len: int = 256,
    lr: float = 3e-3,
    seed: int = 7,
) -> dict:
    backend = get_backend(backend_name)
    tok = ByteTokenizer()
    base_raw = load_config(config_path)
    mamba_cfg = dataclasses.replace(
        base_raw,
        vocab_size=256,
        seq_len=seq_len,
        precision="fp32",
    )
    mamba_cfg.validate()
    gdn2_cfg = _make_gdn2_cfg(mamba_cfg)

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

    results: Dict[str, dict] = {}
    for label, cfg in (("mamba2", mamba_cfg), ("gdn2", gdn2_cfg)):
        backend.seed(seed)
        model = backend.model_cls(cfg)
        opt = backend.make_optimizer(model, base_lr=lr)
        step_fn = backend.make_train_step(model, opt, grad_clip=1.0)
        t0 = time.perf_counter()
        for s in range(steps):
            mb = train_batches[s % len(train_batches)]
            step_fn(model, [mb], lr=lr)
        train_sec = time.perf_counter() - t0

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
        results[label] = {
            "params": cfg.num_parameters(),
            "train_sec": round(train_sec, 2),
            "val_bpb": round(val_bpb, 4),
            "code_recall_rank_top1": round(float(recall["rank_top1_rate"]), 4),
            "code_recall_mrr": round(float(recall["mrr"]), 4),
            "code_recall_token_acc": round(float(recall["token_accuracy"]), 4),
            "code_needle_token_acc": round(float(needle["token_accuracy"]), 4),
            "code_needle_exact_match": round(float(needle["exact_match_rate"]), 4),
            "code_needle_ce_nats": round(float(needle["ce"]), 4),
        }

    return {
        "config": config_path,
        "backend": backend.name,
        "steps": steps,
        "seq_len": seq_len,
        "mamba2": results["mamba2"],
        "gdn2": results["gdn2"],
        "bpb_delta": round(results["gdn2"]["val_bpb"] - results["mamba2"]["val_bpb"], 4),
        "recall_mrr_delta": round(
            results["gdn2"]["code_recall_mrr"] - results["mamba2"]["code_recall_mrr"], 4
        ),
        "needle_acc_delta": round(
            results["gdn2"]["code_needle_token_acc"] - results["mamba2"]["code_needle_token_acc"],
            4,
        ),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="GDN-2 vs Mamba-2 A/B ablation & benchmark (#464)")
    p.add_argument("--mode", choices=("bench", "train-ablation", "all"), default="all")
    p.add_argument("--config", default="config/code-small-dense.yaml")
    p.add_argument("--train-config", default="config/toy-hybrid.yaml")
    p.add_argument("--backend", default="auto", choices=("auto", "mlx", "cuda"))
    p.add_argument("--precision", default="bf16", choices=("fp32", "fp16", "bf16"))
    p.add_argument("--lengths", default="512,1024,2048")
    p.add_argument("--decode-tokens", type=int, default=24)
    p.add_argument("--trials", type=int, default=2)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    lengths = tuple(int(x.strip()) for x in args.lengths.split(",") if x.strip())
    report: Dict[str, object] = {}
    if args.mode in ("bench", "all"):
        report["bench"] = run_bench(
            args.config,
            backend_name=args.backend,
            precision=args.precision,
            lengths=lengths,
            decode_tokens=args.decode_tokens,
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

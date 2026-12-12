"""Unified state-tracking, 1x->16x state-norm, and scalar stability CLI (#484).

Compares scalar-decay Mamba-2 (`recurrent_mixer="mamba2"`) against Phase-Rotated
Option C GDN-2 (`recurrent_mixer="gdn2"`, plus optional `gdn2_no_rope` ablation)
across three Stage 2/3 verification axes:

  1. `state-tracking`: Parity (Z_2), Modular Arithmetic (Z_m), and S_5
     permutation composition trained at `train_seq_len` and evaluated at
     in-distribution (`1x`) and extrapolated (`2x`, `4x`) sequence lengths.
  2. `state-norm`: Per-layer recurrent state Frobenius norm `||S_t||_F`
     boundedness audit across `1x -> 16x` training context length under both
     parallel `prefill` and single-token `step` rollouts.
  3. `scalar-audit`: fp64-reference ULP, cancellation, subnormal, zero-norm,
     and overflow audit for `dt_bias` inverse-softplus, GDN-2 L2 norm, and
     `RMSNorm`.

Examples:
    .venv/bin/python scripts/eval_state_tracking.py --mode all --include-gdn2-no-rope
    .venv/bin/python scripts/eval_state_tracking.py --mode state-tracking --backend cuda --steps 200
    .venv/bin/python scripts/eval_state_tracking.py --mode all --json-out /tmp/audit.json
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.conformance.scalar_stability import format_scalar_audit_table, run_all_scalar_audits
from src.conformance.state_norm_audit import audit_model_state_norms, format_state_norm_table
from src.eval.state_tracking import (
    VALID_TASKS,
    evaluate_state_tracking,
    format_state_tracking_table,
    make_state_tracking_batch,
    task_vocab_size,
)
from src.model.backend import get_backend
from src.model.blocks import MambaConfig


def _parse_int_csv(raw: str) -> list[int]:
    try:
        vals = [int(tok.strip()) for tok in raw.split(",") if tok.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected positive comma-separated integers, got {raw!r}"
        ) from exc
    if not vals or any(v < 1 for v in vals):
        raise argparse.ArgumentTypeError(
            f"expected positive comma-separated integers, got {raw!r}"
        )
    return vals


def _parse_non_negative_int(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected non-negative integer, got {raw!r}") from exc
    if val < 0:
        raise argparse.ArgumentTypeError(f"expected non-negative integer, got {raw!r}")
    return val


def _parse_str_csv(raw: str, valid: Sequence[str]) -> list[str]:
    vals = [tok.strip() for tok in raw.split(",") if tok.strip()]
    bad = [v for v in vals if v not in valid]
    if not vals or bad:
        raise argparse.ArgumentTypeError(
            f"invalid items {bad!r}; expected subset of {tuple(valid)}"
        )
    return vals


def _sanitize_for_json(obj: Any) -> Any:
    """Recursively replace non-finite floats with None and unwrap NumPy scalars."""
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float):
        return None if not math.isfinite(obj) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _build_config(
    *,
    variant: str,
    vocab_size: int,
    seq_len: int,
    d_model: int,
    n_layers: int,
    gdn_head_dim: int,
    chunk_size: int,
) -> MambaConfig:
    head_dim = min(16, d_model)
    gdn_hd = min(gdn_head_dim, d_model)
    if variant == "mamba2":
        cfg = MambaConfig(
            d_model=d_model,
            n_layers=n_layers,
            head_dim=head_dim,
            d_state=16,
            vocab_size=vocab_size,
            seq_len=seq_len,
            chunk_size=chunk_size,
            precision="fp32",
            recurrent_mixer="mamba2",
        )
    elif variant == "gdn2":
        cfg = MambaConfig(
            d_model=d_model,
            n_layers=n_layers,
            head_dim=head_dim,
            d_state=16,
            vocab_size=vocab_size,
            seq_len=seq_len,
            chunk_size=chunk_size,
            precision="fp32",
            recurrent_mixer="gdn2",
            gdn_head_dim=gdn_hd,
            gdn_use_rope_phase=True,
        )
    elif variant == "gdn2_no_rope":
        cfg = MambaConfig(
            d_model=d_model,
            n_layers=n_layers,
            head_dim=head_dim,
            d_state=16,
            vocab_size=vocab_size,
            seq_len=seq_len,
            chunk_size=chunk_size,
            precision="fp32",
            recurrent_mixer="gdn2",
            gdn_head_dim=gdn_hd,
            gdn_use_rope_phase=False,
        )
    else:
        raise ValueError(f"unknown variant {variant!r}")
    cfg.validate()
    return cfg


def run_state_tracking_benchmark(
    backend: Any,
    *,
    variants: Sequence[str],
    tasks: Sequence[str],
    modulus: int = 5,
    supervision: str = "dense",
    steps: int = 200,
    batch_size: int = 32,
    eval_batch_size: int = 128,
    train_seq_len: int = 16,
    eval_multiples: Sequence[int] = (1, 2, 4),
    d_model: int = 64,
    n_layers: int = 2,
    gdn_head_dim: int = 16,
    chunk_size: int = 16,
    lr: float = 3e-3,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Train each variant on each state-tracking task and evaluate across length multiples."""
    rows: list[dict[str, Any]] = []
    for task in tasks:
        vocab = task_vocab_size(task, modulus=modulus)
        chance = 1.0 / float(vocab)
        for variant in variants:
            cfg = _build_config(
                variant=variant,
                vocab_size=vocab,
                seq_len=train_seq_len,
                d_model=d_model,
                n_layers=n_layers,
                gdn_head_dim=gdn_head_dim,
                chunk_size=chunk_size,
            )
            backend.seed(seed)
            model = backend.model_cls(cfg)
            opt = backend.make_optimizer(model, lr)
            train_step = backend.make_sft_train_step(model, opt)

            train_rng = np.random.default_rng(seed)
            t0 = time.perf_counter()
            last_loss = float("nan")
            for _ in range(steps):
                batch = make_state_tracking_batch(
                    train_rng,
                    batch_size,
                    train_seq_len,
                    task=task,
                    modulus=modulus,
                    supervision=supervision,
                )
                out = train_step(model, [batch], lr)
                # Backends return a metrics dict, (loss, grad_norm) tuple, or scalar
                if isinstance(out, dict):
                    last_loss = float(out["loss"])
                elif isinstance(out, tuple):
                    last_loss = float(out[0])
                else:
                    last_loss = float(out)
            train_s = time.perf_counter() - t0

            for mult in eval_multiples:
                eval_len = mult * train_seq_len
                eval_rng = np.random.default_rng(seed + 10_000 + mult)
                inputs, targets, mask = make_state_tracking_batch(
                    eval_rng,
                    eval_batch_size,
                    eval_len,
                    task=task,
                    modulus=modulus,
                    supervision=supervision,
                )
                logits = backend.to_numpy(model.forward(inputs))
                metrics = evaluate_state_tracking(logits, targets, mask)
                rows.append(
                    {
                        "variant": variant,
                        "task": task,
                        "train_seq_len": train_seq_len,
                        "eval_len": eval_len,
                        "multiple": mult,
                        "steps": steps,
                        "final_loss": last_loss,
                        "train_seconds": round(train_s, 3),
                        "chance": chance,
                        **metrics,
                    }
                )
    return rows


def run_state_norm_benchmark(
    backend: Any,
    *,
    variants: Sequence[str],
    train_seq_len: int = 16,
    norm_multiples: Sequence[int] = (1, 2, 4, 8, 16),
    norm_modes: Sequence[str] = ("prefill", "step"),
    d_model: int = 64,
    n_layers: int = 2,
    gdn_head_dim: int = 16,
    chunk_size: int = 16,
    vocab_size: int = 128,
    batch_size: int = 2,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Audit recurrent state norms `||S_t||_F` across `1x -> 16x` for each variant."""
    results: list[dict[str, Any]] = []
    for variant in variants:
        cfg = _build_config(
            variant=variant,
            vocab_size=vocab_size,
            seq_len=train_seq_len,
            d_model=d_model,
            n_layers=n_layers,
            gdn_head_dim=gdn_head_dim,
            chunk_size=chunk_size,
        )
        backend.seed(seed)
        model = backend.model_cls(cfg)
        for mode in norm_modes:
            res = audit_model_state_norms(
                backend,
                model,
                train_seq_len=train_seq_len,
                multiples=norm_multiples,
                mode=mode,
                batch_size=batch_size,
                seed=seed,
                context=f"{variant}/{mode}",
            )
            results.append({"variant": variant, **res})
    return results


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--mode",
        choices=("state-tracking", "state-norm", "scalar-audit", "all"),
        default="all",
        help="Which audit/benchmark suites to execute (default: all).",
    )
    ap.add_argument(
        "--backend",
        choices=("auto", "cuda", "mlx"),
        default="auto",
        help="Execution backend (default: auto).",
    )
    ap.add_argument(
        "--tasks",
        type=functools.partial(_parse_str_csv, valid=VALID_TASKS),
        default="parity,mod_arith,s5",
        help="Comma-separated state-tracking tasks (default: parity,mod_arith,s5).",
    )
    ap.add_argument("--modulus", type=int, default=5, help="Modulus for mod_arith (default: 5).")
    ap.add_argument(
        "--supervision",
        choices=("dense", "final"),
        default="dense",
        help="Supervision mask mode (default: dense).",
    )
    ap.add_argument(
        "--steps",
        type=_parse_non_negative_int,
        default=200,
        help="Training steps per probe (default: 200).",
    )
    ap.add_argument("--batch-size", type=int, default=32, help="Training batch size (default: 32).")
    ap.add_argument("--eval-batch-size", type=int, default=128, help="Eval batch size (default: 128).")
    ap.add_argument("--train-seq-len", type=int, default=16, help="Base training seq_len (default: 16).")
    ap.add_argument(
        "--eval-multiples",
        type=_parse_int_csv,
        default="1,2,4",
        help="Comma-separated length multiples for state-tracking eval (default: 1,2,4).",
    )
    ap.add_argument(
        "--norm-multiples",
        type=_parse_int_csv,
        default="1,2,4,8,16",
        help="Comma-separated length multiples for state-norm audit (default: 1,2,4,8,16).",
    )
    ap.add_argument(
        "--norm-modes",
        type=functools.partial(_parse_str_csv, valid=("prefill", "step")),
        default="prefill,step",
        help="Comma-separated rollout modes for state-norm audit (default: prefill,step).",
    )
    ap.add_argument("--d-model", type=int, default=64, help="Tiny-proxy model width (default: 64).")
    ap.add_argument("--n-layers", type=int, default=2, help="Tiny-proxy layer count (default: 2).")
    ap.add_argument("--gdn-head-dim", type=int, default=16, help="GDN-2 head dim (default: 16).")
    ap.add_argument("--chunk-size", type=int, default=16, help="SSD/GDN-2 chunk size (default: 16).")
    ap.add_argument("--lr", type=float, default=3e-3, help="AdamW learning rate (default: 3e-3).")
    ap.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed (default: 0).")
    ap.add_argument(
        "--include-gdn2-no-rope",
        action="store_true",
        help="Also benchmark gdn2 with gdn_use_rope_phase=False.",
    )
    ap.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write full structured JSON results.",
    )
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    tasks = args.tasks
    eval_multiples = args.eval_multiples
    norm_multiples = args.norm_multiples
    norm_modes = args.norm_modes

    variants = ["mamba2", "gdn2"]
    if args.include_gdn2_no_rope:
        variants.append("gdn2_no_rope")

    report: dict[str, Any] = {
        "mode": args.mode,
        "variants": variants,
        "seed": args.seed,
    }

    backend = None
    if args.mode in ("state-tracking", "state-norm", "all"):
        backend = get_backend(args.backend)
        report["backend"] = backend.name

    if args.mode in ("state-tracking", "all"):
        st_rows = run_state_tracking_benchmark(
            backend,
            variants=variants,
            tasks=tasks,
            modulus=args.modulus,
            supervision=args.supervision,
            steps=args.steps,
            batch_size=args.batch_size,
            eval_batch_size=args.eval_batch_size,
            train_seq_len=args.train_seq_len,
            eval_multiples=eval_multiples,
            d_model=args.d_model,
            n_layers=args.n_layers,
            gdn_head_dim=args.gdn_head_dim,
            chunk_size=args.chunk_size,
            lr=args.lr,
            seed=args.seed,
        )
        report["state_tracking"] = st_rows
        print(f"\n=== State-Tracking Probes (backend={backend.name}, steps={args.steps}, L_train={args.train_seq_len}) ===")
        print(format_state_tracking_table(st_rows))

    if args.mode in ("state-norm", "all"):
        sn_results = run_state_norm_benchmark(
            backend,
            variants=variants,
            train_seq_len=args.train_seq_len,
            norm_multiples=norm_multiples,
            norm_modes=norm_modes,
            d_model=args.d_model,
            n_layers=args.n_layers,
            gdn_head_dim=args.gdn_head_dim,
            chunk_size=args.chunk_size,
            seed=args.seed,
        )
        report["state_norm"] = sn_results
        print(f"\n=== Long-Context Recurrent State-Norm Audit (backend={backend.name}, L_train={args.train_seq_len}) ===")
        print(format_state_norm_table(sn_results))

    exit_code = 0
    if args.mode in ("scalar-audit", "all"):
        scalar_res = run_all_scalar_audits()
        report["scalar_audit"] = scalar_res
        print("\n=== Scalar Nonlinear Numerical Stability Audit (fp64 reference) ===")
        print(format_scalar_audit_table(scalar_res))
        if not scalar_res["ok"]:
            exit_code = 1

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(_sanitize_for_json(report), indent=2, allow_nan=False) + "\n"
        )
        print(f"\nWrote JSON report to {args.json_out}")

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

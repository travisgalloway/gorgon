#!/usr/bin/env python3
"""Stage 6 post-RLVR on-policy self-distillation of Gorgon's Soft-MTP draft head (#595).

Trains ONLY `mtp_blocks.*` on a frozen post-trained Gorgon trunk using strictly
on-policy self-generated completions (`code`, `<think>`, `repo_edit`, `tool_call`)
with zero external or proprietary teacher data. Supports both:
  - Detached MTP head attachment (`mtp_depth: 0` trunk checkpoints such as `0.1.0`)
  - Pretrain-initialized MTP head continuation (`0.5.0` `#605`)

Modes:
  - `--mode collect`: sample on-policy rollouts (via `--rollout-server` or in-process)
  - `--mode train`:   run frozen-trunk Soft-MTP KL (+ optional CE) distillation on shards
  - `--mode all`:     collect rollouts then distill and export `.safetensors` + `.config.json`
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.tokenize import load_m12_tokenizer
from src.model.backend import get_backend
from src.model.blocks import MambaConfig, load_config
from src.train.checkpoint import (
    _atomic_write_text,
    list_weight_keys,
    load_config_sidecar,
    load_weights,
    save_weights,
)
from src.train.mtp_distill import (
    RolloutCollectorConfig,
    build_stage6_meta,
    collect_on_policy_rollouts,
    iter_distill_microbatches,
    load_clean_prompts,
    load_rollout_records,
    snapshot_trunk_hashes,
    verify_trunk_invariance,
)


class _VocabBoundedByteTokenizer:
    """Offline byte tokenizer bounded to `vocab_size` for toy/smoke configs."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = max(1, int(vocab_size))
        self.eos_token_id: Optional[int] = None

    def encode(self, text: str) -> List[int]:
        raw = text.encode("utf-8")
        if self.vocab_size >= 256:
            return list(raw)
        return [b % self.vocab_size for b in raw]

    def decode(self, ids: Sequence[int]) -> str:
        return bytes(int(i) & 0xFF for i in ids).decode("utf-8", "replace")


def _resolve_tokenizer(tokenizer_arg: str, vocab_size: int) -> Any:
    if tokenizer_arg == "byte":
        return _VocabBoundedByteTokenizer(vocab_size=vocab_size)
    if tokenizer_arg != "auto":
        return load_m12_tokenizer(tokenizer_arg)
    if vocab_size >= 49152:
        try:
            return load_m12_tokenizer()
        except FileNotFoundError:
            pass
    return _VocabBoundedByteTokenizer(vocab_size=vocab_size)


def _resolve_config(args: argparse.Namespace) -> MambaConfig:
    cfg: Optional[MambaConfig] = None
    if args.config is not None:
        cfg = load_config(args.config)
    elif args.checkpoint is not None:
        cfg = load_config_sidecar(args.checkpoint)
    if cfg is None:
        raise ValueError("Must pass --config <yaml> or a --checkpoint with a .config.json sidecar")

    target_depth = (
        int(args.mtp_depth)
        if args.mtp_depth is not None
        else (int(cfg.mtp_depth) if int(cfg.mtp_depth) > 0 else 1)
    )
    if target_depth < 1:
        raise ValueError(f"Stage 6 MTP distillation requires mtp_depth >= 1, got {target_depth}")

    distill_cfg = dataclasses.replace(
        cfg,
        mtp_depth=target_depth,
        mtp_soft_kl_weight=float(args.mtp_soft_kl_weight),
        mtp_loss_weight=float(args.mtp_loss_weight),
    )
    distill_cfg.validate()
    return distill_cfg


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Stage 6 post-RLVR frozen-trunk on-policy Soft-MTP self-distillation (#595)."
    )
    p.add_argument("--mode", choices=("collect", "train", "all"), default="all")
    p.add_argument("--config", type=str, default=None, help="Path to model YAML config")
    p.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Post-trained trunk checkpoint (.safetensors); supports mtp_depth=0 or >=1",
    )
    p.add_argument("--mtp-depth", type=int, default=None, help="MTP draft head depth (>=1)")
    p.add_argument(
        "--mtp-soft-kl-weight",
        type=float,
        default=1.0,
        help="Soft-MTP KL weight alpha in [0, 1] (default: 1.0)",
    )
    p.add_argument(
        "--mtp-ce-weight",
        type=float,
        default=None,
        help="Optional explicit CE weight added alongside Soft-MTP KL (default: None)",
    )
    p.add_argument(
        "--mtp-loss-weight",
        type=float,
        default=1.0,
        help="MTP auxiliary loss weight lambda (default: 1.0 when trunk is frozen)",
    )
    p.add_argument("--prompts", type=str, default=None, help="Clean-license prompt JSONL path")
    p.add_argument("--dataset-id", type=str, default=None, help="Dataset ID for exclusion check")
    p.add_argument("--tokenizer", type=str, default="auto", help="Tokenizer path, 'auto', or 'byte'")
    p.add_argument(
        "--rollout-server",
        type=str,
        default=None,
        help="Optional gorgon-serve HTTP/UDS URL for RolloutClient offload (#608)",
    )
    p.add_argument(
        "--rollout-out",
        type=str,
        default="runs/mtp_stage6/rollouts.jsonl",
        help="Path to write/read on-policy rollout JSONL shards",
    )
    p.add_argument(
        "--target-tokens",
        type=int,
        default=100_000_000,
        help="Target on-policy completion tokens to collect (50M-150M production; small for smoke)",
    )
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--group-size", type=int, default=1)

    p.add_argument("--backend", choices=("auto", "mlx", "cuda"), default="auto")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--output",
        type=str,
        default="runs/mtp_stage6/distilled.safetensors",
        help="Output path for exported distilled safetensors (+ .config.json)",
    )
    p.add_argument(
        "--verify-trunk-invariance",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Verify bit-identical SHA-256 invariance of all trunk tensors & MoE biases",
    )
    p.add_argument(
        "--metrics-out",
        type=str,
        default=None,
        help="Optional JSON path to write Stage 6 distillation summary metrics",
    )
    return p


def _validate_args(args: argparse.Namespace) -> None:
    if args.mtp_ce_weight is not None and float(args.mtp_ce_weight) < 0.0:
        raise ValueError(f"--mtp-ce-weight must be >= 0.0, got {args.mtp_ce_weight}")
    if float(args.mtp_loss_weight) < 0.0:
        raise ValueError(f"--mtp-loss-weight must be >= 0.0, got {args.mtp_loss_weight}")
    if args.mode in ("train", "all"):
        if int(args.steps) < 1:
            raise ValueError(f"--steps must be >= 1 for mode={args.mode!r}, got {args.steps}")
        if int(args.batch_size) < 1:
            raise ValueError(f"--batch-size must be >= 1, got {args.batch_size}")
        if int(args.grad_accum) < 1:
            raise ValueError(f"--grad-accum must be >= 1, got {args.grad_accum}")
        if int(args.seq_len) < 2:
            raise ValueError(f"--seq-len must be >= 2, got {args.seq_len}")
        if float(args.lr) <= 0.0:
            raise ValueError(f"--lr must be > 0.0, got {args.lr}")
        if float(args.grad_clip) < 0.0:
            raise ValueError(f"--grad-clip must be >= 0.0, got {args.grad_clip}")


def run_cli(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_args(args)

    cfg = _resolve_config(args)
    needs_local_model = not (args.mode == "collect" and args.rollout_server is not None)
    backend = get_backend(args.backend) if needs_local_model else None
    if backend is not None:
        backend.seed(int(args.seed))

    model = backend.model_cls(cfg) if backend is not None else None
    detached_init = True
    if args.checkpoint is not None:
        ckpt_keys = list_weight_keys(args.checkpoint)
        detached_init = not any(k.startswith("mtp_blocks.") for k in ckpt_keys)
        if model is not None:
            load_weights(model, args.checkpoint, allow_missing_mtp=True)

    summary: Dict[str, Any] = {
        "mode": args.mode,
        "backend": backend.name if backend is not None else "rollout-server",
        "mtp_depth": int(cfg.mtp_depth),
        "mtp_soft_kl_weight": float(cfg.mtp_soft_kl_weight),
        "mtp_ce_weight": args.mtp_ce_weight,
        "mtp_loss_weight": float(cfg.mtp_loss_weight),
        "detached_init": detached_init,
    }

    rollout_manifest: Optional[Dict[str, Any]] = None
    if args.mode in ("collect", "all"):
        prompts = load_clean_prompts(args.prompts, dataset_id=args.dataset_id)
        tokenizer = _resolve_tokenizer(args.tokenizer, cfg.vocab_size)
        collector_cfg = RolloutCollectorConfig(
            target_tokens=int(args.target_tokens),
            max_new_tokens=int(args.max_new_tokens),
            temperature=float(args.temperature),
            top_k=int(args.top_k),
            top_p=float(args.top_p),
            group_size=int(args.group_size),
            seed=int(args.seed),
        )
        rollout_manifest = collect_on_policy_rollouts(
            prompts,
            tokenizer,
            args.rollout_out,
            collector_cfg,
            model=None if args.rollout_server else model,
            to_numpy=backend.to_numpy if backend is not None else np.asarray,
            rollout_server=args.rollout_server,
            checkpoint_path=args.checkpoint,
        )
        summary["rollout_manifest"] = rollout_manifest

    if args.mode in ("train", "all"):
        records = load_rollout_records(args.rollout_out)
        rollout_tokens = sum(int(sum(r["mask"])) for r in records)
        before_hashes = (
            snapshot_trunk_hashes(model._portable_state_dict())
            if args.verify_trunk_invariance
            else None
        )

        optimizer = backend.make_optimizer(model, float(args.lr))
        train_step = backend.make_sft_train_step(
            model,
            optimizer,
            grad_clip=float(args.grad_clip),
            freeze_trunk=True,
            mtp_ce_weight=args.mtp_ce_weight,
        )

        batch_iter = iter_distill_microbatches(
            records,
            batch_size=int(args.batch_size),
            seq_len=int(args.seq_len),
            seed=int(args.seed),
        )

        losses: List[float] = []
        grad_norms: List[float] = []
        for _step in range(int(args.steps)):
            micro_batches = [next(batch_iter) for _ in range(int(args.grad_accum))]
            metrics = train_step(model, micro_batches, float(args.lr))
            losses.append(float(metrics["loss"]))
            grad_norms.append(float(metrics["grad_norm"]))

        exported_state = model._portable_state_dict()
        invariance_report: Dict[str, Any] = {"verified": False}
        if before_hashes is not None:
            invariance_report = verify_trunk_invariance(before_hashes, exported_state)

        stage_meta = build_stage6_meta(
            mtp_depth=int(cfg.mtp_depth),
            mtp_soft_kl_weight=float(cfg.mtp_soft_kl_weight),
            mtp_ce_weight=args.mtp_ce_weight,
            mtp_loss_weight=float(cfg.mtp_loss_weight),
            rollout_tokens=rollout_tokens,
            steps=int(args.steps),
            final_loss=losses[-1] if losses else float("nan"),
            trunk_invariance_verified=bool(invariance_report.get("verified", False)),
            detached_init=detached_init,
            source_checkpoint=args.checkpoint,
        )

        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_weights(exported_state, str(out_path), config=cfg, stage_meta=stage_meta)

        summary.update({
            "output": str(out_path),
            "rollout_tokens": rollout_tokens,
            "steps": int(args.steps),
            "initial_loss": losses[0] if losses else None,
            "final_loss": losses[-1] if losses else None,
            "mean_grad_norm": float(np.mean(grad_norms)) if grad_norms else None,
            "trunk_invariance": invariance_report,
            "stage_meta": stage_meta,
        })

    if args.metrics_out is not None:
        m_out = Path(args.metrics_out)
        m_out.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(str(m_out), json.dumps(summary, indent=2))

    return summary


def main() -> None:
    summary = run_cli()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

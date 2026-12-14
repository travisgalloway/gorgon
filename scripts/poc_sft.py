"""CLI orchestrator for POC Small MoE dual-mode Instruction & Code SFT (#424).

Subcommands:
  plan        Validate a `POCSFTPlan` targeting `config/code-small-moe.yaml` and emit the exact
              `scripts/sft.py --corpus-form dual_mode` launch command (no duplicate SFT trainer).
  build-data  Build the clean-license dual-mode SFT corpus (`dual_mode.jsonl` + manifest).
  verify      Run the deterministic dual-mode prompt battery under `AdaptiveReasoningGate` (#362),
              enforcing 100% ChatML/dual-mode format compliance and sub-second FIM latency.

Examples:
  .venv/bin/python scripts/poc_sft.py plan --config config/code-small-moe.yaml
  .venv/bin/python scripts/poc_sft.py build-data --sources handauthored --byte-fallback --out-root /tmp/shared
  .venv/bin/python scripts/poc_sft.py verify --stub-model --byte-fallback --strict
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path
from typing import Optional, Sequence

from src.data.dual_mode_sft import (
    DUAL_MODE_SOURCES,
    build_dual_mode_sft,
    compose_dual_mode_sources,
)
from src.data.instruct_sft import _effective_vocab_size, _load_tokenizer
from src.train.poc_sft import (
    DualModeStubModel,
    POCSFTPlan,
    evaluate_dual_mode_battery,
)


def _cmd_plan(args: argparse.Namespace) -> int:
    plan = POCSFTPlan(
        config_path=args.config,
        init_checkpoint=args.init,
        data_dir=args.data,
        out_dir=args.out,
        corpus_forms=tuple(args.corpus_form),
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        base_lr=args.base_lr,
        grad_clip=args.grad_clip,
        val_frac=args.val_frac,
        seed=args.seed,
        max_len=args.max_len,
        max_fim_latency_ms=args.max_fim_latency_ms,
        max_reasoning_tokens=args.max_reasoning_tokens,
        backend=args.backend,
    )
    summary = plan.to_dict()
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"POC SFT Plan (#424): config={summary['config_path']} "
        f"d_model={summary['model']['d_model']} n_layers={summary['model']['n_layers']} "
        f"experts={summary['model']['n_experts']} top_k={summary['model']['top_k']} "
        f"chat_eos={summary['chat_eos']} forms={summary['corpus_forms']}"
    )
    print(f"Launch command:\n  {shlex.join(summary['command'])}")
    return 0


def _cmd_build_data(args: argparse.Namespace) -> int:
    rows = compose_dual_mode_sources(args.sources, max_per_source=args.max_per_source)
    manifest = build_dual_mode_sft(
        rows,
        args.out_root,
        tokenizer=args.tokenizer,
        model_id=args.model_id,
        seq_len=args.seq_len,
        byte_fallback=args.byte_fallback,
        max_seq_len=args.max_seq_len,
    )
    print(
        f"dual_mode sft: {manifest['n_records']} records ({manifest['n_skipped']} skipped, "
        f"{manifest['n_decontam_dropped']} decontam dropped, {manifest['n_tokens']} tokens, "
        f"mode_counts={manifest['mode_counts']}, chat_eos={manifest['chat_eos']}) "
        f"-> {manifest['tokenized_path']}"
    )
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    tok = _load_tokenizer(args.tokenizer, args.model_id, args.byte_fallback)
    to_numpy = None

    if args.stub_model:
        model = DualModeStubModel(
            tok,
            leak_think_on_fim=args.stub_leak_fim_think,
            unclosed_think=args.stub_unclosed_think,
            fim_delay_ms=args.stub_fim_delay_ms,
        )
    else:
        # Lazy backend import only when running a real model checkpoint
        from src.model.backend import get_backend
        from src.model.blocks import load_config
        from src.train.checkpoint import check_weight_keys, load_weights_dict

        backend = get_backend(args.backend)
        cfg = load_config(str(args.config))
        tok_vocab = _effective_vocab_size(tok)
        if tok_vocab is not None and tok_vocab > cfg.vocab_size:
            raise ValueError(
                f"tokenizer effective vocab_size ({tok_vocab}) exceeds model config "
                f"vocab_size ({cfg.vocab_size}); pass matching --tokenizer / --config"
            )
        backend.seed(args.seed)
        model = backend.model_cls(cfg)
        if args.weights is not None:
            weights = load_weights_dict(str(args.weights))
            check_weight_keys(weights, model._portable_state_dict(), where=f"--weights {args.weights}")
            model._load_portable(weights)
        to_numpy = backend.to_numpy

    kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "max_reasoning_tokens": args.max_reasoning_tokens,
        "max_fim_latency_ms": args.max_fim_latency_ms,
        "temperature": args.temperature,
        "seed": args.seed,
    }
    if to_numpy is not None:
        kwargs["to_numpy"] = to_numpy

    report = evaluate_dual_mode_battery(model, tok, **kwargs)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    status = "PASS" if report["passed"] else "FAIL"
    lat_cmp = "<" if report["fim_latency_passed"] else ">="
    print(
        f"dual_mode verify [{status}]: {report['n_passed']}/{report['n_cases']} compliant "
        f"(rate={report['format_compliance_rate']:.2%}, "
        f"fim_leaks={report['fim_think_leakage_count']}, "
        f"fim_p95={report['fim_p95_latency_ms']:.2f}ms {lat_cmp} {report['max_fim_latency_ms']:.1f}ms, "
        f"reasoning_act={report['complex_reasoning_activation_rate']:.2%})"
    )
    if not report["passed"]:
        for c in report["cases"]:
            if not c["passed"]:
                print(f"  FAIL {c['id']} ({c['mode']}): {'; '.join(c['violations'])}")
        if not report["fim_latency_passed"]:
            print(
                f"  FAIL fim_latency: fim_p95={report['fim_p95_latency_ms']:.2f}ms "
                f">= max_fim_latency_ms={report['max_fim_latency_ms']:.1f}ms"
            )
    if args.strict and not report["passed"]:
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="subcommand", required=True)

    # --- plan ---
    p_plan = sub.add_parser("plan", help="validate POC Small MoE SFT plan and print launch command")
    p_plan.add_argument("--config", type=Path, default=Path("config/code-small-moe.yaml"))
    p_plan.add_argument("--init", type=Path, default=Path("runs/small_moe_poc/weights.safetensors"))
    p_plan.add_argument("--data", type=Path, default=Path("data/shared/sft/tokenized/m12-2k"))
    p_plan.add_argument("--out", type=Path, default=Path("runs/poc_sft_dual_mode"))
    p_plan.add_argument("--corpus-form", nargs="+", default=["dual_mode"])
    p_plan.add_argument("--epochs", type=int, default=2)
    p_plan.add_argument("--batch-size", type=int, default=4)
    p_plan.add_argument("--grad-accum", type=int, default=8)
    p_plan.add_argument("--base-lr", type=float, default=2e-5)
    p_plan.add_argument("--grad-clip", type=float, default=1.0)
    p_plan.add_argument("--val-frac", type=float, default=0.05)
    p_plan.add_argument("--seed", type=int, default=0)
    p_plan.add_argument("--max-len", type=int, default=None)
    p_plan.add_argument("--max-fim-latency-ms", type=float, default=1000.0)
    p_plan.add_argument("--max-reasoning-tokens", type=int, default=256)
    p_plan.add_argument("--backend", choices=("auto", "mlx", "cuda"), default="auto")
    p_plan.add_argument("--json-out", type=Path, default=None)
    p_plan.set_defaults(func=_cmd_plan)

    # --- build-data ---
    p_data = sub.add_parser("build-data", help="build clean-license dual-mode SFT corpus")
    p_data.add_argument("--sources", nargs="+", default=["handauthored"], choices=DUAL_MODE_SOURCES)
    p_data.add_argument("--out-root", type=Path, default=Path("data/shared"))
    p_data.add_argument(
        "--tokenizer",
        choices=("m12", "qwen3", "qwen25", "olmo", "starcoder2"),
        default="m12",
    )
    p_data.add_argument("--model-id", default=None)
    p_data.add_argument("--byte-fallback", action="store_true")
    p_data.add_argument("--seq-len", type=int, default=2048)
    p_data.add_argument("--max-seq-len", type=int, default=2048)
    p_data.add_argument("--max-per-source", type=int, default=None)
    p_data.set_defaults(func=_cmd_build_data)

    # --- verify ---
    p_ver = sub.add_parser("verify", help="run #424 dual-mode format & FIM latency battery")
    p_ver.add_argument("--config", type=Path, default=Path("config/code-small-moe.yaml"))
    p_ver.add_argument("--weights", type=Path, default=None)
    p_ver.add_argument("--backend", choices=("auto", "mlx", "cuda"), default="auto")
    p_ver.add_argument("--tokenizer", choices=("m12", "qwen3", "qwen25", "olmo", "starcoder2"), default="m12")
    p_ver.add_argument("--model-id", default=None)
    p_ver.add_argument("--byte-fallback", action="store_true")
    p_ver.add_argument("--stub-model", action="store_true", help="use deterministic portable stub model")
    p_ver.add_argument("--stub-leak-fim-think", action="store_true", help="inject FIM <think> leak in stub")
    p_ver.add_argument("--stub-unclosed-think", action="store_true", help="inject unclosed <think> in stub")
    p_ver.add_argument("--stub-fim-delay-ms", type=float, default=0.0, help="inject FIM delay in stub")
    p_ver.add_argument("--max-new-tokens", type=int, default=512)
    p_ver.add_argument("--max-reasoning-tokens", type=int, default=256)
    p_ver.add_argument("--max-fim-latency-ms", type=float, default=1000.0)
    p_ver.add_argument("--temperature", type=float, default=0.0)
    p_ver.add_argument("--seed", type=int, default=0)
    p_ver.add_argument("--json-out", type=Path, default=None)
    p_ver.add_argument("--strict", action="store_true", help="exit 1 if any acceptance criterion fails")
    p_ver.set_defaults(func=_cmd_verify)

    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())

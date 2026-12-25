"""CLI orchestrator for MVP 32k Scaled Multi-Turn Instruction & Repository Reasoning SFT (#433).

Subcommands:
  plan        Validate an `MVPSFTPlan` targeting `config/code-large-v2.yaml` at 32k context
              (`seq_len=32768`, `rope_base=1_000_000.0`) and emit the exact `scripts/sft.py`
              launch command (zero duplicate SFT trainers).
  build-data  Build the clean-license 32k dual-mode SFT corpus (`dual_mode.jsonl` + manifest).
  verify      Run the #433 acceptance verification suite:
                1. 1,000-dialogue held-out ChatML + tool-calling + dual-mode `<think>` battery
                2. Multi-file repository context retention probes up to 32,768 tokens

Examples:
  .venv/bin/python scripts/mvp_sft.py plan --config config/code-large-v2.yaml
  .venv/bin/python scripts/mvp_sft.py build-data --sources mvp_repo handauthored --byte-fallback --out-root /tmp/shared
  .venv/bin/python scripts/mvp_sft.py verify --stub-model --byte-fallback --strict
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path
from typing import Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.data.dual_mode_sft import (
    DUAL_MODE_SOURCES,
    build_dual_mode_sft,
    compose_dual_mode_sources,
)
from src.data.instruct_sft import _effective_vocab_size, _load_tokenizer
from src.train.mvp_sft import (
    DEFAULT_CONTEXT_TIERS,
    DEFAULT_MVP_ROPE_BASE,
    DEFAULT_MVP_SEQ_LEN,
    MVPSFTPlan,
    MVPSFTStubModel,
    apply_sft_config_overrides,
    evaluate_chatml_and_tool_battery,
    evaluate_multifile_context_retention,
)

#: Canonical Stage 4.1 SFT source blend for `0.1.0` (#574, #603), including `nl2sh_alfa`.
STAGE4_SFT_BLEND_SOURCES: tuple[str, ...] = (
    "mvp_repo",
    "handauthored",
    "opencodeinstruct",
    "nl2sh_alfa",
    "mot",
    "openthoughts3",
    "tool",
)


def _cmd_plan(args: argparse.Namespace) -> int:
    plan = MVPSFTPlan(
        config_path=args.config,
        init_checkpoint=args.init,
        data_dir=args.data,
        out_dir=args.out,
        corpus_forms=tuple(args.corpus_form),
        seq_len=args.seq_len,
        rope_base=args.rope_base,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        base_lr=args.base_lr,
        grad_clip=args.grad_clip,
        val_frac=args.val_frac,
        seed=args.seed,
        max_len=args.max_len,
        max_reasoning_tokens=args.max_reasoning_tokens,
        max_fim_latency_ms=args.max_fim_latency_ms,
        backend=args.backend,
        allow_short_context=args.allow_short_context,
    )
    summary = plan.to_dict()
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    m = summary["model"]
    print(
        f"MVP SFT Plan (#433): config={summary['config_path']} "
        f"d_model={m['d_model']} n_layers={m['n_layers']} "
        f"experts={m['n_experts']} top_k={m['top_k']} engram={m['use_engram']} "
        f"seq_len={summary['seq_len']} rope_base={summary['rope_base']:.1f} "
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
        f"mvp dual_mode sft: {manifest['n_records']} records ({manifest['n_skipped']} skipped, "
        f"{manifest['n_decontam_dropped']} decontam dropped, {manifest['n_tokens']} tokens, "
        f"seq_len={manifest['seq_len']}, mode_counts={manifest['mode_counts']}, "
        f"chat_eos={manifest['chat_eos']}) -> {manifest['tokenized_path']}"
    )
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    tok = _load_tokenizer(args.tokenizer, args.model_id, args.byte_fallback)
    to_numpy = None

    if args.stub_model:
        model = MVPSFTStubModel(
            tok,
            corrupt_chatml_every=args.stub_corrupt_chatml_every,
            corrupt_tool_schema=args.stub_corrupt_tool_schema,
            unclosed_think=args.stub_unclosed_think,
            leak_think_on_direct=args.stub_leak_direct_think,
            context_retention_limit=args.stub_context_limit,
        )
    else:
        # Lazy backend import only when running a real model checkpoint
        from src.model.backend import get_backend
        from src.model.blocks import load_config
        from src.train.checkpoint import check_weight_keys, load_weights_dict

        backend = get_backend(args.backend)
        cfg = load_config(str(args.config))
        cfg = apply_sft_config_overrides(
            cfg,
            seq_len=max(cfg.seq_len, max(args.context_lengths)),
            rope_base=args.rope_base,
        )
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
            check_weight_keys(
                weights,
                model._portable_state_dict(),
                where=f"--weights {args.weights}",
            )
            model._load_portable(weights)
        to_numpy = backend.to_numpy

    common_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "max_reasoning_tokens": args.max_reasoning_tokens,
        "temperature": args.temperature,
        "seed": args.seed,
    }
    if to_numpy is not None:
        common_kwargs["to_numpy"] = to_numpy

    dialogue_report = evaluate_chatml_and_tool_battery(
        model,
        tok,
        n_dialogues=args.n_dialogues,
        max_fim_latency_ms=args.max_fim_latency_ms,
        **common_kwargs,
    )
    context_report = evaluate_multifile_context_retention(
        model,
        tok,
        context_lengths=tuple(args.context_lengths),
        min_retention_rate=args.min_retention_rate,
        **common_kwargs,
    )
    overall_passed = bool(dialogue_report["passed"] and context_report["passed"])
    report = {
        "passed": overall_passed,
        "dialogue_battery": dialogue_report,
        "multifile_context": context_report,
    }

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    status = "PASS" if overall_passed else "FAIL"
    print(
        f"mvp_sft verify [{status}]: "
        f"dialogues={dialogue_report['n_passed']}/{dialogue_report['n_dialogues']} "
        f"(chatml={dialogue_report['chatml_adherence_rate']:.2%}, "
        f"tool_schema={dialogue_report['tool_schema_adherence_rate']:.2%}, "
        f"reasoning={dialogue_report['reasoning_activation_rate']:.2%}, "
        f"direct_think_leaks={dialogue_report['direct_think_leakage_count']}) | "
        f"context={context_report['n_passed']}/{context_report['n_probes']} "
        f"(retention={context_report['overall_retention_rate']:.2%}, "
        f"max_ctx={context_report['max_verified_context_tokens']}/"
        f"{context_report['required_context_tokens']})"
    )
    if not dialogue_report["passed"]:
        if not dialogue_report.get("fim_latency_passed", True):
            print(
                f"  FAIL fim_latency: p95={dialogue_report['fim_p95_latency_ms']:.3f}ms "
                f"> max={dialogue_report['max_fim_latency_ms']:.3f}ms"
            )
        for fail in dialogue_report["sample_failures"][:5]:
            print(f"  FAIL dialogue {fail['id']} ({fail['category']}): {'; '.join(fail['violations'])}")
    if not context_report["passed"]:
        for p in context_report["probes"]:
            if not p["passed"]:
                print(
                    f"  FAIL context {p['id']} (tokens={p['actual_prompt_tokens']}, "
                    f"retention={p['retention_rate']:.2%}): {'; '.join(p['violations'])}"
                )

    if args.strict and not overall_passed:
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="subcommand", required=True)

    # --- plan ---
    p_plan = sub.add_parser("plan", help="validate MVP 32k SFT plan and print scripts/sft.py command")
    p_plan.add_argument("--config", type=Path, default=Path("config/code-large-v2.yaml"))
    p_plan.add_argument("--init", type=Path, default=Path("runs/mvp-pretrain/weights.safetensors"))
    p_plan.add_argument("--data", type=Path, default=Path("data/shared/sft/tokenized/m12-32k"))
    p_plan.add_argument("--out", type=Path, default=Path("runs/mvp_sft_scaled_reasoning"))
    p_plan.add_argument("--corpus-form", nargs="+", default=["dual_mode"])
    p_plan.add_argument("--seq-len", type=int, default=DEFAULT_MVP_SEQ_LEN)
    p_plan.add_argument("--rope-base", type=float, default=DEFAULT_MVP_ROPE_BASE)
    p_plan.add_argument("--epochs", type=int, default=2)
    p_plan.add_argument("--batch-size", type=int, default=2)
    p_plan.add_argument("--grad-accum", type=int, default=16)
    p_plan.add_argument("--base-lr", type=float, default=1.5e-5)
    p_plan.add_argument("--grad-clip", type=float, default=1.0)
    p_plan.add_argument("--val-frac", type=float, default=0.05)
    p_plan.add_argument("--seed", type=int, default=42)
    p_plan.add_argument("--max-len", type=int, default=None)
    p_plan.add_argument("--max-reasoning-tokens", type=int, default=1024)
    p_plan.add_argument("--max-fim-latency-ms", type=float, default=1000.0)
    p_plan.add_argument("--backend", choices=("auto", "mlx", "cuda"), default="auto")
    p_plan.add_argument("--allow-short-context", action="store_true")
    p_plan.add_argument("--json-out", type=Path, default=None)
    p_plan.set_defaults(func=_cmd_plan)

    # --- build-data ---
    p_data = sub.add_parser("build-data", help="build clean-license 32k dual-mode SFT corpus")
    p_data.add_argument(
        "--sources",
        nargs="+",
        default=["mvp_repo", "handauthored"],
        choices=DUAL_MODE_SOURCES,
    )
    p_data.add_argument("--out-root", type=Path, default=Path("data/shared"))
    p_data.add_argument(
        "--tokenizer",
        choices=("m12", "qwen3", "qwen25", "olmo", "starcoder2"),
        default="m12",
    )
    p_data.add_argument("--model-id", default=None)
    p_data.add_argument("--byte-fallback", action="store_true")
    p_data.add_argument("--seq-len", type=int, default=DEFAULT_MVP_SEQ_LEN)
    p_data.add_argument("--max-seq-len", type=int, default=DEFAULT_MVP_SEQ_LEN)
    p_data.add_argument("--max-per-source", type=int, default=None)
    p_data.set_defaults(func=_cmd_build_data)

    # --- verify ---
    p_ver = sub.add_parser(
        "verify",
        help="run #433 1,000-dialogue ChatML/tool battery and 32k multi-file context probes",
    )
    p_ver.add_argument("--config", type=Path, default=Path("config/code-large-v2.yaml"))
    p_ver.add_argument("--weights", type=Path, default=None)
    p_ver.add_argument("--rope-base", type=float, default=DEFAULT_MVP_ROPE_BASE)
    p_ver.add_argument("--backend", choices=("auto", "mlx", "cuda"), default="auto")
    p_ver.add_argument(
        "--tokenizer",
        choices=("m12", "qwen3", "qwen25", "olmo", "starcoder2"),
        default="m12",
    )
    p_ver.add_argument("--model-id", default=None)
    p_ver.add_argument("--byte-fallback", action="store_true")
    p_ver.add_argument("--stub-model", action="store_true", help="use deterministic portable stub model")
    p_ver.add_argument("--stub-corrupt-chatml-every", type=int, default=0)
    p_ver.add_argument("--stub-corrupt-tool-schema", action="store_true")
    p_ver.add_argument("--stub-unclosed-think", action="store_true")
    p_ver.add_argument("--stub-leak-direct-think", action="store_true")
    p_ver.add_argument("--stub-context-limit", type=int, default=None)
    p_ver.add_argument("--n-dialogues", type=int, default=1000)
    p_ver.add_argument(
        "--context-lengths",
        type=int,
        nargs="+",
        default=list(DEFAULT_CONTEXT_TIERS),
    )
    p_ver.add_argument("--min-retention-rate", type=float, default=1.0)
    p_ver.add_argument("--max-new-tokens", type=int, default=256)
    p_ver.add_argument("--max-reasoning-tokens", type=int, default=1024)
    p_ver.add_argument("--max-fim-latency-ms", type=float, default=1000.0)
    p_ver.add_argument("--temperature", type=float, default=0.0)
    p_ver.add_argument("--seed", type=int, default=42)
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

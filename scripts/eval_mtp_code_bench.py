#!/usr/bin/env python3
"""MTP code-completion speculative decoding acceptance benchmark CLI (#446).

Evaluates native Multi-Token Prediction (MTP) speculative decoding
(``src/serve/spec_decode.py::spec_decode(..., use_mtp=True)``) on checked-in
code-completion prompt sets (``eval_sets/humaneval_ts/humaneval_ts.jsonl`` or
``eval_sets/code_recall/fixture_repo.jsonl``), verifies exact greedy equivalence,
and writes structured provenance-tracked results to ``results/mtp_code_benchmark.json``.

Examples:
    # Against a pre-trained MTP checkpoint:
    .venv/bin/python scripts/eval_mtp_code_bench.py \\
        --config config/code-small-moe.yaml \\
        --checkpoint runs/mtp_ckpt/weights.safetensors \\
        --backend cuda --tokenizer-json artifacts/tokenizer.json \\
        --eval-set humaneval_ts --max-new 32 --gamma 1 \\
        --output results/mtp_code_benchmark.json

    # Local reproducible small-checkpoint MTP run on clean-license TypeScript fixtures:
    .venv/bin/python scripts/eval_mtp_code_bench.py \\
        --backend mlx --byte-tokenizer --eval-set humaneval_ts --limit 20 \\
        --train-local-steps 120 --mtp-depth 1 --mtp-soft-kl-weight 1.0 \\
        --max-new 32 --gamma 1 --seed 42 \\
        --output results/mtp_code_benchmark.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import sys
from typing import Any, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval.code_suite import load_code_files, make_byte_encoder, make_swift_encoder
from src.eval.mtp_code_bench import (
    DEFAULT_EVAL_PATHS,
    evaluate_mtp_code_benchmark,
    load_code_prompts,
    validate_mtp_model,
)


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--config", type=Path, default=None, help="Model config YAML (must have mtp_depth >= 1)")
    ap.add_argument("--checkpoint", "--weights", dest="checkpoint", type=Path, default=None,
                    help="Portable weights (.safetensors) to load")
    ap.add_argument("--backend", choices=("auto", "mlx", "cuda"), default="auto")
    ap.add_argument("--eval-set", choices=tuple(sorted(DEFAULT_EVAL_PATHS)), default="humaneval_ts")
    ap.add_argument("--eval-path", type=Path, default=None, help="Optional override JSONL path")
    ap.add_argument("--limit", type=int, default=None, help="Cap number of code prompts evaluated")
    ap.add_argument("--max-prompt-tokens", type=int, default=128,
                    help="Tail-truncate prompts longer than this many tokens (default: 128)")
    ap.add_argument("--byte-tokenizer", action="store_true", help="Use ByteTokenizer (vocab 256)")
    ap.add_argument("--tokenizer-json", type=Path, default=None, help="Path to tokenizer.json")
    ap.add_argument("--tokenizer-bin", default="gorgon-tokenize")
    ap.add_argument("--max-new", type=int, default=32, help="Tokens generated per prompt")
    ap.add_argument("--gamma", type=int, default=1, help="MTP draft tokens per round")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--verify-greedy", dest="verify_greedy", action="store_true", default=True,
                    help="Verify exact token-for-token greedy equivalence (default: enabled)")
    ap.add_argument("--no-verify-greedy", dest="verify_greedy", action="store_false",
                    help="Disable unspeculated greedy equivalence check")
    ap.add_argument("--verify-sampled", action="store_true", default=False,
                    help="Also verify deterministic-seed sampled lossless equivalence (#595)")
    ap.add_argument("--sample-temperature", type=float, default=0.8,
                    help="Temperature for --verify-sampled check (default: 0.8)")
    ap.add_argument("--train-local-steps", type=int, default=0,
                    help="Train a small deterministic local MTP checkpoint for N steps on "
                         "clean-license eval_sets/code_recall/fixture_repo.jsonl")
    ap.add_argument("--mtp-depth", type=int, default=1,
                    help="MTP depth for --train-local-steps (default: 1)")
    ap.add_argument("--mtp-soft-kl-weight", type=float, default=1.0,
                    help="Soft-MTP KL weight for --train-local-steps (default: 1.0)")
    ap.add_argument("--local-lr", type=float, default=3e-3,
                    help="Learning rate for --train-local-steps (default: 3e-3)")
    ap.add_argument("--save-checkpoint", type=Path, default=None,
                    help="Optional path to save locally trained weights (.safetensors)")
    ap.add_argument("--output", type=Path, default=REPO_ROOT / "results/mtp_code_benchmark.json",
                    help="Output benchmark JSON path")
    ap.add_argument("--strict-60pct", action="store_true",
                    help="Exit non-zero if measured accept_rate <= 0.60")
    return ap.parse_args(argv)


def _format_reproducible_command(argv: Optional[List[str]] = None) -> str:
    raw = argv if argv is not None else sys.argv[1:]
    parts = [".venv/bin/python", "scripts/eval_mtp_code_bench.py", *raw]
    return " ".join(shlex.quote(p) for p in parts)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _train_local_mtp_model(
    backend_obj: Any,
    encode: Any,
    *,
    steps: int,
    mtp_depth: int,
    mtp_soft_kl_weight: float,
    lr: float,
    seed: int,
    save_path: Optional[Path],
) -> Tuple[Any, Any, dict]:
    """Train a small deterministic local MTP model on clean-license TypeScript fixture files."""
    from src.model.blocks import MambaConfig
    from src.train.checkpoint import save_weights

    if mtp_depth < 1:
        raise ValueError(f"--mtp-depth must be >= 1, got {mtp_depth}")

    fixture_path = REPO_ROOT / "eval_sets/code_recall/fixture_repo.jsonl"
    files = load_code_files(fixture_path)
    seq_len = 64
    vocab_size = 256
    cfg = MambaConfig(
        d_model=64,
        n_layers=2,
        head_dim=16,
        d_state=8,
        vocab_size=vocab_size,
        seq_len=seq_len,
        mtp_depth=mtp_depth,
        mtp_loss_weight=0.5,
        mtp_soft_kl_weight=mtp_soft_kl_weight,
        precision="fp32",
    )
    cfg.validate()

    stream: List[int] = []
    for f in files:
        toks = [int(t) for t in encode(f["text"])]
        out_of_range = [t for t in toks if t < 0 or t >= vocab_size]
        if out_of_range:
            raise ValueError(
                f"Tokenizer/model vocab_size mismatch in local training corpus: "
                f"found out-of-range token ID(s) (min={min(out_of_range)}, max={max(out_of_range)}) "
                f"for local trainer vocab_size={vocab_size}; use --byte-tokenizer."
            )
        stream.extend(toks)
    if len(stream) < seq_len + 2:
        raise RuntimeError(f"fixture corpus too short ({len(stream)} tokens) for seq_len={seq_len}")

    chunks: List[Tuple[np.ndarray, np.ndarray]] = []
    stride = seq_len // 2
    for start in range(0, len(stream) - seq_len - 1, stride):
        inp = np.array([stream[start : start + seq_len]], dtype=np.int64)
        tgt = np.array([stream[start + 1 : start + seq_len + 1]], dtype=np.int64)
        chunks.append((inp, tgt))

    backend_obj.seed(seed)
    model = backend_obj.model_cls(cfg)
    rng = np.random.default_rng(seed)

    if backend_obj.name == "mlx":
        import mlx.optimizers as optim
        from src.model.mlx_train_step import make_train_step

        opt = optim.AdamW(learning_rate=lr)
        step_fn = make_train_step(model, opt, grad_clip=1.0)
    else:
        import torch
        from src.model.cuda_train_step import make_train_step

        opt = torch.optim.AdamW(model.parameters(), lr=lr)
        step_fn = make_train_step(model, opt, grad_clip=1.0)

    final_loss = None
    for _ in range(steps):
        idx = int(rng.integers(0, len(chunks)))
        res = step_fn(model, [chunks[idx]], lr)
        final_loss = float(res["loss"])

    saved_str = None
    saved_sha = None
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_weights(model, str(save_path), config=cfg)
        saved_str = str(save_path)
        saved_sha = _sha256_file(save_path)

    train_meta = {
        "train_corpus": "eval_sets/code_recall/fixture_repo.jsonl",
        "train_corpus_sha256": _sha256_file(fixture_path),
        "train_corpus_license": "clean-license repo fixtures (MIT/in-repo TypeScript)",
        "train_steps": steps,
        "train_lr": lr,
        "seed": seed,
        "final_loss": final_loss,
        "d_model": cfg.d_model,
        "n_layers": cfg.n_layers,
        "vocab_size": cfg.vocab_size,
        "num_parameters": cfg.num_parameters(),
        "saved_checkpoint": saved_str,
        "saved_checkpoint_sha256": saved_sha,
    }
    return model, cfg, train_meta


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)

    if args.train_local_steps < 0:
        raise SystemExit(f"--train-local-steps must be non-negative, got {args.train_local_steps}")
    if args.train_local_steps > 0 and args.tokenizer_json is not None:
        raise SystemExit(
            "--train-local-steps uses a 256-vocab local trainer and cannot be paired with "
            "--tokenizer-json; pass --byte-tokenizer instead."
        )
    if args.train_local_steps > 0 and (args.config is not None or args.checkpoint is not None):
        raise SystemExit(
            "--train-local-steps cannot be combined with --config or --checkpoint"
        )
    if args.train_local_steps == 0 and args.config is None and args.checkpoint is None:
        raise SystemExit("pass --config (and --checkpoint), or --checkpoint with sidecar, or --train-local-steps > 0")

    try:
        if args.tokenizer_json is not None:
            encode = make_swift_encoder(args.tokenizer_json, binary=args.tokenizer_bin)
            tok_info = {"kind": "swift", "tokenizer_json": str(args.tokenizer_json), "binary": args.tokenizer_bin}
        else:
            encode = make_byte_encoder()
            tok_info = {"kind": "byte", "vocab_size": 256}
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc

    from src.model.backend import get_backend
    from src.model.blocks import load_config
    from src.train.checkpoint import load_config_sidecar, load_weights

    preloaded_cfg = None
    if args.train_local_steps == 0:
        try:
            if args.config is not None:
                preloaded_cfg = load_config(str(args.config))
            else:
                preloaded_cfg = load_config_sidecar(str(args.checkpoint))
                if preloaded_cfg is None:
                    raise ValueError(f"No .config.json sidecar found for {args.checkpoint}; pass --config")
            preloaded_cfg.validate()
        except (ValueError, FileNotFoundError) as exc:
            raise SystemExit(str(exc)) from exc
        if preloaded_cfg.mtp_depth < 1:
            raise SystemExit(
                f"MTP code benchmark requires mtp_depth >= 1, got mtp_depth={preloaded_cfg.mtp_depth} "
                f"in {args.config or args.checkpoint}. Refusing to fall back to prompt-lookup drafting."
            )
        if args.checkpoint is None:
            raise SystemExit(
                "--checkpoint is required when evaluating with --config "
                "(refusing untrained_init benchmark; pass --checkpoint or --train-local-steps > 0)"
            )

    backend_obj = get_backend(args.backend)
    extra_meta: dict = {}

    if args.train_local_steps > 0:
        try:
            model, cfg, train_meta = _train_local_mtp_model(
                backend_obj,
                encode,
                steps=args.train_local_steps,
                mtp_depth=args.mtp_depth,
                mtp_soft_kl_weight=args.mtp_soft_kl_weight,
                lr=args.local_lr,
                seed=args.seed,
                save_path=args.save_checkpoint,
            )
        except (ValueError, FileNotFoundError) as exc:
            raise SystemExit(str(exc)) from exc
        has_saved_ckpt = bool(train_meta.get("saved_checkpoint"))
        provenance_kind = (
            "local_trained_small_checkpoint"
            if has_saved_ckpt
            else "local_trained_in_memory_smoke"
        )
        config_str = (
            f"inline(d_model={cfg.d_model},n_layers={cfg.n_layers},"
            f"mtp_depth={cfg.mtp_depth},mtp_soft_kl_weight={cfg.mtp_soft_kl_weight})"
        )
        checkpoint_str = train_meta.get("saved_checkpoint") or "in_memory_local_smoke"
        extra_meta["local_training"] = train_meta
    else:
        cfg = preloaded_cfg
        if cfg.mtp_depth < 1:
            raise SystemExit(
                f"MTP code benchmark requires mtp_depth >= 1, got mtp_depth={cfg.mtp_depth} "
                f"in {args.config or args.checkpoint}. Refusing to fall back to prompt-lookup drafting."
            )
        if args.checkpoint is None:
            raise SystemExit(
                "--checkpoint is required when evaluating with --config "
                "(refusing untrained_init benchmark; pass --checkpoint or --train-local-steps > 0)"
            )
        backend_obj.seed(args.seed)
        model = backend_obj.model_cls(cfg)
        try:
            load_weights(model, str(args.checkpoint))
        except (ValueError, FileNotFoundError) as exc:
            raise SystemExit(str(exc)) from exc
        provenance_kind = "trained_checkpoint"
        config_str = str(args.config) if args.config is not None else f"{args.checkpoint}.config.json"
        checkpoint_str = str(args.checkpoint)
        sidecar_path = Path(f"{args.checkpoint}.config.json")
        if sidecar_path.exists():
            try:
                raw_sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
                if isinstance(raw_sidecar, dict) and "stage_meta" in raw_sidecar:
                    extra_meta["stage_meta"] = raw_sidecar["stage_meta"]
            except Exception:
                pass

    try:
        validate_mtp_model(model)
        prompts = load_code_prompts(
            eval_set=args.eval_set,
            eval_path=args.eval_path,
            limit=args.limit,
            repo_root=REPO_ROOT,
        )
        report = evaluate_mtp_code_benchmark(
            model,
            prompts,
            encode,
            max_new=args.max_new,
            gamma=args.gamma,
            max_prompt_tokens=args.max_prompt_tokens,
            verify_greedy=args.verify_greedy,
            verify_sampled=args.verify_sampled,
            sample_temperature=args.sample_temperature,
            eval_set=args.eval_set,
            eval_path=str(args.eval_path) if args.eval_path else DEFAULT_EVAL_PATHS[args.eval_set],
            checkpoint=checkpoint_str,
            config_path=config_str,
            backend=backend_obj.name,
            tokenizer_info=tok_info,
            command=_format_reproducible_command(argv),
            provenance_kind=provenance_kind,
            mtp_soft_kl_weight=cfg.mtp_soft_kl_weight,
            seed=args.seed,
            extra_metadata=extra_meta or None,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(
        f"[mtp-code-bench] eval_set={report['eval_set']} n_prompts={report['n_prompts']} "
        f"accepted={report['total_accepted']}/{report['total_drafted']} "
        f"({report['accept_rate'] * 100:.2f}%) meets_60pct={report['meets_60pct_claim']} "
        f"greedy_verified={report['greedy_verified']} tok/s={report['tokens_per_second']:.1f}"
    )
    if args.output is not None:
        print(f"[mtp-code-bench] wrote {args.output}")

    if args.strict_60pct and not report["meets_60pct_claim"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

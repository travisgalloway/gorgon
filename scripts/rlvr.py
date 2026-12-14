"""RLVR / GRPO with verifiable rewards (#78) — math first.

The cleanest post-training stage: sample K completions per problem from a checkpoint,
reward each with a **verifier** (math exact-match by default — no sandbox, the cheapest
clean reward loop), standardize the rewards within the group to advantages, and take a GRPO
step. The model generates the solutions; the verifier judges — so only problems + answers
are needed, no reference solutions (docs/design/08-corpus-pipeline.md lines 120-123).

  python scripts/rlvr.py --config config/poc.yaml --init runs/sft/weights.safetensors \
      --problems math.jsonl --steps 200 --out runs/rlvr --ckpt-every 50

`--problems` is JSONL with `{"prompt": "...", "answer": "..."}` per line. `--reward math`
(default) uses the final-number exact-match; `--reward exact` uses normalized string match.
`--reward lsp` (#230) is the diagnostic-cleanliness verifier reward for #198's SSI RLVR
arm — `src.train.verifiers.LspVerifier` over `src.lsp.oracle.CompositeOracle`. It is
**static analysis only** (never executes candidate code) and is therefore safe to enable
by default, unlike `CodeVerifier` below: real TS/Rust/SQL *execution* grading needs a
sandbox (CodeVerifier is opt-in, off in CI) — out of scope for this driver. Supports
both MLX and CUDA/PyTorch backends via `--backend auto|mlx|cuda` (#425).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import sys
from typing import Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.train.grpo import (DEFAULT_GSPO_EPS_HIGH, DEFAULT_GSPO_EPS_LOW,
                            DEFAULT_SAPO_TAU_NEG, DEFAULT_SAPO_TAU_POS,
                            advantage_stats, align_rollout_routing_for_training,
                            compute_kl_penalty, group_advantages,
                            is_zero_variance_group, kl_stats, reward_stats)
from src.train.verifiers import (CppVerifier, KotlinVerifier, LspVerifier, MathVerifier,
                                 MemoizedVerifier, RustVerifier, SwiftVerifier,
                                 SympyVerifier, ToolSchemaVerifier,
                                 When2CallAbstentionVerifier, Z3Verifier,
                                 exact_match_reward, math_reward,
                                 score_rollouts)


def collate_rollouts(rollouts, advantages, ref_logp=None, old_logp=None,
                     replay_routing=None, *, pad_id: int = 0):
    """Pad a group of (prompt_ids, gen_ids) rollouts into a GRPO/GSPO/SAPO micro-batch
    `(inputs, targets, mask, advantages)` (5-tuple with `ref_logp`, 6-tuple with
    `ref_logp` and `old_logp`, or 7-tuple adding `replay_routing` for R3); mask = 1 on
    the generated (completion) tokens so the loss only credits what the model produced."""
    fulls = [list(p) + list(g) for p, g in rollouts]
    glens = [len(g) for _, g in rollouts]
    L = max(len(f) for f in fulls)
    B = len(fulls)
    full = np.full((B, L), pad_id, dtype=np.int64)
    gen_mask = np.zeros((B, L), dtype=np.float32)
    for i, (f, gl) in enumerate(zip(fulls, glens)):
        full[i, :len(f)] = f
        gen_mask[i, len(f) - gl:len(f)] = 1.0          # the trailing gl tokens are generated
    inputs, targets = full[:, :-1], full[:, 1:]
    mask = gen_mask[:, 1:]                              # target j is a gen token?
    adv_arr = np.asarray(advantages, dtype=np.float32)
    if replay_routing is not None:
        ref_arr = np.asarray(ref_logp, dtype=np.float32) if ref_logp is not None else None
        old_arr = np.asarray(old_logp, dtype=np.float32) if old_logp is not None else None
        return inputs, targets, mask, adv_arr, ref_arr, old_arr, replay_routing
    if old_logp is not None:
        ref_arr = np.asarray(ref_logp, dtype=np.float32) if ref_logp is not None else None
        return inputs, targets, mask, adv_arr, ref_arr, np.asarray(old_logp, dtype=np.float32)
    if ref_logp is not None:
        return inputs, targets, mask, adv_arr, np.asarray(ref_logp, dtype=np.float32)
    return inputs, targets, mask, adv_arr


def _make_token_batch(backend_name: str, arr_np: np.ndarray, *, model=None):
    """Create a backend-compatible integer token batch from a NumPy array (#425)."""
    if backend_name == "mlx":
        import mlx.core as mx
        return mx.array(arr_np)
    if backend_name != "cuda":
        raise ValueError(f"unsupported backend {backend_name!r}; expected 'mlx' or 'cuda'")
    # CUDA backend `prefill()`/`step()` accept NumPy int arrays (via `np.asarray`)
    # and transfer them onto the model's device internally; passing a CUDA tensor
    # would fail inside `np.asarray(token_batch)`.
    return np.asarray(arr_np, dtype=np.int64)


def _compute_masked_seq_logprob(
    backend_name: str, model, mb_in, mb_tgt, mb_mask, *, no_grad: bool = False
):
    """Dispatch `_masked_seq_logprob` across MLX and CUDA/PyTorch backends (#425)."""
    if backend_name == "mlx":
        from src.model.mlx_train_step import _masked_seq_logprob
        return _masked_seq_logprob(model, mb_in, mb_tgt, mb_mask)
    if backend_name != "cuda":
        raise ValueError(f"unsupported backend {backend_name!r}; expected 'mlx' or 'cuda'")
    import torch
    from src.model.cuda_train_step import _masked_seq_logprob

    ctx = torch.no_grad() if no_grad else contextlib.nullcontext()
    with ctx:
        return _masked_seq_logprob(model, mb_in, mb_tgt, mb_mask)


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path("config/poc.yaml"))
    ap.add_argument("--seq-len", type=int, default=None,
                    help="optional context length override for --config (e.g. 32768)")
    ap.add_argument("--rope-base", type=float, default=None,
                    help="optional RoPE base override for --config (e.g. 1000000.0)")
    ap.add_argument("--backend", choices=("auto", "mlx", "cuda"), default="auto",
                    help="hardware backend (default auto: mlx if available else cuda/torch)")
    ap.add_argument("--init", type=Path, required=True, help="checkpoint weights (SFT base)")
    ap.add_argument("--problems", type=Path, required=True, help="JSONL {prompt, answer}")
    ap.add_argument("--reward", choices=("math", "exact", "lsp", "tool-schema", "when2call", "sympy", "z3", "rust-static", "cpp-static", "c-static", "swift-static", "kotlin-static", "sql", "data-pipeline", "pipeline", "openapi", "graphql", "protobuf", "clean-architecture", "architecture", "data-contracts", "ts-web", "typescript-web", "react", "python-web", "fastapi", "django", "go-web", "java-web", "spring", "csharp-web", "dotnet", "php-web", "laravel", "ruby-web", "rails", "web-backend", "web", "cloud-infra", "terraform", "docker", "kubernetes", "k8s", "shell", "bash", "html-tailwind", "tailwind", "migration-replay", "migration", "contract-diff", "contract_diff", "execution", "mutation-exec-lsp", "blast-radius"), default="math")
    ap.add_argument("--mutation-gamma", type=float, default=0.5,
                    help="--reward mutation-exec-lsp only: AST mutation kill weight gamma (default 0.5)")
    ap.add_argument("--mutation-max-mutants", type=int, default=10,
                    help="--reward mutation-exec-lsp only: max AST mutants per passing sample (default 10)")
    ap.add_argument("--exec-timeout-s", type=float, default=2.0,
                    help="--reward mutation-exec-lsp only: per-execution sandbox timeout in seconds (default 2.0)")
    ap.add_argument("--exec-memory-mb", type=int, default=256,
                    help="--reward mutation-exec-lsp only: per-execution sandbox memory limit in MB (default 256)")
    ap.add_argument("--diag-clean-bonus", type=float, default=0.5,
                    help="--reward mutation-exec-lsp only: bonus for zero diagnostics on passing code (default 0.5)")
    ap.add_argument("--require-lsp-oracle", action=argparse.BooleanOptionalAction, default=False,
                    help="--reward mutation-exec-lsp only: fail preflight if TS LSP oracle is unavailable (default off)")
    ap.add_argument("--blast-radius-toolchain", choices=("auto", "tsc", "pyright"), default="auto",
                    help="--reward blast-radius only: compiler toolchain for preflight & diagnostics (default auto)")
    ap.add_argument("--blast-radius-timeout-s", type=float, default=5.0,
                    help="--reward blast-radius only: per-call compiler diagnostic timeout in seconds (default 5.0)")
    ap.add_argument("--oracle", choices=("ts", "opengrep", "both"), default="ts",
                    help="--reward lsp only: diagnostic oracle (persistent TS-LSP by "
                         "default; #278's ~350ms didChange debounce makes 'both' costly "
                         "at K-completions-per-step scale, so 'ts' is the default)")
    ap.add_argument("--lsp-timeout-s", type=float, default=10.0,
                    help="--reward lsp only: per-call oracle timeout")
    ap.add_argument("--lsp-hatches", choices=("superset", "directives", "none"), default="superset",
                    help="--reward lsp only: escape-hatch set the hack floor enforces — "
                         "'superset' (default, the #225 M5 gate), 'directives' (the "
                         "narrower ts_ignore/ts_expect_error/ts_nocheck/as_any/"
                         "as_unknown_as ablation), or 'none' (control arm, hack floor off)")
    ap.add_argument("--lsp-ignore-module-resolution", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="--reward lsp only: drop module-resolution diagnostics (TS2307 "
                         "etc.) before scoring — an unresolved import only weakens "
                         "checking, it doesn't invent errors (default on)")
    ap.add_argument("--lsp-reward-mode", choices=("graded", "binary", "hybrid"), default="graded",
                    help="--reward lsp only: reward shaping mode (default graded)")
    ap.add_argument("--lsp-syntax-penalty", type=float, default=None,
                    help="--reward lsp only: explicit TS1xxx syntax error penalty weight")
    ap.add_argument("--lsp-hallucinated-import-penalty", type=float, default=None,
                    help="--reward lsp only: explicit hallucinated-import penalty weight")
    ap.add_argument("--lsp-symbol-resolution-penalty", type=float, default=None,
                    help="--reward lsp only: explicit symbol-resolution penalty weight")
    ap.add_argument("--out", type=Path, default=Path("runs/rlvr"),
                    help="output dir for weights.safetensors (default runs/rlvr); kept "
                         "separate from --init so the base checkpoint is never clobbered")
    ap.add_argument("--ckpt-every", type=int, default=0,
                    help="save intermediate weights every N steps (0 = only at the end), "
                         "so a long run that crashes does not lose all progress")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--group-size", type=int, default=8, help="K completions per problem")
    ap.add_argument("--verifier-workers", type=int, default=4,
                    help="concurrent worker threads for rollout scoring (0 or 1 = sequential)")
    ap.add_argument("--verifier-cache", action=argparse.BooleanOptionalAction, default=True,
                    help="memoize verifier rewards across identical completions (default on)")
    ap.add_argument("--fail-fast", action=argparse.BooleanOptionalAction, default=True,
                    help="skip oracle/compiler when output is degenerate or hacked (default on)")
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--byte-fallback", action="store_true", help="offline testing only")
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tokenizer", choices=("auto", "m12", "qwen3", "qwen25", "olmo", "starcoder2"),
                    default="auto",
                    help="tokenizer matching model config (default auto)")
    ap.add_argument("--chat-eos", default=None,
                    help="override chat EOS stop string (default: <|im_end|>)")
    ap.add_argument("--enforce-chat-eos", action=argparse.BooleanOptionalAction, default=True,
                    help="enforce chat EOS consistency SFT -> RL -> serving (default on)")
    ap.add_argument("--beta", type=float, default=0.0,
                    help="KL penalty coefficient beta (default 0.0; >0 penalizes divergence from --ref)")
    ap.add_argument("--ref", type=Path, default=None,
                    help="reference model weights for KL penalty (default: --init)")
    ap.add_argument("--track-kl", action=argparse.BooleanOptionalAction, default=False,
                    help="track KL penalty diagnostics against reference model (default off)")
    ap.add_argument("--max-kl-threshold", type=float, default=0.5,
                    help="maximum allowed per-step mean KL for kl_stable telemetry (default: 0.5)")
    ap.add_argument("--kl-estimator", choices=("schulman", "log_ratio"), default="schulman",
                    help="estimator for KL divergence (default: schulman)")
    ap.add_argument("--use-gspo", action=argparse.BooleanOptionalAction, default=False,
                    help="use GSPO sequence-level ratios + asymmetric clip-higher (#460/#488)")
    ap.add_argument("--gspo-eps-low", type=float, default=DEFAULT_GSPO_EPS_LOW,
                    help=f"GSPO lower clipping epsilon (default: {DEFAULT_GSPO_EPS_LOW})")
    ap.add_argument("--gspo-eps-high", type=float, default=DEFAULT_GSPO_EPS_HIGH,
                    help=f"GSPO upper clip-higher epsilon (default: {DEFAULT_GSPO_EPS_HIGH})")
    ap.add_argument("--use-sapo", action=argparse.BooleanOptionalAction, default=False,
                    help="use SAPO smooth asymmetric soft-gated policy objective (#488)")
    ap.add_argument("--sapo-tau-pos", type=float, default=DEFAULT_SAPO_TAU_POS,
                    help=f"SAPO positive-advantage temperature (default: {DEFAULT_SAPO_TAU_POS})")
    ap.add_argument("--sapo-tau-neg", type=float, default=DEFAULT_SAPO_TAU_NEG,
                    help=f"SAPO negative-advantage temperature (default: {DEFAULT_SAPO_TAU_NEG})")
    ap.add_argument("--use-r3", action=argparse.BooleanOptionalAction, default=False,
                    help="enable Rollout Routing Replay (R3) for MoE RLVR stability (#488)")
    ap.add_argument("--dapo-filter", action=argparse.BooleanOptionalAction, default=False,
                    help="DAPO dynamic sampling: skip zero-variance rollout groups (#460)")
    ap.add_argument("--normalize-std", action=argparse.BooleanOptionalAction, default=True,
                    help="standardize group advantages by std (use --no-normalize-std for Dr. GRPO)")
    args = ap.parse_args(argv)

    if args.use_gspo and args.use_sapo:
        ap.error("--use-gspo and --use-sapo are mutually exclusive")
    if not math.isfinite(args.max_kl_threshold) or args.max_kl_threshold <= 0.0:
        ap.error(f"--max-kl-threshold must be finite and > 0, got {args.max_kl_threshold}")
    if args.seq_len is not None and args.seq_len <= 0:
        ap.error(f"--seq-len must be a positive integer, got {args.seq_len}")
    if args.rope_base is not None and (not math.isfinite(args.rope_base) or args.rope_base <= 0.0):
        ap.error(f"--rope-base must be a finite positive float, got {args.rope_base}")

    # Fail fast BEFORE any model load — an --reward lsp run with no toolchain
    # should not pay the checkpoint-load cost only to die on step 0's first reward.
    if args.reward == "lsp":
        from src.lsp.oracle import resolve_oracle
        if not resolve_oracle(args.oracle):
            raise SystemExit(
                f"no toolchain for --oracle {args.oracle} — for 'ts'/'both', run `npm install` "
                "in eval_sets/ts_error_injection and `npm i -D typescript-language-server`; "
                "for 'opengrep', install opengrep and put it on PATH "
                "(see eval_sets/opengrep_rules/README.md).")
    elif args.reward == "rust-static":
        from src.train.verifiers.systems_mobile import resolve_rust_toolchain
        if not resolve_rust_toolchain():
            raise SystemExit("no toolchain for --reward rust-static (rustc / cargo required on PATH)")
    elif args.reward in ("cpp-static", "c-static"):
        from src.train.verifiers.systems_mobile import resolve_cpp_toolchain
        if not resolve_cpp_toolchain():
            raise SystemExit("no toolchain for --reward cpp-static (clang++ / g++ required on PATH)")
    elif args.reward == "swift-static":
        from src.train.verifiers.systems_mobile import resolve_swift_toolchain
        if not resolve_swift_toolchain():
            raise SystemExit("no toolchain for --reward swift-static (swiftc required on PATH)")
    elif args.reward == "kotlin-static":
        from src.train.verifiers.systems_mobile import resolve_kotlin_toolchain
        if not resolve_kotlin_toolchain():
            raise SystemExit("no toolchain for --reward kotlin-static (kotlinc required on PATH)")
    elif args.reward == "sql":
        from src.train.verifiers.data_contracts import resolve_sql_toolchain
        resolve_sql_toolchain()
    elif args.reward == "protobuf":
        from src.train.verifiers.data_contracts import resolve_protobuf_toolchain
        resolve_protobuf_toolchain()
    elif args.reward == "openapi":
        from src.train.verifiers.data_contracts import resolve_openapi_toolchain
        resolve_openapi_toolchain()
    elif args.reward == "graphql":
        from src.train.verifiers.data_contracts import resolve_graphql_toolchain
        resolve_graphql_toolchain()
    elif args.reward in ("data-pipeline", "pipeline", "clean-architecture", "architecture", "data-contracts"):
        pass
    elif args.reward in ("ts-web", "typescript-web", "react"):
        from src.train.verifiers.web_backend import resolve_ts_web_toolchain
        resolve_ts_web_toolchain()
    elif args.reward in ("python-web", "fastapi", "django"):
        from src.train.verifiers.web_backend import resolve_python_web_toolchain
        resolve_python_web_toolchain()
    elif args.reward == "go-web":
        from src.train.verifiers.web_backend import resolve_go_web_toolchain
        resolve_go_web_toolchain()
    elif args.reward in ("java-web", "spring"):
        from src.train.verifiers.web_backend import resolve_java_web_toolchain
        resolve_java_web_toolchain()
    elif args.reward in ("csharp-web", "dotnet"):
        from src.train.verifiers.web_backend import resolve_csharp_web_toolchain
        resolve_csharp_web_toolchain()
    elif args.reward in ("php-web", "laravel"):
        from src.train.verifiers.web_backend import resolve_php_web_toolchain
        resolve_php_web_toolchain()
    elif args.reward in ("ruby-web", "rails"):
        from src.train.verifiers.web_backend import resolve_ruby_web_toolchain
        resolve_ruby_web_toolchain()
    elif args.reward in ("web-backend", "web"):
        pass
    elif args.reward in ("cloud-infra", "terraform", "docker", "kubernetes", "k8s", "shell", "bash", "html-tailwind", "tailwind"):
        pass
    elif args.reward == "execution":
        from src.train.verifiers.execution import resolve_execution_toolchain
        if not resolve_execution_toolchain():
            raise SystemExit("no toolchain for --reward execution (python or node required on PATH)")
    elif args.reward == "mutation-exec-lsp":
        if not math.isfinite(args.mutation_gamma) or args.mutation_gamma < 0.0:
            raise SystemExit(
                f"invalid --mutation-gamma {args.mutation_gamma!r} (must be finite and >= 0)"
            )
        if args.mutation_max_mutants < 0:
            raise SystemExit(
                f"invalid --mutation-max-mutants {args.mutation_max_mutants!r} (must be >= 0)"
            )
        if not math.isfinite(args.exec_timeout_s) or args.exec_timeout_s <= 0.0:
            raise SystemExit(
                f"invalid --exec-timeout-s {args.exec_timeout_s!r} (must be finite and > 0)"
            )
        if args.exec_memory_mb <= 0:
            raise SystemExit(
                f"invalid --exec-memory-mb {args.exec_memory_mb!r} (must be > 0)"
            )
        if not math.isfinite(args.diag_clean_bonus) or args.diag_clean_bonus < 0.0:
            raise SystemExit(
                f"invalid --diag-clean-bonus {args.diag_clean_bonus!r} (must be finite and >= 0)"
            )
        if not math.isfinite(args.lsp_timeout_s) or args.lsp_timeout_s <= 0.0:
            raise SystemExit(
                f"invalid --lsp-timeout-s {args.lsp_timeout_s!r} (must be finite and > 0)"
            )
        if args.lsp_syntax_penalty is not None and (
            not math.isfinite(args.lsp_syntax_penalty) or args.lsp_syntax_penalty < 0.0
        ):
            raise SystemExit(
                f"invalid --lsp-syntax-penalty {args.lsp_syntax_penalty!r} (must be finite and >= 0)"
            )
        if args.lsp_hallucinated_import_penalty is not None and (
            not math.isfinite(args.lsp_hallucinated_import_penalty)
            or args.lsp_hallucinated_import_penalty < 0.0
        ):
            raise SystemExit(
                f"invalid --lsp-hallucinated-import-penalty "
                f"{args.lsp_hallucinated_import_penalty!r} (must be finite and >= 0)"
            )
        from src.train.verifiers.execution import resolve_execution_toolchain
        if not resolve_execution_toolchain():
            raise SystemExit(
                "no toolchain for --reward mutation-exec-lsp (python or node required on PATH)"
            )
        if args.require_lsp_oracle:
            from src.lsp.oracle import resolve_oracle
            if not resolve_oracle(args.oracle):
                raise SystemExit(
                    f"no LSP toolchain for --oracle {args.oracle} while --require-lsp-oracle is set"
                )
    elif args.reward == "blast-radius":
        if not math.isfinite(args.blast_radius_timeout_s) or args.blast_radius_timeout_s <= 0:
            raise SystemExit(
                f"invalid --blast-radius-timeout-s {args.blast_radius_timeout_s!r} "
                "(must be a finite positive number)"
            )
        from src.train.verifiers.repository_context import resolve_blast_radius_toolchain
        if not resolve_blast_radius_toolchain(args.blast_radius_toolchain):
            tool_hint = (
                "tsc or pyright"
                if args.blast_radius_toolchain == "auto"
                else args.blast_radius_toolchain
            )
            raise SystemExit(
                f"no toolchain for --reward blast-radius ({tool_hint} required on PATH; "
                "run `npm install` in eval_sets/ts_error_injection for tsc or install pyright)"
            )

    from src.model.backend import get_backend
    from src.model.blocks import load_config
    from src.serve.generate import generate
    from src.serve.sessions import SessionStore
    from src.serve.sampling import sample
    from src.data import chat_template
    from src.data.tokenize import (ByteTokenizer, load_m12_tokenizer, load_olmo_tokenizer,
                                   load_qwen3_tokenizer, load_qwen25_tokenizer,
                                   load_starcoder2_tokenizer)
    from src.serve.generate import enforce_chat_eos_consistency, resolve_eos_ids
    from src.train.moe_balance import attach_balancer, balancer_for_config
    from src.train.checkpoint import check_weight_keys, load_weights_dict
    from src.train.mvp_rlvr import apply_rlvr_config_overrides

    backend = get_backend(args.backend)
    backend.seed(args.seed)
    cfg = apply_rlvr_config_overrides(
        load_config(str(args.config)),
        seq_len=args.seq_len,
        rope_base=args.rope_base,
    )
    model = backend.model_cls(cfg)
    # #214: MLX's load is silently lenient (missing key -> stays at random init, wrong
    # shape -> silently rebound), so check explicitly before loading. Load the
    # safetensors once and reuse the dict for both the check and the load itself
    # (matches scripts/train.py's --init path) rather than reading it twice.
    init_weights = load_weights_dict(str(args.init))
    check_weight_keys(init_weights, model._portable_state_dict(),
                      where=f"--init {args.init}")
    model._load_portable(init_weights)

    tok_choice = args.tokenizer
    if tok_choice == "auto":
        tok_choice = "qwen25" if cfg.vocab_size > 65536 else "olmo"

    if args.byte_fallback:
        tok = ByteTokenizer()
    elif tok_choice == "m12":
        tok = load_m12_tokenizer(args.model_id)
    elif tok_choice == "qwen3":
        tok = load_qwen3_tokenizer(args.model_id)
    elif tok_choice == "qwen25":
        tok = load_qwen25_tokenizer(args.model_id)
    elif tok_choice == "starcoder2":
        tok = load_starcoder2_tokenizer(args.model_id)
    else:
        tok = load_olmo_tokenizer(args.model_id)

    expected_chat_eos = args.chat_eos or chat_template.CHAT_EOS
    if args.enforce_chat_eos and (tok_choice in ("m12", "qwen3", "qwen25") or args.chat_eos is not None):
        enforce_chat_eos_consistency(tok, expected_chat_eos=expected_chat_eos,
                                     where="scripts/rlvr.py")

    eos_set = resolve_eos_ids(tok, chat_eos=expected_chat_eos, include_chat_eos=True)
    eos = getattr(tok, "eos_token_id", None)
    if eos is None and eos_set:
        eos = next(iter(eos_set))
    store = SessionStore(model)
    np_to = backend.to_numpy
    opt = backend.make_optimizer(model, args.lr)
    # Loss-Free-Balancing (#213): see scripts/train.py for the off-switch. The bias
    # arrives with `--init`'s portable weights (D3); attach_balancer adopts it, pushes it
    # into the routers, and enables load counting. `balancer=None` is a no-op on either
    # backend's make_grpo_train_step (#214).
    balancer = balancer_for_config(cfg)
    grpo_step = backend.make_grpo_train_step(model, opt, balancer=balancer,
                                            beta=args.beta, kl_estimator=args.kl_estimator,
                                            use_gspo=args.use_gspo,
                                            eps_low=args.gspo_eps_low,
                                            eps_high=args.gspo_eps_high,
                                            use_sapo=args.use_sapo,
                                            sapo_tau_pos=args.sapo_tau_pos,
                                            sapo_tau_neg=args.sapo_tau_neg)
    attach_balancer(balancer, model)

    ref_model = None
    if args.beta > 0.0 or args.track_kl or args.ref is not None:
        ref_weights_path = args.ref or args.init
        ref_model = backend.model_cls(cfg)
        ref_weights = load_weights_dict(str(ref_weights_path))
        check_weight_keys(ref_weights, ref_model._portable_state_dict(),
                          where=f"--ref {ref_weights_path}")
        ref_model._load_portable(ref_weights)

    problems = [json.loads(ln) for ln in args.problems.read_text(encoding="utf-8").splitlines()
                if ln.strip()]
    if not problems:
        raise SystemExit(f"no problems in {args.problems}")
    rng = np.random.default_rng(args.seed)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    weights_path = str(out / "weights.safetensors")
    telemetry_path = out / "telemetry.json"

    with contextlib.ExitStack() as stack:
        raw_verifier = None
        if args.reward == "math":
            raw_verifier = MathVerifier(use_sympy=True, fail_fast=args.fail_fast)
            stack.enter_context(raw_verifier)
            reward_fn = None
        elif args.reward == "exact":
            raw_verifier, reward_fn = exact_match_reward, None
        elif args.reward == "lsp":
            raw_verifier = LspVerifier(
                kind=args.oracle,
                timeout_s=args.lsp_timeout_s,
                ignore_module_resolution=args.lsp_ignore_module_resolution,
                hatches=args.lsp_hatches,
                fail_fast=args.fail_fast,
                reward_mode=args.lsp_reward_mode,
                syntax_penalty=args.lsp_syntax_penalty,
                hallucinated_import_penalty=args.lsp_hallucinated_import_penalty,
                symbol_resolution_penalty=args.lsp_symbol_resolution_penalty,
            )
            stack.enter_context(raw_verifier)
            reward_fn = None
        elif args.reward == "tool-schema":
            raw_verifier = ToolSchemaVerifier()
            stack.enter_context(raw_verifier)
            reward_fn = None
        elif args.reward == "when2call":
            raw_verifier = When2CallAbstentionVerifier()
            stack.enter_context(raw_verifier)
            reward_fn = None
        elif args.reward == "sympy":
            raw_verifier = SympyVerifier()
            stack.enter_context(raw_verifier)
            reward_fn = None
        elif args.reward == "z3":
            raw_verifier = Z3Verifier()
            stack.enter_context(raw_verifier)
            reward_fn = None
        elif args.reward == "rust-static":
            raw_verifier = RustVerifier(fail_fast=args.fail_fast)
            stack.enter_context(raw_verifier)
            reward_fn = None
        elif args.reward in ("cpp-static", "c-static"):
            raw_verifier = CppVerifier(fail_fast=args.fail_fast)
            stack.enter_context(raw_verifier)
            reward_fn = None
        elif args.reward == "swift-static":
            raw_verifier = SwiftVerifier(fail_fast=args.fail_fast)
            stack.enter_context(raw_verifier)
            reward_fn = None
        elif args.reward == "kotlin-static":
            raw_verifier = KotlinVerifier(fail_fast=args.fail_fast)
            stack.enter_context(raw_verifier)
            reward_fn = None
        elif args.reward == "sql":
            from src.train.verifiers.data_contracts import SqlVerifier
            raw_verifier = SqlVerifier(fail_fast=args.fail_fast)
            stack.enter_context(raw_verifier)
            reward_fn = None
        elif args.reward in ("data-pipeline", "pipeline"):
            from src.train.verifiers.data_contracts import DataPipelineVerifier
            raw_verifier = DataPipelineVerifier(fail_fast=args.fail_fast)
            stack.enter_context(raw_verifier)
            reward_fn = None
        elif args.reward == "openapi":
            from src.train.verifiers.data_contracts import OpenApiVerifier
            raw_verifier = OpenApiVerifier(fail_fast=args.fail_fast)
            stack.enter_context(raw_verifier)
            reward_fn = None
        elif args.reward == "graphql":
            from src.train.verifiers.data_contracts import GraphQLVerifier
            raw_verifier = GraphQLVerifier(fail_fast=args.fail_fast)
            stack.enter_context(raw_verifier)
            reward_fn = None
        elif args.reward == "protobuf":
            from src.train.verifiers.data_contracts import ProtobufVerifier
            raw_verifier = ProtobufVerifier(fail_fast=args.fail_fast)
            stack.enter_context(raw_verifier)
            reward_fn = None
        elif args.reward in ("clean-architecture", "architecture"):
            from src.train.verifiers.data_contracts import CleanArchitectureVerifier
            raw_verifier = CleanArchitectureVerifier(fail_fast=args.fail_fast)
            stack.enter_context(raw_verifier)
            reward_fn = None
        elif args.reward == "data-contracts":
            from src.train.verifiers.data_contracts import DataContractsVerifier
            raw_verifier = DataContractsVerifier(fail_fast=args.fail_fast)
            stack.enter_context(raw_verifier)
            reward_fn = None
        elif args.reward in ("ts-web", "typescript-web", "react"):
            from src.train.verifiers.web_backend import TypeScriptWebVerifier
            raw_verifier = TypeScriptWebVerifier(fail_fast=args.fail_fast)
            stack.enter_context(raw_verifier)
            reward_fn = None
        elif args.reward in ("python-web", "fastapi", "django"):
            from src.train.verifiers.web_backend import PythonWebVerifier
            raw_verifier = PythonWebVerifier(fail_fast=args.fail_fast)
            stack.enter_context(raw_verifier)
            reward_fn = None
        elif args.reward == "go-web":
            from src.train.verifiers.web_backend import GoWebVerifier
            raw_verifier = GoWebVerifier(fail_fast=args.fail_fast)
            stack.enter_context(raw_verifier)
            reward_fn = None
        elif args.reward in ("java-web", "spring"):
            from src.train.verifiers.web_backend import JavaWebVerifier
            raw_verifier = JavaWebVerifier(fail_fast=args.fail_fast)
            stack.enter_context(raw_verifier)
            reward_fn = None
        elif args.reward in ("csharp-web", "dotnet"):
            from src.train.verifiers.web_backend import CSharpWebVerifier
            raw_verifier = CSharpWebVerifier(fail_fast=args.fail_fast)
            stack.enter_context(raw_verifier)
            reward_fn = None
        elif args.reward in ("php-web", "laravel"):
            from src.train.verifiers.web_backend import PhpWebVerifier
            raw_verifier = PhpWebVerifier(fail_fast=args.fail_fast)
            stack.enter_context(raw_verifier)
            reward_fn = None
        elif args.reward in ("ruby-web", "rails"):
            from src.train.verifiers.web_backend import RubyWebVerifier
            raw_verifier = RubyWebVerifier(fail_fast=args.fail_fast)
            stack.enter_context(raw_verifier)
            reward_fn = None
        elif args.reward in ("web-backend", "web"):
            from src.train.verifiers.web_backend import WebBackendVerifier
            raw_verifier = WebBackendVerifier(fail_fast=args.fail_fast)
            stack.enter_context(raw_verifier)
            reward_fn = None
        elif args.reward == "terraform":
            from src.train.verifiers.cloud_infra import TerraformVerifier
            raw_verifier = TerraformVerifier(fail_fast=args.fail_fast)
            stack.enter_context(raw_verifier)
            reward_fn = None
        elif args.reward == "docker":
            from src.train.verifiers.cloud_infra import DockerfileVerifier
            raw_verifier = DockerfileVerifier(fail_fast=args.fail_fast)
            stack.enter_context(raw_verifier)
            reward_fn = None
        elif args.reward in ("kubernetes", "k8s"):
            from src.train.verifiers.cloud_infra import KubernetesVerifier
            raw_verifier = KubernetesVerifier(fail_fast=args.fail_fast)
            stack.enter_context(raw_verifier)
            reward_fn = None
        elif args.reward in ("shell", "bash"):
            from src.train.verifiers.cloud_infra import ShellVerifier
            raw_verifier = ShellVerifier(fail_fast=args.fail_fast)
            stack.enter_context(raw_verifier)
            reward_fn = None
        elif args.reward in ("html-tailwind", "tailwind"):
            from src.train.verifiers.cloud_infra import HtmlTailwindVerifier
            raw_verifier = HtmlTailwindVerifier(fail_fast=args.fail_fast)
            stack.enter_context(raw_verifier)
            reward_fn = None
        elif args.reward == "cloud-infra":
            from src.train.verifiers.cloud_infra import CloudInfraVerifier
            raw_verifier = CloudInfraVerifier(fail_fast=args.fail_fast)
            stack.enter_context(raw_verifier)
            reward_fn = None
        elif args.reward in ("migration-replay", "migration"):
            from src.train.verifiers.schema_evolution import MigrationReplayVerifier
            raw_verifier = MigrationReplayVerifier(fail_fast=args.fail_fast)
            stack.enter_context(raw_verifier)
            reward_fn = None
        elif args.reward in ("contract-diff", "contract_diff"):
            from src.train.verifiers.schema_evolution import ContractDiffVerifier
            raw_verifier = ContractDiffVerifier(fail_fast=args.fail_fast)
            stack.enter_context(raw_verifier)
            reward_fn = None
        elif args.reward == "execution":
            from src.train.verifiers.execution import SandboxedCodeVerifier
            raw_verifier = SandboxedCodeVerifier(fail_fast=args.fail_fast)
            stack.enter_context(raw_verifier)
            reward_fn = None
        elif args.reward == "mutation-exec-lsp":
            from src.train.verifiers.execution import MutationExecutionLspVerifier
            raw_verifier = MutationExecutionLspVerifier(
                oracle_kind=args.oracle,
                oracle_timeout_s=args.lsp_timeout_s,
                require_lsp_oracle=args.require_lsp_oracle,
                timeout_s=args.exec_timeout_s,
                memory_limit_mb=args.exec_memory_mb,
                gamma=args.mutation_gamma,
                max_mutants=args.mutation_max_mutants,
                diag_clean_bonus=args.diag_clean_bonus,
                syntax_penalty=(
                    args.lsp_syntax_penalty if args.lsp_syntax_penalty is not None else 0.50
                ),
                hallucinated_import_penalty=(
                    args.lsp_hallucinated_import_penalty
                    if args.lsp_hallucinated_import_penalty is not None
                    else 0.45
                ),
                hatches=args.lsp_hatches,
                ignore_module_resolution=args.lsp_ignore_module_resolution,
                fail_fast=args.fail_fast,
            )
            stack.enter_context(raw_verifier)
            reward_fn = None
        elif args.reward == "blast-radius":
            from src.train.verifiers.repository_context import BlastRadiusVerifier
            raw_verifier = BlastRadiusVerifier(
                toolchain=args.blast_radius_toolchain,
                fail_fast=args.fail_fast,
                timeout_s=args.blast_radius_timeout_s,
            )
            stack.enter_context(raw_verifier)
            reward_fn = None
        else:
            raise ValueError(f"unknown reward {args.reward}")

        if args.verifier_cache and raw_verifier is not None:
            verifier = MemoizedVerifier(raw_verifier)
            stack.enter_context(verifier)
        else:
            verifier = raw_verifier if hasattr(raw_verifier, "reward") else None
            if verifier is None:
                reward_fn = raw_verifier

        executor = None
        if args.verifier_workers > 1:
            executor = ThreadPoolExecutor(max_workers=args.verifier_workers)
            stack.callback(executor.shutdown, wait=True)

        run_start = time.monotonic()



        latest_stats = {"mean_reward": 0.0, "frac_solved": 0.0}
        latest_adv_stat = {"mean_adv": 0.0, "mean_abs_adv": 0.0}
        latest_mean_kl = None
        kl_history: list[float] = []
        latest_metrics = {"loss": 0.0}
        n_skipped_zero_var = 0

        def write_telemetry() -> None:
            elapsed = time.monotonic() - run_start
            t = verifier.telemetry() if verifier is not None else {}
            t["elapsed_wall_s"] = elapsed
            if "wall_s" in t:
                t["oracle_wall_frac"] = (t["wall_s"] / elapsed) if elapsed > 0 else 0.0
            all_kl_finite = all(math.isfinite(k) for k in kl_history)
            finite_kls = [k for k in kl_history if math.isfinite(k)]
            any_kl_negative = any(k < -1e-6 for k in finite_kls)
            max_kl = (
                float(max(finite_kls))
                if (finite_kls and all_kl_finite)
                else None
            )
            mean_kl_over_run = (
                float(sum(finite_kls) / len(finite_kls))
                if (finite_kls and all_kl_finite)
                else None
            )
            kl_spike_count = sum(
                1 for k in kl_history
                if (not math.isfinite(k)) or k > args.max_kl_threshold or k < -1e-6
            )
            kl_stable = bool(
                all_kl_finite
                and not any_kl_negative
                and (max_kl is None or max_kl <= args.max_kl_threshold)
            )
            t["grpo"] = {
                "step": step if "step" in locals() else 0,
                "backend": backend.name,
                "loss": float(latest_metrics.get("loss", 0.0)),
                "mean_reward": float(latest_stats.get("mean_reward", 0.0)),
                "frac_solved": float(latest_stats.get("frac_solved", 0.0)),
                "mean_adv": float(latest_adv_stat.get("mean_adv", 0.0)),
                "mean_abs_adv": float(latest_adv_stat.get("mean_abs_adv", 0.0)),
                "mean_kl": (
                    float(latest_mean_kl)
                    if (latest_mean_kl is not None and math.isfinite(latest_mean_kl))
                    else None
                ),
                "kl_history": [float(k) if math.isfinite(k) else None for k in kl_history],
                "max_kl": max_kl,
                "mean_kl_over_run": mean_kl_over_run,
                "kl_spike_count": kl_spike_count,
                "kl_threshold": float(args.max_kl_threshold),
                "kl_stable": kl_stable,
                "train_rollout_kl": (
                    float(latest_metrics["train_rollout_kl"])
                    if "train_rollout_kl" in latest_metrics
                    else None
                ),
                "beta": args.beta,
                "use_gspo": args.use_gspo,
                "gspo_eps_low": args.gspo_eps_low,
                "gspo_eps_high": args.gspo_eps_high,
                "use_sapo": args.use_sapo,
                "sapo_tau_pos": args.sapo_tau_pos,
                "sapo_tau_neg": args.sapo_tau_neg,
                "use_r3": args.use_r3,
                "dapo_filter": args.dapo_filter,
                "normalize_std": args.normalize_std,
                "n_skipped_zero_var": n_skipped_zero_var,
            }
            telemetry_path.write_text(json.dumps(t, indent=2), encoding="utf-8")

        for step in range(args.steps):
            prob = problems[step % len(problems)]
            prompt_text = prob.get("prompt") or prob.get("question") or ""
            prompt_ids = list(tok.encode(prompt_text)) or [eos or 0]
            extra_kwargs = {}
            if "tools" in prob:
                extra_kwargs["tools"] = prob["tools"]
            if "category" in prob:
                extra_kwargs["category"] = prob["category"]
            if "abstain" in prob:
                extra_kwargs["abstain"] = prob["abstain"]
            if "constraints" in prob:
                extra_kwargs["constraints"] = prob["constraints"]
            if "tests" in prob:
                extra_kwargs["tests"] = prob["tests"]
            if "test_code" in prob:
                extra_kwargs["test_code"] = prob["test_code"]
            if "language" in prob:
                extra_kwargs["language"] = prob["language"]
            if "runner" in prob:
                extra_kwargs["runner"] = prob["runner"]
            if "allowed_imports" in prob:
                extra_kwargs["allowed_imports"] = prob["allowed_imports"]
            if "repo" in prob:
                extra_kwargs["repo"] = prob["repo"]
            if "mutated_file" in prob:
                extra_kwargs["mutated_file"] = prob["mutated_file"]
            if "mutated_content" in prob:
                extra_kwargs["mutated_content"] = prob["mutated_content"]
            if "ground_truth" in prob:
                extra_kwargs["ground_truth"] = prob["ground_truth"]
            step_reward_fn = (partial(verifier.reward, prompt=prompt_text, **extra_kwargs)
                              if verifier is not None else reward_fn)
            # Batched rollout generation: parallel prefill + concurrent decode across group_size
            r3_active = bool(
                args.use_r3
                and hasattr(model, "moe_blocks")
                and model.moe_blocks()
                and cfg.top_k < cfg.n_experts
            )
            recorded_routing = None
            p_np = np.repeat(
                np.asarray([int(t) for t in prompt_ids], dtype=np.int64)[None, :],
                args.group_size,
                axis=0,
            )
            p_batch = _make_token_batch(backend.name, p_np, model=model)
            if r3_active:
                model.pop_moe_recorded_routing()
                model.set_moe_routing_record(True)
            rollout_ctx = contextlib.nullcontext()
            if backend.name == "cuda":
                import torch
                rollout_ctx = torch.no_grad()
            try:
                with rollout_ctx:
                    logits, state = model.prefill(p_batch, last_only=True)
                    batched_gens = [[] for _ in range(args.group_size)]
                    rollout_logp = np.zeros(args.group_size, dtype=np.float64)
                    finished = [False] * args.group_size
                    rngs = [np.random.default_rng(int(rng.integers(1 << 30))) for _ in range(args.group_size)]

                    logits_np = np_to(logits)
                    for _ in range(args.max_new_tokens):
                        next_tokens = []
                        all_done = True
                        for k in range(args.group_size):
                            if finished[k]:
                                next_tokens.append(eos or 0)
                                continue
                            row = np.asarray(logits_np[k], dtype=np.float64).reshape(-1)
                            tk = sample(logits_np[k], temperature=args.temperature, top_k=args.top_k, rng=rngs[k])
                            row_max = float(row.max())
                            lse = row_max + float(np.log(np.exp(row - row_max).sum()))
                            rollout_logp[k] += float(row[tk] - lse)
                            batched_gens[k].append(tk)
                            if (eos is not None and tk == eos) or (eos_set and tk in eos_set):
                                finished[k] = True
                                next_tokens.append(tk)
                            else:
                                all_done = False
                                next_tokens.append(tk)
                        if all_done:
                            break
                        step_batch = _make_token_batch(
                            backend.name,
                            np.asarray(next_tokens, dtype=np.int64),
                            model=model,
                        )
                        logits, state = model.step(step_batch, state)
                        logits_np = np_to(logits)
            finally:
                if r3_active:
                    model.set_moe_routing_record(False)
                    recorded_routing = model.pop_moe_recorded_routing()

            rollouts = [(prompt_ids, g or [eos or 0]) for g in batched_gens]
            ans_str = str(prob.get("answer") if prob.get("answer") is not None else prob.get("solution", ""))
            decoded_completions = [tok.decode(g) for g in batched_gens]
            rewards = score_rollouts(step_reward_fn, decoded_completions, ans_str, executor=executor)

            if args.dapo_filter and is_zero_variance_group(rewards):
                n_skipped_zero_var += 1
                latest_stats = reward_stats(rewards)
                if args.ckpt_every and step > 0 and step % args.ckpt_every == 0:
                    model.save(weights_path)
                continue

            adv = group_advantages([rewards], normalize_std=args.normalize_std)[0]  # (K,)
            adv_stat = advantage_stats(adv)
            latest_adv_stat = adv_stat

            ref_logp = None
            old_logp = None
            mean_kl = None
            replay_routing = None
            mb_in, mb_tgt, mb_mask, _ = collate_rollouts(rollouts, adv)
            if r3_active and recorded_routing:
                replay_routing = align_rollout_routing_for_training(
                    recorded_routing, seq_len=mb_in.shape[1], top_k=cfg.top_k
                )
            if args.use_gspo or args.use_sapo or args.use_r3:
                old_logp = rollout_logp.astype(np.float32)
            if ref_model is not None:
                pol_lp_arr = _compute_masked_seq_logprob(
                    backend.name, model, mb_in, mb_tgt, mb_mask, no_grad=True
                )
                pol_logp = np_to(pol_lp_arr)
                ref_lp_arr = _compute_masked_seq_logprob(
                    backend.name, ref_model, mb_in, mb_tgt, mb_mask, no_grad=True
                )
                ref_logp = np_to(ref_lp_arr)
                k_stat = kl_stats(pol_logp, ref_logp, estimator=args.kl_estimator)
                mean_kl = k_stat["mean_kl"]
                latest_mean_kl = mean_kl
                kl_history.append(float(mean_kl))

            mb = collate_rollouts(
                rollouts, adv, ref_logp=ref_logp, old_logp=old_logp,
                replay_routing=replay_routing,
            )
            metrics = grpo_step(model, [mb], args.lr)
            latest_metrics = metrics

            if step % args.log_every == 0:
                stats = reward_stats(rewards)
                latest_stats = stats
                line = (f"step {step:4d}  loss {metrics['loss']:.4f}  "
                       f"mean_reward {stats['mean_reward']:.3f}  solved {stats['frac_solved']:.3f}  "
                       f"mean_adv {adv_stat['mean_adv']:.3f}")
                if mean_kl is not None:
                    line += f"  mean_kl {mean_kl:.4f}"
                if verifier is not None:
                    t = verifier.telemetry()
                    elapsed = time.monotonic() - run_start
                    if "n_samples" in t:
                        n = max(t.get("n_samples", 0), 1)
                        line += (f"  oracle_calls {t.get('n_calls', 0)}  oracle_wall_s {t.get('wall_s', 0.0):.1f}  "
                                f"frac_hacked {t.get('n_hacked', 0) / n:.3f}  "
                                f"frac_degenerate {t.get('n_degenerate', 0) / n:.3f}  "
                                f"oracle_wall_frac {(t.get('wall_s', 0.0) / elapsed) if elapsed > 0 else 0.0:.3f}")
                        if "n_valid" in t:
                            line += (f"  frac_valid {t.get('n_valid', 0) / n:.3f}  "
                                    f"frac_hallucinated {t.get('n_hallucinations', 0) / n:.3f}  "
                                    f"frac_syntax_err {t.get('n_syntax_errors', 0) / n:.3f}")
                        if "n_hallucinated_imports" in t:
                            line += (f"  clean_rate {t.get('clean_rate', 0.0):.3f}  "
                                    f"syntax_err {t.get('n_syntax_errors', 0)}  "
                                    f"hallucinated_imports {t.get('n_hallucinated_imports', 0)}  "
                                    f"symbol_err {t.get('n_symbol_errors', 0)}")
                        if "mutant_kill_rate" in t:
                            line += (f"  pass_rate {t.get('pass_rate', 0.0):.3f}  "
                                    f"mut_kill {t.get('mutant_kill_rate', 0.0):.3f}  "
                                    f"mut_score {t.get('mean_mutation_score', 0.0):.3f}")
                        if "n_abstain_success" in t:
                            line += (f"  frac_abstain {t.get('n_abstain_success', 0) / n:.3f}  "
                                    f"frac_spurious {t.get('n_spurious_calls', 0) / n:.3f}")
                        if "n_equivalent" in t:
                            line += f"  frac_equiv {t.get('n_equivalent', 0) / n:.3f}"
                        if "n_satisfied" in t:
                            line += f"  frac_sat {t.get('n_satisfied', 0) / n:.3f}"
                        if "n_exact" in t:
                            line += f"  frac_exact {t.get('n_exact', 0) / n:.3f}  frac_sympy {t.get('n_sympy', 0) / n:.3f}"
                    if "cache_hit_rate" in t and (t.get("cache_hits", 0) + t.get("cache_misses", 0)) > 0:
                        line += f"  cache_hit {t['cache_hit_rate']:.2f}"
                print(line)
            if args.ckpt_every and step > 0 and step % args.ckpt_every == 0:
                model.save(weights_path)
                print(f"  [ckpt] step {step} -> {weights_path}")
                if verifier is not None:
                    write_telemetry()   # a crashed long run still leaves cost evidence

        model.save(weights_path)
        if verifier is not None:
            write_telemetry()
        print(f"done — wrote {weights_path}")


if __name__ == "__main__":
    main()

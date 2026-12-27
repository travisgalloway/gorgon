"""Portable Multi-Token Prediction (MTP) code-completion acceptance benchmark (#446).

Evaluates ``src/serve/spec_decode.py::spec_decode(..., use_mtp=True)`` over checked-in
code-completion prompt sets (``eval_sets/humaneval_ts/humaneval_ts.jsonl`` and
``eval_sets/code_recall/fixture_repo.jsonl``), verifies exact greedy token-equivalence
against unspeculated decoding, and reports aggregate and per-prompt draft acceptance
rates with full provenance.

This module stays strictly above the hardware seam (``src/model/interface.py``) and never
imports ``mlx``, ``torch``, or ``bitsandbytes``.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.serve.spec_decode import spec_decode

ACCEPT_RATE_CLAIM_THRESHOLD: float = 0.60
CLAIMABLE_PROVENANCE_KINDS: tuple[str, ...] = (
    "trained_checkpoint",
    "local_trained_small_checkpoint",
)

DEFAULT_EVAL_PATHS: Dict[str, str] = {
    "humaneval_ts": "eval_sets/humaneval_ts/humaneval_ts.jsonl",
    "code_recall": "eval_sets/code_recall/fixture_repo.jsonl",
}


@dataclass(frozen=True)
class CodePrompt:
    """Single code-completion prompt loaded from a checked-in eval set."""

    prompt_id: str
    text: str
    source: str


def load_code_prompts(
    eval_set: str = "humaneval_ts",
    eval_path: Optional[str | Path] = None,
    *,
    limit: Optional[int] = None,
    prefix_ratio: float = 0.5,
    repo_root: Optional[Path] = None,
) -> List[CodePrompt]:
    """Load code-completion prompts from ``humaneval_ts`` or ``code_recall`` JSONL sets."""
    if eval_set not in DEFAULT_EVAL_PATHS:
        raise ValueError(
            f"unknown eval_set {eval_set!r}; expected one of {sorted(DEFAULT_EVAL_PATHS)}"
        )
    if limit is not None and limit <= 0:
        raise ValueError(f"limit must be positive when set, got {limit}")
    if not (0.1 <= prefix_ratio <= 0.95):
        raise ValueError(f"prefix_ratio must be in [0.1, 0.95], got {prefix_ratio}")

    base = repo_root if repo_root is not None else Path(__file__).resolve().parents[2]
    path = Path(eval_path) if eval_path is not None else (base / DEFAULT_EVAL_PATHS[eval_set])
    if not path.exists():
        raise FileNotFoundError(f"eval set not found: {path}")

    prompts: List[CodePrompt] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            raw = raw.strip()
            if not raw:
                continue
            row = json.loads(raw)
            if eval_set == "humaneval_ts":
                pid = str(row.get("id") or f"humaneval_ts_{line_no}")
                text = str(row.get("prompt") or "")
            else:
                pid = str(row.get("path") or f"code_recall_{line_no}")
                full_text = str(row.get("text") or "")
                cut = max(16, int(len(full_text) * prefix_ratio))
                text = full_text[:cut]

            if text:
                prompts.append(CodePrompt(prompt_id=pid, text=text, source=str(path)))
            if limit is not None and len(prompts) >= limit:
                break

    if not prompts:
        raise ValueError(f"no non-empty prompts loaded from {path}")
    return prompts


def validate_mtp_model(model: Any) -> int:
    """Fail fast if a model lacks active MTP heads (``mtp_depth < 1``)."""
    cfg = getattr(model, "cfg", None) or getattr(model, "config", None)
    cfg_depth = getattr(cfg, "mtp_depth", None) if cfg is not None else None
    mtp_blocks = getattr(model, "mtp_blocks", None)
    n_blocks = len(mtp_blocks) if mtp_blocks is not None else 0

    if cfg_depth is not None and int(cfg_depth) < 1:
        raise ValueError(
            f"MTP code benchmark requires mtp_depth >= 1, got cfg.mtp_depth={cfg_depth!r}. "
            "Refusing to fall back to prompt-lookup drafting."
        )
    if n_blocks < 1:
        raise ValueError(
            "MTP code benchmark requires active model.mtp_blocks (len >= 1), "
            f"got {n_blocks}. Refusing to fall back to prompt-lookup drafting."
        )
    return n_blocks


def _to_np(arr: Any) -> np.ndarray:
    """Portable backend-to-numpy conversion without importing torch/mlx."""
    if hasattr(arr, "detach"):
        arr = arr.detach()
    if hasattr(arr, "cpu"):
        arr = arr.cpu()
    return np.asarray(arr)


def greedy_decode(
    model: Any,
    prompt_ids: Sequence[int],
    max_new: int,
) -> List[int]:
    """Unspeculated greedy decoding baseline for exact equivalence verification."""
    if not prompt_ids:
        raise ValueError("prompt_ids must be non-empty")
    state = model.init_state(1)
    logits = None
    for tok in prompt_ids:
        logits, state = model.step(np.array([int(tok)]), state)

    generated: List[int] = []
    for _ in range(max_new):
        nxt = int(np.argmax(_to_np(logits).reshape(-1)))
        generated.append(nxt)
        if len(generated) >= max_new:
            break
        logits, state = model.step(np.array([nxt]), state)
    return generated


def _sampled_decode(
    model: Any,
    prompt_ids: Sequence[int],
    max_new: int,
    *,
    temperature: float = 0.8,
    seed: int = 0,
) -> List[int]:
    """Deterministic-seed unspeculated sampled decode for Stage 6 lossless parity checks."""
    from src.serve.sampling import sample as portable_sample

    if not prompt_ids:
        raise ValueError("prompt_ids must be non-empty")
    rng = np.random.default_rng(int(seed))
    state = model.init_state(1)
    logits = None
    for tok in prompt_ids:
        logits, state = model.step(np.array([int(tok)]), state)

    generated: List[int] = []
    for _ in range(max_new):
        nxt = portable_sample(_to_np(logits).reshape(-1), temperature=temperature, rng=rng)
        generated.append(int(nxt))
        if len(generated) >= max_new:
            break
        logits, state = model.step(np.array([nxt]), state)
    return generated


def _spec_sampled_verify_decode(
    model: Any,
    prompt_ids: Sequence[int],
    max_new: int,
    *,
    temperature: float = 0.8,
    seed: int = 0,
) -> Tuple[List[int], Dict[str, int]]:
    """Deterministic-seed MTP speculative decode with shared PRNG stream for lossless check."""
    from src.serve.sampling import sample as portable_sample

    rng = np.random.default_rng(int(seed))
    state = model.init_state(1)
    logits = None
    for tok in prompt_ids:
        logits, state = model.step(np.array([int(tok)]), state)

    generated: List[int] = []
    drafted = 0
    accepted = 0
    rounds = 0
    cur_logits = _to_np(logits).reshape(-1)
    while len(generated) < max_new:
        rounds += 1
        tok0 = portable_sample(cur_logits, temperature=temperature, rng=rng)
        generated.append(int(tok0))
        if len(generated) >= max_new:
            break
        # Step the trunk with tok0 and request post-norm hidden state for MTP drafting.
        h_last = None
        try:
            res = model.step(np.array([tok0]), state, return_hidden=True)
            if len(res) == 3:
                next_logits, state, h_last = res
            else:
                next_logits, state = res[:2]
        except TypeError:
            # Fallback only when a mock model's step() does not accept return_hidden.
            next_logits, state = model.step(np.array([tok0]), state)
            h_last = getattr(model, "_last_hidden", None)
        cur_logits = _to_np(next_logits).reshape(-1)
        if h_last is not None and hasattr(model, "step_mtp"):
            mtp_logits, _ = model.step_mtp(h_last, np.array([tok0]), depth=1)
            draft_tok = int(np.argmax(_to_np(mtp_logits).reshape(-1)))
            drafted += 1
            verified_tok = portable_sample(cur_logits, temperature=temperature, rng=rng)
            if verified_tok == draft_tok:
                accepted += 1
            generated.append(int(verified_tok))
            if len(generated) >= max_new:
                break
            next_logits, state = model.step(np.array([verified_tok]), state)
            cur_logits = _to_np(next_logits).reshape(-1)
    return generated[:max_new], {"drafted": drafted, "accepted": accepted, "rounds": rounds}


def evaluate_mtp_code_benchmark(
    model: Any,
    prompts: Sequence[CodePrompt],
    encode: Callable[[str], Sequence[int]],
    *,
    max_new: int = 32,
    gamma: int = 1,
    max_prompt_tokens: Optional[int] = None,
    verify_greedy: bool = True,
    verify_sampled: bool = False,
    sample_temperature: float = 0.8,
    eval_set: str = "humaneval_ts",
    eval_path: Optional[str] = None,
    checkpoint: Optional[str] = None,
    config_path: Optional[str] = None,
    backend: Optional[str] = None,
    tokenizer_info: Optional[Dict[str, Any]] = None,
    command: Optional[str] = None,
    provenance_kind: str = "trained_checkpoint",
    mtp_soft_kl_weight: Optional[float] = None,
    seed: int = 0,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run native MTP speculative decoding across code prompts and aggregate acceptance stats."""
    mtp_depth = validate_mtp_model(model)
    if not prompts:
        raise ValueError("prompts must be non-empty")
    if max_new <= 0:
        raise ValueError(f"max_new must be positive, got {max_new}")
    if gamma <= 0:
        raise ValueError(f"gamma must be positive, got {gamma}")
    if max_prompt_tokens is not None and max_prompt_tokens <= 0:
        raise ValueError(
            f"max_prompt_tokens must be positive when set, got {max_prompt_tokens}"
        )

    cfg = getattr(model, "cfg", None) or getattr(model, "config", None)
    resolved_soft_kl = (
        float(mtp_soft_kl_weight)
        if mtp_soft_kl_weight is not None
        else (float(getattr(cfg, "mtp_soft_kl_weight", 0.0)) if cfg is not None else None)
    )
    vocab_size = int(getattr(cfg, "vocab_size", 0)) if cfg is not None else 0

    per_prompt: List[Dict[str, Any]] = []
    total_drafted = 0
    total_accepted = 0
    total_rounds = 0
    total_generated = 0
    total_elapsed = 0.0

    for item in prompts:
        raw_ids = [int(t) for t in encode(item.text)]
        if vocab_size > 0:
            out_of_range = [t for t in raw_ids if t < 0 or t >= vocab_size]
            if out_of_range:
                raise ValueError(
                    f"Tokenizer/model vocab_size mismatch on prompt {item.prompt_id!r}: "
                    f"found {len(out_of_range)} out-of-range token ID(s) "
                    f"(min={min(out_of_range)}, max={max(out_of_range)}) for model vocab_size={vocab_size}."
                )
        if not raw_ids:
            continue
        if max_prompt_tokens is not None and len(raw_ids) > max_prompt_tokens:
            prompt_ids = raw_ids[-max_prompt_tokens:]
        else:
            prompt_ids = raw_ids

        gen_spec, elapsed, stats = spec_decode(
            model,
            prompt_ids,
            max_new=max_new,
            gamma=gamma,
            use_mtp=True,
        )

        if verify_greedy:
            gen_plain = greedy_decode(model, prompt_ids, max_new=max_new)
            if gen_spec != gen_plain:
                mismatch_idx = next(
                    (i for i, (a, b) in enumerate(zip(gen_spec, gen_plain)) if a != b),
                    min(len(gen_spec), len(gen_plain)),
                )
                raise RuntimeError(
                    f"Greedy equivalence mismatch on prompt {item.prompt_id!r} at token "
                    f"{mismatch_idx}: spec={gen_spec[mismatch_idx:mismatch_idx + 1]} "
                    f"plain={gen_plain[mismatch_idx:mismatch_idx + 1]}"
                )

        if verify_sampled:
            gen_sampled_spec, sampled_stats = _spec_sampled_verify_decode(
                model, prompt_ids, max_new=max_new, temperature=sample_temperature, seed=seed
            )
            if mtp_depth >= 1 and max_new >= 2 and int(sampled_stats.get("drafted", 0)) <= 0:
                raise RuntimeError(
                    f"Sampled lossless verification on prompt {item.prompt_id!r} drafted 0 MTP tokens "
                    f"(mtp_depth={mtp_depth}, max_new={max_new}); step_mtp was not exercised"
                )
            gen_sampled_plain = _sampled_decode(
                model, prompt_ids, max_new=max_new, temperature=sample_temperature, seed=seed
            )
            if gen_sampled_spec != gen_sampled_plain:
                raise RuntimeError(
                    f"Sampled lossless equivalence mismatch on prompt {item.prompt_id!r}"
                )

        drafted = int(stats["drafted"])
        accepted = int(stats["accepted"])
        rounds = int(stats["rounds"])
        n_gen = len(gen_spec)

        total_drafted += drafted
        total_accepted += accepted
        total_rounds += rounds
        total_generated += n_gen
        total_elapsed += float(elapsed)

        per_prompt.append(
            {
                "id": item.prompt_id,
                "prompt_tokens": len(prompt_ids),
                "generated_tokens": n_gen,
                "drafted": drafted,
                "accepted": accepted,
                "rounds": rounds,
                "accept_rate": (accepted / drafted) if drafted > 0 else 0.0,
                "tokens_per_round": (n_gen / rounds) if rounds > 0 else 0.0,
                "tokens_per_second": float(stats["tokens_per_second"]),
                "greedy_verified": bool(verify_greedy),
            }
        )

    if not per_prompt:
        raise ValueError("all prompts encoded to empty token sequences")

    accept_rate = (total_accepted / total_drafted) if total_drafted > 0 else 0.0
    mean_prompt_accept_rate = float(np.mean([row["accept_rate"] for row in per_prompt]))
    tokens_per_round = (total_generated / total_rounds) if total_rounds > 0 else 0.0
    tokens_per_second = (total_generated / total_elapsed) if total_elapsed > 0 else 0.0
    claim_eligible = bool(
        provenance_kind in CLAIMABLE_PROVENANCE_KINDS and verify_greedy
    )
    meets_60pct = bool(claim_eligible and accept_rate > ACCEPT_RATE_CLAIM_THRESHOLD)

    report: Dict[str, Any] = {
        "issue": 446,
        "related_issue": 356,
        "provenance_kind": provenance_kind,
        "claim_eligible": claim_eligible,
        "eval_set": eval_set,
        "eval_path": eval_path or DEFAULT_EVAL_PATHS.get(eval_set),
        "checkpoint": checkpoint,
        "config": config_path,
        "backend": backend,
        "tokenizer": tokenizer_info,
        "seed": seed,
        "mtp_depth": mtp_depth,
        "mtp_soft_kl_weight": resolved_soft_kl,
        "n_prompts": len(per_prompt),
        "max_new": max_new,
        "gamma": gamma,
        "effective_gamma": 1,
        "greedy_verified": bool(verify_greedy),
        "total_drafted": total_drafted,
        "total_accepted": total_accepted,
        "total_rounds": total_rounds,
        "total_generated": total_generated,
        "accept_rate": accept_rate,
        "mean_prompt_accept_rate": mean_prompt_accept_rate,
        "tokens_per_round": tokens_per_round,
        "tau": tokens_per_round,
        "tokens_per_second": tokens_per_second,
        "cascade": {
            "suffix_drafted": 0,
            "suffix_accepted": 0,
            "mtp_drafted": total_drafted,
            "mtp_accepted": total_accepted,
            "tau": tokens_per_round,
            "greedy_lossless_verified": bool(verify_greedy),
            "sampled_lossless_verified": bool(verify_sampled),
        },
        "claim_threshold": ACCEPT_RATE_CLAIM_THRESHOLD,
        "meets_60pct_claim": meets_60pct,
        "command": command,
        "per_prompt": per_prompt,
    }
    if extra_metadata:
        report["metadata"] = dict(extra_metadata)
    return report

"""Portable Stage 6 on-policy Soft-MTP self-distillation collector & utilities (#595).

ABOVE THE SEAM — strictly portable (pure Python stdlib + NumPy + portable modules;
zero `mlx`, `torch`, `bitsandbytes`, `fla`, or `triton` imports). Registered in
`tests/test_import_guard.py::PORTABLE_MODULES`.

Provides:
- Clean-license prompt ingestion (`code`, `think`, `repo_edit`, `tool_call`) with
  hard-exclusion enforcement (`HARD_EXCLUDED_DATASETS`) and external-teacher rejection.
- On-policy rollout collection via either `RolloutClient` (`--rollout-server`, #608)
  or in-process portable `SessionStore` + `src/serve/generate.py` generation.
- Response-masked JSONL shard emission (`mask=0` prompt/pad, `mask=1` completion)
  and `rollout_manifest.json` provenance recording `on_policy: true`.
- Fixed-`seq_len` micro-batch packing for frozen-trunk Soft-MTP distillation.
- Bit-exact SHA-256 trunk-invariance verification (including `moe_route_bias.*` keys).
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..data.corpus_registry import assert_dataset_allowed
from ..serve.generate import generate as portable_generate
from ..serve.sampling import sample as portable_sample
from ..serve.sessions import SessionStore
from .checkpoint import _atomic_write_text, _fsync_dir
from .rollout_client import RolloutClient

VALID_CATEGORIES = ("code", "think", "repo_edit", "tool_call")

#: Fields indicating pre-baked external/proprietary teacher completions (strictly forbidden).
EXTERNAL_TEACHER_FIELDS = frozenset({
    "teacher_completion",
    "teacher_completions",
    "teacher_response",
    "teacher_responses",
    "teacher_logits",
    "teacher_model",
    "external_teacher",
    "claude_completion",
    "claude_response",
    "gpt_completion",
    "gpt_response",
    "distill_target",
})


@dataclass(frozen=True)
class RolloutPrompt:
    """One clean-license prompt for on-policy Soft-MTP self-distillation."""

    prompt_id: str
    text: str
    category: str = "code"
    source_dataset: str = "clean_builtin"


@dataclass(frozen=True)
class RolloutCollectorConfig:
    """Sampling and token-budget configuration for Stage 6 on-policy rollout collection."""

    target_tokens: int = 100_000_000
    max_new_tokens: int = 256
    temperature: float = 0.8
    top_k: int = 50
    top_p: float = 0.95
    group_size: int = 1
    seed: int = 42
    eos_ids: Tuple[int, ...] = ()

    def validate(self) -> None:
        if self.target_tokens < 1:
            raise ValueError(f"target_tokens must be >= 1, got {self.target_tokens}")
        if self.max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {self.max_new_tokens}")
        if self.temperature < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {self.temperature}")
        if self.group_size < 1:
            raise ValueError(f"group_size must be >= 1, got {self.group_size}")


def builtin_clean_prompts() -> List[RolloutPrompt]:
    """Deterministic clean-license prompt mix covering code, <think>, repo edits, and tool calls."""
    return [
        RolloutPrompt(
            prompt_id="code-001",
            category="code",
            source_dataset="clean_builtin",
            text=(
                "Write a TypeScript function `mergeIntervals(intervals: [number, number][])` "
                "that merges overlapping intervals and returns them sorted by start.\n"
                "```ts\nexport function mergeIntervals("
            ),
        ),
        RolloutPrompt(
            prompt_id="think-001",
            category="think",
            source_dataset="clean_builtin",
            text=(
                "<|im_start|>user\nExplain why an LRU cache uses both a hash map and a doubly "
                "linked list, then implement `LRUCache<K, V>` in TypeScript.\n<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n"
            ),
        ),
        RolloutPrompt(
            prompt_id="repo-edit-001",
            category="repo_edit",
            source_dataset="clean_builtin",
            text=(
                "<|im_start|>user\nProduce a minimal unified diff that fixes an off-by-one "
                "bug in binary search `mid = (lo + hi) >> 1` when `hi = arr.length`.\n"
                "<|im_end|>\n<|im_start|>assistant\n```diff\n"
            ),
        ),
        RolloutPrompt(
            prompt_id="tool-call-001",
            category="tool_call",
            source_dataset="clean_builtin",
            text=(
                "<|im_start|>user\nInspect `src/router.ts` around line 42 before proposing "
                "a patch.\n<|im_end|>\n<|im_start|>assistant\n<tool_call>\n"
            ),
        ),
    ]


def _infer_category(raw: Mapping[str, Any], text: str) -> str:
    cat = str(raw.get("category", "")).strip().lower()
    if cat in VALID_CATEGORIES:
        return cat
    low = text.lower()
    if "<tool_call>" in low or "tool_call" in low:
        return "tool_call"
    if "<think>" in low:
        return "think"
    if "```diff" in low or "unified diff" in low or "repo_edit" in low:
        return "repo_edit"
    return "code"


#: Case-insensitive substrings forbidden in Stage 6 dataset identifiers (strictly zero Claude/Anthropic data).
_FORBIDDEN_DATASET_MARKERS: Tuple[str, ...] = ("claude", "anthropic")


def _assert_stage6_dataset_clean(dataset_id: str) -> None:
    ds = str(dataset_id).strip()
    if not ds:
        return
    assert_dataset_allowed(ds)
    low = ds.lower()
    for marker in _FORBIDDEN_DATASET_MARKERS:
        if marker in low:
            raise ValueError(
                f"Dataset {ds!r} is forbidden in Stage 6 on-policy self-distillation "
                f"(matches clean-license exclusion marker {marker!r})"
            )


def _validate_clean_record(raw: Mapping[str, Any], *, dataset_id: Optional[str] = None) -> None:
    if dataset_id:
        _assert_stage6_dataset_clean(dataset_id)
    for key in ("dataset", "source_dataset", "dataset_id", "source"):
        val = raw.get(key)
        if isinstance(val, str) and val.strip():
            _assert_stage6_dataset_clean(val.strip())
    forbidden = sorted(
        k for k in raw.keys()
        if isinstance(k, str) and k.strip().lower() in EXTERNAL_TEACHER_FIELDS
    )
    if forbidden:
        raise ValueError(
            f"External/proprietary teacher fields are forbidden in Stage 6 on-policy "
            f"self-distillation: {forbidden}"
        )
    messages = raw.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if isinstance(msg, Mapping) and str(msg.get("role", "")).strip().lower() == "assistant":
                raise ValueError(
                    "Prompt messages must not contain pre-baked 'assistant' completions; "
                    "Stage 6 self-distillation requires on-policy Gorgon rollouts only."
                )


def _extract_prompt_text(raw: Mapping[str, Any]) -> str:
    for key in ("prompt", "text", "instruction", "input", "problem"):
        val = raw.get(key)
        if isinstance(val, str) and val.strip():
            return val
    messages = raw.get("messages")
    if isinstance(messages, list) and messages:
        parts: List[str] = []
        for msg in messages:
            if not isinstance(msg, Mapping):
                continue
            role = str(msg.get("role", "user")).strip().lower()
            if role == "assistant":
                # Pre-baked assistant turns are not allowed as distillation targets;
                # Stage 6 strictly samples completions on-policy from Gorgon.
                raise ValueError(
                    "Prompt messages must not contain pre-baked 'assistant' completions; "
                    "Stage 6 self-distillation requires on-policy Gorgon rollouts only."
                )
            content = str(msg.get("content", ""))
            parts.append(f"<|im_start|>{role}\n{content}\n<|im_end|>\n")
        parts.append("<|im_start|>assistant\n")
        return "".join(parts)
    raise ValueError(
        f"Prompt record missing prompt/text/instruction/messages field: keys={sorted(raw.keys())}"
    )


def load_clean_prompts(
    path: Optional[Path | str],
    *,
    dataset_id: Optional[str] = None,
) -> List[RolloutPrompt]:
    """Load clean-license prompts from a JSONL file (or builtin clean prompts if `path` is None).

    Enforces `HARD_EXCLUDED_DATASETS` via `assert_dataset_allowed` and rejects any
    pre-baked external teacher completion fields.
    """
    if dataset_id:
        _assert_stage6_dataset_clean(dataset_id)
    if path is None:
        return builtin_clean_prompts()
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Prompt JSONL not found: {p}")
    prompts: List[RolloutPrompt] = []
    with p.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{p}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(raw, Mapping):
                raise ValueError(f"{p}:{line_no}: expected JSON object")
            _validate_clean_record(raw, dataset_id=dataset_id)
            text = _extract_prompt_text(raw)
            pid = str(
                raw.get("prompt_id")
                or raw.get("id")
                or raw.get("task_id")
                or f"prompt-{line_no:06d}"
            )
            src = str(raw.get("source_dataset") or raw.get("dataset") or dataset_id or p.name)
            prompts.append(
                RolloutPrompt(
                    prompt_id=pid,
                    text=text,
                    category=_infer_category(raw, text),
                    source_dataset=src,
                )
            )
    if not prompts:
        raise ValueError(f"Prompt file {p} contained zero valid prompt records")
    return prompts


def build_response_masked_record(
    *,
    prompt_id: str,
    category: str,
    prompt_ids: Sequence[int],
    completion_ids: Sequence[int],
    finish_reason: str,
    seed: int,
    source_dataset: str = "clean_builtin",
) -> Dict[str, Any]:
    """Build one SFT-compatible response-masked rollout record (`mask=0` prompt, `mask=1` completion)."""
    p_ids = [int(t) for t in prompt_ids]
    c_ids = [int(t) for t in completion_ids]
    if not p_ids:
        raise ValueError("prompt_ids must be non-empty")
    if not c_ids:
        raise ValueError("completion_ids must be non-empty")
    full = p_ids + c_ids
    input_ids = full[:-1]
    target_ids = full[1:]
    prompt_prefix_len = len(p_ids) - 1
    mask = [0] * prompt_prefix_len + [1] * len(c_ids)
    assert len(input_ids) == len(target_ids) == len(mask)
    return {
        "prompt_id": str(prompt_id),
        "category": str(category),
        "source_dataset": str(source_dataset),
        "prompt_ids": p_ids,
        "completion_ids": c_ids,
        "input_ids": input_ids,
        "target_ids": target_ids,
        "mask": mask,
        "finish_reason": str(finish_reason),
        "seed": int(seed),
        "on_policy": True,
    }


def _file_sha256(path: Optional[Path | str]) -> Optional[str]:
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _generate_in_process_group(
    model: Any,
    to_numpy: Callable[[Any], np.ndarray],
    prompt_ids: Sequence[int],
    *,
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    eos_ids: Sequence[int],
    seeds: Sequence[int],
) -> Tuple[List[List[int]], List[str]]:
    """Run deterministic in-process on-policy generation via portable `SessionStore` + `generate`."""
    store = SessionStore(model)
    completions: List[List[int]] = []
    finish_reasons: List[str] = []
    eos_set = {int(e) for e in eos_ids}
    top_k_arg = int(top_k) if top_k and top_k > 0 else None
    top_p_arg = float(top_p) if top_p and top_p < 1.0 else None

    for idx in range(group_size):
        sid = f"mtp-distill-{idx}"
        store.create(sid)
        rng = np.random.default_rng(int(seeds[idx]))

        def _sampler(logits: np.ndarray, _rng=rng) -> int:
            return portable_sample(
                logits,
                temperature=float(temperature),
                top_k=top_k_arg,
                top_p=top_p_arg,
                rng=_rng,
            )

        gen_ids = portable_generate(
            store,
            sid,
            prompt_ids,
            sampler=_sampler,
            to_numpy=to_numpy,
            max_new_tokens=int(max_new_tokens),
            eos_id=eos_set if eos_set else None,
            adaptive_reasoning=False,
        )
        store.remove(sid)
        reason = "eos" if (gen_ids and gen_ids[-1] in eos_set) else "length"
        completions.append([int(t) for t in gen_ids])
        finish_reasons.append(reason)
    return completions, finish_reasons


def collect_on_policy_rollouts(
    prompts: Sequence[RolloutPrompt],
    tokenizer: Any,
    out_path: Path | str,
    config: RolloutCollectorConfig,
    *,
    model: Any = None,
    to_numpy: Callable[[Any], np.ndarray] = np.asarray,
    rollout_client: Optional[RolloutClient] = None,
    rollout_server: Optional[str] = None,
    checkpoint_path: Optional[Path | str] = None,
    manifest_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Collect on-policy Gorgon rollouts until `total_completion_tokens >= config.target_tokens`.

    Supports either `rollout_client` / `rollout_server` (`gorgon-serve` `#608` offload)
    or in-process portable `model` generation. Atomically writes JSONL rollout shards
    and a companion `rollout_manifest.json` recording `on_policy: true`.
    """
    config.validate()
    if not prompts:
        raise ValueError("prompts must be non-empty")
    if rollout_client is None and rollout_server is not None:
        rollout_client = RolloutClient(rollout_server)
    if rollout_client is None and model is None:
        raise ValueError("collect_on_policy_rollouts requires either rollout_client/rollout_server or model")

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    m_path = Path(manifest_path) if manifest_path is not None else (out_file.parent / "rollout_manifest.json")

    eos_ids = list(config.eos_ids)
    if not eos_ids:
        tok_eos = getattr(tokenizer, "eos_token_id", None)
        if tok_eos is not None:
            eos_ids = [int(tok_eos)]

    encoded_prompts: List[Tuple[RolloutPrompt, List[int]]] = []
    for p in prompts:
        ids = [int(t) for t in tokenizer.encode(p.text)]
        if not ids:
            raise ValueError(f"Prompt {p.prompt_id!r} encoded to zero tokens")
        encoded_prompts.append((p, ids))

    total_records = 0
    category_counts: Dict[str, int] = {c: 0 for c in VALID_CATEGORIES}
    total_prompt_tokens = 0
    total_completion_tokens = 0
    sample_idx = 0
    round_idx = 0
    source_kind = "gorgon-serve" if rollout_client is not None else "in-process"

    fd, tmp_path = tempfile.mkstemp(dir=str(out_file.parent), prefix=".tmp-", suffix=".jsonl")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            while total_completion_tokens < config.target_tokens:
                prompt_obj, prompt_ids = encoded_prompts[round_idx % len(encoded_prompts)]
                seeds = [int(config.seed) + sample_idx + g for g in range(config.group_size)]
                if rollout_client is not None:
                    res = rollout_client.rollout_group(
                        prompt_ids,
                        group_size=config.group_size,
                        max_new_tokens=config.max_new_tokens,
                        temperature=config.temperature,
                        top_k=config.top_k,
                        top_p=config.top_p,
                        eos_ids=eos_ids,
                        seeds=seeds,
                        return_logprobs=False,
                        return_routing=False,
                    )
                    completions = res.completions
                    finish_reasons = res.finish_reasons
                else:
                    completions, finish_reasons = _generate_in_process_group(
                        model,
                        to_numpy,
                        prompt_ids,
                        group_size=config.group_size,
                        max_new_tokens=config.max_new_tokens,
                        temperature=config.temperature,
                        top_k=config.top_k,
                        top_p=config.top_p,
                        eos_ids=eos_ids,
                        seeds=seeds,
                    )

                any_emitted = False
                for comp_ids, reason, s in zip(completions, finish_reasons, seeds):
                    if not comp_ids:
                        continue
                    any_emitted = True
                    rec = build_response_masked_record(
                        prompt_id=f"{prompt_obj.prompt_id}#s{sample_idx}",
                        category=prompt_obj.category,
                        prompt_ids=prompt_ids,
                        completion_ids=comp_ids,
                        finish_reason=reason,
                        seed=s,
                        source_dataset=prompt_obj.source_dataset,
                    )
                    fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
                    total_records += 1
                    total_prompt_tokens += len(prompt_ids)
                    total_completion_tokens += len(comp_ids)
                    category_counts[prompt_obj.category] = category_counts.get(prompt_obj.category, 0) + 1
                    sample_idx += 1
                    if total_completion_tokens >= config.target_tokens:
                        break

                if not any_emitted:
                    raise RuntimeError("Rollout source produced an empty completion; cannot reach target_tokens")
                round_idx += 1

            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, str(out_file))
        _fsync_dir(str(out_file.parent))
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise

    manifest: Dict[str, Any] = {
        "stage": "stage6_mtp_self_distill",
        "on_policy": True,
        "source": source_kind,
        "rollout_server": rollout_client.endpoint if rollout_client is not None else None,
        "rollout_path": str(out_file),
        "checkpoint_path": str(checkpoint_path) if checkpoint_path is not None else None,
        "checkpoint_sha256": _file_sha256(checkpoint_path),
        "total_records": total_records,
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "target_tokens": config.target_tokens,
        "category_counts": category_counts,
        "sampling": asdict(config),
    }
    _atomic_write_text(str(m_path), json.dumps(manifest, indent=2))
    return manifest


def load_rollout_records(path: Path | str) -> List[Dict[str, Any]]:
    """Load response-masked rollout records from a Stage 6 JSONL shard."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Rollout JSONL not found: {p}")
    records: List[Dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{p}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(rec, dict):
                raise ValueError(f"{p}:{line_no}: expected JSON object")
            _validate_clean_record(rec)
            if rec.get("on_policy") is not True:
                raise ValueError(
                    f"{p}:{line_no}: record must explicitly set on_policy=True (got {rec.get('on_policy')!r})"
                )
            for req in ("input_ids", "target_ids", "mask"):
                if req not in rec or not isinstance(rec[req], list) or not rec[req]:
                    raise ValueError(f"{p}:{line_no}: missing or empty {req!r}")
            if not (len(rec["input_ids"]) == len(rec["target_ids"]) == len(rec["mask"])):
                raise ValueError(f"{p}:{line_no}: input_ids/target_ids/mask length mismatch")
            if sum(float(x) for x in rec["mask"]) <= 0.0:
                # Skip zero-completion rows safely rather than feeding empty-mask rows to training.
                continue
            records.append(rec)
    if not records:
        raise ValueError(f"Rollout shard {p} contained zero records")
    return records


def iter_distill_microbatches(
    records: Sequence[Mapping[str, Any]],
    *,
    batch_size: int,
    seq_len: int,
    seed: int = 0,
    pad_id: int = 0,
) -> Iterator[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Infinite deterministic iterator of `(inputs, targets, mask)` micro-batches.

    Pads or truncates each record to `seq_len` with `mask=0` on prompt and pad tokens
    and `mask=1` strictly on generated on-policy completion tokens.
    """
    if not records:
        raise ValueError("records must be non-empty")
    if batch_size < 1 or seq_len < 2:
        raise ValueError(f"batch_size ({batch_size}) >= 1 and seq_len ({seq_len}) >= 2 required")
    rng = np.random.default_rng(int(seed))
    n = len(records)
    order = rng.permutation(n)
    cursor = 0

    while True:
        inputs = np.full((batch_size, seq_len), int(pad_id), dtype=np.int32)
        targets = np.full((batch_size, seq_len), int(pad_id), dtype=np.int32)
        mask = np.zeros((batch_size, seq_len), dtype=np.float32)

        for b in range(batch_size):
            if cursor >= n:
                order = rng.permutation(n)
                cursor = 0
            rec = records[int(order[cursor])]
            cursor += 1
            in_ids = rec["input_ids"]
            tgt_ids = rec["target_ids"]
            m_vals = rec["mask"]
            if len(in_ids) > seq_len:
                # Tail-truncate so response completion tokens (mask=1) at the end of the
                # sequence are preserved rather than clipped off by long prompts.
                in_ids = in_ids[-seq_len:]
                tgt_ids = tgt_ids[-seq_len:]
                m_vals = m_vals[-seq_len:]
            L = len(in_ids)
            inputs[b, :L] = np.asarray(in_ids, dtype=np.int32)
            targets[b, :L] = np.asarray(tgt_ids, dtype=np.int32)
            mask[b, :L] = np.asarray(m_vals, dtype=np.float32)

        yield inputs, targets, mask


def _tensor_digest(arr: Any) -> str:
    np_arr = np.ascontiguousarray(np.asarray(arr))
    h = hashlib.sha256()
    h.update(str(np_arr.dtype).encode("utf-8"))
    h.update(b":")
    h.update(str(np_arr.shape).encode("utf-8"))
    h.update(b":")
    h.update(np_arr.tobytes())
    return h.hexdigest()


def snapshot_trunk_hashes(state_dict: Mapping[str, Any]) -> Dict[str, str]:
    """Compute exact SHA-256 digests for every non-`mtp_blocks.*` tensor (including `moe_route_bias.*`)."""
    return {
        k: _tensor_digest(v)
        for k, v in sorted(state_dict.items())
        if not k.startswith("mtp_blocks.")
    }


def verify_trunk_invariance(
    before_hashes: Mapping[str, str],
    after_state_dict: Mapping[str, Any],
) -> Dict[str, Any]:
    """Verify every trunk parameter and MoE routing bias is bit-identical after distillation.

    Raises `AssertionError` if any trunk key was added, removed, or modified by even 1 bit.
    """
    after_hashes = snapshot_trunk_hashes(after_state_dict)
    missing = sorted(set(before_hashes) - set(after_hashes))
    added = sorted(set(after_hashes) - set(before_hashes))
    changed = sorted(
        k for k in (set(before_hashes) & set(after_hashes))
        if before_hashes[k] != after_hashes[k]
    )
    if missing or added or changed:
        raise AssertionError(
            f"Trunk invariance violated: changed={changed[:8]}, missing={missing[:8]}, added={added[:8]}"
        )
    return {
        "verified": True,
        "trunk_tensor_count": len(after_hashes),
        "changed": [],
    }


def build_stage6_meta(
    *,
    mtp_depth: int,
    mtp_soft_kl_weight: float,
    mtp_ce_weight: Optional[float],
    mtp_loss_weight: float,
    rollout_tokens: int,
    steps: int,
    final_loss: float,
    trunk_invariance_verified: bool,
    detached_init: bool,
    source_checkpoint: Optional[str] = None,
) -> Dict[str, Any]:
    """Build durable `stage_meta` sidecar provenance for exported Stage 6 checkpoints."""
    return {
        "stage": "stage6_mtp_self_distill",
        "on_policy": True,
        "mtp_depth": int(mtp_depth),
        "mtp_soft_kl_weight": float(mtp_soft_kl_weight),
        "mtp_ce_weight": float(mtp_ce_weight) if mtp_ce_weight is not None else None,
        "mtp_loss_weight": float(mtp_loss_weight),
        "rollout_tokens": int(rollout_tokens),
        "steps": int(steps),
        "final_loss": float(final_loss),
        "trunk_invariance_verified": bool(trunk_invariance_verified),
        "detached_init": bool(detached_init),
        "source_checkpoint": source_checkpoint,
    }

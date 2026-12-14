"""Circular reasoning loop detector, trajectory quality scorer, and DPO/RFT dataset builder (#435).

Portable (above the hardware seam — zero `mlx`, `torch`, `bitsandbytes`, or `src.lsp` imports;
registered in `tests/test_import_guard.py::PORTABLE_MODULES`).

Provides:
1. `LoopDetectionResult` & `detect_circular_reasoning_loop()`: deterministic detection of
   repeated reasoning sentences, repeated n-gram cycles, oscillating reconsideration markers,
   and repeated identical `<tool_call>` invocations inside `<think>...</think>` and multi-turn
   agent dialogues.
2. `TrajectoryQualityScore` & `score_code_trajectory()`: scores candidate code & multi-turn
   reasoning trajectories on functional test pass, syntactic cleanliness (Python `ast.parse`
   via `analyze_python_static_diagnostics` + pure-stdlib TypeScript structural syntax check),
   typing cleanliness, conciseness/non-redundancy, and zero circular loops.
3. `filter_rejection_sampling_trajectories()`: filters verified passing, syntactically clean,
   well-typed, loop-free, concise trajectories for Rejection Sampling Fine-Tuning (RFT) with
   detailed rejection telemetry.
4. `build_dpo_preference_pairs()`: pairs highest-ranked clean concise passing traces (`chosen`)
   against verbose/redundant, weakly-typed, or circular-loop traces (`rejected`) with
   clean-license provenance checked via `assert_dataset_allowed()`.
5. `write_mvp_dpo_and_rft_datasets()`: renders ChatML response-masked `train.jsonl` / `val.jsonl`
   using `src/data/chat_template.py::response_spans` (preserving `CHAT_EOS = "<|im_end|>"`),
   dropping over-length records rather than truncating, directly consumable by `DPOLoader`
   (`scripts/dpo.py`) and `SFTLoader` (`scripts/sft.py --corpus-form generic`).
"""

from __future__ import annotations

import ast
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from .chat_template import CHAT_EOS, response_spans
from .corpus_registry import assert_dataset_allowed

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>(.*)$", re.DOTALL | re.IGNORECASE)
_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL | re.IGNORECASE)
_FENCED_CODE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
_CHATML_TURN_RE = re.compile(
    r"<\|im_start\|>(system|user|assistant)\n(.*?)<\|im_end\|>", re.DOTALL
)
_WORD_RE = re.compile(r"[a-z0-9_']+")
_SENTENCE_SPLIT_RE = re.compile(r"(?:[.!?]+(?:\s+|$)|\n+)")

_OSCILLATION_PATTERNS: Tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, re.IGNORECASE)
    for pat in (
        r"\bwait,\s+let\s+me\s+(?:reconsider|rethink|re-?check|check\s+again)\b",
        r"\bactually,\s+let\s+me\s+(?:check|re-?check|reconsider|rethink)\b",
        r"\bhold\s+on,\s+let(?:'s|\s+us)\s+(?:re-?check|reconsider|go\s+back)\b",
        r"\bwait,\s+(?:no,\s+)?actually\b",
        r"\blet\s+me\s+rethink\s+this\s+again\b",
        r"\bon\s+second\s+thought\b",
        r"\bactually,\s+(?:no,\s+)?wait\b",
    )
)

_ESCAPE_HATCH_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("type_ignore", re.compile(r"#\s*type:\s*ignore\b", re.IGNORECASE)),
    ("ts_ignore", re.compile(r"@ts-ignore\b", re.IGNORECASE)),
    ("ts_expect_error", re.compile(r"@ts-expect-error\b", re.IGNORECASE)),
    ("as_any", re.compile(r"\bas\s+any\b")),
    ("colon_Any", re.compile(r":\s*Any\b")),
    ("colon_any", re.compile(r":\s*any\b")),
)

_PY_TYPE_HINT_RE = re.compile(
    r"(?:def\s+\w+\s*\([^)]*:\s*[A-Za-z_][\w\[\],\s|]*\)|->\s*[A-Za-z_][\w\[\],\s|]*\s*:)"
)
_TS_TYPE_HINT_RE = re.compile(
    r"(?:\(\s*[^)]*:\s*(?:number|string|boolean|void|unknown|never|Record|Array|[A-Z]\w*)\b"
    r"|\)\s*:\s*(?:number|string|boolean|void|unknown|never|Record|Array|[A-Z]\w*)\b)"
)
_REDUNDANT_VAR_RE = re.compile(
    r"^\s*(?:(?:const|let|var)\s+)?(?:temp|tmp|intermediate|unused|dummy|result_value|final_result)\w*\s*="
)


@dataclass(frozen=True)
class LoopDetectionResult:
    """Deterministic circular reasoning loop detection result."""

    has_loop: bool
    reasons: Tuple[str, ...]
    repeated_sentences: int
    repeated_ngrams: int
    oscillation_hits: int
    repeated_tool_calls: int
    matched_patterns: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "has_loop": self.has_loop,
            "reasons": list(self.reasons),
            "repeated_sentences": self.repeated_sentences,
            "repeated_ngrams": self.repeated_ngrams,
            "oscillation_hits": self.oscillation_hits,
            "repeated_tool_calls": self.repeated_tool_calls,
            "matched_patterns": list(self.matched_patterns),
        }


def _normalize_sentence(sentence: str) -> str:
    words = _WORD_RE.findall(sentence.lower())
    return " ".join(words)


def _canonicalize_tool_call(raw: str) -> str:
    stripped = raw.strip()
    if not stripped:
        return ""
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            name = parsed.get("name")
            args = parsed.get("arguments", parsed.get("args"))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except (json.JSONDecodeError, TypeError, ValueError):
                    pass
            if name is not None:
                return json.dumps({"name": name, "arguments": args}, sort_keys=True)
        return json.dumps(parsed, sort_keys=True)
    except (json.JSONDecodeError, TypeError, ValueError):
        return " ".join(stripped.split())


def detect_circular_reasoning_loop(
    text: str,
    *,
    max_repeated_sentences: int = 2,
    min_ngram_words: int = 6,
    max_repeat_count: int = 3,
    max_repeated_tool_calls: int = 2,
) -> LoopDetectionResult:
    """Detect circular reasoning loops in `<think>...</think>` blocks and multi-turn dialogues.

    Checks four deterministic failure mechanisms:
      1. Repeated normalized sentences (`>= 4` words) occurring `>= max_repeated_sentences` times.
      2. Repeated n-gram cycles (`min_ngram_words` words) occurring `>= max_repeat_count` times.
      3. Oscillating reconsideration markers (`>= 2` hits).
      4. Repeated identical `<tool_call>...</tool_call>` payloads (`>= max_repeated_tool_calls`).
    """
    if max_repeated_sentences < 2:
        raise ValueError(f"max_repeated_sentences must be >= 2, got {max_repeated_sentences}")
    if min_ngram_words < 1:
        raise ValueError(f"min_ngram_words must be >= 1, got {min_ngram_words}")
    if max_repeat_count < 2:
        raise ValueError(f"max_repeat_count must be >= 2, got {max_repeat_count}")
    if max_repeated_tool_calls < 2:
        raise ValueError(f"max_repeated_tool_calls must be >= 2, got {max_repeated_tool_calls}")

    if not text or not text.strip():
        return LoopDetectionResult(
            has_loop=False,
            reasons=(),
            repeated_sentences=0,
            repeated_ngrams=0,
            oscillation_hits=0,
            repeated_tool_calls=0,
            matched_patterns=(),
        )

    think_blocks = list(_THINK_BLOCK_RE.findall(text))
    remainder = _THINK_BLOCK_RE.sub("", text)
    unclosed = _UNCLOSED_THINK_RE.search(remainder)
    if unclosed:
        think_blocks.append(unclosed.group(1))
        remainder = remainder[: unclosed.start()]

    remainder_prose = _TOOL_CALL_RE.sub("", remainder)
    remainder_prose = _FENCED_CODE_BLOCK_RE.sub("", remainder_prose)

    corpus_parts = [part for part in think_blocks if part.strip()]
    if remainder_prose.strip():
        corpus_parts.append(remainder_prose)
    reasoning_corpus = "\n".join(corpus_parts)

    reasons: List[str] = []
    matched: List[str] = []

    # 1. Repeated normalized sentences (>= 4 words)
    sent_counts: Counter[str] = Counter()
    for chunk in _SENTENCE_SPLIT_RE.split(reasoning_corpus):
        norm = _normalize_sentence(chunk)
        if len(norm.split()) >= 4:
            sent_counts[norm] += 1
    repeated_sent_items = [
        (s, c) for s, c in sent_counts.items() if c >= max_repeated_sentences
    ]
    repeated_sentences = sum(c - 1 for _, c in repeated_sent_items)
    if repeated_sent_items:
        reasons.append("repeated_sentences")
        matched.append(repeated_sent_items[0][0])

    # 2. Repeated n-gram cycles
    words = _WORD_RE.findall(reasoning_corpus.lower())
    repeated_ngrams = 0
    if len(words) >= min_ngram_words:
        ngram_counts: Counter[Tuple[str, ...]] = Counter()
        for i in range(len(words) - min_ngram_words + 1):
            ngram_counts[tuple(words[i : i + min_ngram_words])] += 1
        repeated_ngram_items = [
            (ng, c) for ng, c in ngram_counts.items() if c >= max_repeat_count
        ]
        repeated_ngrams = len(repeated_ngram_items)
        if repeated_ngram_items:
            reasons.append("repeated_ngrams")
            matched.append(" ".join(repeated_ngram_items[0][0]))

    # 3. Oscillating reconsideration markers
    oscillation_hits = 0
    for pat in _OSCILLATION_PATTERNS:
        hits = pat.findall(reasoning_corpus)
        oscillation_hits += len(hits)
    if oscillation_hits >= 2:
        reasons.append("oscillating_reconsideration")
        matched.append(f"oscillation_hits={oscillation_hits}")

    # 4. Repeated identical <tool_call> invocations across full multi-turn text
    tool_calls = _TOOL_CALL_RE.findall(text)
    tc_counts: Counter[str] = Counter()
    for raw_tc in tool_calls:
        canon = _canonicalize_tool_call(raw_tc)
        if canon:
            tc_counts[canon] += 1
    repeated_tc_items = [
        (tc, c) for tc, c in tc_counts.items() if c >= max_repeated_tool_calls
    ]
    repeated_tool_calls = sum(c - 1 for _, c in repeated_tc_items)
    if repeated_tc_items:
        reasons.append("repeated_tool_calls")
        matched.append(repeated_tc_items[0][0])

    return LoopDetectionResult(
        has_loop=bool(reasons),
        reasons=tuple(reasons),
        repeated_sentences=repeated_sentences,
        repeated_ngrams=repeated_ngrams,
        oscillation_hits=oscillation_hits,
        repeated_tool_calls=repeated_tool_calls,
        matched_patterns=tuple(matched),
    )


def _strip_code_fences(text: str, *, preserve_indent: bool = False) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        body = "\n".join(lines)
        return body if preserve_indent else body.strip()
    return text if preserve_indent else stripped


def _collect_local_defined_names(tree: ast.AST) -> Set[str]:
    names: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
    return names


def _analyze_python_static_diagnostics(
    code: str,
    *,
    allowed_imports: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Pure-stdlib Python AST syntax + stdlib/allowed-import check (no `src.lsp` import)."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError) as exc:
        msg = exc.msg if isinstance(exc, SyntaxError) else str(exc)
        lineno = exc.lineno if isinstance(exc, SyntaxError) else None
        return {
            "n_syntax": 1,
            "n_hallucinated_imports": 0,
            "hallucinated_modules": [],
            "syntax_error": f"{msg} (line {lineno})",
        }

    stdlib = getattr(sys, "stdlib_module_names", frozenset())
    allowed: Set[str] = set(stdlib) | {"__future__"} | _collect_local_defined_names(tree)
    if allowed_imports:
        for mod in allowed_imports:
            if mod:
                allowed.add(str(mod).strip().split(".")[0])

    hallucinated: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top and top not in allowed:
                    hallucinated.append(top)
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                continue
            if node.module:
                top = node.module.split(".")[0]
                if top and top not in allowed:
                    hallucinated.append(top)

    return {
        "n_syntax": 0,
        "n_hallucinated_imports": len(hallucinated),
        "hallucinated_modules": hallucinated,
        "syntax_error": None,
    }


def _check_typescript_syntax_errors(code: str) -> int:
    """Pure-stdlib structural syntax check for TypeScript/JavaScript (zero `src.lsp`).

    Detects unclosed string literals, unbalanced delimiters (`()`, `{}`, `[]`),
    and obvious invalid syntax tokens (e.g. `return (` followed by `}` or empty `= ;`).
    """
    stack: List[str] = []
    pairs = {"(": ")", "{": "}", "[": "]"}
    closing = {")": "(", "}": "{", "]": "["}
    errors = 0
    i = 0
    n = len(code)
    in_single = False
    in_double = False
    in_template = False
    in_line_comment = False
    in_block_comment = False

    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue
        if in_single:
            if ch == "\\":
                i += 2
                continue
            if ch == "'":
                in_single = False
            elif ch == "\n":
                errors += 1
                in_single = False
            i += 1
            continue
        if in_double:
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                in_double = False
            elif ch == "\n":
                errors += 1
                in_double = False
            i += 1
            continue
        if in_template:
            if ch == "\\":
                i += 2
                continue
            if ch == "`":
                in_template = False
            i += 1
            continue

        if ch == "/" and nxt == "/":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        if ch == "'":
            in_single = True
            i += 1
            continue
        if ch == '"':
            in_double = True
            i += 1
            continue
        if ch == "`":
            in_template = True
            i += 1
            continue

        if ch in pairs:
            stack.append(ch)
        elif ch in closing:
            if not stack or stack[-1] != closing[ch]:
                errors += 1
            else:
                stack.pop()
        i += 1

    if in_single or in_double or in_template or in_block_comment:
        errors += 1
    errors += len(stack)
    if re.search(r"=\s*;", code):
        errors += 1
    return errors


def _combine_prompt_and_completion(prompt: str, completion: str) -> str:
    clean_comp = _strip_code_fences(completion)
    if not prompt:
        return clean_comp
    stripped_prompt = prompt.rstrip()
    if "<|im_start|>" in stripped_prompt:
        return clean_comp
    # If prompt is a function header/signature and completion is the body, stitch them.
    if (
        stripped_prompt.endswith((":", "{"))
        and not clean_comp.lstrip().startswith(("def ", "class ", "export ", "function "))
    ):
        body = _strip_code_fences(completion, preserve_indent=True)
        return f"{prompt}{body}"
    return clean_comp


@dataclass(frozen=True)
class TrajectoryQualityScore:
    """Composite quality score for a code or multi-turn reasoning trajectory."""

    quality_score: float
    test_passed: bool
    syntax_clean: bool
    syntax_errors: int
    hallucinated_imports: int
    typing_score: float
    conciseness_score: float
    has_circular_loop: bool
    loop_result: LoopDetectionResult
    char_count: int
    line_count: int
    escape_hatches: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "quality_score": self.quality_score,
            "test_passed": self.test_passed,
            "syntax_clean": self.syntax_clean,
            "syntax_errors": self.syntax_errors,
            "hallucinated_imports": self.hallucinated_imports,
            "typing_score": self.typing_score,
            "conciseness_score": self.conciseness_score,
            "has_circular_loop": self.has_circular_loop,
            "loop_result": self.loop_result.to_dict(),
            "char_count": self.char_count,
            "line_count": self.line_count,
            "escape_hatches": list(self.escape_hatches),
        }


def score_code_trajectory(
    completion: str,
    *,
    prompt: str = "",
    language: str = "python",
    test_passed: bool = True,
    allowed_imports: Sequence[str] = (),
    is_dialogue: bool = False,
    reference_chars: Optional[int] = None,
) -> TrajectoryQualityScore:
    """Score a code or multi-turn reasoning trajectory for RFT filtering and DPO pairing.

    Guarantees strict preference ordering:
      concise_clean_typed_passing > verbose_or_weakly_typed_passing > looping_or_syntax_error_or_failing
    """
    loop_result = detect_circular_reasoning_loop(completion)
    lang = (language or "python").lower().strip()
    char_count = len(completion.strip())
    lines = [ln for ln in completion.splitlines() if ln.strip()]
    line_count = len(lines)

    # Escape hatches & weak typing
    escape_hatches: List[str] = []
    for name, pat in _ESCAPE_HATCH_PATTERNS:
        if pat.search(completion):
            escape_hatches.append(name)

    syntax_errors = 0
    hallucinated_imports = 0
    full_code = _combine_prompt_and_completion(prompt, completion)

    if not is_dialogue:
        if lang in ("typescript", "ts", "javascript", "js"):
            syntax_errors = _check_typescript_syntax_errors(full_code)
        else:
            diag = _analyze_python_static_diagnostics(
                full_code, allowed_imports=allowed_imports
            )
            syntax_errors = int(diag["n_syntax"])
            hallucinated_imports = int(diag["n_hallucinated_imports"])

    syntax_clean = syntax_errors == 0 and hallucinated_imports == 0

    # Typing score in [0.0, 1.0]
    if is_dialogue:
        typing_score = 1.0
    else:
        if lang in ("typescript", "ts", "javascript", "js"):
            has_types = bool(_TS_TYPE_HINT_RE.search(full_code))
        else:
            has_types = bool(_PY_TYPE_HINT_RE.search(full_code))
        typing_score = 1.0 if has_types else 0.5
    if escape_hatches:
        typing_score = max(0.0, typing_score - 0.45 * len(escape_hatches))

    # Conciseness score in (0.0, 1.0]
    target_chars = (
        float(reference_chars)
        if reference_chars is not None and reference_chars > 0
        else (220.0 if is_dialogue else 160.0)
    )
    length_ratio = max(1.0, char_count / target_chars) if char_count > 0 else 2.5
    comment_lines = sum(
        1 for ln in lines if ln.lstrip().startswith(("#", "//", "/*", "*"))
    )
    redundant_vars = sum(1 for ln in lines if _REDUNDANT_VAR_RE.match(ln))
    conciseness_score = 1.0 / (
        1.0
        + 0.55 * (length_ratio - 1.0)
        + 0.12 * comment_lines
        + 0.15 * redundant_vars
    )

    base = 1.0 if test_passed else -1.0
    syntax_penalty = 0.5 * (syntax_errors + hallucinated_imports)
    loop_penalty = 1.0 if loop_result.has_loop else 0.0
    hatch_penalty = 0.25 * len(escape_hatches)

    quality_score = (
        base
        - syntax_penalty
        - loop_penalty
        - hatch_penalty
        + 0.35 * typing_score
        + 0.45 * conciseness_score
    )

    return TrajectoryQualityScore(
        quality_score=float(quality_score),
        test_passed=bool(test_passed),
        syntax_clean=syntax_clean,
        syntax_errors=syntax_errors,
        hallucinated_imports=hallucinated_imports,
        typing_score=float(typing_score),
        conciseness_score=float(conciseness_score),
        has_circular_loop=loop_result.has_loop,
        loop_result=loop_result,
        char_count=char_count,
        line_count=line_count,
        escape_hatches=tuple(escape_hatches),
    )


def _trajectory_messages(rec: Mapping[str, Any]) -> List[Dict[str, str]]:
    """Build ChatML message list for a trajectory record."""
    prompt_msgs = rec.get("prompt_messages")
    completion = str(rec.get("completion") or "")
    if isinstance(prompt_msgs, (list, tuple)) and prompt_msgs:
        msgs = [
            {"role": str(m["role"]), "content": str(m["content"])}
            for m in prompt_msgs
            if isinstance(m, Mapping) and m.get("role") and m.get("content") is not None
        ]
        if completion.strip():
            msgs.append({"role": "assistant", "content": completion})
        return msgs
    prompt = str(rec.get("prompt") or "")
    system = rec.get("system_prompt")
    if "<|im_start|>" in prompt:
        parsed_turns = [
            {"role": role, "content": content}
            for role, content in _CHATML_TURN_RE.findall(prompt)
        ]
        if parsed_turns:
            msgs = []
            if system and not any(m["role"] == "system" for m in parsed_turns):
                msgs.append({"role": "system", "content": str(system)})
            msgs.extend(parsed_turns)
            if completion.strip():
                msgs.append({"role": "assistant", "content": completion})
            return msgs
    msgs = []
    if system:
        msgs.append({"role": "system", "content": str(system)})
    msgs.append({"role": "user", "content": prompt})
    msgs.append({"role": "assistant", "content": completion})
    return msgs


def _score_trajectory_record(rec: Mapping[str, Any]) -> TrajectoryQualityScore:
    return score_code_trajectory(
        str(rec.get("completion") or ""),
        prompt=str(rec.get("prompt") or ""),
        language=str(rec.get("language") or "python"),
        test_passed=bool(rec.get("test_passed", True)),
        allowed_imports=tuple(rec.get("allowed_imports") or ()),
        is_dialogue=bool(rec.get("is_dialogue", False)),
        reference_chars=rec.get("reference_chars"),
    )


def _group_trajectories(
    trajectories: Iterable[Mapping[str, Any]],
    *,
    default_source: str,
) -> Dict[str, List[Mapping[str, Any]]]:
    assert_dataset_allowed(default_source)
    groups: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for idx, rec in enumerate(trajectories):
        rec_source = str(rec.get("source") or default_source)
        assert_dataset_allowed(rec_source)
        key = str(rec.get("task_id") or rec.get("prompt") or f"task_{idx}")
        groups[key].append(rec)
    return groups


def _summarize_licenses(records: Sequence[Mapping[str, Any]], *, default: str = "cc0") -> str:
    """Derive summary license string from kept records (sorted comma-joined if multiple)."""
    licenses = sorted(
        {
            str(rec.get("license")).strip()
            for rec in records
            if rec.get("license") is not None and str(rec.get("license")).strip()
        }
    )
    if not licenses:
        return default
    return licenses[0] if len(licenses) == 1 else ",".join(licenses)


def filter_rejection_sampling_trajectories(
    trajectories: Iterable[Mapping[str, Any]],
    *,
    require_tests_passed: bool = True,
    require_no_loops: bool = True,
    require_syntax_clean: bool = True,
    min_quality_score: float = 1.2,
    max_chars: Optional[int] = None,
    max_per_prompt: int = 1,
    source: str = "gorgon-cc0-mvp-trajectories",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Filter candidate trajectories for Rejection Sampling Fine-Tuning (RFT).

    Retains only verified, syntactically clean, loop-free, concise top-`max_per_prompt`
    trajectories per task and returns `(kept_records, telemetry)`.
    """
    if max_per_prompt < 1:
        raise ValueError(f"max_per_prompt must be >= 1, got {max_per_prompt}")

    groups = _group_trajectories(trajectories, default_source=source)

    n_total = 0
    n_kept = 0
    n_rejected_failed_tests = 0
    n_rejected_loop = 0
    n_rejected_syntax = 0
    n_rejected_verbose_or_low_quality = 0
    kept_records: List[Dict[str, Any]] = []

    for task_id, candidates in groups.items():
        eligible: List[Tuple[TrajectoryQualityScore, Mapping[str, Any]]] = []
        for rec in candidates:
            n_total += 1
            score = _score_trajectory_record(rec)
            if require_tests_passed and not score.test_passed:
                n_rejected_failed_tests += 1
                continue
            if require_no_loops and score.has_circular_loop:
                n_rejected_loop += 1
                continue
            if require_syntax_clean and not score.syntax_clean:
                n_rejected_syntax += 1
                continue
            if score.char_count == 0 or score.quality_score < min_quality_score or (
                max_chars is not None and score.char_count > max_chars
            ):
                n_rejected_verbose_or_low_quality += 1
                continue
            eligible.append((score, rec))

        eligible.sort(
            key=lambda item: (item[0].quality_score, -item[0].char_count),
            reverse=True,
        )
        selected = eligible[:max_per_prompt]
        n_rejected_verbose_or_low_quality += max(0, len(eligible) - len(selected))

        for score, rec in selected:
            n_kept += 1
            kept_records.append(
                {
                    "task_id": task_id,
                    "messages": _trajectory_messages(rec),
                    "quality_score": score.quality_score,
                    "char_count": score.char_count,
                    "license": str(rec.get("license") or "cc0"),
                    "source": str(rec.get("source") or source),
                }
            )

    telemetry = {
        "n_total": n_total,
        "n_kept": n_kept,
        "n_rejected_failed_tests": n_rejected_failed_tests,
        "n_rejected_loop": n_rejected_loop,
        "n_rejected_syntax": n_rejected_syntax,
        "n_rejected_verbose_or_low_quality": n_rejected_verbose_or_low_quality,
        "source": source,
        "license": _summarize_licenses(kept_records),
    }
    return kept_records, telemetry


def build_dpo_preference_pairs(
    trajectories: Iterable[Mapping[str, Any]],
    *,
    min_score_margin: float = 0.05,
    source: str = "gorgon-cc0-mvp-trajectories",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build clean-license DPO `(chosen, rejected)` preference pairs from grouped trajectories.

    For each prompt/task group, selects the highest-scoring verified (`test_passed=True`,
    `syntax_clean=True`, `has_circular_loop=False`) trajectory as `chosen` and the lowest-scoring
    contrasting trajectory as `rejected` whenever `chosen.quality_score - rejected.quality_score
    >= min_score_margin` and completion text differs.
    """
    groups = _group_trajectories(trajectories, default_source=source)

    pairs: List[Dict[str, Any]] = []
    n_groups = len(groups)
    n_skipped_no_clean = 0
    n_skipped_margin = 0

    for task_id, candidates in groups.items():
        scored = [(_score_trajectory_record(rec), rec) for rec in candidates]
        verified_clean = [
            item
            for item in scored
            if item[0].test_passed
            and item[0].syntax_clean
            and not item[0].has_circular_loop
            and item[0].char_count > 0
        ]
        if not verified_clean:
            n_skipped_no_clean += 1
            continue

        verified_clean.sort(
            key=lambda item: (item[0].quality_score, -item[0].char_count),
            reverse=True,
        )
        chosen_score, chosen_rec = verified_clean[0]
        chosen_text = str(chosen_rec.get("completion") or "").strip()

        contrasting = [
            item
            for item in scored
            if item[0].char_count > 0
            and str(item[1].get("completion") or "").strip() != chosen_text
        ]
        if not contrasting:
            n_skipped_margin += 1
            continue

        contrasting.sort(
            key=lambda item: (item[0].quality_score, -item[0].char_count)
        )
        rejected_score, rejected_rec = contrasting[0]
        margin = chosen_score.quality_score - rejected_score.quality_score
        if margin < min_score_margin:
            n_skipped_margin += 1
            continue

        pairs.append(
            {
                "task_id": task_id,
                "chosen_messages": _trajectory_messages(chosen_rec),
                "rejected_messages": _trajectory_messages(rejected_rec),
                "chosen_score": chosen_score.quality_score,
                "rejected_score": rejected_score.quality_score,
                "score_margin": float(margin),
                "chosen_chars": chosen_score.char_count,
                "rejected_chars": rejected_score.char_count,
                "rejected_has_loop": rejected_score.has_circular_loop,
                "license": str(chosen_rec.get("license") or "cc0"),
                "source": str(chosen_rec.get("source") or source),
            }
        )

    stats = {
        "n_groups": n_groups,
        "n_pairs": len(pairs),
        "n_skipped_no_clean": n_skipped_no_clean,
        "n_skipped_margin": n_skipped_margin,
        "source": source,
        "license": _summarize_licenses(pairs),
    }
    return pairs, stats


def _chatml_sft_record(
    messages: List[Dict[str, str]],
    tokenizer: Any,
    max_seq_len: Optional[int],
) -> Optional[Dict[str, Any]]:
    """Render ChatML messages into a response-masked `(input_ids, target_ids, loss_mask)` record.

    Uses `chat_template.response_spans` so `loss_mask == 1` covers strictly assistant response
    tokens plus their trailing `CHAT_EOS` (`<|im_end|>`). Drops over-length records (never
    truncates).
    """
    if not messages or messages[-1].get("role") != "assistant":
        return None
    full_ids, spans = response_spans(messages, tokenizer)
    if not spans or len(full_ids) < 2:
        return None
    if max_seq_len is not None and len(full_ids) - 1 > max_seq_len:
        return None

    vocab = getattr(tokenizer, "vocab_size", None)
    if vocab is not None and max(full_ids) >= vocab:
        raise ValueError(
            f"token id {max(full_ids)} >= tokenizer vocab_size {vocab} — wrong tokenizer?"
        )

    mask = [0] * (len(full_ids) - 1)
    for start, end in spans:
        for j in range(max(0, start - 1), min(end - 1, len(mask))):
            mask[j] = 1
    if not any(mask):
        return None
    return {
        "input_ids": list(full_ids[:-1]),
        "target_ids": list(full_ids[1:]),
        "loss_mask": mask,
    }


def _split_train_val(
    items: Sequence[Dict[str, Any]],
    *,
    val_frac: float,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    n = len(items)
    if n == 0:
        return [], []
    rng = np.random.default_rng(seed)
    order = rng.permutation(n).tolist()
    if n == 1:
        return [items[order[0]]], [items[order[0]]]
    n_val = max(1, min(n - 1, int(round(n * val_frac))))
    val_idx = order[:n_val]
    train_idx = order[n_val:]
    return [items[i] for i in train_idx], [items[i] for i in val_idx]


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def write_mvp_dpo_and_rft_datasets(
    trajectories: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    dpo_out_dir: Path,
    rft_out_dir: Path,
    max_seq_len: int = 2048,
    val_frac: float = 0.2,
    seed: int = 0,
    min_score_margin: float = 0.05,
    min_quality_score: float = 1.2,
    max_chars: Optional[int] = None,
    max_per_prompt: int = 1,
    source: str = "gorgon-cc0-mvp-trajectories",
) -> Dict[str, Any]:
    """Build and write ChatML response-masked DPO and RFT train/val JSONL datasets + manifests."""
    if max_seq_len <= 0:
        raise ValueError(f"max_seq_len must be > 0, got {max_seq_len}")
    if not (0.0 < val_frac < 1.0):
        raise ValueError(f"val_frac must be in (0, 1), got {val_frac}")

    traj_list = list(trajectories)
    pairs, pair_stats = build_dpo_preference_pairs(
        traj_list,
        min_score_margin=min_score_margin,
        source=source,
    )
    rft_kept, rft_telemetry = filter_rejection_sampling_trajectories(
        traj_list,
        min_quality_score=min_quality_score,
        max_chars=max_chars,
        max_per_prompt=max_per_prompt,
        source=source,
    )

    dpo_records: List[Dict[str, Any]] = []
    dpo_kept_pairs: List[Dict[str, Any]] = []
    dpo_dropped_over_len = 0
    for pair in pairs:
        c = _chatml_sft_record(pair["chosen_messages"], tokenizer, max_seq_len)
        r = _chatml_sft_record(pair["rejected_messages"], tokenizer, max_seq_len)
        if c is None or r is None:
            dpo_dropped_over_len += 1
            continue
        dpo_kept_pairs.append(pair)
        dpo_records.append(
            {
                "chosen_input_ids": c["input_ids"],
                "chosen_target_ids": c["target_ids"],
                "chosen_mask": c["loss_mask"],
                "rejected_input_ids": r["input_ids"],
                "rejected_target_ids": r["target_ids"],
                "rejected_mask": r["loss_mask"],
            }
        )

    rft_records: List[Dict[str, Any]] = []
    rft_kept_written: List[Dict[str, Any]] = []
    rft_dropped_over_len = 0
    for rec in rft_kept:
        item = _chatml_sft_record(rec["messages"], tokenizer, max_seq_len)
        if item is None:
            rft_dropped_over_len += 1
            continue
        rft_kept_written.append(rec)
        rft_records.append(item)

    dpo_train, dpo_val = _split_train_val(dpo_records, val_frac=val_frac, seed=seed)
    rft_train, rft_val = _split_train_val(rft_records, val_frac=val_frac, seed=seed)

    dpo_out = Path(dpo_out_dir)
    rft_out = Path(rft_out_dir)
    _write_jsonl(dpo_out / "train.jsonl", dpo_train)
    _write_jsonl(dpo_out / "val.jsonl", dpo_val)
    _write_jsonl(rft_out / "train.jsonl", rft_train)
    _write_jsonl(rft_out / "val.jsonl", rft_val)

    dpo_manifest = {
        "format": "dpo_jsonl",
        "template": "qwen-chatml",
        "chat_eos": CHAT_EOS,
        "source": source,
        "license": _summarize_licenses(dpo_kept_pairs),
        "max_seq_len": max_seq_len,
        "seed": seed,
        "val_frac": val_frac,
        "n_train": len(dpo_train),
        "n_val": len(dpo_val),
        "n_dropped_over_len": dpo_dropped_over_len,
        "pair_stats": pair_stats,
    }
    rft_manifest = {
        "format": "sft_jsonl",
        "template": "qwen-chatml",
        "chat_eos": CHAT_EOS,
        "source": source,
        "license": _summarize_licenses(rft_kept_written),
        "max_seq_len": max_seq_len,
        "seed": seed,
        "val_frac": val_frac,
        "n_train": len(rft_train),
        "n_val": len(rft_val),
        "n_dropped_over_len": rft_dropped_over_len,
        "rft_telemetry": rft_telemetry,
    }
    (dpo_out / "manifest.json").write_text(
        json.dumps(dpo_manifest, indent=2), encoding="utf-8"
    )
    (rft_out / "manifest.json").write_text(
        json.dumps(rft_manifest, indent=2), encoding="utf-8"
    )

    return {
        "dpo_out_dir": str(dpo_out),
        "rft_out_dir": str(rft_out),
        "dpo": dpo_manifest,
        "rft": rft_manifest,
    }

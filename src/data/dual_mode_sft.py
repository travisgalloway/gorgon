"""Build the clean-license **dual-mode SFT corpus** for POC Small MoE fine-tuning (#424).

Combines two complementary code-model skills under one response-masked ChatML + FIM schema:

1. **Direct-mode FIM completions (`direct_fim`)**:
   Inline fill-in-the-middle prompts (`<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>`)
   paired with direct middle completions terminated by `<|im_end|>`, with `loss_mask == 1` strictly
   on the middle completion + `<|im_end|>` and strictly zero `<think>` / `</think>` tokens.
2. **Multi-turn instruction refactoring, bugfixing, and code generation (`reasoning` / `direct_chat`)**:
   Strict Qwen ChatML (`<|im_start|>` / `<|im_end|>`) conversations using
   `chat_template.SYSTEM_PROMPT_REASONING` with balanced `<think>...</think>` chain-of-thought
   traces before the final answer/code on complex refactors & bugfixes, and
   `chat_template.SYSTEM_PROMPT_DIRECT` without `<think>` tokens on direct codegen prompts.

Writes the canonical `shared/sft/` two-artifact layout consumed by `scripts/sft.py --corpus-form dual_mode`:

    <out_root>/sft/
        cleaned/dual_mode/records.jsonl
        tokenized/<tok>-<k>/dual_mode.jsonl
        tokenized/<tok>-<k>/dual_mode-manifest.json

ABOVE THE SEAM — strictly portable (no `mlx`, `torch`, or `bitsandbytes`). Offline path:
checked-in CC0 `handauthored` dual-mode fixtures + `--byte-fallback`.

CLI:
    python -m src.data.dual_mode_sft --sources handauthored --byte-fallback --out-root /tmp/shared
    python -m src.data.dual_mode_sft --sources handauthored code mot --tokenizer m12 --seq-len 2048
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from . import chat_template, storage
from .chat_template import (
    CHAT_EOS,
    FIM_MIDDLE,
    FIM_PREFIX,
    FIM_SUFFIX,
    IM_END,
    IM_START,
    MODE_DIRECT,
    MODE_REASONING,
    THINK_END,
    THINK_START,
    _encode,
)
from .corpus_registry import assert_dataset_allowed
from .instruct_sft import _effective_vocab_size, _load_tokenizer
from .tool_sources import (
    TOOL_CALL_CLOSE,
    TOOL_CALL_OPEN,
    TOOL_RESPONSE_CLOSE,
    TOOL_RESPONSE_OPEN,
    TOOLS_CLOSE,
    TOOLS_OPEN,
    validate_call_against_tools,
)

MODE_DIRECT_FIM = "direct_fim"
MODE_DIRECT_CHAT = "direct_chat"
MODE_REASONING_CHAT = "reasoning"
VALID_DUAL_MODES = (MODE_DIRECT_FIM, MODE_DIRECT_CHAT, MODE_REASONING_CHAT)

_VALID_ROLES = ("system", "user", "assistant")

DUAL_MODE_SOURCES = (
    "handauthored",
    "mvp_repo",
    "code",
    "architecture",
    "opencodeinstruct",
    "nl2sh_alfa",
    "mot",
    "openthoughts3",
    "tool",
)

_FORBIDDEN_LIVE_LSP_TOKENS = frozenset({"tsserver", "tsc", "lsp"})
_CAMEL_ACRONYM_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")
_CAMEL_LOWER_UPPER_RE = re.compile(r"([a-z0-9])([A-Z])")
_LSP_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")


# --------------------------------------------------------------------------- #
# Strict ChatML & Dual-Mode Validation Helpers
# --------------------------------------------------------------------------- #

def validate_chatml_text(text: str) -> List[str]:
    """Validate strict Qwen ChatML framing on `text`.

    Checks:
      - Non-empty string starting with `<|im_start|>` and ending with `<|im_end|>`.
      - Balanced `<|im_start|>` and `<|im_end|>` delimiters.
      - Every turn has a valid role header (`system`, `user`, or `assistant`) followed by `\\n`.
      - No stray text outside `<|im_start|>...<|im_end|>` frames and no nested markers.
      - Non-empty turn content.

    Returns a list of violation descriptions (empty list means 100% compliant).
    """
    violations: List[str] = []
    if not isinstance(text, str) or not text.strip():
        return ["empty ChatML text"]

    n_start = text.count(IM_START)
    n_end = text.count(IM_END)
    if n_start == 0 or n_end == 0:
        violations.append(f"missing ChatML delimiters (im_start={n_start}, im_end={n_end})")
        return violations
    if n_start != n_end:
        violations.append(f"unbalanced ChatML delimiters (im_start={n_start}, im_end={n_end})")

    pos = 0
    turn_idx = 0
    n = len(text)
    while pos < n:
        # Allow only newline/whitespace separators between turns
        while pos < n and text[pos] in ("\n", "\r"):
            pos += 1
        if pos >= n:
            break
        if not text.startswith(IM_START, pos):
            snippet = text[pos : pos + 32]
            violations.append(f"stray text outside ChatML turn at offset {pos}: {snippet!r}")
            break
        body_start = pos + len(IM_START)
        end_idx = text.find(IM_END, body_start)
        if end_idx == -1:
            violations.append(f"unclosed ChatML turn {turn_idx} starting at offset {pos}")
            break
        turn_body = text[body_start:end_idx]
        if IM_START in turn_body:
            violations.append(f"nested {IM_START} inside turn {turn_idx}")
        nl_idx = turn_body.find("\n")
        if nl_idx == -1:
            violations.append(f"turn {turn_idx} missing newline after role header")
        else:
            role = turn_body[:nl_idx]
            content = turn_body[nl_idx + 1 :]
            if role not in _VALID_ROLES:
                violations.append(f"turn {turn_idx} has invalid role {role!r}")
            if not content.strip():
                violations.append(f"turn {turn_idx} ({role}) has empty content")
        pos = end_idx + len(IM_END)
        turn_idx += 1

    if turn_idx == 0 and not violations:
        violations.append("no ChatML turns parsed")
    return violations


def validate_reasoning_trace(content: str) -> List[str]:
    """Validate a single assistant turn's `<think>...</think>` trace and final answer."""
    violations: List[str] = []
    if not isinstance(content, str) or not content.strip():
        return ["empty assistant reasoning turn"]
    n_open = content.count(THINK_START)
    n_close = content.count(THINK_END)
    if n_open == 0:
        violations.append("missing <think> opening tag in reasoning turn")
    if n_close == 0:
        violations.append("missing </think> closing tag in reasoning turn")
    if n_open > 1:
        violations.append(f"multiple/reopened <think> tags ({n_open}) in reasoning turn")
    if n_close > 1:
        violations.append(f"multiple </think> tags ({n_close}) in reasoning turn")
    if n_open == 1 and n_close == 1:
        open_idx = content.find(THINK_START)
        close_idx = content.find(THINK_END)
        if close_idx < open_idx:
            violations.append("</think> appears before <think>")
        else:
            thought = content[open_idx + len(THINK_START) : close_idx].strip()
            answer = content[close_idx + len(THINK_END) :].strip()
            if not thought:
                violations.append("empty reasoning body inside <think>...</think>")
            if not answer:
                violations.append("missing final answer/code after </think>")
    return violations


def _is_forbidden_live_lsp_tool(name: str) -> bool:
    """Return True if `name` refers to a live-LSP tool (strictly confined to Python RLVR)."""
    split_camel = _CAMEL_ACRONYM_RE.sub(r"\1_\2", name.strip())
    split_camel = _CAMEL_LOWER_UPPER_RE.sub(r"\1_\2", split_camel)
    low = split_camel.lower()
    if low in _FORBIDDEN_LIVE_LSP_TOKENS:
        return True
    tokens = [tok for tok in _LSP_TOKEN_SPLIT_RE.split(low) if tok]
    return any(tok in _FORBIDDEN_LIVE_LSP_TOKENS for tok in tokens)


def _matches_json_schema_type(value, expected_type) -> bool:
    """Return True if `value` matches JSON Schema primitive `expected_type` (str or list[str])."""
    if isinstance(expected_type, list):
        return any(_matches_json_schema_type(value, t) for t in expected_type)
    if not isinstance(expected_type, str):
        return True
    t = expected_type.strip().lower()
    if t == "string":
        return isinstance(value, str)
    if t == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if t == "number":
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        )
    if t == "boolean":
        return isinstance(value, bool)
    if t == "array":
        return isinstance(value, list)
    if t == "object":
        return isinstance(value, dict)
    if t == "null":
        return value is None
    return True


def _extract_declared_tools(messages: Sequence[dict]) -> List[dict]:
    """Extract declared tool schemas from the system turn's `<tools>[...]</tools>` block."""
    for m in messages:
        if m.get("role") == "system":
            content = m.get("content") or ""
            start = content.find(TOOLS_OPEN)
            end = content.find(TOOLS_CLOSE)
            if start != -1 and end != -1 and end > start:
                body = content[start + len(TOOLS_OPEN) : end].strip()
                try:
                    parsed = json.loads(body)
                except (json.JSONDecodeError, ValueError):
                    return []
                if isinstance(parsed, list):
                    return [t for t in parsed if isinstance(t, dict)]
                return []
            break
    return []


def validate_tool_calls_in_turn(content: str, tools: Sequence[dict]) -> List[str]:
    """Validate `<tool_call>...</tool_call>` blocks in one assistant turn against `tools`.

    Enforces:
      - Balanced `<tool_call>` / `</tool_call>` tags and non-nested spans.
      - Prohibition of `<tool_call>` inside `<think>...</think>`.
      - Valid JSON object payload with non-empty string `"name"` and dict `"arguments"`.
      - Prohibition of live-LSP tool names (`tsserver`, `tsc`, `lsp_*`, `run_lsp`).
      - Schema conformance against declared `<tools>` via `tool_sources.validate_call_against_tools()`.

    Returns a list of violation descriptions (empty list means 100% compliant).
    """
    violations: List[str] = []
    if not isinstance(content, str):
        return ["assistant turn content must be a string"]

    declared_list = [t for t in tools if isinstance(t, dict)]
    for t in declared_list:
        decl_name = t.get("name")
        if isinstance(decl_name, str) and _is_forbidden_live_lsp_tool(decl_name):
            violations.append(
                f"declared tool {decl_name!r} is a forbidden live-LSP tool "
                "(live LSP is strictly RLVR-only)"
            )

    n_open = content.count(TOOL_CALL_OPEN)
    n_close = content.count(TOOL_CALL_CLOSE)
    if n_open == 0 and n_close == 0:
        return violations
    if n_open != n_close:
        violations.append(
            f"unbalanced {TOOL_CALL_OPEN}/{TOOL_CALL_CLOSE} tags (open={n_open}, close={n_close})"
        )

    # Reject any <tool_call> inside any <think>...</think> (or after an unclosed <think>)
    think_pos = 0
    while True:
        t_open = content.find(THINK_START, think_pos)
        if t_open == -1:
            break
        t_close = content.find(THINK_END, t_open + len(THINK_START))
        think_span = (
            content[t_open + len(THINK_START) : t_close]
            if t_close != -1
            else content[t_open + len(THINK_START) :]
        )
        if TOOL_CALL_OPEN in think_span or TOOL_CALL_CLOSE in think_span:
            violations.append("<tool_call> must not appear inside <think>...</think>")
            break
        if t_close == -1:
            break
        think_pos = t_close + len(THINK_END)

    by_name = {t.get("name"): t for t in declared_list if t.get("name")}

    pos = 0
    call_idx = 0
    while True:
        s = content.find(TOOL_CALL_OPEN, pos)
        if s == -1:
            if TOOL_CALL_CLOSE in content[pos:] and n_open == n_close:
                violations.append(f"stray {TOOL_CALL_CLOSE} without matching {TOOL_CALL_OPEN}")
            break
        # Check for a stray closing tag before this opening tag
        if TOOL_CALL_CLOSE in content[pos:s] and n_open == n_close:
            violations.append(f"stray {TOOL_CALL_CLOSE} before {TOOL_CALL_OPEN} at offset {s}")
        e = content.find(TOOL_CALL_CLOSE, s + len(TOOL_CALL_OPEN))
        if e == -1:
            violations.append(f"unclosed {TOOL_CALL_OPEN} block at index {call_idx}")
            break
        body = content[s + len(TOOL_CALL_OPEN) : e]
        if TOOL_CALL_OPEN in body:
            violations.append(f"nested {TOOL_CALL_OPEN} inside tool_call[{call_idx}]")
            pos = e + len(TOOL_CALL_CLOSE)
            call_idx += 1
            continue

        try:
            call = json.loads(body.strip())
        except (json.JSONDecodeError, ValueError) as exc:
            violations.append(f"tool_call[{call_idx}] malformed JSON: {exc}")
            pos = e + len(TOOL_CALL_CLOSE)
            call_idx += 1
            continue

        if not isinstance(call, dict):
            violations.append(f"tool_call[{call_idx}] payload must be a JSON object")
        else:
            name = call.get("name")
            arguments = call.get("arguments")
            if not isinstance(name, str) or not name.strip():
                violations.append(f"tool_call[{call_idx}] missing non-empty string 'name'")
            elif _is_forbidden_live_lsp_tool(name):
                violations.append(
                    f"tool_call[{call_idx}] invokes forbidden live-LSP tool {name!r} "
                    "(live LSP is strictly RLVR-only)"
                )
            elif not isinstance(arguments, dict):
                violations.append(f"tool_call[{call_idx}] 'arguments' must be a JSON object")
            elif not declared_list:
                violations.append(
                    f"tool_call[{call_idx}] invokes {name!r} but no <tools> schema was declared"
                )
            elif not validate_call_against_tools(call, declared_list):
                if name not in by_name:
                    violations.append(f"tool_call[{call_idx}] invokes undeclared tool {name!r}")
                else:
                    req = (by_name[name].get("parameters") or {}).get("required") or []
                    missing = [r for r in req if r not in arguments]
                    violations.append(
                        f"tool_call[{call_idx}] for {name!r} failed schema validation "
                        f"(missing required argument(s): {missing})"
                    )
            else:
                props = (by_name[name].get("parameters") or {}).get("properties")
                if isinstance(props, dict):
                    for arg_name, arg_val in arguments.items():
                        prop_schema = props.get(arg_name)
                        if isinstance(prop_schema, dict) and "type" in prop_schema:
                            expected_type = prop_schema["type"]
                            if not _matches_json_schema_type(arg_val, expected_type):
                                violations.append(
                                    f"tool_call[{call_idx}] for {name!r} argument {arg_name!r} "
                                    f"expected type {expected_type!r}, got {type(arg_val).__name__}"
                                )

        pos = e + len(TOOL_CALL_CLOSE)
        call_idx += 1

    return violations


def _fim_parts_of(record: dict) -> Tuple[str, str]:
    """Extract `(prompt, completion)` for a `direct_fim` record."""
    if "prefix" in record or "suffix" in record or "middle" in record:
        prefix = str(record.get("prefix") or "")
        suffix = str(record.get("suffix") or "")
        middle = str(record.get("middle") or "")
        prompt = f"{FIM_PREFIX}{prefix}{FIM_SUFFIX}{suffix}{FIM_MIDDLE}"
        return prompt, middle
    prompt = str(record.get("prompt") or "")
    completion = str(record.get("completion") or record.get("middle") or "")
    return prompt, completion


def _normalize_chat_record_messages(record: dict, mode: str) -> List[dict]:
    """Normalize and inject mode-appropriate system prompt for chat records."""
    raw = record.get("messages")
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{mode} record must have a non-empty `messages` list")
    msgs: List[dict] = []
    for i, m in enumerate(raw):
        if not isinstance(m, dict):
            raise ValueError(f"{mode} record message[{i}] is not a dict")
        role = m.get("role")
        content = m.get("content")
        if role not in _VALID_ROLES:
            raise ValueError(f"{mode} record message[{i}] has invalid role {role!r}")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"{mode} record message[{i}] ({role}) has empty content")
        msgs.append({"role": role, "content": content.strip()})
    if msgs[-1]["role"] != "assistant":
        raise ValueError(f"{mode} record must end with an assistant turn")
    chat_mode = MODE_REASONING if mode == MODE_REASONING_CHAT else MODE_DIRECT
    return chat_template.format_mode_messages(msgs, mode=chat_mode)


def validate_dual_mode_record(record: dict) -> None:
    """Enforce strict ChatML, FIM sentinel, and `<think>`/`</think>` invariants on `record`.

    Raises `ValueError` with a descriptive diagnostic on any violation.
    """
    if not isinstance(record, dict):
        raise ValueError("dual-mode record must be a dict")
    mode = record.get("mode")
    if mode not in VALID_DUAL_MODES:
        raise ValueError(
            f"invalid dual-mode record mode {mode!r}; expected one of {VALID_DUAL_MODES}"
        )

    if mode == MODE_DIRECT_FIM:
        prompt, middle = _fim_parts_of(record)
        p_idx = prompt.find(FIM_PREFIX)
        s_idx = prompt.find(FIM_SUFFIX)
        m_idx = prompt.find(FIM_MIDDLE)
        if p_idx == -1 or s_idx == -1 or m_idx == -1 or not (p_idx < s_idx < m_idx):
            raise ValueError(
                "direct_fim record prompt must contain <|fim_prefix|>, <|fim_suffix|>, "
                "and <|fim_middle|> in order"
            )
        if not prompt.endswith(FIM_MIDDLE):
            raise ValueError("direct_fim record prompt must end with <|fim_middle|>")
        if not middle.strip():
            raise ValueError("direct_fim record must have a non-empty middle completion")
        if THINK_START in middle or THINK_END in middle:
            raise ValueError(
                "direct_fim record completion must not contain <think> or </think> tokens"
            )
        if IM_START in middle or IM_END in middle:
            raise ValueError(
                "direct_fim record completion must not contain raw ChatML delimiters"
            )
        return

    # Chat modes: direct_chat or reasoning
    msgs = _normalize_chat_record_messages(record, mode)
    rendered = chat_template.render(msgs)
    chatml_violations = validate_chatml_text(rendered)
    if chatml_violations:
        raise ValueError(f"{mode} record failed ChatML validation: {'; '.join(chatml_violations)}")

    assistant_turns = [m["content"] for m in msgs if m["role"] == "assistant"]
    if not assistant_turns:
        raise ValueError(f"{mode} record has no assistant turns")

    if mode == MODE_DIRECT_CHAT:
        for i, content in enumerate(assistant_turns):
            if THINK_START in content or THINK_END in content:
                raise ValueError(
                    f"direct_chat assistant turn {i} must not contain <think> or </think>"
                )
    elif mode == MODE_REASONING_CHAT:
        for i, content in enumerate(assistant_turns):
            trace_violations = validate_reasoning_trace(content)
            if trace_violations:
                raise ValueError(
                    f"reasoning assistant turn {i} malformed: {'; '.join(trace_violations)}"
                )

    declared_tools = _extract_declared_tools(msgs)
    for i, content in enumerate(assistant_turns):
        if declared_tools or TOOL_CALL_OPEN in content or TOOL_CALL_CLOSE in content:
            tool_violations = validate_tool_calls_in_turn(content, declared_tools)
            if tool_violations:
                raise ValueError(
                    f"{mode} assistant turn {i} failed tool_call validation: "
                    f"{'; '.join(tool_violations)}"
                )


# --------------------------------------------------------------------------- #
# Checked-in CC0 Handauthored Dual-Mode Fixtures (Offline Path)
# --------------------------------------------------------------------------- #

def handauthored_dual_mode_records() -> List[dict]:
    """Deterministic checked-in CC0 dual-mode SFT records covering Python, TypeScript, Rust, and Go.

    Includes:
      - `direct_fim`: 8 inline FIM completions (2 per language), zero `<think>`/`</think>`.
      - `reasoning`: 6 multi-turn refactoring & bugfixing traces with balanced `<think>...</think>`.
      - `direct_chat`: 4 direct code generation pairs with `SYSTEM_PROMPT_DIRECT`.
    """
    records: List[dict] = [
        # --- direct_fim (8 records: Python, TypeScript, Rust, Go) ---
        {
            "mode": MODE_DIRECT_FIM,
            "language": "python",
            "prefix": "def clamp(value: float, lo: float, hi: float) -> float:\n    if lo > hi:\n        raise ValueError('lo > hi')\n    ",
            "suffix": "\n",
            "middle": "return max(lo, min(value, hi))",
            "source": "handauthored",
            "license": "cc0",
        },
        {
            "mode": MODE_DIRECT_FIM,
            "language": "python",
            "prefix": "def chunked(items: list[int], size: int) -> list[list[int]]:\n    if size <= 0:\n        raise ValueError('size must be positive')\n    ",
            "suffix": "\n",
            "middle": "return [items[i : i + size] for i in range(0, len(items), size)]",
            "source": "handauthored",
            "license": "cc0",
        },
        {
            "mode": MODE_DIRECT_FIM,
            "language": "typescript",
            "prefix": "export function uniqueSorted(nums: readonly number[]): number[] {\n  ",
            "suffix": "\n}\n",
            "middle": "return Array.from(new Set(nums)).sort((a, b) => a - b);",
            "source": "handauthored",
            "license": "cc0",
        },
        {
            "mode": MODE_DIRECT_FIM,
            "language": "typescript",
            "prefix": "export function parsePort(raw: string | undefined, fallback = 8080): number {\n  const n = Number(raw);\n  ",
            "suffix": "\n}\n",
            "middle": "return Number.isInteger(n) && n > 0 && n <= 65535 ? n : fallback;",
            "source": "handauthored",
            "license": "cc0",
        },
        {
            "mode": MODE_DIRECT_FIM,
            "language": "rust",
            "prefix": "pub fn sum_even(values: &[i64]) -> i64 {\n    ",
            "suffix": "\n}\n",
            "middle": "values.iter().copied().filter(|v| v % 2 == 0).sum()",
            "source": "handauthored",
            "license": "cc0",
        },
        {
            "mode": MODE_DIRECT_FIM,
            "language": "rust",
            "prefix": "pub fn first_non_empty<'a>(items: &'a [&'a str]) -> Option<&'a str> {\n    ",
            "suffix": "\n}\n",
            "middle": "items.iter().copied().find(|s| !s.trim().is_empty())",
            "source": "handauthored",
            "license": "cc0",
        },
        {
            "mode": MODE_DIRECT_FIM,
            "language": "go",
            "prefix": "func MinInt(a, b int) int {\n\t",
            "suffix": "\n}\n",
            "middle": "if a < b {\n\t\treturn a\n\t}\n\treturn b",
            "source": "handauthored",
            "license": "cc0",
        },
        {
            "mode": MODE_DIRECT_FIM,
            "language": "go",
            "prefix": "func ContainsString(xs []string, target string) bool {\n\tfor _, x := range xs {\n\t\t",
            "suffix": "\n\t}\n\treturn false\n}\n",
            "middle": "if x == target {\n\t\t\treturn true\n\t\t}",
            "source": "handauthored",
            "license": "cc0",
        },
        # --- direct_chat (4 records: Python, TypeScript, Rust, Go) ---
        {
            "mode": MODE_DIRECT_CHAT,
            "language": "python",
            "messages": [
                {"role": "system", "content": chat_template.SYSTEM_PROMPT_DIRECT},
                {
                    "role": "user",
                    "content": "Write a Python function `is_palindrome(s: str) -> bool` ignoring case and non-alphanumeric chars.",
                },
                {
                    "role": "assistant",
                    "content": (
                        "```python\n"
                        "def is_palindrome(s: str) -> bool:\n"
                        "    cleaned = [ch.lower() for ch in s if ch.isalnum()]\n"
                        "    return cleaned == cleaned[::-1]\n"
                        "```"
                    ),
                },
            ],
            "source": "handauthored",
            "license": "cc0",
        },
        {
            "mode": MODE_DIRECT_CHAT,
            "language": "typescript",
            "messages": [
                {"role": "system", "content": chat_template.SYSTEM_PROMPT_DIRECT},
                {
                    "role": "user",
                    "content": "Write a TypeScript helper `groupBy<T, K extends string>(items: T[], keyFn: (x: T) => K): Record<K, T[]>`.",
                },
                {
                    "role": "assistant",
                    "content": (
                        "```typescript\n"
                        "export function groupBy<T, K extends string>(items: T[], keyFn: (x: T) => K): Record<K, T[]> {\n"
                        "  const out = {} as Record<K, T[]>;\n"
                        "  for (const item of items) {\n"
                        "    const k = keyFn(item);\n"
                        "    (out[k] ??= []).push(item);\n"
                        "  }\n"
                        "  return out;\n"
                        "}\n"
                        "```"
                    ),
                },
            ],
            "source": "handauthored",
            "license": "cc0",
        },
        {
            "mode": MODE_DIRECT_CHAT,
            "language": "rust",
            "messages": [
                {"role": "system", "content": chat_template.SYSTEM_PROMPT_DIRECT},
                {
                    "role": "user",
                    "content": "Write a Rust function `dedup_preserve_order(xs: &[i32]) -> Vec<i32>`.",
                },
                {
                    "role": "assistant",
                    "content": (
                        "```rust\n"
                        "use std::collections::HashSet;\n\n"
                        "pub fn dedup_preserve_order(xs: &[i32]) -> Vec<i32> {\n"
                        "    let mut seen = HashSet::new();\n"
                        "    xs.iter().copied().filter(|x| seen.insert(*x)).collect()\n"
                        "}\n"
                        "```"
                    ),
                },
            ],
            "source": "handauthored",
            "license": "cc0",
        },
        {
            "mode": MODE_DIRECT_CHAT,
            "language": "go",
            "messages": [
                {"role": "system", "content": chat_template.SYSTEM_PROMPT_DIRECT},
                {
                    "role": "user",
                    "content": "Write a Go function `ReverseStrings(xs []string) []string` that does not mutate the input slice.",
                },
                {
                    "role": "assistant",
                    "content": (
                        "```go\n"
                        "func ReverseStrings(xs []string) []string {\n"
                        "\tout := make([]string, len(xs))\n"
                        "\tfor i, v := range xs {\n"
                        "\t\tout[len(xs)-1-i] = v\n"
                        "\t}\n"
                        "\treturn out\n"
                        "}\n"
                        "```"
                    ),
                },
            ],
            "source": "handauthored",
            "license": "cc0",
        },
        # --- reasoning (6 records: multi-turn refactor & bugfix across Py/TS/Rust/Go) ---
        {
            "mode": MODE_REASONING_CHAT,
            "language": "python",
            "messages": [
                {"role": "system", "content": chat_template.SYSTEM_PROMPT_REASONING},
                {
                    "role": "user",
                    "content": (
                        "Fix the bug in this Python cache:\n"
                        "def memo_add(x, cache=[]):\n"
                        "    cache.append(x)\n"
                        "    return cache"
                    ),
                },
                {
                    "role": "assistant",
                    "content": (
                        "<think>\n"
                        "Using a mutable list literal `cache=[]` as a default argument shares one list across all calls.\n"
                        "Replacing the default with `None` and allocating a fresh list inside the body fixes the aliasing bug.\n"
                        "</think>\n"
                        "```python\n"
                        "def memo_add(x: int, cache: list[int] | None = None) -> list[int]:\n"
                        "    items = [] if cache is None else cache\n"
                        "    items.append(x)\n"
                        "    return items\n"
                        "```"
                    ),
                },
                {
                    "role": "user",
                    "content": "Refactor it so callers passing an existing list do not see it mutated in place.",
                },
                {
                    "role": "assistant",
                    "content": (
                        "<think>\n"
                        "To avoid mutating a caller-supplied list, copy it before appending and return the new list.\n"
                        "</think>\n"
                        "```python\n"
                        "def memo_add(x: int, cache: list[int] | None = None) -> list[int]:\n"
                        "    return [*(cache or ()), x]\n"
                        "```"
                    ),
                },
            ],
            "source": "handauthored",
            "license": "cc0",
        },
        {
            "mode": MODE_REASONING_CHAT,
            "language": "typescript",
            "messages": [
                {"role": "system", "content": chat_template.SYSTEM_PROMPT_REASONING},
                {
                    "role": "user",
                    "content": (
                        "Bugfix: `function retry(fn, n) { while (n--) { try { return fn(); } catch {} } }` "
                        "swallows the last error and fails when n=0."
                    ),
                },
                {
                    "role": "assistant",
                    "content": (
                        "<think>\n"
                        "1. Validate `attempts >= 1` so n=0 fails explicitly.\n"
                        "2. Capture the latest error and rethrow it after exhausting all attempts.\n"
                        "</think>\n"
                        "```typescript\n"
                        "export function retry<T>(fn: () => T, attempts: number): T {\n"
                        "  if (attempts < 1) throw new RangeError('attempts must be >= 1');\n"
                        "  let lastErr: unknown;\n"
                        "  for (let i = 0; i < attempts; i++) {\n"
                        "    try { return fn(); } catch (err) { lastErr = err; }\n"
                        "  }\n"
                        "  throw lastErr;\n"
                        "}\n"
                        "```"
                    ),
                },
            ],
            "source": "handauthored",
            "license": "cc0",
        },
        {
            "mode": MODE_REASONING_CHAT,
            "language": "rust",
            "messages": [
                {"role": "system", "content": chat_template.SYSTEM_PROMPT_REASONING},
                {
                    "role": "user",
                    "content": "Refactor `fn divide(a: i64, b: i64) -> i64 { a / b }` to avoid division-by-zero and i64::MIN / -1 overflow panics.",
                },
                {
                    "role": "assistant",
                    "content": (
                        "<think>\n"
                        "Both `b == 0` and `(i64::MIN, -1)` panic with `/`.\n"
                        "`i64::checked_div` handles both cases cleanly and returns `Option<i64>`.\n"
                        "</think>\n"
                        "```rust\n"
                        "pub fn safe_divide(a: i64, b: i64) -> Option<i64> {\n"
                        "    a.checked_div(b)\n"
                        "}\n"
                        "```"
                    ),
                },
            ],
            "source": "handauthored",
            "license": "cc0",
        },
        {
            "mode": MODE_REASONING_CHAT,
            "language": "go",
            "messages": [
                {"role": "system", "content": chat_template.SYSTEM_PROMPT_REASONING},
                {
                    "role": "user",
                    "content": "Fix the nil-map panic in `func Inc(m map[string]int, k string) map[string]int { m[k]++; return m }`.",
                },
                {
                    "role": "assistant",
                    "content": (
                        "<think>\n"
                        "Writing to a nil Go map panics at runtime.\n"
                        "Initialize the map when `m == nil` before incrementing `m[k]`.\n"
                        "</think>\n"
                        "```go\n"
                        "func Inc(m map[string]int, k string) map[string]int {\n"
                        "\tif m == nil {\n"
                        "\t\tm = make(map[string]int)\n"
                        "\t}\n"
                        "\tm[k]++\n"
                        "\treturn m\n"
                        "}\n"
                        "```"
                    ),
                },
            ],
            "source": "handauthored",
            "license": "cc0",
        },
        {
            "mode": MODE_REASONING_CHAT,
            "language": "python",
            "messages": [
                {"role": "system", "content": chat_template.SYSTEM_PROMPT_REASONING},
                {
                    "role": "user",
                    "content": "Fix off-by-one bug in binary search: `while lo < hi: mid = (lo + hi) // 2; ... hi = mid - 1`.",
                },
                {
                    "role": "assistant",
                    "content": (
                        "<think>\n"
                        "When using an inclusive right bound `hi = len(arr) - 1`, the loop must continue while `lo <= hi` so single-element ranges are checked.\n"
                        "</think>\n"
                        "```python\n"
                        "def bsearch(arr: list[int], target: int) -> int:\n"
                        "    lo, hi = 0, len(arr) - 1\n"
                        "    while lo <= hi:\n"
                        "        mid = (lo + hi) // 2\n"
                        "        if arr[mid] == target:\n"
                        "            return mid\n"
                        "        if arr[mid] < target:\n"
                        "            lo = mid + 1\n"
                        "        else:\n"
                        "            hi = mid - 1\n"
                        "    return -1\n"
                        "```"
                    ),
                },
            ],
            "source": "handauthored",
            "license": "cc0",
        },
        {
            "mode": MODE_REASONING_CHAT,
            "language": "typescript",
            "messages": [
                {"role": "system", "content": chat_template.SYSTEM_PROMPT_REASONING},
                {
                    "role": "user",
                    "content": "Refactor `arr.sort()` on numbers so `[10, 2, 1]` sorts numerically without mutating `arr`.",
                },
                {
                    "role": "assistant",
                    "content": (
                        "<think>\n"
                        "Default `Array.prototype.sort()` compares strings lexicographically and mutates in place.\n"
                        "Copy with spread `[...arr]` and pass numeric comparator `(a, b) => a - b`.\n"
                        "</think>\n"
                        "```typescript\n"
                        "export function sortNumeric(arr: readonly number[]): number[] {\n"
                        "  return [...arr].sort((a, b) => a - b);\n"
                        "}\n"
                        "```"
                    ),
                },
            ],
            "source": "handauthored",
            "license": "cc0",
        },
    ]
    return records


def mvp_repo_dual_mode_records() -> List[dict]:
    """Deterministic checked-in CC0 multi-file repository reasoning & tool-use records (#433).

    Covers Python, TypeScript, Rust, and Go across:
      - Multi-file code refactoring (`reasoning`, multi-turn)
      - Unit test synthesis (`reasoning`)
      - Multi-file architecture Q&A (`reasoning`)
      - Tool-calling + `<tool_response>` follow-up and tool-abstention (`reasoning`)
      - Direct repository helper generation (`direct_chat`) and inline FIM (`direct_fim`)
    """
    repo_tools = [
        {
            "name": "read_file",
            "description": "Read a workspace source file by relative path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path"},
                    "start_line": {"type": "integer", "description": "Optional 1-based start line"},
                },
                "required": ["path"],
            },
        },
        {
            "name": "grep_search",
            "description": "Search workspace files for a symbol or literal pattern.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Search pattern"},
                    "path": {"type": "string", "description": "Optional subdirectory"},
                },
                "required": ["pattern"],
            },
        },
        {
            "name": "run_tests",
            "description": "Run a targeted unit test command in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Test file or filter target"},
                },
                "required": ["target"],
            },
        },
    ]
    tools_block = f"{TOOLS_OPEN}\n{json.dumps(repo_tools)}\n{TOOLS_CLOSE}"
    sys_with_tools = f"{chat_template.SYSTEM_PROMPT_REASONING}\n{tools_block}"

    return [
        # 1. Multi-file Python refactoring (multi-turn)
        {
            "mode": MODE_REASONING_CHAT,
            "language": "python",
            "messages": [
                {"role": "system", "content": chat_template.SYSTEM_PROMPT_REASONING},
                {
                    "role": "user",
                    "content": (
                        "Refactor the retry policy across these two repository files so backoff "
                        "is capped by `MAX_BACKOFF_S` from `config.py`:\n\n"
                        "# --- file: pkg/config.py ---\n"
                        "BASE_BACKOFF_S = 0.25\n"
                        "MAX_BACKOFF_S = 8.0\n\n"
                        "# --- file: pkg/client.py ---\n"
                        "from .config import BASE_BACKOFF_S\n"
                        "def compute_delay(attempt: int) -> float:\n"
                        "    return BASE_BACKOFF_S * (2 ** attempt)\n"
                    ),
                },
                {
                    "role": "assistant",
                    "content": (
                        "<think>\n"
                        "`pkg/config.py` defines `MAX_BACKOFF_S = 8.0`, while `pkg/client.py` "
                        "only imports `BASE_BACKOFF_S` and lets exponential backoff grow unbounded.\n"
                        "Import `MAX_BACKOFF_S`, guard `attempt < 0`, and clamp with `min(...)`.\n"
                        "</think>\n"
                        "```python\n"
                        "# pkg/client.py\n"
                        "from .config import BASE_BACKOFF_S, MAX_BACKOFF_S\n\n"
                        "def compute_delay(attempt: int) -> float:\n"
                        "    if attempt < 0:\n"
                        "        raise ValueError('attempt must be >= 0')\n"
                        "    return min(MAX_BACKOFF_S, BASE_BACKOFF_S * (2 ** attempt))\n"
                        "```"
                    ),
                },
                {
                    "role": "user",
                    "content": "Add an optional `max_backoff_s` override parameter that defaults to `MAX_BACKOFF_S`.",
                },
                {
                    "role": "assistant",
                    "content": (
                        "<think>\n"
                        "Add `max_backoff_s: float = MAX_BACKOFF_S`, validate `max_backoff_s > 0`, "
                        "and clamp against it.\n"
                        "</think>\n"
                        "```python\n"
                        "# pkg/client.py\n"
                        "from .config import BASE_BACKOFF_S, MAX_BACKOFF_S\n\n"
                        "def compute_delay(attempt: int, max_backoff_s: float = MAX_BACKOFF_S) -> float:\n"
                        "    if attempt < 0:\n"
                        "        raise ValueError('attempt must be >= 0')\n"
                        "    if max_backoff_s <= 0:\n"
                        "        raise ValueError('max_backoff_s must be > 0')\n"
                        "    return min(max_backoff_s, BASE_BACKOFF_S * (2 ** attempt))\n"
                        "```"
                    ),
                },
            ],
            "source": "mvp_repo",
            "license": "cc0",
        },
        # 2. Multi-file TypeScript test synthesis
        {
            "mode": MODE_REASONING_CHAT,
            "language": "typescript",
            "messages": [
                {"role": "system", "content": chat_template.SYSTEM_PROMPT_REASONING},
                {
                    "role": "user",
                    "content": (
                        "Synthesize unit tests covering normal and boundary inputs for:\n\n"
                        "# --- file: src/limits.ts ---\n"
                        "export const MAX_PAGE_SIZE = 100;\n\n"
                        "# --- file: src/paginate.ts ---\n"
                        "import { MAX_PAGE_SIZE } from './limits';\n"
                        "export function clampPageSize(raw: number): number {\n"
                        "  if (!Number.isInteger(raw) || raw < 1) return 1;\n"
                        "  return Math.min(raw, MAX_PAGE_SIZE);\n"
                        "}\n"
                    ),
                },
                {
                    "role": "assistant",
                    "content": (
                        "<think>\n"
                        "Cover: valid in-range integer, value above `MAX_PAGE_SIZE` (clamped to 100), "
                        "zero/negative integers (clamped to 1), and non-integer values like `NaN` or `2.5`.\n"
                        "</think>\n"
                        "```typescript\n"
                        "import { describe, expect, it } from 'vitest';\n"
                        "import { MAX_PAGE_SIZE } from '../src/limits';\n"
                        "import { clampPageSize } from '../src/paginate';\n\n"
                        "describe('clampPageSize', () => {\n"
                        "  it('keeps valid sizes unchanged', () => {\n"
                        "    expect(clampPageSize(25)).toBe(25);\n"
                        "  });\n"
                        "  it('clamps values above MAX_PAGE_SIZE', () => {\n"
                        "    expect(clampPageSize(MAX_PAGE_SIZE + 50)).toBe(MAX_PAGE_SIZE);\n"
                        "  });\n"
                        "  it('clamps non-positive or non-integer inputs to 1', () => {\n"
                        "    expect(clampPageSize(0)).toBe(1);\n"
                        "    expect(clampPageSize(-4)).toBe(1);\n"
                        "    expect(clampPageSize(2.5)).toBe(1);\n"
                        "  });\n"
                        "});\n"
                        "```"
                    ),
                },
            ],
            "source": "mvp_repo",
            "license": "cc0",
        },
        # 3. Multi-file Rust architecture Q&A
        {
            "mode": MODE_REASONING_CHAT,
            "language": "rust",
            "messages": [
                {"role": "system", "content": chat_template.SYSTEM_PROMPT_REASONING},
                {
                    "role": "user",
                    "content": (
                        "Explain how `SessionRegistry` avoids holding a global mutex during I/O:\n\n"
                        "# --- file: src/session.rs ---\n"
                        "pub struct Session { pub id: String, pub seq: u64 }\n\n"
                        "# --- file: src/registry.rs ---\n"
                        "use std::collections::HashMap;\n"
                        "use std::sync::{Arc, Mutex};\n"
                        "use crate::session::Session;\n"
                        "pub struct SessionRegistry { inner: Mutex<HashMap<String, Arc<Session>>> }\n"
                        "impl SessionRegistry {\n"
                        "    pub fn get(&self, id: &str) -> Option<Arc<Session>> {\n"
                        "        self.inner.lock().unwrap().get(id).cloned()\n"
                        "    }\n"
                        "}\n"
                    ),
                },
                {
                    "role": "assistant",
                    "content": (
                        "<think>\n"
                        "`SessionRegistry::get` locks `self.inner`, clones only the `Arc<Session>` "
                        "reference-counted pointer, and immediately drops the `MutexGuard` at the "
                        "end of `get`. Callers then perform I/O using their owned `Arc<Session>` "
                        "without blocking other threads from accessing the registry map.\n"
                        "</think>\n"
                        "`SessionRegistry::get` acquires the `Mutex` only long enough to look up `id` "
                        "and clone the cheap `Arc<Session>` handle. The `MutexGuard` is dropped before "
                        "`get` returns, so downstream I/O operates on the cloned `Arc<Session>` with "
                        "zero contention on the map lock."
                    ),
                },
            ],
            "source": "mvp_repo",
            "license": "cc0",
        },
        # 4. Multi-file Go refactoring + table-driven tests
        {
            "mode": MODE_REASONING_CHAT,
            "language": "go",
            "messages": [
                {"role": "system", "content": chat_template.SYSTEM_PROMPT_REASONING},
                {
                    "role": "user",
                    "content": (
                        "Refactor `RouteKey` to normalize trailing slashes and write a Go table-driven test:\n\n"
                        "# --- file: internal/router/key.go ---\n"
                        "package router\n"
                        "func RouteKey(method, path string) string { return method + \" \" + path }\n"
                    ),
                },
                {
                    "role": "assistant",
                    "content": (
                        "<think>\n"
                        "Trim trailing `/` unless `path == \"/\"`, uppercase `method`, and test root, "
                        "trailing-slash, and lowercase method cases in a table-driven `TestRouteKey`.\n"
                        "</think>\n"
                        "```go\n"
                        "package router\n\n"
                        "import \"strings\"\n\n"
                        "func RouteKey(method, path string) string {\n"
                        "\tif len(path) > 1 {\n"
                        "\t\tpath = strings.TrimRight(path, \"/\")\n"
                        "\t\tif path == \"\" {\n"
                        "\t\t\tpath = \"/\"\n"
                        "\t\t}\n"
                        "\t}\n"
                        "\treturn strings.ToUpper(method) + \" \" + path\n"
                        "}\n"
                        "```\n"
                        "```go\n"
                        "package router\n\n"
                        "import \"testing\"\n\n"
                        "func TestRouteKey(t *testing.T) {\n"
                        "\tcases := []struct{ m, p, want string }{\n"
                        "\t\t{\"get\", \"/users/\", \"GET /users\"},\n"
                        "\t\t{\"GET\", \"/\", \"GET /\"},\n"
                        "\t}\n"
                        "\tfor _, tc := range cases {\n"
                        "\t\tif got := RouteKey(tc.m, tc.p); got != tc.want {\n"
                        "\t\t\tt.Fatalf(\"got %q want %q\", got, tc.want)\n"
                        "\t\t}\n"
                        "\t}\n"
                        "}\n"
                        "```"
                    ),
                },
            ],
            "source": "mvp_repo",
            "license": "cc0",
        },
        # 5. Multi-turn tool-calling dialogue with <tool_response> follow-up
        {
            "mode": MODE_REASONING_CHAT,
            "language": "python",
            "messages": [
                {"role": "system", "content": sys_with_tools},
                {
                    "role": "user",
                    "content": "Find where `DEFAULT_TIMEOUT_S` is defined in `src/` and check its value.",
                },
                {
                    "role": "assistant",
                    "content": (
                        "<think>\n"
                        "Use `grep_search` to locate `DEFAULT_TIMEOUT_S` under `src/`.\n"
                        "</think>\n"
                        f"{TOOL_CALL_OPEN}"
                        '{"name": "grep_search", "arguments": {"pattern": "DEFAULT_TIMEOUT_S", "path": "src"}}'
                        f"{TOOL_CALL_CLOSE}"
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"{TOOL_RESPONSE_OPEN}"
                        '{"matches": ["src/net/timeouts.py:12: DEFAULT_TIMEOUT_S = 30.0"]}'
                        f"{TOOL_RESPONSE_CLOSE}"
                    ),
                },
                {
                    "role": "assistant",
                    "content": (
                        "<think>\n"
                        "The search result directly gives the file, line, and constant value.\n"
                        "</think>\n"
                        "`DEFAULT_TIMEOUT_S` is defined at `src/net/timeouts.py:12` with value `30.0`."
                    ),
                },
            ],
            "source": "mvp_repo",
            "license": "cc0",
        },
        # 6. Tool-calling abstention dialogue (tools declared, no call needed)
        {
            "mode": MODE_REASONING_CHAT,
            "language": "python",
            "messages": [
                {"role": "system", "content": sys_with_tools},
                {
                    "role": "user",
                    "content": "Why should SFT drop over-length records instead of truncating them mid-turn?",
                },
                {
                    "role": "assistant",
                    "content": (
                        "<think>\n"
                        "This is a conceptual SFT design question; no workspace file search is needed.\n"
                        "Truncating mid-turn strips closing chat-EOS, reasoning, or tool-call "
                        "delimiters and teaches the model to emit incomplete frames.\n"
                        "</think>\n"
                        "Dropping over-length records instead of truncating preserves complete ChatML "
                        "turn, reasoning-block, and tool-call boundaries so the model never "
                        "trains on malformed or unclosed assistant turns."
                    ),
                },
            ],
            "source": "mvp_repo",
            "license": "cc0",
        },
        # 7. Direct repository helper codegen
        {
            "mode": MODE_DIRECT_CHAT,
            "language": "python",
            "messages": [
                {"role": "system", "content": chat_template.SYSTEM_PROMPT_DIRECT},
                {
                    "role": "user",
                    "content": "Write a Python helper `normalize_relpath(p: str) -> str` stripping leading `./`.",
                },
                {
                    "role": "assistant",
                    "content": (
                        "```python\n"
                        "def normalize_relpath(p: str) -> str:\n"
                        "    return p[2:] if p.startswith('./') else p\n"
                        "```"
                    ),
                },
            ],
            "source": "mvp_repo",
            "license": "cc0",
        },
        # 8. Direct inline FIM in a multi-file context
        {
            "mode": MODE_DIRECT_FIM,
            "language": "python",
            "prefix": (
                "# --- file: pkg/constants.py ---\n"
                "MAX_RETRIES = 3\n\n"
                "# --- file: pkg/runner.py ---\n"
                "from .constants import MAX_RETRIES\n"
                "def should_retry(attempt: int) -> bool:\n    "
            ),
            "suffix": "\n",
            "middle": "return 0 <= attempt < MAX_RETRIES",
            "source": "mvp_repo",
            "license": "cc0",
        },
    ]


# --------------------------------------------------------------------------- #
# Clean-License Source Composition
# --------------------------------------------------------------------------- #

def compose_dual_mode_sources(
    sources: Sequence[str],
    *,
    max_per_source: Optional[int] = None,
) -> Iterator[dict]:
    """Yield dual-mode tagged records from clean-license sources.

    Supported sources:
      - `handauthored`: checked-in CC0 FIM + direct_chat + reasoning fixtures.
      - `code`, `architecture`, `opencodeinstruct`: clean-license SFT sources (tagged `direct_chat`,
        filtered to ensure zero `<think>`/`</think>` leakage; HF loaders enforce `assert_dataset_allowed()`).
      - `mot`, `openthoughts3`: clean-license reasoning traces (tagged `reasoning`, filtered to valid
        `<think>...</think>` + final answer; HF loaders enforce `assert_dataset_allowed()`).
    """
    for src in sources:
        assert_dataset_allowed(src)
        if src not in DUAL_MODE_SOURCES:
            raise ValueError(
                f"unknown dual-mode source {src!r}; expected one of {DUAL_MODE_SOURCES}"
            )
        if max_per_source is not None and max_per_source <= 0:
            continue
        emitted = 0
        if src == "handauthored":
            for rec in handauthored_dual_mode_records():
                if max_per_source is not None and emitted >= max_per_source:
                    break
                yield rec
                emitted += 1
        elif src == "mvp_repo":
            for rec in mvp_repo_dual_mode_records():
                if max_per_source is not None and emitted >= max_per_source:
                    break
                yield rec
                emitted += 1
        elif src == "tool":
            from .tool_sources import iter_tool_sft

            for row in iter_tool_sft(["handauthored", "coding_agent"], max_per_source=None):
                if max_per_source is not None and emitted >= max_per_source:
                    break
                msgs = row.get("messages") or []
                has_think = any(
                    m.get("role") == "assistant" and THINK_START in (m.get("content") or "")
                    for m in msgs
                )
                candidate = {
                    "mode": MODE_REASONING_CHAT if has_think else MODE_DIRECT_CHAT,
                    "messages": msgs,
                    "source": row.get("source", "tool"),
                    "license": row.get("license", "cc0"),
                }
                try:
                    validate_dual_mode_record(candidate)
                except ValueError:
                    continue
                yield candidate
                emitted += 1
        elif src in ("code", "architecture", "opencodeinstruct", "nl2sh_alfa"):
            from .sft_sources import iter_clean_sft

            for row in iter_clean_sft([src], max_per_source=None):
                msgs = row.get("messages") or []
                candidate = {
                    "mode": MODE_DIRECT_CHAT,
                    "messages": msgs,
                    "source": row.get("source", src),
                    "license": row.get("license", "unknown"),
                }
                try:
                    validate_dual_mode_record(candidate)
                except ValueError:
                    continue
                yield candidate
                emitted += 1
                if max_per_source is not None and emitted >= max_per_source:
                    break
        elif src in ("mot", "openthoughts3"):
            from .reasoning_traces import iter_reasoning_traces

            for row in iter_reasoning_traces([src], max_per_source=None):
                msgs = row.get("messages") or []
                candidate = {
                    "mode": MODE_REASONING_CHAT,
                    "messages": msgs,
                    "source": row.get("source", src),
                    "license": row.get("license", "unknown"),
                }
                try:
                    validate_dual_mode_record(candidate)
                except ValueError:
                    continue
                yield candidate
                emitted += 1
                if max_per_source is not None and emitted >= max_per_source:
                    break


# --------------------------------------------------------------------------- #
# Tokenization, Masking, Decontamination & Corpus Builder
# --------------------------------------------------------------------------- #

def _record_contaminated(record: dict, decon) -> bool:
    """Return True if any text field in a dual-mode record triggers `decon`."""
    if decon is None:
        return False
    if record.get("mode") == MODE_DIRECT_FIM:
        prompt, middle = _fim_parts_of(record)
        return bool(decon.contaminated(prompt) or decon.contaminated(middle))
    from .dedup import messages_contaminated

    return messages_contaminated(record.get("messages") or [], decon)


def _tokenize_and_mask_record(
    record: dict,
    tokenizer,
    max_seq_len: Optional[int],
    vocab: Optional[int],
) -> Optional[dict]:
    """Tokenize and response-mask one validated dual-mode record, or return None if over length."""
    mode = record["mode"]
    if mode == MODE_DIRECT_FIM:
        prompt, middle = _fim_parts_of(record)
        prompt_ids = _encode(tokenizer, prompt)
        full_ids = _encode(tokenizer, f"{prompt}{middle}{CHAT_EOS}")
        spans = [(len(prompt_ids), len(full_ids))]
    else:
        msgs = _normalize_chat_record_messages(record, mode)
        full_ids, spans = chat_template.response_spans(msgs, tokenizer)

    if not spans or len(full_ids) < 2:
        return None
    if max_seq_len is not None and len(full_ids) - 1 > max_seq_len:
        return None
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
    return {"input_ids": full_ids[:-1], "target_ids": full_ids[1:], "loss_mask": mask}


def build_dual_mode_sft(
    rows: Iterable[dict],
    out_root,
    *,
    tokenizer: str = "m12",
    model_id: Optional[str] = None,
    seq_len: int = 2048,
    byte_fallback: bool = False,
    max_seq_len: int = 2048,
    decontaminator=None,
    enforce_canaries: bool = True,
) -> dict:
    """Build the clean-license dual-mode SFT corpus end to end.

    1. Applies default-on canary decontamination (`default_canary_decontaminator()`) unless
       disabled with `enforce_canaries=False` and `decontaminator=None`.
    2. Validates every surviving record with `validate_dual_mode_record()` (raising `ValueError`
       immediately on malformed ChatML, leaked `<think>`/`</think>` in direct/FIM records, or
       unbalanced/empty reasoning traces).
    3. Writes cleaned JSONL to `<out_root>/sft/cleaned/dual_mode/records.jsonl`.
    4. Tokenizes and response-masks into `<out_root>/sft/tokenized/<tok>-<k>/dual_mode.jsonl`
       and `dual_mode-manifest.json`. Over-length records (`> max_seq_len`) are dropped, never
       truncated.
    """
    out_root = Path(out_root)
    cleaned_path = storage.sft_cleaned_dir(out_root, "dual_mode") / "records.jsonl"
    tok_dir = storage.sft_tokenized_dir(out_root, tokenizer, seq_len)
    tokenized_path = tok_dir / "dual_mode.jsonl"
    manifest_path = tok_dir / "dual_mode-manifest.json"

    active_decon = decontaminator
    if active_decon is None and enforce_canaries:
        from .dedup import default_canary_decontaminator

        active_decon = default_canary_decontaminator()

    n_decontam_dropped = 0
    cleaned_rows: List[dict] = []
    for rec in rows:
        if isinstance(rec, dict) and rec.get("source"):
            assert_dataset_allowed(str(rec["source"]))
        validate_dual_mode_record(rec)
        if _record_contaminated(rec, active_decon):
            n_decontam_dropped += 1
            continue
        mode = rec["mode"]
        if mode == MODE_DIRECT_FIM:
            prompt, middle = _fim_parts_of(rec)
            cleaned_rows.append(
                {
                    "mode": mode,
                    "prompt": prompt,
                    "middle": middle,
                    "language": rec.get("language", "unknown"),
                    "source": rec.get("source", "unknown"),
                    "license": rec.get("license", "unknown"),
                }
            )
        else:
            msgs = _normalize_chat_record_messages(rec, mode)
            cleaned_rows.append(
                {
                    "mode": mode,
                    "messages": msgs,
                    "language": rec.get("language", "unknown"),
                    "source": rec.get("source", "unknown"),
                    "license": rec.get("license", "unknown"),
                }
            )

    cleaned_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cleaned_path, "w", encoding="utf-8", newline="\n") as f:
        for row in cleaned_rows:
            f.write(json.dumps(row) + "\n")

    tok = _load_tokenizer(tokenizer, model_id, byte_fallback)
    vocab = _effective_vocab_size(tok)
    tok_dir.mkdir(parents=True, exist_ok=True)

    n_records = 0
    n_skipped = 0
    n_tokens = 0
    sources: Dict[str, int] = {}
    mode_counts: Dict[str, int] = {m: 0 for m in VALID_DUAL_MODES}

    with open(tokenized_path, "w", encoding="utf-8", newline="\n") as f:
        for row in cleaned_rows:
            out = _tokenize_and_mask_record(row, tok, max_seq_len, vocab)
            if out is None:
                n_skipped += 1
                continue
            f.write(json.dumps(out) + "\n")
            n_records += 1
            n_tokens += len(out["input_ids"])
            mode_counts[row["mode"]] = mode_counts.get(row["mode"], 0) + 1
            src = row["source"]
            sources[src] = sources.get(src, 0) + 1

    manifest = {
        "form": "dual_mode",
        "dual_mode": True,
        "tokenizer": tokenizer,
        "model_id": getattr(tok, "name_or_path", None) if not byte_fallback else None,
        "byte_fallback": byte_fallback,
        "template": "qwen-chatml",
        "chat_eos": CHAT_EOS,
        "seq_len": seq_len,
        "max_seq_len": max_seq_len,
        "n_records": n_records,
        "n_skipped": n_skipped,
        "n_decontam_dropped": n_decontam_dropped,
        "n_tokens": n_tokens,
        "mode_counts": mode_counts,
        "sources": sources,
        "cleaned_path": str(cleaned_path),
        "tokenized_path": str(tokenized_path),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--sources",
        nargs="+",
        default=["handauthored"],
        choices=DUAL_MODE_SOURCES,
        help="clean-license dual-mode SFT sources to include",
    )
    ap.add_argument(
        "--out-root",
        type=Path,
        default=Path("data/shared"),
        help="root for the shared prefix (writes <root>/sft/...)",
    )
    ap.add_argument(
        "--tokenizer",
        choices=("m12", "qwen3", "qwen25", "olmo", "starcoder2"),
        default="m12",
    )
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--byte-fallback", action="store_true", help="offline testing only")
    ap.add_argument("--seq-len", type=int, default=2048, help="tokenized-prefix dir width (m12-2k)")
    ap.add_argument(
        "--max-seq-len",
        type=int,
        default=2048,
        help="drop examples longer than this (never truncate)",
    )
    ap.add_argument("--max-per-source", type=int, default=None)
    args = ap.parse_args(argv)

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


if __name__ == "__main__":
    main()

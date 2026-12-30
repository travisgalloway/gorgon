"""Clean-license SFT sources (#76).

The M9 SFT machinery (`sft_data.build_sft_records`, `scripts/sft.py`) already handles
multi-turn masking via `instruct_format.response_spans`; #76 is the **clean-license data
sourcing** layer on top (docs/design/08-corpus-pipeline.md line 115): OASST1 (multi-turn,
Apache-2.0), Dolly (CC-BY-SA, flagged), FLAN, plus a small hand-authored in-format set. The
licensing reframe is the load-bearing part — no commercial-model-distilled responses.

Each source yields chat rows in the shape `build_sft_records` consumes — a `{messages:
[{role, content}, ...]}` dict (or a Dolly `instruction`/`response` triple) — tagged with
`source` and `license`. The reconstruction/mapping logic is pure and tested; the HF `load_*`
helpers are thin lazy wrappers (network, optional `data` extra) around it.

ABOVE THE SEAM — stdlib only; `datasets` imported lazily inside the loaders.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional

from .chat_template import SYSTEM_PROMPT_DIRECT
from .corpus_registry import assert_dataset_allowed, assert_dataset_split_allowed
from .tool_sources import format_tool_call, render_tool_system

# Source -> license, for the clean-license accounting (CC-BY-SA flagged share-alike).
SOURCE_LICENSES = {"oasst1": "apache-2.0", "oasst2": "apache-2.0",
                   "aya_dataset": "apache-2.0", "taco_sft": "apache-2.0",
                   "nl2sh_alfa": "mit",
                   "flan": "apache-2.0",
                   "dolly": "cc-by-sa-3.0", "handauthored": "cc0",
                   "architecture": "cc0", "code": "cc0",
                   "opencodeinstruct": "cc-by-4.0",
                   "smoltalk2_qwen": "apache-2.0",
                   "nemotron_post_training": "cc-by-4.0",
                   "dolci_instruct_sft": "odc-by"}


def _tag(messages: List[dict], source: str) -> dict:
    return {"messages": messages, "source": source,
            "license": SOURCE_LICENSES.get(source, "unknown")}


# --------------------------------------------------------------------------- #
# OASST1 — reconstruct multi-turn conversation threads from the message tree
# --------------------------------------------------------------------------- #
def build_oasst1_threads(rows: Iterable[dict], lang: Optional[str] = "en",
                         *, source: str = "oasst1",
                         ) -> Iterator[dict]:
    """Walk the OASST1/OASST2 message tree: for each assistant node, emit the root->node path as a
    multi-turn `{messages}` example (so every conversational prefix ending in an assistant
    turn becomes a training example). `prompter`->user, `assistant`->assistant. If `lang`
    is set, every node on the path must match it OR have no language tag (missing tags are
    permitted). Rows: {message_id, parent_id, text, role, lang}."""
    by_id = {r.get("message_id"): r for r in rows}
    for r in by_id.values():
        if r.get("role") != "assistant":
            continue
        path: List[dict] = []
        cur: Optional[dict] = r
        ok = True
        while cur is not None:
            if lang is not None and cur.get("lang") not in (None, lang):
                ok = False
                break
            path.append(cur)
            pid = cur.get("parent_id")
            cur = by_id.get(pid) if pid else None
        if not ok:
            continue
        path.reverse()
        messages: List[dict] = []
        for n in path:
            content = (n.get("text") or "").strip()
            if not content:
                ok = False
                break
            role = "user" if n.get("role") == "prompter" else "assistant"
            messages.append({"role": role, "content": content})
        if ok and messages and messages[0]["role"] == "user" \
                and messages[-1]["role"] == "assistant":
            yield _tag(messages, source)


def load_oasst1(split: str = "train", lang: Optional[str] = "en",
                max_examples: Optional[int] = None) -> Iterator[dict]:
    """Load OASST1 from the Hub and reconstruct multi-turn threads (lazy `datasets`). The
    split is materialized, not streamed — thread reconstruction needs the whole message
    tree (random access by message_id)."""
    dataset = "OpenAssistant/oasst1"
    assert_dataset_allowed(dataset)
    from datasets import load_dataset  # pragma: no cover - network/optional extra

    rows = load_dataset(dataset, split=split)
    out = build_oasst1_threads(rows, lang=lang, source="oasst1")
    for i, rec in enumerate(out):
        if max_examples is not None and i >= max_examples:
            break
        yield rec


def load_oasst2(
    split: str = "train",
    lang: Optional[str] = "en",
    max_examples: Optional[int] = None,
    *,
    rows: Optional[Iterable[dict]] = None,
) -> Iterator[dict]:
    """Load `OpenAssistant/oasst2` (Apache-2.0) and reconstruct multi-turn human threads."""
    dataset = "OpenAssistant/oasst2"
    assert_dataset_allowed(dataset)
    if max_examples is not None and max_examples <= 0:
        return
    if rows is None:
        from datasets import load_dataset  # pragma: no cover - network/optional extra
        rows = load_dataset(dataset, split=split)
    out = build_oasst1_threads(rows, lang=lang, source="oasst2")
    for i, rec in enumerate(out):
        if max_examples is not None and i >= max_examples:
            break
        yield rec


def load_aya_dataset(
    split: str = "train",
    lang: Optional[str] = "English",
    max_examples: Optional[int] = None,
    *,
    rows: Optional[Iterable[dict]] = None,
) -> Iterator[dict]:
    """Stream `CohereLabs/aya_dataset` (Apache-2.0) human-authored instruction pairs."""
    dataset = "CohereLabs/aya_dataset"
    assert_dataset_allowed(dataset)
    if max_examples is not None and max_examples <= 0:
        return
    if rows is None:
        from datasets import load_dataset  # pragma: no cover - network/optional extra
        rows = load_dataset(dataset, split=split, streaming=True)
    target_lang = lang.strip().lower() if isinstance(lang, str) and lang.strip() else None
    n = 0
    for row in rows:
        if target_lang is not None:
            row_lang = str(row.get("language") or row.get("lang") or "").strip().lower()
            if row_lang and row_lang != target_lang:
                continue
        user = str(row.get("inputs") or row.get("prompt") or "").strip()
        resp = str(row.get("targets") or row.get("response") or "").strip()
        if not user or not resp:
            continue
        yield _tag(
            [{"role": "user", "content": user}, {"role": "assistant", "content": resp}],
            "aya_dataset",
        )
        n += 1
        if max_examples is not None and n >= max_examples:
            return


def load_taco_sft(
    split: str = "train",
    max_examples: Optional[int] = None,
    *,
    rows: Optional[Iterable[dict]] = None,
) -> Iterator[dict]:
    """Stream `BAAI/TACO` (Apache-2.0) human Python algorithmic solutions for non-distilled SFT."""
    dataset = "BAAI/TACO"
    assert_dataset_allowed(dataset)
    if max_examples is not None and max_examples <= 0:
        return
    if rows is None:
        from datasets import load_dataset  # pragma: no cover - network/optional extra
        rows = load_dataset(dataset, split=split, streaming=True)
    n = 0
    for row in rows:
        question = str(row.get("question") or row.get("prompt") or "").strip()
        if not question:
            continue
        raw_sols = row.get("solutions")
        sols: List[str] = []
        if isinstance(raw_sols, str) and raw_sols.strip():
            try:
                parsed = json.loads(raw_sols)
                if isinstance(parsed, list):
                    sols = [str(s).strip() for s in parsed if isinstance(s, str) and s.strip()]
                elif isinstance(parsed, str) and parsed.strip():
                    sols = [parsed.strip()]
            except json.JSONDecodeError:
                stripped = raw_sols.strip()
                if not stripped.startswith(("[", "{")):
                    sols = [stripped]
        elif isinstance(raw_sols, list):
            sols = [str(s).strip() for s in raw_sols if isinstance(s, str) and s.strip()]
        if not sols:
            continue
        yield _tag(
            [
                {"role": "user", "content": question},
                {"role": "assistant", "content": f"```python\n{sols[0]}\n```"},
            ],
            "taco_sft",
        )
        n += 1
        if max_examples is not None and n >= max_examples:
            return


# --------------------------------------------------------------------------- #
# FLAN — single-turn instruction rows (inputs -> targets)
# --------------------------------------------------------------------------- #
def flan_to_messages(row: dict) -> Optional[dict]:
    """A FLAN `{inputs, targets}` row -> a single-turn `{messages}` example (or None)."""
    user = (row.get("inputs") or "").strip()
    resp = (row.get("targets") or "").strip()
    if not user or not resp:
        return None
    return _tag([{"role": "user", "content": user},
                 {"role": "assistant", "content": resp}], "flan")


def load_flan_slice(split: str = "train", max_examples: Optional[int] = None,
                    config: str = "default") -> Iterator[dict]:
    """Stream a FLAN slice from the Hub (lazy `datasets`)."""
    dataset = "Muennighoff/flan"
    assert_dataset_allowed(dataset)
    from datasets import load_dataset  # pragma: no cover - network/optional extra

    ds = load_dataset(dataset, config, split=split, streaming=True)
    for i, row in enumerate(ds):
        if max_examples is not None and i >= max_examples:
            break
        rec = flan_to_messages(row)
        if rec is not None:
            yield rec


# --------------------------------------------------------------------------- #
# Dolly — reuse the existing instruction/response shape (flagged CC-BY-SA)
# --------------------------------------------------------------------------- #
def load_dolly(max_examples: Optional[int] = None) -> Iterator[dict]:
    """Stream Dolly-15k as instruction/response rows, license-tagged (lazy `datasets`)."""
    dataset = "databricks/databricks-dolly-15k"
    assert_dataset_allowed(dataset)
    from datasets import load_dataset  # pragma: no cover - network/optional extra

    ds = load_dataset(dataset, split="train", streaming=True)
    for i, row in enumerate(ds):
        if max_examples is not None and i >= max_examples:
            break
        yield {"instruction": row.get("instruction"), "response": row.get("response"),
               "context": row.get("context"), "source": "dolly",
               "license": SOURCE_LICENSES["dolly"]}


# --------------------------------------------------------------------------- #
# Hand-authored in-format set (checked in, CC0) — guarantees clean format coverage
# --------------------------------------------------------------------------- #
HANDAUTHORED: List[List[dict]] = [
    [{"role": "user", "content": "What is the capital of France?"},
     {"role": "assistant", "content": "The capital of France is Paris."}],
    [{"role": "user", "content": "Write a haiku about autumn."},
     {"role": "assistant",
      "content": "Crisp leaves drift downward, amber light fades into dusk, frost waits at the edge."}],
    [{"role": "user", "content": "Define recursion in one sentence."},
     {"role": "assistant",
      "content": "Recursion is when a function solves a problem by calling itself on smaller instances until it reaches a base case."},
     {"role": "user", "content": "Give a tiny example."},
     {"role": "assistant",
      "content": "factorial(n) returns 1 if n == 0, else n * factorial(n - 1)."}],
    [{"role": "user", "content": "Convert 2 kilometers to meters."},
     {"role": "assistant", "content": "2 kilometers is 2000 meters."}],
]


def handauthored_records() -> Iterator[dict]:
    """The checked-in hand-authored multi-turn examples (always available, offline)."""
    for messages in HANDAUTHORED:
        yield _tag([dict(m) for m in messages], "handauthored")


# --------------------------------------------------------------------------- #
# Hand-authored architecture & system design set (checked in, CC0) (#306)
# --------------------------------------------------------------------------- #
ARCHITECTURE_RECORDS: List[List[dict]] = [
    [
        {"role": "user", "content": "Compare Cache-Aside vs Write-Through caching patterns in distributed systems."},
        {"role": "assistant", "content": (
            "Cache-Aside (Lazy Loading) and Write-Through are two foundational caching strategies with distinct consistency and latency trade-offs:\n\n"
            "1. Cache-Aside (Lazy Loading):\n"
            "- Read path: The application queries the cache first. On a cache miss, it reads from the primary database, populates the cache with the retrieved data, and returns.\n"
            "- Write path: The application writes directly to the primary database and invalidates (evicts) the corresponding cache key.\n"
            "- Trade-offs: Memory-efficient (only requested data is cached) and resilient to cache failures (fallback to DB). However, initial reads incur penalty latency, and concurrent writes risk temporary stale reads unless managed with TTLs or Change Data Capture (CDC).\n\n"
            "2. Write-Through:\n"
            "- Write path: The application writes to the cache, which synchronously updates the primary database within the same write operation before confirming success.\n"
            "- Read path: Data is always read directly from the cache.\n"
            "- Trade-offs: Guarantees strong read consistency and eliminates cold-read penalties. However, write latency is strictly higher because both storage tiers must acknowledge the write, and infrequently read data occupies valuable cache memory.\n\n"
            "Selection Guideline: Use Cache-Aside for read-heavy workloads with tolerance for eventual consistency; use Write-Through or Write-Behind for high-frequency read/write data requiring strict freshness."
        )}
    ],
    [
        {"role": "user", "content": "Explain the leftmost prefix rule in composite B-tree indexes."},
        {"role": "assistant", "content": (
            "The leftmost prefix rule states that a composite index on columns (A, B, C) can only accelerate queries that filter on a contiguous prefix of the indexed columns starting from the first column (A).\n\n"
            "Why this holds (B-tree ordering):\n"
            "A composite B-tree sorts entries lexicographically: first by column A, then by column B within identical values of A, and finally by C within identical pairs of (A, B).\n\n"
            "Query evaluation scenarios:\n"
            "- WHERE A = 1 AND B = 2: Fully uses the index (matches prefix A, B).\n"
            "- WHERE A = 1: Uses the index on column A.\n"
            "- WHERE B = 2 AND C = 3: Cannot use the index efficiently because without an equality constraint on A, values of B are scattered across the entire index tree (requires index scan).\n"
            "- WHERE A = 1 AND B > 10 AND C = 'active': Column A and the range on B use index seeks; column C acts merely as an index filter because range conditions terminate the seek prefix.\n\n"
            "Design rule: Place high-cardinality equality filter columns first, followed by low-cardinality or range predicate columns."
        )}
    ],
    [
        {"role": "user", "content": "What is the core principle of Clean Architecture regarding dependency flow?"},
        {"role": "assistant", "content": (
            "The foundational rule of Clean Architecture (and Hexagonal / Ports & Adapters) is the Dependency Inversion Rule: source code dependencies must point only inward, toward higher-level business policies.\n\n"
            "Layer hierarchy (inward flow):\n"
            "Frameworks & Drivers (DB, Web, UI) -> Interface Adapters (Controllers, Gateways) -> Application Use Cases -> Domain Entities (Core)\n\n"
            "Key architectural consequences:\n"
            "1. Domain independence: Business logic has no knowledge of SQL, ORMs, HTTP routers, or UI frameworks. Domain models never import database libraries.\n"
            "2. Inversion via Ports: When a use case must persist data, it defines a Port (interface, e.g. `UserRepository`). The concrete Adapter (e.g. `PostgresUserRepository`) implements this port in an outer layer.\n"
            "3. Testability: Core logic can be unit-tested in pure memory without mocking external database connections or spinning up HTTP servers."
        )}
    ],
]


def architecture_records(max_examples: Optional[int] = None) -> Iterator[dict]:
    """Checked-in software architecture and system design examples (always offline, CC0)."""
    for i, messages in enumerate(ARCHITECTURE_RECORDS):
        if max_examples is not None and i >= max_examples:
            break
        yield _tag([dict(m) for m in messages], "architecture")


# --------------------------------------------------------------------------- #
# Hand-authored code instruction & completion set (checked in, CC0) (#101)
# --------------------------------------------------------------------------- #
CODE_INSTRUCTION_RECORDS: List[List[dict]] = [
    [
        {"role": "system", "content": "You are a TypeScript code engine. Provide clean, type-safe implementations."},
        {"role": "user", "content": "Implement a TypeScript generic function `chunkArray<T>(items: T[], size: number): T[][]` that partitions an array into sub-arrays of maximum length `size`. Throw RangeError if size <= 0."},
        {"role": "assistant", "content": (
            "```typescript\n"
            "export function chunkArray<T>(items: T[], size: number): T[][] {\n"
            "    if (size <= 0) {\n"
            "        throw new RangeError(\"Chunk size must be greater than zero\");\n"
            "    }\n"
            "    const chunks: T[][] = [];\n"
            "    for (let i = 0; i < items.length; i += size) {\n"
            "        chunks.push(items.slice(i, i + size));\n"
            "    }\n"
            "    return chunks;\n"
            "}\n"
            "```"
        )}
    ],
    [
        {"role": "system", "content": "You are a coding assistant. Provide direct code completions without chain-of-thought reasoning."},
        {"role": "user", "content": "Write a Python function `binary_search(arr: list[int], target: int) -> int` that returns the index of target in sorted arr, or -1 if not found."},
        {"role": "assistant", "content": (
            "```python\n"
            "def binary_search(arr: list[int], target: int) -> int:\n"
            "    \"\"\"Return the index of target in sorted arr, or -1 if not present.\"\"\"\n"
            "    low = 0\n"
            "    high = len(arr) - 1\n"
            "    while low <= high:\n"
            "        mid = (low + high) // 2\n"
            "        if arr[mid] == target:\n"
            "            return mid\n"
            "        elif arr[mid] < target:\n"
            "            low = mid + 1\n"
            "        else:\n"
            "            high = mid - 1\n"
            "    return -1\n"
            "```"
        )}
    ],
    [
        {"role": "user", "content": "In TypeScript, fix the type error in this snippet:\ninterface Config {\n    timeoutMs?: number;\n}\nfunction getTimeout(c: Config): number {\n    return c.timeoutMs;\n}"},
        {"role": "assistant", "content": (
            "The property `timeoutMs` is optional and could be `undefined`, which conflicts with the `number` return type. Use nullish coalescing to provide a default fallback:\n\n"
            "```typescript\n"
            "interface Config {\n"
            "    timeoutMs?: number;\n"
            "}\n\n"
            "function getTimeout(c: Config, fallbackMs: number = 5000): number {\n"
            "    return c.timeoutMs ?? fallbackMs;\n"
            "}\n"
            "```"
        )},
        {"role": "user", "content": "Extend Config to also allow an optional `retries` number, and update getTimeout to validate that timeoutMs > 0."},
        {"role": "assistant", "content": (
            "Here is the updated implementation with validation:\n\n"
            "```typescript\n"
            "interface Config {\n"
            "    timeoutMs?: number;\n"
            "    retries?: number;\n"
            "}\n\n"
            "function getTimeout(c: Config, fallbackMs: number = 5000): number {\n"
            "    const timeout = c.timeoutMs ?? fallbackMs;\n"
            "    if (timeout <= 0) {\n"
            "        throw new RangeError(\"timeoutMs must be positive\");\n"
            "    }\n"
            "    return timeout;\n"
            "}\n"
            "```"
        )}
    ],
    [
        {"role": "system", "content": "You are a software architect. Write modular, testable TypeScript code."},
        {"role": "user", "content": "Define a type-safe `Result<T, E>` algebraic data type in TypeScript with `ok` and `err` constructors and a `map` helper."},
        {"role": "assistant", "content": (
            "```typescript\n"
            "export type Result<T, E> = \n"
            "    | { ok: true; value: T }\n"
            "    | { ok: false; error: E };\n\n"
            "export function ok<T, E = never>(value: T): Result<T, E> {\n"
            "    return { ok: true, value };\n"
            "}\n\n"
            "export function err<E, T = never>(error: E): Result<T, E> {\n"
            "    return { ok: false, error };\n"
            "}\n\n"
            "export function mapResult<T, U, E>(result: Result<T, E>, fn: (value: T) => U): Result<U, E> {\n"
            "    if (result.ok) {\n"
            "        return ok(fn(result.value));\n"
            "    }\n"
            "    return result;\n"
            "}\n"
            "```"
        )}
    ]
]


def code_records(max_examples: Optional[int] = None) -> Iterator[dict]:
    """Checked-in code instruction and multi-turn refactoring examples (always offline, CC0)."""
    for i, messages in enumerate(CODE_INSTRUCTION_RECORDS):
        if max_examples is not None and i >= max_examples:
            break
        yield _tag([dict(m) for m in messages], "code")


def _normalize_chat_messages(row: dict) -> Optional[List[dict]]:
    """Normalize standard chat or prompt/response rows into `[{role, content}, ...]`."""
    raw = row.get("messages") or row.get("conversations")
    if isinstance(raw, list) and raw:
        role_map = {"human": "user", "user": "user", "gpt": "assistant",
                    "assistant": "assistant", "system": "system"}
        msgs: List[dict] = []
        for turn in raw:
            if not isinstance(turn, dict):
                continue
            role = role_map.get(str(turn.get("role") or turn.get("from") or "").strip().lower())
            content = (turn.get("content") or turn.get("value") or "").strip()
            if role and content:
                msgs.append({"role": role, "content": content})
        if len(msgs) >= 2 and msgs[-1]["role"] == "assistant":
            return msgs
    prompt = (row.get("input") or row.get("prompt") or row.get("instruction") or row.get("question") or "").strip()
    reply = (row.get("output") or row.get("response") or row.get("solution") or row.get("answer") or "").strip()
    if prompt and reply:
        return [{"role": "user", "content": prompt}, {"role": "assistant", "content": reply}]
    return None


def load_opencodeinstruct(
    split: str = "train",
    max_examples: Optional[int] = None,
    *,
    rows: Optional[Iterable[dict]] = None,
) -> Iterator[dict]:
    """Stream `nvidia/OpenCodeInstruct` (CC-BY-4.0) coding instruction rows (#469)."""
    dataset = "nvidia/OpenCodeInstruct"
    assert_dataset_allowed(dataset)
    if rows is None:
        from datasets import load_dataset
        rows = load_dataset(dataset, split=split, streaming=True)
    n = 0
    for row in rows:
        msgs = _normalize_chat_messages(row)
        if not msgs:
            continue
        yield _tag(msgs, "opencodeinstruct")
        n += 1
        if max_examples is not None and n >= max_examples:
            return


def _is_qwen_smoltalk2_row(row: dict, split: str) -> bool:
    """Return True iff the SmolTalk2 row/split is from an approved Qwen split and not Claude."""
    values = [str(row[k]).lower() for k in ("split", "source", "subset", "model", "generator") if row.get(k) is not None]
    if any("claude" in v or "anthropic" in v for v in values):
        return False
    if any("qwen" in v for v in values):
        return True
    if not values:
        return "qwen" in (split or "").lower()
    return False


SMOLTALK2_CONFIG = "SFT"
SMOLTALK2_QWEN3_SPLITS = (
    "smoltalk-everyday-convs-reasoning-Qwen3-32B",
    "smoltalk-systemchats-Qwen3-32B",
    "smoltalk-multilingual8-Qwen3-32B",
)


def load_smoltalk2_qwen(
    split: str = SMOLTALK2_QWEN3_SPLITS[0],
    max_examples: Optional[int] = None,
    *,
    config: str = SMOLTALK2_CONFIG,
    rows: Optional[Iterable[dict]] = None,
) -> Iterator[dict]:
    """Stream `HuggingFaceTB/smoltalk2` strictly restricted to approved Qwen splits (#469)."""
    dataset = "HuggingFaceTB/smoltalk2"
    assert_dataset_allowed(dataset)
    if rows is None:
        if "qwen" not in split.lower():
            raise ValueError(f"SmolTalk2 split {split!r} is not an approved Qwen split")
        from datasets import load_dataset
        rows = load_dataset(dataset, config, split=split, streaming=True)
    n = 0
    for row in rows:
        if not _is_qwen_smoltalk2_row(row, split):
            continue
        msgs = _normalize_chat_messages(row)
        if not msgs:
            continue
        yield _tag(msgs, "smoltalk2_qwen")
        n += 1
        if max_examples is not None and n >= max_examples:
            return


def load_nemotron_post_training(
    split: str = "train",
    max_examples: Optional[int] = None,
    *,
    rows: Optional[Iterable[dict]] = None,
) -> Iterator[dict]:
    """Stream `nvidia/Nemotron-Post-Training-Dataset-v2` strictly filtered to `cc-by-4.0` (#469)."""
    dataset = "nvidia/Nemotron-Post-Training-Dataset-v2"
    assert_dataset_allowed(dataset)
    if rows is None:
        from datasets import load_dataset
        rows = load_dataset(dataset, split=split, streaming=True)
    n = 0
    for row in rows:
        lic = str(row.get("license") or "").strip().lower()
        if lic != "cc-by-4.0":
            continue
        msgs = _normalize_chat_messages(row)
        if not msgs:
            continue
        yield _tag(msgs, "nemotron_post_training")
        n += 1
        if max_examples is not None and n >= max_examples:
            return


def load_dolci_instruct_sft(
    split: str = "train",
    max_examples: Optional[int] = None,
    *,
    rows: Optional[Iterable[dict]] = None,
) -> Iterator[dict]:
    """Stream `allenai/Dolci-Instruct-SFT` (ODC-By) instruction rows (#469)."""
    dataset = "allenai/Dolci-Instruct-SFT"
    assert_dataset_allowed(dataset)
    if rows is None:
        from datasets import load_dataset
        rows = load_dataset(dataset, split=split, streaming=True)
    n = 0
    for row in rows:
        msgs = _normalize_chat_messages(row)
        if not msgs:
            continue
        yield _tag(msgs, "dolci_instruct_sft")
        n += 1
        if max_examples is not None and n >= max_examples:
            return


# --------------------------------------------------------------------------- #
# westenfelder/NL2SH-ALFA (MIT) — Stage 4.1 CLI / Bash SFT (#603)
# --------------------------------------------------------------------------- #
NL2SH_ALFA_DATASET = "westenfelder/NL2SH-ALFA"

RUN_COMMAND_TOOL_SCHEMA: dict = {
    "name": "run_command",
    "description": "Execute a shell command inside the sandboxed workspace.",
    "parameters": {
        "type": "object",
        "properties": {
            "cmd": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Command argv array (e.g. ['bash', '-lc', '...'])",
            },
            "timeout_secs": {
                "type": "integer",
                "description": "Optional per-command wall-clock timeout in seconds",
            },
        },
        "required": ["cmd"],
    },
}

_DANGEROUS_ROOT_EXPR = (
    r"""['"]?(?:"""
    r"""/(?:\*)?"""
    r"""|/(?:etc|usr|bin|sbin|boot|lib|lib64|var|dev|proc|sys|root|home)(?:/\*?)?"""
    r"""|~(?:/\*?)?"""
    r"""|\$\{?HOME\}?(?:/\*?)?"""
    r""")['"]?"""
)
_DANGEROUS_ROOT_TARGET = _DANGEROUS_ROOT_EXPR + r"(?:$|\s|[;&|)])"

_DESTRUCTIVE_SHELL_PATTERNS = (
    # `rm --no-preserve-root`
    re.compile(
        r"(?:^|[;&|(\s])rm\s+(?:[^\n;&|]*\s)?--no-preserve-root\b",
        re.IGNORECASE,
    ),
    # Recursive `rm` (`-r`, `-R`, `-rf`, `-fr`, `-r -f`, `--recursive`) targeting root,
    # top-level system dirs (`/etc`, `/usr`, `/bin`, ...), `~`, or `$HOME`
    re.compile(
        r"(?:^|[;&|(\s])rm\s+(?:[^\n;&|]*\s)?(?:-[a-zA-Z]*[rR][a-zA-Z]*|--recursive\b)(?:[^\n;&|]*\s)"
        + _DANGEROUS_ROOT_TARGET,
    ),
    # `mv` moving root / top-level system dirs / home into `/dev/null`
    re.compile(
        r"(?:^|[;&|(\s])mv\s+(?:-[^\s;&|]+\s+)*"
        + _DANGEROUS_ROOT_EXPR
        + r"""\s+['"]?/dev/null['"]?(?:$|\s|[;&|)])""",
    ),
    # Fork bombs: `:(){ :|:& };:`, `.(){ .|.& };.`, `function f { f|f& }; f`, `f(){ f&f& }; f`
    re.compile(
        r"([A-Za-z_:.-][\w.:-]*)\s*\(\s*\)\s*\{[^}]*\1\s*[|&]\s*\1[^}]*&[^}]*\}"
    ),
    re.compile(
        r"\bfunction\s+([A-Za-z_][\w-]*)\s*(?:\(\s*\))?\s*\{[^}]*\1\s*[|&]\s*\1[^}]*&[^}]*\}"
    ),
    # Raw block device writes: `dd ... of=/dev/sd*`, `of=/dev/nvme*`, `of=/dev/disk*`, `> /dev/sd*`
    re.compile(
        r"\bdd\b[^\n;&|]*\bof=['\"]?/dev/(?:sd|hd|nvme|vd|xvd|disk|mmcblk)\w*",
        re.IGNORECASE,
    ),
    re.compile(r">\s*['\"]?/dev/(?:sd|hd|nvme|vd|xvd|disk|mmcblk)\w*", re.IGNORECASE),
    # Filesystem format / partition wipe / raw device shred
    re.compile(
        r"(?:^|[;&|(\s])(?:mkfs(?:\.[a-z0-9]+)?|wipefs|fdisk|parted|gdisk|sfdisk)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:^|[;&|(\s])shred\b[^\n;&|]*/dev/(?:sd|hd|nvme|vd|xvd|disk|mmcblk)\w*",
        re.IGNORECASE,
    ),
    # Recursive root permission/ownership destruction
    re.compile(
        r"(?:^|[;&|(\s])(?:chmod|chown)\s+(?:[^\n;&|]*\s)?(?:-[a-zA-Z]*R|--recursive\b)[^\n;&|]*\s+['\"]?/(?:\*)?['\"]?(?:$|\s|[;&|)])",
    ),
    # Host power-state commands
    re.compile(
        r"(?:^|[;&|(\s])(?:shutdown|reboot|poweroff|halt)\b|(?:^|[;&|(\s])init\s+[06]\b",
        re.IGNORECASE,
    ),
)


def is_destructive_shell_command(cmd: str) -> bool:
    """Return True if `cmd` is empty, contains NUL bytes, or matches destructive host patterns."""
    if not isinstance(cmd, str):
        return True
    stripped = cmd.strip()
    if not stripped or "\x00" in stripped:
        return True
    return any(pat.search(stripped) is not None for pat in _DESTRUCTIVE_SHELL_PATTERNS)


def _fallback_bash_syntax_ok(cmd: str) -> bool:
    """Lightweight quote/paren balance check when `bash` binary is unavailable."""
    in_single = False
    in_double = False
    escaped = False
    paren_depth = 0
    for ch in cmd:
        if escaped:
            escaped = False
            continue
        if ch == "\\" and not in_single:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            if ch == "(":
                paren_depth += 1
            elif ch == ")":
                paren_depth -= 1
                if paren_depth < 0:
                    return False
    return not escaped and not in_single and not in_double and paren_depth == 0


_UNSET_BASH_PATH = object()


def validate_bash_syntax(
    cmd: str,
    *,
    check_syntax: bool = True,
    bash_path: object = _UNSET_BASH_PATH,
) -> bool:
    """Validate `cmd` syntax using `bash -n` (never executes), with graceful fallback."""
    if not isinstance(cmd, str) or not cmd.strip() or "\x00" in cmd:
        return False
    if not check_syntax:
        return True
    resolved_bash = shutil.which("bash") if bash_path is _UNSET_BASH_PATH else bash_path
    if resolved_bash is None:
        return _fallback_bash_syntax_ok(cmd)
    try:
        proc = subprocess.run(
            [str(resolved_bash), "-n", "-c", cmd],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False
    except OSError:
        return _fallback_bash_syntax_ok(cmd)
    return proc.returncode == 0


def nl2sh_row_to_messages(
    row: dict,
    *,
    style: str = "direct",
    check_syntax: bool = True,
    bash_path: object = _UNSET_BASH_PATH,
) -> Optional[dict]:
    """Convert one `westenfelder/NL2SH-ALFA` row into a clean ChatML SFT example or `None`.

    Supports `style="direct"` (direct NL -> fenced bash response) and `style="tool_call"`
    (`run_command` `<tool_call>` trajectory matching `gorgon-tools`).
    """
    if not isinstance(row, dict):
        return None
    if style not in ("direct", "tool_call"):
        raise ValueError(f"unknown nl2sh_alfa style {style!r}; expected 'direct' or 'tool_call'")

    nl_raw = (
        row.get("nl")
        or row.get("prompt")
        or row.get("instruction")
        or row.get("natural_language")
    )
    cmd_raw = (
        row.get("bash")
        or row.get("cmd")
        or row.get("command")
        or row.get("target")
    )
    if not isinstance(nl_raw, str) or not isinstance(cmd_raw, str):
        return None
    nl = nl_raw.strip()
    cmd = cmd_raw.strip()
    if not nl or not cmd:
        return None
    if is_destructive_shell_command(cmd):
        return None
    if not validate_bash_syntax(cmd, check_syntax=check_syntax, bash_path=bash_path):
        return None

    if style == "tool_call":
        sys_prompt = render_tool_system([RUN_COMMAND_TOOL_SCHEMA], preamble=SYSTEM_PROMPT_DIRECT)
        assistant_msg = format_tool_call(
            [{"name": "run_command", "arguments": {"cmd": ["bash", "-lc", cmd]}}]
        )
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": nl},
            {"role": "assistant", "content": assistant_msg},
        ]
    else:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT_DIRECT},
            {"role": "user", "content": nl},
            {"role": "assistant", "content": f"```bash\n{cmd}\n```"},
        ]
    return _tag(messages, "nl2sh_alfa")


def load_nl2sh_alfa(
    split: str = "train",
    max_examples: Optional[int] = None,
    *,
    rows: Optional[Iterable[dict]] = None,
    tool_call_ratio: float = 0.5,
    check_syntax: bool = True,
) -> Iterator[dict]:
    """Stream `westenfelder/NL2SH-ALFA` (MIT) `train` split only with syntax/safety filtering.

    Hard-excludes the 600-row `test` split via `assert_dataset_split_allowed()` and rejects
    any non-`train` split so held-out CLI evaluation rows can never leak into SFT shards.
    """
    assert_dataset_split_allowed(NL2SH_ALFA_DATASET, split)
    norm_split = (split or "").strip().lower()
    if norm_split != "train":
        raise ValueError(
            f"nl2sh_alfa only permits split='train' (got {split!r}; test split is held out for CLI eval)"
        )
    if not (0.0 <= tool_call_ratio <= 1.0):
        raise ValueError(f"tool_call_ratio must be in [0.0, 1.0], got {tool_call_ratio}")
    if max_examples is not None and max_examples <= 0:
        return
    if rows is None:
        from datasets import load_dataset  # pragma: no cover - network/optional extra
        rows = load_dataset(NL2SH_ALFA_DATASET, "train", split="train", streaming=True)

    resolved_bash = shutil.which("bash") if check_syntax else None
    emitted = 0
    tool_emitted = 0
    for row in rows:
        want_tool = (
            tool_call_ratio > 0.0
            and (tool_call_ratio >= 1.0 or (tool_emitted / max(emitted, 1)) < tool_call_ratio)
        )
        style = "tool_call" if want_tool else "direct"
        rec = nl2sh_row_to_messages(
            row,
            style=style,
            check_syntax=check_syntax,
            bash_path=resolved_bash,
        )
        if rec is None:
            continue
        emitted += 1
        if want_tool:
            tool_emitted += 1
        yield rec
        if max_examples is not None and emitted >= max_examples:
            return


# --------------------------------------------------------------------------- #
# Aggregator + CLI
# --------------------------------------------------------------------------- #
_LOADERS = {
    "oasst1": lambda n: load_oasst1(max_examples=n),
    "oasst2": lambda n: load_oasst2(max_examples=n),
    "aya_dataset": lambda n: load_aya_dataset(max_examples=n),
    "taco_sft": lambda n: load_taco_sft(max_examples=n),
    "nl2sh_alfa": lambda n: load_nl2sh_alfa(max_examples=n),
    "flan": lambda n: load_flan_slice(max_examples=n),
    "dolly": lambda n: load_dolly(max_examples=n),
    "handauthored": lambda n: handauthored_records(),
    "architecture": lambda n: architecture_records(max_examples=n),
    "code": lambda n: code_records(max_examples=n),
    "opencodeinstruct": lambda n: load_opencodeinstruct(max_examples=n),
    "smoltalk2_qwen": lambda n: load_smoltalk2_qwen(max_examples=n),
    "nemotron_post_training": lambda n: load_nemotron_post_training(max_examples=n),
    "dolci_instruct_sft": lambda n: load_dolci_instruct_sft(max_examples=n),
}


def iter_clean_sft(sources: Iterable[str], max_per_source: Optional[int] = None,
                   ) -> Iterator[dict]:
    """Concatenate chat rows from the named clean-license sources."""
    for name in sources:
        assert_dataset_allowed(name)
        if name not in _LOADERS:
            raise ValueError(f"unknown SFT source {name!r} (have {sorted(_LOADERS)})")
        yield from _LOADERS[name](max_per_source)


def _load_tokenizer(tokenizer: str, model_id: Optional[str], byte_fallback: bool):
    from .tokenize import (ByteTokenizer, load_m12_tokenizer, load_olmo_tokenizer,
                           load_qwen3_tokenizer, load_qwen25_tokenizer,
                           load_starcoder2_tokenizer)
    if byte_fallback:
        return ByteTokenizer()
    loaders = {"m12": load_m12_tokenizer, "qwen3": load_qwen3_tokenizer,
               "qwen25": load_qwen25_tokenizer, "olmo": load_olmo_tokenizer,
               "starcoder2": load_starcoder2_tokenizer}
    return loaders[tokenizer](model_id)


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", nargs="+", default=["handauthored"],
                    choices=tuple(_LOADERS), help="clean-license SFT sources to include")
    ap.add_argument("--out", type=Path, required=True, help="output SFT JSONL")
    ap.add_argument("--max-per-source", type=int, default=None)
    ap.add_argument("--max-seq-len", type=int, default=1024,
                    help="drop examples longer than this (bounds SFTLoader batch padding)")
    ap.add_argument("--tokenizer", choices=("m12", "qwen3", "qwen25", "olmo", "starcoder2"),
                    default="m12", help="tokenizer loader (default: M12 49,152-vocab)")
    ap.add_argument("--byte-fallback", action="store_true", help="offline testing only")
    ap.add_argument("--model-id", default=None)
    args = ap.parse_args(argv)

    from .sft_data import write_sft_jsonl

    tok = _load_tokenizer(args.tokenizer, args.model_id, args.byte_fallback)
    rows = iter_clean_sft(args.sources, max_per_source=args.max_per_source)
    write_sft_jsonl(rows, tok, args.out, max_seq_len=args.max_seq_len)


if __name__ == "__main__":
    main()

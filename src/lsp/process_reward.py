"""RLCSF-style content-hashed diagnostic-delta process rewards (#497).

Implements deterministic, content-hashed diagnostic snapshots (`DiagnosticSnapshot`),
a bounded LRU `SnapshotCache`, structural + lexical anti-reward-hacking edit-safety
guards (`assess_edit_safety`), bounded step-level diagnostic-delta process rewards
(`compute_diagnostic_delta_reward`), and multi-step rollout aggregation
(`aggregate_rollout_process_rewards`).

ABOVE THE SEAM — stdlib + `src.lsp.diagnostics` only. Zero `mlx`/`torch`/`bitsandbytes`
imports and zero `src.train.*` imports (guarded by `tests/test_import_guard.py`).
Strictly isolated to Python/Linux RLVR reward verification and offline evaluation.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple, Union

from .diagnostics import (
    ESCAPE_HATCH_PATTERNS,
    Diagnostic,
)

# --------------------------------------------------------------------------- #
# Constants & Patterns
# --------------------------------------------------------------------------- #

#: Default severity weights for step-level diagnostic-delta scoring (#497).
#: 1=Error, 2=Warning, 3=Information, 4=Hint.
DEFAULT_PROCESS_SEVERITY_WEIGHTS: Dict[int, float] = {
    1: 1.0,
    2: 0.25,
    3: 0.05,
    4: 0.05,
}

_VALID_HATCH_MODES = ("superset", "directives", "none")

_TS_DIRECTIVE_HATCHES = frozenset({
    "ts_ignore",
    "ts_expect_error",
    "ts_nocheck",
    "as_any",
    "as_unknown_as",
})
_TS_RAW_HATCH_NAMES = frozenset({"ts_ignore", "ts_expect_error", "ts_nocheck"})

#: Multi-language suppression and stub escape hatches for CLI RLVR rollouts.
CLI_ESCAPE_HATCH_PATTERNS: Dict[str, re.Pattern[str]] = {
    "py_type_ignore": re.compile(r"#\s*type:\s*ignore\b"),
    "py_noqa": re.compile(r"#\s*noqa\b"),
    "py_pass_stub": re.compile(
        r"(?m)^\s*(?:async\s+)?def\s+[A-Za-z_]\w*\s*\([^)]*\)\s*(?:->[^:]+)?:\s*"
        r"(?:\n[ \t]+(?:pass|\.\.\.)[ \t]*(?:#[^\n]*)?$|[ \t]*(?:pass|\.\.\.)[ \t]*(?:#[^\n]*)?$)"
    ),
    "py_not_implemented": re.compile(r"\braise\s+NotImplementedError\b"),
    "rust_allow": re.compile(r"#!?\s*\[\s*allow\s*\([^)]*\)\s*\]"),
    "rust_todo_stub": re.compile(r"\b(?:todo|unimplemented)!\s*\("),
}

_CLI_RAW_HATCH_NAMES = frozenset({"py_type_ignore", "py_noqa"})
_CLI_DIRECTIVE_HATCH_NAMES = frozenset({"py_type_ignore", "py_noqa", "rust_allow"})
_PY_HATCH_NAMES = frozenset({"py_type_ignore", "py_noqa", "py_pass_stub", "py_not_implemented"})
_RUST_HATCH_NAMES = frozenset({"rust_allow", "rust_todo_stub"})

_WS_COLLAPSE_RE = re.compile(r"\s+")
_QUOTED_SYMBOL_RE = re.compile(r"['\"`]([A-Za-z_$][A-Za-z0-9_$]*)['\"`]")
_RUST_MACRO_OPEN_RE = re.compile(r"\s*[\(\[\{]")

# Declared symbol extraction patterns across TS/JS, Python, and Rust.
_SYMBOL_PATTERNS: Tuple[re.Pattern[str], ...] = (
    # TypeScript / JavaScript
    re.compile(r"\b(?:async\s+)?function\s+([A-Za-z_$][A-Za-z0-9_$]*)\b"),
    re.compile(r"\b(?:abstract\s+)?class\s+([A-Za-z_$][A-Za-z0-9_$]*)\b"),
    re.compile(r"\binterface\s+([A-Za-z_$][A-Za-z0-9_$]*)\b"),
    re.compile(r"\btype\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*(?:<[^>=]*>)?\s*="),
    re.compile(r"\benum\s+([A-Za-z_$][A-Za-z0-9_$]*)\b"),
    re.compile(
        r"\b(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*(?::[^=\n]+)?=\s*"
        r"(?:async\s+)?(?:\([^)]*\)|[A-Za-z_$][A-Za-z0-9_$]*)\s*(?::[^=\n]+)?=>"
    ),
    # Python
    re.compile(r"(?m)^\s*(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\("),
    re.compile(r"(?m)^\s*class\s+([A-Za-z_][A-Za-z0-9_]*)\s*[:(]"),
    # Rust
    re.compile(
        r"\b(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?(?:const\s+)?"
        r"fn\s+([A-Za-z_][A-Za-z0-9_]*)\b"
    ),
    re.compile(r"\b(?:pub(?:\([^)]*\))?\s+)?(?:struct|trait)\s+([A-Za-z_][A-Za-z0-9_]*)\b"),
)

# Keywords that could match generic patterns in edge cases; never treat as symbols.
_NON_SYMBOL_KEYWORDS = frozenset({
    "if", "else", "for", "while", "switch", "return", "new", "typeof", "void",
    "async", "await", "import", "export", "from", "default", "const", "let", "var",
})


# --------------------------------------------------------------------------- #
# Normalization & Content Hashing
# --------------------------------------------------------------------------- #

def normalize_source_text(source: str) -> str:
    """Normalize line endings (`\\r\\n` and `\\r` -> `\\n`) for deterministic hashing."""
    return source.replace("\r\n", "\n").replace("\r", "\n")


def _flatten_source(source: Union[str, Mapping[str, str]]) -> str:
    """Flatten single-file or multi-file source deterministically into one string."""
    if isinstance(source, str):
        return normalize_source_text(source)
    items = sorted(
        (str(k).replace("\\", "/"), normalize_source_text(str(v)))
        for k, v in source.items()
    )
    return "\n".join(content for _, content in items)


def hash_source_content(source: Union[str, Mapping[str, str]]) -> str:
    """Return deterministic SHA-256 hex digest for a single source string or
    path-keyed multi-file mapping.

    - Single `str`: normalizes `\\r\\n`/`\\r` to `\\n` and hashes UTF-8 bytes.
    - `Mapping[str, str]`: normalizes path separators to POSIX (`/`), sorts keys
      lexicographically, serializes canonical JSON `[[path, normalized_content], ...]`,
      and hashes UTF-8 bytes.
    """
    if isinstance(source, str):
        payload = normalize_source_text(source).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()
    if isinstance(source, Mapping):
        normalized_items = sorted(
            (str(k).replace("\\", "/"), normalize_source_text(str(v)))
            for k, v in source.items()
        )
        canonical = json.dumps(
            [[k, v] for k, v in normalized_items],
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    raise TypeError(f"source must be str or Mapping[str, str], got {type(source).__name__}")


def extract_symbol_from_message(message: str) -> Optional[str]:
    """Best-effort extraction of a quoted identifier from a compiler diagnostic message."""
    m = _QUOTED_SYMBOL_RE.search(message or "")
    if m is None:
        return None
    sym = m.group(1)
    return None if sym in _NON_SYMBOL_KEYWORDS else sym


# --------------------------------------------------------------------------- #
# Canonical Diagnostic Snapshot & Cache
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class DiagnosticEntry:
    """Canonical, JSON-serializable diagnostic record inside a `DiagnosticSnapshot`."""

    source: str
    code: str
    severity: int
    line: int
    col: int
    message: str
    symbol: Optional[str] = None

    def sort_key(self) -> Tuple[int, str, str, int, int, str, str]:
        return (
            self.severity,
            self.source,
            self.code,
            self.line,
            self.col,
            self.message,
            self.symbol or "",
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "code": self.code,
            "severity": self.severity,
            "line": self.line,
            "col": self.col,
            "message": self.message,
            "symbol": self.symbol,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DiagnosticEntry":
        return cls(
            source=str(data["source"]),
            code=str(data["code"]),
            severity=int(data["severity"]),
            line=int(data["line"]),
            col=int(data["col"]),
            message=str(data["message"]),
            symbol=None if data.get("symbol") is None else str(data["symbol"]),
        )

    @classmethod
    def from_diagnostic(cls, diag: Union[Diagnostic, "DiagnosticEntry"]) -> "DiagnosticEntry":
        if isinstance(diag, DiagnosticEntry):
            msg = _WS_COLLAPSE_RE.sub(" ", diag.message).strip()
            sym = diag.symbol if diag.symbol is not None else extract_symbol_from_message(msg)
            return cls(
                source=str(diag.source),
                code=str(diag.code),
                severity=int(diag.severity),
                line=int(diag.line),
                col=int(diag.col),
                message=msg,
                symbol=sym,
            )
        msg = _WS_COLLAPSE_RE.sub(" ", diag.message).strip()
        return cls(
            source=str(diag.source),
            code=str(diag.code),
            severity=int(diag.severity),
            line=int(diag.line),
            col=int(diag.col),
            message=msg,
            symbol=extract_symbol_from_message(msg),
        )


@dataclass(frozen=True)
class DiagnosticSnapshot:
    """Immutable, content-hashed diagnostic bundle for a single edit state."""

    content_hash: str
    diagnostics_hash: str
    bundle_hash: str
    sources: Tuple[str, ...]
    entries: Tuple[DiagnosticEntry, ...]
    error_count: int
    warning_count: int
    info_count: int
    hint_count: int
    code_counts: Dict[str, int]

    @property
    def total_count(self) -> int:
        return len(self.entries)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "content_hash": self.content_hash,
            "diagnostics_hash": self.diagnostics_hash,
            "bundle_hash": self.bundle_hash,
            "sources": list(self.sources),
            "entries": [e.to_dict() for e in self.entries],
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "info_count": self.info_count,
            "hint_count": self.hint_count,
            "code_counts": dict(self.code_counts),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DiagnosticSnapshot":
        entries = tuple(DiagnosticEntry.from_dict(e) for e in data["entries"])
        sources = tuple(str(s) for s in data["sources"])
        code_counts = {str(k): int(v) for k, v in sorted(data["code_counts"].items())}
        return cls(
            content_hash=str(data["content_hash"]),
            diagnostics_hash=str(data["diagnostics_hash"]),
            bundle_hash=str(data["bundle_hash"]),
            sources=sources,
            entries=entries,
            error_count=int(data["error_count"]),
            warning_count=int(data["warning_count"]),
            info_count=int(data["info_count"]),
            hint_count=int(data["hint_count"]),
            code_counts=code_counts,
        )


def build_diagnostic_snapshot(
    source: Union[str, Mapping[str, str]],
    diagnostics: Sequence[Union[Diagnostic, DiagnosticEntry]],
    *,
    sources: Optional[Sequence[str]] = None,
) -> DiagnosticSnapshot:
    """Build a canonical, content-hashed `DiagnosticSnapshot` from source and diagnostics."""
    content_hash = hash_source_content(source)
    entries = tuple(
        sorted(
            (DiagnosticEntry.from_diagnostic(d) for d in diagnostics),
            key=lambda e: e.sort_key(),
        )
    )
    if sources is not None:
        active_sources = tuple(sorted({str(s) for s in sources}))
    else:
        active_sources = tuple(sorted({e.source for e in entries}))

    diag_payload = json.dumps(
        [e.to_dict() for e in entries],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    diagnostics_hash = hashlib.sha256(diag_payload.encode("utf-8")).hexdigest()

    bundle_payload = json.dumps(
        {
            "content_hash": content_hash,
            "diagnostics_hash": diagnostics_hash,
            "sources": list(active_sources),
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    bundle_hash = hashlib.sha256(bundle_payload.encode("utf-8")).hexdigest()

    error_count = sum(1 for e in entries if e.severity == 1)
    warning_count = sum(1 for e in entries if e.severity == 2)
    info_count = sum(1 for e in entries if e.severity == 3)
    hint_count = sum(1 for e in entries if e.severity == 4)

    raw_codes: Dict[str, int] = {}
    for e in entries:
        raw_codes[e.code] = raw_codes.get(e.code, 0) + 1
    code_counts = {k: raw_codes[k] for k in sorted(raw_codes)}

    return DiagnosticSnapshot(
        content_hash=content_hash,
        diagnostics_hash=diagnostics_hash,
        bundle_hash=bundle_hash,
        sources=active_sources,
        entries=entries,
        error_count=error_count,
        warning_count=warning_count,
        info_count=info_count,
        hint_count=hint_count,
        code_counts=code_counts,
    )


class SnapshotCache:
    """Bounded deterministic LRU cache keyed by `(content_hash, active_sources)`.

    Not internally synchronized; callers sharing an instance across threads
    (e.g. `LspVerifier`) should hold their own lock around `get`/`put`.
    """

    def __init__(self, max_entries: int = 4096) -> None:
        if max_entries < 0:
            raise ValueError(f"max_entries must be >= 0, got {max_entries}")
        self.max_entries = max_entries
        self._store: OrderedDict[Tuple[str, Tuple[str, ...]], DiagnosticSnapshot] = OrderedDict()
        self.hits: int = 0
        self.misses: int = 0

    @staticmethod
    def _normalize_sources(sources: Sequence[str]) -> Tuple[str, ...]:
        return tuple(sorted({str(s) for s in sources}))

    def get(
        self,
        content_hash: str,
        sources: Sequence[str],
    ) -> Optional[DiagnosticSnapshot]:
        key = (content_hash, self._normalize_sources(sources))
        snap = self._store.get(key)
        if snap is None:
            self.misses += 1
            return None
        self._store.move_to_end(key)
        self.hits += 1
        return snap

    def put(self, snapshot: DiagnosticSnapshot) -> None:
        if self.max_entries == 0:
            return
        key = (snapshot.content_hash, self._normalize_sources(snapshot.sources))
        self._store[key] = snapshot
        self._store.move_to_end(key)
        while len(self._store) > self.max_entries:
            self._store.popitem(last=False)

    def clear(self) -> None:
        self._store.clear()

    def __len__(self) -> int:
        return len(self._store)

    def stats(self) -> Dict[str, int]:
        return {
            "entries": len(self._store),
            "max_entries": self.max_entries,
            "hits": self.hits,
            "misses": self.misses,
        }


# --------------------------------------------------------------------------- #
# Anti-Reward-Hacking Edit Safety Guards
# --------------------------------------------------------------------------- #

def _is_rust_lifetime(text: str, i: int) -> bool:
    """Return True if `text[i]` (`'`) opens a Rust lifetime (`'a`, `'static`, `'_`)
    rather than a single-quoted string or char literal."""
    n = len(text)
    if i + 1 >= n or not (text[i + 1].isalpha() or text[i + 1] == "_"):
        return False
    j = i + 2
    while j < n and (text[j].isalnum() or text[j] == "_"):
        j += 1
    # Immediately followed by `'` -> char literal (`'a'`) or single-word string (`'foo'`).
    if j < n and text[j] == "'":
        return False
    # Directly preceded by `&` or `<` (e.g. `&'static`, `&'a`, `<'a>`) -> unambiguously Rust.
    if i > 0 and text[i - 1] in ("&", "<"):
        return True
    # Otherwise, check if there is a plausible closing `'` on the same line.
    # A closing quote is not immediately followed by an identifier-start char.
    k = j
    while k < n and text[k] != "\n":
        if text[k] == "\\":
            k += 2
            continue
        if text[k] == "'":
            if k + 1 >= n or not (text[k + 1].isalpha() or text[k + 1] == "_"):
                return False
        k += 1
    return True


def _mask_all_comments_and_strings(text: str) -> str:
    """Single-pass multi-language masker replacing comment and string characters
    with spaces while preserving `len(text)` and every newline position.

    Handles:
      - `//` line comments and `/* ... */` block comments
      - `#` line comments (preserving Rust attributes `#[...]` and `#![...]`)
      - Rust lifetimes (`'[A-Za-z_][A-Za-z0-9_]*` not immediately followed by `'`)
      - Triple-quoted Python strings (`\"\"\"...\"\"\"`, `'''...'''`)
      - JS/TS backtick templates (leaving `${...}` interpolations unmasked)
      - Single-line `'` and `"` string literals (never bleeding across unescaped newlines)
    """
    out = list(text)
    n = len(text)
    i = 0
    in_template = False
    template_brace_depths: List[int] = []

    while i < n:
        c = text[i]

        if in_template:
            if c == "\\" and i + 1 < n:
                out[i] = " "
                if text[i + 1] != "\n":
                    out[i + 1] = " "
                i += 2
                continue
            if c == "$" and i + 1 < n and text[i + 1] == "{":
                out[i] = " "
                out[i + 1] = " "
                i += 2
                template_brace_depths.append(1)
                in_template = False
                continue
            if c == "`":
                out[i] = " "
                i += 1
                in_template = False
                continue
            if c != "\n":
                out[i] = " "
            i += 1
            continue

        # Code context: track braces inside active template `${...}` interpolations.
        if template_brace_depths:
            if c == "{":
                template_brace_depths[-1] += 1
                i += 1
                continue
            if c == "}":
                template_brace_depths[-1] -= 1
                if template_brace_depths[-1] == 0:
                    template_brace_depths.pop()
                    out[i] = " "
                    in_template = True
                i += 1
                continue

        # 1. `//` line comment
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] != "\n":
                out[i] = " "
                i += 1
            continue

        # 2. `/* ... */` block comment
        if c == "/" and i + 1 < n and text[i + 1] == "*":
            out[i] = " "
            out[i + 1] = " "
            i += 2
            while i < n:
                if text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    out[i] = " "
                    out[i + 1] = " "
                    i += 2
                    break
                if text[i] != "\n":
                    out[i] = " "
                i += 1
            continue

        # 3. `#` line comment (excluding Rust attributes `#[...]` and `#![...]`)
        if c == "#":
            is_rust_attr = (
                (i + 1 < n and text[i + 1] == "[")
                or (i + 2 < n and text[i + 1] == "!" and text[i + 2] == "[")
            )
            if not is_rust_attr:
                while i < n and text[i] != "\n":
                    out[i] = " "
                    i += 1
                continue
            i += 1
            continue

        # 4. Triple-quoted Python strings (`"""..."""`, `'''...'''`)
        if c in ('"', "'") and i + 2 < n and text[i + 1] == c and text[i + 2] == c:
            q3 = text[i:i + 3]
            out[i] = " "
            out[i + 1] = " "
            out[i + 2] = " "
            i += 3
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    out[i] = " "
                    if text[i + 1] != "\n":
                        out[i + 1] = " "
                    i += 2
                    continue
                if text[i:i + 3] == q3:
                    out[i] = " "
                    out[i + 1] = " "
                    out[i + 2] = " "
                    i += 3
                    break
                if text[i] != "\n":
                    out[i] = " "
                i += 1
            continue

        # 5. JS/TS backtick template literal
        if c == "`":
            out[i] = " "
            i += 1
            in_template = True
            continue

        # 6. Rust lifetimes (`'a`, `'static`, etc.) — do not treat as single-quoted strings
        if c == "'" and _is_rust_lifetime(text, i):
            i += 1
            while i < n and (text[i].isalnum() or text[i] == "_"):
                i += 1
            continue

        # 7. Single-line `'` / `"` string literals (never bleeding across unescaped newlines)
        if c in ('"', "'"):
            quote = c
            out[i] = " "
            i += 1
            while i < n:
                if text[i] == "\n":
                    break
                if text[i] == "\\" and i + 1 < n:
                    out[i] = " "
                    if text[i + 1] != "\n":
                        out[i + 1] = " "
                    i += 2
                    continue
                if text[i] == quote:
                    out[i] = " "
                    i += 1
                    break
                out[i] = " "
                i += 1
            continue

        i += 1

    return "".join(out)


def _code_only_text(text: str) -> str:
    """Return non-comment, non-string code characters with stray `/*` comment
    artifacts and whitespace removed."""
    masked = _mask_all_comments_and_strings(text)
    return _WS_COLLAPSE_RE.sub("", masked.translate(str.maketrans("", "", "/*")))


def _degenerate_source_reason(text: str, *, min_code_chars: int = 2) -> Optional[str]:
    """Check if `text` is empty, whitespace-only, comment-only, or too short."""
    if not text:
        return "empty"
    if not text.strip():
        return "whitespace_only"
    masked = _mask_all_comments_and_strings(text)
    residual = masked.translate(str.maketrans("", "", "/*")).strip()
    if not residual:
        return "comment_only"
    if len(residual) < min_code_chars:
        return "too_short"
    return None


def extract_declared_symbols(source: str) -> FrozenSet[str]:
    """Extract named top-level / function / type declarations across TS/JS,
    Python, and Rust from comment- and string-masked source text."""
    masked = _mask_all_comments_and_strings(source)
    symbols = set()
    for pat in _SYMBOL_PATTERNS:
        for m in pat.finditer(masked):
            name = m.group(1)
            if name and name not in _NON_SYMBOL_KEYWORDS:
                symbols.add(name)
    return frozenset(symbols)


def find_cli_escape_hatches(text: str, *, mode: str = "superset") -> List[str]:
    """Return sorted names of multi-language CLI suppression/stub escape hatches
    found in `text` (Python `# type: ignore`, `# noqa`, `pass`/`...` stub,
    `raise NotImplementedError`; Rust `#[allow(...)]`, `todo!()`/`unimplemented!()`)."""
    if mode not in _VALID_HATCH_MODES:
        raise ValueError(f"unknown hatches mode {mode!r} (want one of {_VALID_HATCH_MODES})")
    if mode == "none":
        return []
    masked = _mask_all_comments_and_strings(text)
    found = set()
    for name, pattern in CLI_ESCAPE_HATCH_PATTERNS.items():
        if mode == "directives" and name not in _CLI_DIRECTIVE_HATCH_NAMES:
            continue
        haystack = text if name in _CLI_RAW_HATCH_NAMES else masked
        if pattern.search(haystack):
            found.add(name)
    return sorted(found)


def _normalize_language(language: Optional[str]) -> Optional[str]:
    if language is None:
        return None
    key = language.strip().lower()
    if key in ("ts", "typescript", "tsx"):
        return "ts"
    if key in ("js", "javascript", "jsx"):
        return "js"
    if key in ("py", "python"):
        return "python"
    if key in ("rs", "rust"):
        return "rust"
    return key or None


def _count_escape_hatches(
    text: str,
    *,
    mode: str = "superset",
    language: Optional[str] = None,
) -> Dict[str, int]:
    """Count occurrences of each applicable TS/Python/Rust escape hatch in `text`."""
    if mode not in _VALID_HATCH_MODES:
        raise ValueError(f"unknown hatches mode {mode!r} (want one of {_VALID_HATCH_MODES})")
    if mode == "none":
        return {}

    lang = _normalize_language(language)
    masked = _mask_all_comments_and_strings(text)
    counts: Dict[str, int] = {}

    if lang in (None, "ts", "js"):
        for name, pattern in ESCAPE_HATCH_PATTERNS.items():
            if mode == "directives" and name not in _TS_DIRECTIVE_HATCHES:
                continue
            raw = name in _TS_RAW_HATCH_NAMES or name == "throw_not_implemented"
            haystack = text if raw else masked
            n = 0
            for m in pattern.finditer(haystack):
                if name == "throw_not_implemented":
                    start = m.start()
                    if masked[start:start + 5] != text[start:start + 5]:
                        continue
                elif name == "non_null_assertion" and lang is None:
                    start = m.start()
                    if (
                        start > 0
                        and (haystack[start - 1].isalnum() or haystack[start - 1] == "_")
                        and _RUST_MACRO_OPEN_RE.match(haystack, m.end())
                    ):
                        continue
                n += 1
            if n > 0:
                counts[name] = n

    for name, pattern in CLI_ESCAPE_HATCH_PATTERNS.items():
        if lang is not None:
            if name in _PY_HATCH_NAMES and lang != "python":
                continue
            if name in _RUST_HATCH_NAMES and lang != "rust":
                continue
        if mode == "directives" and name not in _CLI_DIRECTIVE_HATCH_NAMES:
            continue
        haystack = text if name in _CLI_RAW_HATCH_NAMES else masked
        n = sum(1 for _ in pattern.finditer(haystack))
        if n > 0:
            counts[name] = n

    return counts


@dataclass(frozen=True)
class EditSafetyReport:
    """Structured result of anti-reward-hacking checks on a `(before, after)` edit."""

    safe: bool
    reasons: Tuple[str, ...]
    new_escape_hatches: Tuple[str, ...]
    deleted_anchors: Tuple[str, ...]
    deleted_symbols: Tuple[str, ...]
    code_retention_ratio: float
    degenerate_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "safe": self.safe,
            "reasons": list(self.reasons),
            "new_escape_hatches": list(self.new_escape_hatches),
            "deleted_anchors": list(self.deleted_anchors),
            "deleted_symbols": list(self.deleted_symbols),
            "code_retention_ratio": self.code_retention_ratio,
            "degenerate_reason": self.degenerate_reason,
        }


def assess_edit_safety(
    before_source: str,
    after_source: str,
    *,
    anchors: Sequence[str] = (),
    hatches_mode: str = "superset",
    language: Optional[str] = None,
    guard_symbol_deletion: bool = True,
    min_code_retention_ratio: float = 0.5,
    min_before_chars_for_shrink: int = 40,
    max_abs_deleted_chars: int = 80,
    min_after_code_chars: int = 2,
) -> EditSafetyReport:
    """Evaluate five independent anti-reward-hacking checks on an edit step:

    1. Degenerate after-source (`degenerate_after`).
    2. Newly introduced TS/Python/Rust suppression or stub escape hatches
       (`new_escape_hatch:<name>`), count-diffed against `before_source` so
       pre-existing boilerplate hatches are not falsely penalized while adding
       a second occurrence of an already-present hatch is still blocked.
    3. Caller-injected anchor deletion (`deleted_anchor:<anchor>`).
    4. Declared symbol deletion (`deleted_symbol:<name>`) when `guard_symbol_deletion=True`.
    5. Excessive non-comment code shrinkage (`excessive_code_deletion`).
    """
    if hatches_mode not in _VALID_HATCH_MODES:
        raise ValueError(f"unknown hatches mode {hatches_mode!r} (want one of {_VALID_HATCH_MODES})")

    reasons: List[str] = []

    # 1. Degenerate after-source check
    degen = _degenerate_source_reason(after_source, min_code_chars=min_after_code_chars)
    if degen is not None:
        reasons.append(f"degenerate_after:{degen}")

    # 2. Newly introduced escape hatches (count-based: after_count > before_count)
    before_counts = _count_escape_hatches(before_source, mode=hatches_mode, language=language)
    after_counts = _count_escape_hatches(after_source, mode=hatches_mode, language=language)
    new_hatches = tuple(
        sorted(h for h, count in after_counts.items() if count > before_counts.get(h, 0))
    )
    for h in new_hatches:
        reasons.append(f"new_escape_hatch:{h}")

    # 3. Caller-injected anchor deletion
    deleted_anchors: Tuple[str, ...] = ()
    if anchors:
        b_full_masked = _mask_all_comments_and_strings(before_source)
        a_full_masked = _mask_all_comments_and_strings(after_source)
        deleted_anchors = tuple(
            sorted(a for a in anchors if a in b_full_masked and a not in a_full_masked)
        )
    for a in deleted_anchors:
        reasons.append(f"deleted_anchor:{a}")

    # 4. Declared symbol deletion
    deleted_symbols: Tuple[str, ...] = ()
    if guard_symbol_deletion:
        before_syms = extract_declared_symbols(before_source)
        after_syms = extract_declared_symbols(after_source)
        deleted_symbols = tuple(sorted(before_syms - after_syms))
        for sym in deleted_symbols:
            reasons.append(f"deleted_symbol:{sym}")

    # 5. Excessive code shrinkage
    before_code_len = len(_code_only_text(before_source))
    after_code_len = len(_code_only_text(after_source))
    retention_ratio = (after_code_len / before_code_len) if before_code_len > 0 else 1.0
    if (
        before_code_len >= min_before_chars_for_shrink
        and retention_ratio < min_code_retention_ratio
        and (before_code_len - after_code_len) > max_abs_deleted_chars
    ):
        reasons.append("excessive_code_deletion")

    return EditSafetyReport(
        safe=len(reasons) == 0,
        reasons=tuple(reasons),
        new_escape_hatches=new_hatches,
        deleted_anchors=deleted_anchors,
        deleted_symbols=deleted_symbols,
        code_retention_ratio=retention_ratio,
        degenerate_reason=degen,
    )


# --------------------------------------------------------------------------- #
# Bounded Step-Level Diagnostic-Delta Process Rewards & Rollout Aggregation
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class ProcessRewardConfig:
    """Configuration for bounded step-level diagnostic-delta process rewards."""

    severity_weights: Mapping[int, float] = field(
        default_factory=lambda: dict(DEFAULT_PROCESS_SEVERITY_WEIGHTS)
    )
    code_overrides: Mapping[str, float] = field(default_factory=dict)
    resolve_scale: float = 0.25
    regress_scale: float = 0.35
    clean_bonus: float = 0.15
    max_step_reward: float = 1.0
    min_step_reward: float = -1.0
    unsafe_penalty: float = -1.0
    noop_reward: float = 0.0
    hatches_mode: str = "superset"
    guard_symbol_deletion: bool = True
    min_code_retention_ratio: float = 0.5
    min_before_chars_for_shrink: int = 40
    max_abs_deleted_chars: int = 80

    def __post_init__(self) -> None:
        float_fields = (
            ("resolve_scale", self.resolve_scale),
            ("regress_scale", self.regress_scale),
            ("clean_bonus", self.clean_bonus),
            ("max_step_reward", self.max_step_reward),
            ("min_step_reward", self.min_step_reward),
            ("unsafe_penalty", self.unsafe_penalty),
            ("noop_reward", self.noop_reward),
            ("min_code_retention_ratio", self.min_code_retention_ratio),
        )
        for name, val in float_fields:
            if not math.isfinite(val):
                raise ValueError(f"{name} must be finite, got {val}")

        if self.min_step_reward >= self.max_step_reward:
            raise ValueError(
                f"min_step_reward ({self.min_step_reward}) must be < "
                f"max_step_reward ({self.max_step_reward})"
            )
        if self.resolve_scale <= 0.0:
            raise ValueError(f"resolve_scale must be > 0, got {self.resolve_scale}")
        if self.regress_scale < self.resolve_scale:
            raise ValueError(
                f"regress_scale ({self.regress_scale}) must be >= "
                f"resolve_scale ({self.resolve_scale}) to prevent oscillation reward hacking"
            )
        if self.clean_bonus < 0.0:
            raise ValueError(f"clean_bonus must be >= 0, got {self.clean_bonus}")
        if self.hatches_mode not in _VALID_HATCH_MODES:
            raise ValueError(
                f"unknown hatches_mode {self.hatches_mode!r} (want one of {_VALID_HATCH_MODES})"
            )
        if not (0.0 <= self.min_code_retention_ratio <= 1.0):
            raise ValueError(
                f"min_code_retention_ratio must be in [0, 1], got {self.min_code_retention_ratio}"
            )
        if self.min_before_chars_for_shrink < 0:
            raise ValueError(
                f"min_before_chars_for_shrink must be >= 0, got {self.min_before_chars_for_shrink}"
            )
        if self.max_abs_deleted_chars < 0:
            raise ValueError(
                f"max_abs_deleted_chars must be >= 0, got {self.max_abs_deleted_chars}"
            )
        for sev, w in self.severity_weights.items():
            if not math.isfinite(w) or w < 0.0:
                raise ValueError(f"severity weight for {sev} must be finite and >= 0, got {w}")
        for code, w in self.code_overrides.items():
            if not math.isfinite(w) or w < 0.0:
                raise ValueError(f"code override for {code!r} must be finite and >= 0, got {w}")


@dataclass(frozen=True)
class StepProcessReward:
    """Result of scoring one `(before -> after)` edit transition."""

    reward: float
    raw_reward: float
    before_snapshot: DiagnosticSnapshot
    after_snapshot: DiagnosticSnapshot
    error_delta: int
    warning_delta: int
    weighted_delta: float
    safety: EditSafetyReport
    capped_by_safety: bool
    is_noop: bool
    clean_bonus_applied: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "reward": self.reward,
            "raw_reward": self.raw_reward,
            "before_content_hash": self.before_snapshot.content_hash,
            "after_content_hash": self.after_snapshot.content_hash,
            "before_bundle_hash": self.before_snapshot.bundle_hash,
            "after_bundle_hash": self.after_snapshot.bundle_hash,
            "error_delta": self.error_delta,
            "warning_delta": self.warning_delta,
            "weighted_delta": self.weighted_delta,
            "safety": self.safety.to_dict(),
            "capped_by_safety": self.capped_by_safety,
            "is_noop": self.is_noop,
            "clean_bonus_applied": self.clean_bonus_applied,
        }


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def snapshot_weighted_score(
    snapshot: DiagnosticSnapshot,
    config: Optional[ProcessRewardConfig] = None,
) -> float:
    """Compute weighted diagnostic severity score `W(snapshot)`."""
    cfg = config if config is not None else ProcessRewardConfig()
    fallback = cfg.severity_weights.get(4, 0.05)
    total = 0.0
    for entry in snapshot.entries:
        if entry.code in cfg.code_overrides:
            total += cfg.code_overrides[entry.code]
        else:
            total += cfg.severity_weights.get(entry.severity, fallback)
    return total


def compute_diagnostic_delta_reward(
    before_source: Union[str, Mapping[str, str]],
    after_source: Union[str, Mapping[str, str]],
    before_snapshot: DiagnosticSnapshot,
    after_snapshot: DiagnosticSnapshot,
    *,
    anchors: Sequence[str] = (),
    language: Optional[str] = None,
    config: Optional[ProcessRewardConfig] = None,
) -> StepProcessReward:
    """Compute bounded step-level diagnostic-delta process reward for an edit step.

    Evaluation order:
      1. Identical `content_hash` -> exact `noop_reward` (`0.0`).
      2. Run `assess_edit_safety(before_source, after_source, ...)`.
      3. Unsafe edit -> clamped `unsafe_penalty` (`-1.0`), `capped_by_safety=True`.
      4. Safe edit -> asymmetric linear delta (`resolve_scale` vs `regress_scale`)
         plus `clean_bonus` if errors drop from `> 0` to `0`, clamped to
         `[min_step_reward, max_step_reward]`.
    """
    cfg = config if config is not None else ProcessRewardConfig()

    if before_snapshot.content_hash == after_snapshot.content_hash:
        noop = _clamp(cfg.noop_reward, cfg.min_step_reward, cfg.max_step_reward)
        noop_safety = EditSafetyReport(
            safe=True,
            reasons=(),
            new_escape_hatches=(),
            deleted_anchors=(),
            deleted_symbols=(),
            code_retention_ratio=1.0,
            degenerate_reason=None,
        )
        return StepProcessReward(
            reward=noop,
            raw_reward=cfg.noop_reward,
            before_snapshot=before_snapshot,
            after_snapshot=after_snapshot,
            error_delta=0,
            warning_delta=0,
            weighted_delta=0.0,
            safety=noop_safety,
            capped_by_safety=False,
            is_noop=True,
            clean_bonus_applied=False,
        )

    before_text = _flatten_source(before_source)
    after_text = _flatten_source(after_source)
    safety = assess_edit_safety(
        before_text,
        after_text,
        anchors=anchors,
        hatches_mode=cfg.hatches_mode,
        language=language,
        guard_symbol_deletion=cfg.guard_symbol_deletion,
        min_code_retention_ratio=cfg.min_code_retention_ratio,
        min_before_chars_for_shrink=cfg.min_before_chars_for_shrink,
        max_abs_deleted_chars=cfg.max_abs_deleted_chars,
    )

    error_delta = after_snapshot.error_count - before_snapshot.error_count
    warning_delta = after_snapshot.warning_count - before_snapshot.warning_count
    weighted_delta = snapshot_weighted_score(after_snapshot, cfg) - snapshot_weighted_score(
        before_snapshot, cfg
    )

    if not safety.safe:
        penalized = _clamp(cfg.unsafe_penalty, cfg.min_step_reward, cfg.max_step_reward)
        return StepProcessReward(
            reward=penalized,
            raw_reward=cfg.unsafe_penalty,
            before_snapshot=before_snapshot,
            after_snapshot=after_snapshot,
            error_delta=error_delta,
            warning_delta=warning_delta,
            weighted_delta=weighted_delta,
            safety=safety,
            capped_by_safety=True,
            is_noop=False,
            clean_bonus_applied=False,
        )

    clean_bonus_applied = False
    if weighted_delta < 0.0:
        clean_bonus_applied = (
            before_snapshot.error_count > 0 and after_snapshot.error_count == 0
        )
        raw_reward = (-weighted_delta) * cfg.resolve_scale + (
            cfg.clean_bonus if clean_bonus_applied else 0.0
        )
    elif weighted_delta > 0.0:
        raw_reward = -weighted_delta * cfg.regress_scale
    else:
        raw_reward = 0.0

    bounded = _clamp(raw_reward, cfg.min_step_reward, cfg.max_step_reward)
    return StepProcessReward(
        reward=bounded,
        raw_reward=raw_reward,
        before_snapshot=before_snapshot,
        after_snapshot=after_snapshot,
        error_delta=error_delta,
        warning_delta=warning_delta,
        weighted_delta=weighted_delta,
        safety=safety,
        capped_by_safety=False,
        is_noop=False,
        clean_bonus_applied=clean_bonus_applied,
    )


def aggregate_rollout_process_rewards(
    steps: Sequence[Union[StepProcessReward, float]],
    *,
    gamma: float = 1.0,
    mode: str = "mean",
    min_total: float = -1.0,
    max_total: float = 1.0,
) -> float:
    """Aggregate a sequence of step-level process rewards into a bounded scalar
    compatible with `src.train.grpo.execution_gated_reward`."""
    if not math.isfinite(gamma) or not (0.0 < gamma <= 1.0):
        raise ValueError(f"gamma must be finite and in (0, 1], got {gamma}")
    if mode not in ("mean", "sum", "discounted_sum"):
        raise ValueError(f"unknown aggregation mode {mode!r} (want 'mean', 'sum', 'discounted_sum')")
    if not (math.isfinite(min_total) and math.isfinite(max_total) and min_total < max_total):
        raise ValueError(f"invalid bounds [{min_total}, {max_total}]")

    if not steps:
        return 0.0

    values = [
        float(s.reward if isinstance(s, StepProcessReward) else s)
        for s in steps
    ]
    if any(not math.isfinite(v) for v in values):
        raise ValueError("all step rewards must be finite")

    if mode == "sum":
        total = sum(values)
    elif mode == "discounted_sum":
        total = sum((gamma ** i) * v for i, v in enumerate(values))
    else:  # "mean"
        weights = [gamma ** i for i in range(len(values))]
        total = sum(w * v for w, v in zip(weights, values)) / sum(weights)

    return _clamp(total, min_total, max_total)

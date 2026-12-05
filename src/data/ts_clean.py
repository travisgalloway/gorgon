"""Stage 4: the LSP-clean filter — keep only TS files `tsc --noEmit` accepts with zero
diagnostics (#193, locked composability decision #3: train on LSP-clean code so
inference-time LSP feedback in M12 corrects distribution shift instead of fighting the
training prior).

Generalizes the filter loop `scripts/build_clean_prefix_set.py` proved out for the
over-repair probe set: drop `MODULE_RESOLUTION_CODES` (import-bearing files aren't all
marked dirty just because the isolated eval tsconfig can't resolve their imports — see
that script's module docstring for the full rationale) before deciding "clean". This is
the **acceptance-critical** rate for #193: `CleanRateStats` records exactly what fraction
of the sampled corpus survives, and the orchestrator (`scripts/build_ts_clean_corpus.py`)
writes it into `manifest.json`.

ABOVE THE SEAM — stdlib only (the real `tsc_runner` is injected by the caller; this module
never imports `src.lsp.tsc` at module level, only via type-checking-only usage in
docstrings). No `mlx`/`torch` (guarded by `tests/test_import_guard.py`).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Iterable, Iterator, List, Optional

from src.lsp.diagnostics import MODULE_RESOLUTION_CODES

from .corpus import Record


@dataclass
class CleanRateStats:
    """Stage-4 tallies: how many records went in, how many were LSP-clean, how many were
    dirty (had a surviving diagnostic), and how many raised while being checked."""

    n_seen: int = 0
    n_clean: int = 0
    n_dirty: int = 0
    n_error: int = 0

    def as_dict(self) -> dict:
        return {"n_seen": self.n_seen, "n_clean": self.n_clean,
                "n_dirty": self.n_dirty, "n_error": self.n_error}


def tsc_clean(records: Iterable[Record], *, tsc_runner, ignore_module_resolution: bool = True,
              stats: Optional[CleanRateStats] = None) -> Iterator[Record]:
    """Yield only records whose text compiles with zero (surviving) `tsc` diagnostics.

    `tsc_runner` is injected — the real `src.lsp.tsc.TscRunner` for a live run, or a stub
    exposing `.codes(source) -> List[str]` in tests. When `ignore_module_resolution` is
    True (the default — matches `build_clean_prefix_set.py`'s load-bearing lesson),
    `src.lsp.diagnostics.MODULE_RESOLUTION_CODES` are dropped from the code list before the
    clean/dirty decision, so import-bearing real-world files aren't all marked dirty just
    because the sample's tsconfig can't resolve their imports.

    A record whose `tsc_runner.codes()` call raises is counted as `n_error` and skipped
    (never yielded, never counted as clean or dirty) — a toolchain hiccup on one file must
    not corrupt the filter rate for the rest of the corpus."""
    for record in records:
        if stats is not None:
            stats.n_seen += 1
        try:
            codes = tsc_runner.codes(record.text)
        except Exception:
            if stats is not None:
                stats.n_error += 1
            continue
        if ignore_module_resolution:
            codes = [c for c in codes if c not in MODULE_RESOLUTION_CODES]
        if codes:
            if stats is not None:
                stats.n_dirty += 1
            continue
        if stats is not None:
            stats.n_clean += 1
        yield record


_BRACE_LANGS = frozenset({
    "typescript", "ts", "tsx", "javascript", "js", "jsx",
    "rust", "rs", "go", "java", "cpp", "c++", "c", "csharp", "c#",
})
_SCRIPT_LANGS = frozenset({"sql", "bash", "sh", "shell"})
_BASH_LANGS = frozenset({"bash", "sh", "shell"})
_CHAR_LITERAL_LANGS = frozenset({"rust", "rs", "cpp", "c++", "c"})


def _is_short_char_literal(text: str, pos: int) -> int:
    """If `text[pos]` starts a short char literal (`'a'`, `'\\n'`, `'\\''`, `'\\x7f'`),
    return the index immediately after the closing `'`; else return 0.
    Avoids misreading Rust lifetimes (`'a`, `'static`) and C++14 digit separators (`1'000`)."""
    n = len(text)
    if pos + 2 < n and text[pos + 1] != "\\" and text[pos + 1] != "\n" and text[pos + 2] == "'":
        return pos + 3
    if pos + 3 < n and text[pos + 1] == "\\" and text[pos + 3] == "'":
        return pos + 4
    # Hex/unicode escapes like '\x7f' or '\u{1f}' up to 10 chars on same line
    if pos + 2 < n and text[pos + 1] == "\\":
        end = text.find("'", pos + 2, min(n, pos + 12))
        if end != -1 and "\n" not in text[pos:end]:
            return end + 1
    return 0


def _delimiters_balanced(text: str, *, lang: str = "typescript", check_braces: bool = True) -> bool:
    """String- and comment-aware delimiter balance check tailored to `lang` (#469)."""
    norm_lang = (lang or "").strip().lower()
    is_bash = norm_lang in _BASH_LANGS
    is_script = norm_lang in _SCRIPT_LANGS
    is_go = norm_lang == "go"
    is_char_lang = norm_lang in _CHAR_LITERAL_LANGS

    pairs = {"]": "["}
    openers = {"["}
    if not is_bash:
        pairs[")"] = "("
        openers.add("(")
    if check_braces or is_bash:
        pairs["}"] = "{"
        openers.add("{")

    stack: List[str] = []
    n = len(text)
    i = 0
    in_line_comment = False
    in_block_comment = False
    quote: Optional[str] = None

    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""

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

        if quote is not None:
            # Go raw strings (`...`) have no backslash escapes; SQL uses '' escapes.
            if ch == "\\" and not (is_go and quote == "`") and i + 1 < n:
                i += 2
                continue
            if ch == quote:
                quote = None
            elif ch == "\n" and quote in ("'", '"') and not is_script:
                return False
            i += 1
            continue

        if ch == "/" and nxt == "/" and not is_script:
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*" and not is_bash:
            in_block_comment = True
            i += 2
            continue
        if ch == "#" and is_bash:
            in_line_comment = True
            i += 1
            continue
        if ch == "-" and nxt == "-" and norm_lang == "sql":
            in_line_comment = True
            i += 2
            continue

        if ch == "'" and is_char_lang:
            skip_to = _is_short_char_literal(text, i)
            if skip_to:
                i = skip_to
                continue
            # Rust lifetime ('a, 'static) or C++14 digit separator (1'000): not a string opener.
            i += 1
            continue

        if ch in ("'", '"', "`"):
            quote = ch
            i += 1
            continue

        if ch in openers:
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack[-1] != pairs[ch]:
                return False
            stack.pop()
        i += 1

    return quote is None and not in_block_comment and not stack


def code_syntax_quality_reasons(
    text: str,
    *,
    lang: str = "typescript",
    max_line_len: int = 1000,
    max_mean_line_len: float = 200.0,
    min_alnum_ratio: float = 0.25,
) -> List[str]:
    """Return a list of syntax/quality failures for a source file (empty == clean, #469)."""
    reasons: List[str] = []
    if not text or not text.strip():
        return ["empty"]
    if "\x00" in text:
        return ["binary_null_bytes"]

    lines = text.splitlines()
    if lines:
        longest = max(len(ln) for ln in lines)
        mean_len = sum(len(ln) for ln in lines) / len(lines)
        if longest > max_line_len:
            reasons.append("line_too_long")
        if mean_len > max_mean_line_len:
            reasons.append("mean_line_too_long")

    alnum = sum(c.isalnum() for c in text)
    if alnum / len(text) < min_alnum_ratio:
        reasons.append("low_alnum_ratio")

    norm_lang = (lang or "").strip().lower()
    if norm_lang in ("python", "py"):
        try:
            ast.parse(text)
        except (SyntaxError, ValueError):
            reasons.append("python_ast_syntax_error")
    elif norm_lang in _BRACE_LANGS:
        if not _delimiters_balanced(text, lang=norm_lang, check_braces=True):
            reasons.append("unbalanced_delimiters")
    elif norm_lang in _SCRIPT_LANGS:
        if not _delimiters_balanced(text, lang=norm_lang, check_braces=False):
            reasons.append("unbalanced_delimiters")

    return reasons


def code_syntax_quality_ok(
    text: str,
    *,
    lang: str = "typescript",
    max_line_len: int = 1000,
    max_mean_line_len: float = 200.0,
    min_alnum_ratio: float = 0.25,
) -> bool:
    """Return True if a source file passes AST/syntax parsing and code quality heuristics."""
    return not code_syntax_quality_reasons(
        text,
        lang=lang,
        max_line_len=max_line_len,
        max_mean_line_len=max_mean_line_len,
        min_alnum_ratio=min_alnum_ratio,
    )


def code_syntax_and_quality_clean(
    records: Iterable[Record],
    *,
    stats: Optional[CleanRateStats] = None,
) -> Iterator[Record]:
    """Filter code records using AST syntax parsing + code quality heuristics (#469).

    Replaces isolated-file `tsc_clean` (which rejected 200/200 real-world TS files due to
    missing repo-level type definitions) while preserving `CleanRateStats` accounting.
    """
    for record in records:
        if stats is not None:
            stats.n_seen += 1
        try:
            ok = code_syntax_quality_ok(record.text, lang=record.lang or "typescript")
        except Exception:
            if stats is not None:
                stats.n_error += 1
            continue
        if not ok:
            if stats is not None:
                stats.n_dirty += 1
            continue
        if stats is not None:
            stats.n_clean += 1
        yield record

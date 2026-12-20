"""Deterministic Tree-sitter AST-FIM (arXiv:2506.00204) code span masking (#490).

ABOVE THE SEAM. Pure portable Python at import time — never imports ``mlx``,
``torch``, or ``bitsandbytes``. Optional ``tree_sitter`` and language grammars
(``tree_sitter_typescript``, ``tree_sitter_python``) are imported lazily inside
the parser factory so minimal CPU hosts stay functional via deterministic
line-level structural fallback cuts.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
import hashlib
import random
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .chat_template import FIM_MIDDLE, FIM_PREFIX, FIM_SUFFIX

_LANG_ALIASES: Dict[str, str] = {
    "ts": "typescript",
    "typescript": "typescript",
    "mts": "typescript",
    "cts": "typescript",
    "js": "typescript",
    "javascript": "typescript",
    "mjs": "typescript",
    "cjs": "typescript",
    "tsx": "tsx",
    "jsx": "tsx",
    "py": "python",
    "python": "python",
    "pyi": "python",
}

_NON_CODE_DOMAINS = frozenset({"prose", "text", "web", "docs", "markdown", "md", "english", "natural"})
_DEFAULT_CODE_DOMAINS = frozenset({"code", "repo", "typescript", "tsx", "javascript", "python", "ts", "py", "rust", "go", "zig", "java", "cpp", "c"})
_COMMENT_NODE_TYPES = frozenset({"comment", "line_comment", "block_comment"})

_PARSER_CACHE: Dict[str, Optional[Any]] = {}


@dataclass(frozen=True)
class ASTFIMResult:
    """Result of applying AST-FIM to a single source document."""

    text: str
    applied: bool
    cut_strategy: str  # "none" | "ast" | "line_fallback"
    format_mode: str   # "none" | "psm" | "spm"
    prefix: str
    middle: str
    suffix: str
    span: Optional[Tuple[int, int]] = None
    node_type: Optional[str] = None


def supported_ast_languages() -> Tuple[str, ...]:
    """Return canonical language names supported by the lazy Tree-sitter registry."""
    return ("typescript", "tsx", "python")


def normalize_language(language: Optional[str]) -> Optional[str]:
    """Map file extensions or aliases to a canonical Tree-sitter grammar key."""
    if not language:
        return None
    cleaned = str(language).strip().lower().lstrip(".")
    return _LANG_ALIASES.get(cleaned, cleaned or None)


def _get_parser(language: Optional[str]) -> Optional[Any]:
    """Lazily build and cache a Tree-sitter parser for ``language``, or ``None``."""
    canonical = normalize_language(language)
    if canonical not in ("typescript", "tsx", "python"):
        return None
    if canonical in _PARSER_CACHE:
        return _PARSER_CACHE[canonical]

    try:
        from tree_sitter import Language, Parser  # local: optional dependency

        if canonical == "typescript":
            import tree_sitter_typescript as tsts  # local: optional dependency

            parser = Parser(Language(tsts.language_typescript()))
        elif canonical == "tsx":
            import tree_sitter_typescript as tsts  # local: optional dependency

            parser = Parser(Language(tsts.language_tsx()))
        else:
            import tree_sitter_python as tspy  # local: optional dependency

            parser = Parser(Language(tspy.language()))
    except Exception:
        _PARSER_CACHE[canonical] = None
        return None

    _PARSER_CACHE[canonical] = parser
    return parser


def tree_sitter_available(language: Optional[str] = None) -> bool:
    """Return True if ``tree_sitter`` (and optional grammar for ``language``) is available."""
    if language is not None:
        return _get_parser(language) is not None
    return any(_get_parser(lang) is not None for lang in supported_ast_languages())


def _doc_rng(seed: int, doc_index: int) -> random.Random:
    """Derive a cross-platform deterministic PRNG from ``(seed, doc_index)`` via SHA-256."""
    digest = hashlib.sha256(f"{seed}:{doc_index}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest, "big"))


def _build_utf8_byte_to_char_map(source: str) -> Dict[int, int]:
    """Map every valid UTF-8 byte boundary in ``source`` to its Python ``str`` char index."""
    mapping: Dict[int, int] = {0: 0}
    byte_offset = 0
    for char_idx, ch in enumerate(source, start=1):
        byte_offset += len(ch.encode("utf-8"))
        mapping[byte_offset] = char_idx
    return mapping


def _collect_ast_spans(
    source: str,
    parser: Any,
    *,
    min_span_chars: int = 8,
    max_span_ratio: float = 0.75,
) -> List[Tuple[int, int, str]]:
    """Collect error-free named AST node spans ``(start_char, end_char, node_type)``."""
    data = source.encode("utf-8")
    tree = parser.parse(data)
    root = getattr(tree, "root_node", None)
    if root is None:
        return []

    src_len = len(source)
    max_span_chars = max(min_span_chars, int(src_len * max_span_ratio))
    byte_to_char = _build_utf8_byte_to_char_map(source)

    seen: set[Tuple[int, int]] = set()
    candidates: List[Tuple[int, int, str]] = []

    stack = list(reversed(getattr(root, "named_children", ())))
    while stack:
        node = stack.pop()
        if getattr(node, "has_error", False) or getattr(node, "is_missing", False):
            continue

        node_type = str(getattr(node, "type", ""))
        children = getattr(node, "named_children", ())
        if children:
            stack.extend(reversed(children))

        if node_type in _COMMENT_NODE_TYPES:
            continue

        start_b = int(node.start_byte)
        end_b = int(node.end_byte)
        if start_b not in byte_to_char or end_b not in byte_to_char:
            continue

        start_c = byte_to_char[start_b]
        end_c = byte_to_char[end_b]
        span_len = end_c - start_c
        if span_len < min_span_chars or span_len > max_span_chars:
            continue
        if start_c == 0 and end_c == src_len:
            continue
        if (start_c, end_c) in seen:
            continue

        seen.add((start_c, end_c))
        candidates.append((start_c, end_c, node_type))

    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    return candidates


def _sample_uniform_span(
    starts: Sequence[int],
    ends: Sequence[int],
    *,
    min_len: int,
    max_len: int,
    src_len: int,
    rng: random.Random,
) -> Optional[Tuple[int, int]]:
    """Uniformly sample a valid ``(start_c, end_c)`` span in O(N log N) time and O(N) memory.

    ``starts`` and ``ends`` must have equal length ``n`` with strictly increasing
    offsets and ``ends[i] > starts[i]``. Excludes the full-document span ``(0, src_len)``.
    """
    n = len(starts)
    if n == 0 or min_len > max_len:
        return None

    cum_weights: List[int] = []
    ranges: List[Tuple[int, int, int]] = []
    total_weight = 0

    for i in range(n):
        start_c = starts[i]
        j_min = bisect_left(ends, start_c + min_len, lo=i)
        j_max = bisect_right(ends, start_c + max_len, lo=i) - 1
        if start_c == 0 and j_max == n - 1 and ends[j_max] == src_len:
            j_max -= 1
        if j_min <= j_max:
            total_weight += j_max - j_min + 1
            cum_weights.append(total_weight)
            ranges.append((start_c, j_min, j_max))

    if total_weight == 0:
        return None

    pick = rng.randrange(total_weight)
    idx = bisect_right(cum_weights, pick)
    start_c, j_min, j_max = ranges[idx]
    j = rng.randint(j_min, j_max)
    return (start_c, ends[j])


def _select_line_fallback_span(
    source: str,
    rng: random.Random,
    *,
    min_span_chars: int = 8,
    max_span_ratio: float = 0.75,
) -> Optional[Tuple[int, int]]:
    """Select a deterministic line-level (or char-boundary) span when AST is unavailable."""
    src_len = len(source)
    if src_len < 3:
        return None

    max_span_chars = max(1, min(src_len - 1, max(min_span_chars, int(src_len * max_span_ratio))))
    lines = source.splitlines(keepends=True)

    if len(lines) >= 2:
        starts: List[int] = []
        ends: List[int] = []
        pos = 0
        for line in lines:
            nxt = pos + len(line)
            starts.append(pos)
            ends.append(nxt)
            pos = nxt

        span = _sample_uniform_span(
            starts,
            ends,
            min_len=min_span_chars,
            max_len=max_span_chars,
            src_len=src_len,
            rng=rng,
        )
        if span is not None:
            return span
        span = _sample_uniform_span(
            starts,
            ends,
            min_len=1,
            max_len=min(max_span_chars, min_span_chars - 1),
            src_len=src_len,
            rng=rng,
        )
        if span is not None:
            return span

    # Single-line or degenerate fallback: align on whitespace boundaries when possible,
    # always on valid Python str (UTF-8 codepoint) boundaries.
    boundaries = [0]
    for idx, ch in enumerate(source):
        if ch.isspace() and idx + 1 < src_len:
            boundaries.append(idx + 1)
    boundaries.append(src_len)

    if len(boundaries) >= 2:
        span = _sample_uniform_span(
            boundaries[:-1],
            boundaries[1:],
            min_len=1,
            max_len=max_span_chars,
            src_len=src_len,
            rng=rng,
        )
        if span is not None:
            return span

    span_len = max(1, min(max_span_chars, src_len // 3 or 1))
    start_c = rng.randint(0, src_len - span_len)
    end_c = start_c + span_len
    if start_c == 0 and end_c == src_len:
        end_c = src_len - 1
    return (start_c, end_c)


def format_fim(prefix: str, middle: str, suffix: str, *, mode: str = "psm") -> str:
    """Format ``(prefix, middle, suffix)`` with canonical Gorgon FIM sentinels."""
    mode_norm = mode.lower()
    if mode_norm == "psm":
        return f"{FIM_PREFIX}{prefix}{FIM_SUFFIX}{suffix}{FIM_MIDDLE}{middle}"
    if mode_norm == "spm":
        return f"{FIM_SUFFIX}{suffix}{FIM_PREFIX}{prefix}{FIM_MIDDLE}{middle}"
    raise ValueError(f"unknown FIM format mode {mode!r}, expected 'psm' or 'spm'")


def extract_fim_parts(text: str) -> Optional[Tuple[str, str, str, str]]:
    """Parse a PSM or SPM FIM-formatted string into ``(prefix, middle, suffix, mode)``."""
    if text.startswith(FIM_PREFIX):
        rest = text[len(FIM_PREFIX) :]
        if FIM_SUFFIX not in rest:
            return None
        prefix, after_suffix = rest.split(FIM_SUFFIX, 1)
        if FIM_MIDDLE not in after_suffix:
            return None
        suffix, middle = after_suffix.split(FIM_MIDDLE, 1)
        return (prefix, middle, suffix, "psm")
    if text.startswith(FIM_SUFFIX):
        rest = text[len(FIM_SUFFIX) :]
        if FIM_PREFIX not in rest:
            return None
        suffix, after_prefix = rest.split(FIM_PREFIX, 1)
        if FIM_MIDDLE not in after_prefix:
            return None
        prefix, middle = after_prefix.split(FIM_MIDDLE, 1)
        return (prefix, middle, suffix, "spm")
    return None


def transform_document_ast_fim(
    source: str,
    *,
    language: Optional[str] = None,
    doc_index: int = 0,
    seed: int = 42,
    fim_rate: float = 0.50,
    ast_node_rate: float = 0.70,
    format_mode: str = "psm",
    min_span_chars: int = 8,
    max_span_ratio: float = 0.75,
    parser: Optional[Any] = None,
) -> ASTFIMResult:
    """Deterministically transform a single code document using Tree-sitter AST-FIM.

    Parameters
    ----------
    source:
        Raw source code string.
    language:
        Optional language name or extension (e.g. ``"typescript"``, ``"tsx"``, ``"python"``).
    doc_index:
        Deterministic document index mixed with ``seed`` via SHA-256.
    seed:
        Global deterministic seed.
    fim_rate:
        Probability in ``[0, 1]`` of applying FIM to this document (default ``0.50``).
    ast_node_rate:
        Probability in ``[0, 1]`` of selecting a complete Tree-sitter AST node when
        FIM is applied and a grammar is available (default ``0.70``); otherwise falls
        back to deterministic line-level structural cuts.
    format_mode:
        ``"psm"``, ``"spm"``, or ``"joint"`` (50/50 PSM/SPM per document).
    min_span_chars:
        Minimum masked span length in characters.
    max_span_ratio:
        Maximum masked span length as a fraction of ``len(source)``.
    parser:
        Optional pre-built Tree-sitter parser override (primarily for testing).
    """
    if not (0.0 <= fim_rate <= 1.0):
        raise ValueError(f"fim_rate must be in [0, 1], got {fim_rate}")
    if not (0.0 <= ast_node_rate <= 1.0):
        raise ValueError(f"ast_node_rate must be in [0, 1], got {ast_node_rate}")
    mode_norm = format_mode.lower()
    if mode_norm not in ("psm", "spm", "joint"):
        raise ValueError(f"format_mode must be 'psm', 'spm', or 'joint', got {format_mode!r}")
    if min_span_chars < 1:
        raise ValueError(f"min_span_chars must be >= 1, got {min_span_chars}")
    if not (0.0 < max_span_ratio <= 1.0):
        raise ValueError(f"max_span_ratio must be in (0, 1], got {max_span_ratio}")

    rng = _doc_rng(seed, doc_index)
    if len(source) < 3 or rng.random() >= fim_rate:
        return ASTFIMResult(
            text=source,
            applied=False,
            cut_strategy="none",
            format_mode="none",
            prefix=source,
            middle="",
            suffix="",
            span=None,
            node_type=None,
        )

    chosen_format = rng.choice(("psm", "spm")) if mode_norm == "joint" else mode_norm
    use_ast = rng.random() < ast_node_rate

    span: Optional[Tuple[int, int]] = None
    node_type: Optional[str] = None
    cut_strategy = "line_fallback"

    if use_ast:
        active_parser = parser if parser is not None else _get_parser(language)
        if active_parser is not None:
            try:
                ast_spans = _collect_ast_spans(
                    source,
                    active_parser,
                    min_span_chars=min_span_chars,
                    max_span_ratio=max_span_ratio,
                )
            except Exception:
                ast_spans = []
            if ast_spans:
                start_c, end_c, node_type = rng.choice(ast_spans)
                span = (start_c, end_c)
                cut_strategy = "ast"

    if span is None:
        span = _select_line_fallback_span(
            source,
            rng,
            min_span_chars=min_span_chars,
            max_span_ratio=max_span_ratio,
        )
        cut_strategy = "line_fallback"

    if span is None:
        return ASTFIMResult(
            text=source,
            applied=False,
            cut_strategy="none",
            format_mode="none",
            prefix=source,
            middle="",
            suffix="",
            span=None,
            node_type=None,
        )

    start_c, end_c = span
    prefix = source[:start_c]
    middle = source[start_c:end_c]
    suffix = source[end_c:]
    # Exact round-trip invariant guaranteed by Python str slicing on valid char indices.
    assert prefix + middle + suffix == source
    formatted = format_fim(prefix, middle, suffix, mode=chosen_format)
    return ASTFIMResult(
        text=formatted,
        applied=True,
        cut_strategy=cut_strategy,
        format_mode=chosen_format,
        prefix=prefix,
        middle=middle,
        suffix=suffix,
        span=span,
        node_type=node_type,
    )


def _is_code_document(
    doc: Dict[str, Any],
    *,
    domain_key: str,
    lang_key: str,
    code_domains: frozenset[str],
) -> bool:
    if "is_code" in doc and doc["is_code"] is not None:
        return bool(doc["is_code"])

    domain = doc.get(domain_key)
    if domain is not None and str(domain).strip():
        dom_norm = str(domain).strip().lower()
        if dom_norm != "unknown":
            if dom_norm in _NON_CODE_DOMAINS:
                return False
            if dom_norm in code_domains:
                return True
            # Any domain starting with "code" (e.g. "code_ts", "code/python") counts as code.
            if dom_norm.startswith("code"):
                return True
            return False

    lang = doc.get(lang_key) or doc.get("lang") or doc.get("ext")
    if lang is not None and str(lang).strip():
        return str(lang).strip().lower() not in _NON_CODE_DOMAINS
    return True


def apply_ast_fim_to_docs(
    docs: Iterable[Dict[str, Any] | str],
    *,
    seed: int = 42,
    fim_rate: float = 0.50,
    ast_node_rate: float = 0.70,
    format_mode: str = "psm",
    min_span_chars: int = 8,
    max_span_ratio: float = 0.75,
    text_key: str = "text",
    lang_key: str = "language",
    domain_key: str = "domain",
    code_domains: Optional[Sequence[str]] = None,
    parser: Optional[Any] = None,
    doc_index_offset: int = 0,
) -> Tuple[List[Dict[str, Any] | str], Dict[str, Any]]:
    """Apply deterministic AST-FIM across an iterable of documents.

    Non-code dict documents (e.g. ``domain="prose"``) are passed through unchanged.
    Input dicts are never mutated in place. ``doc_index_offset`` offsets the
    per-document deterministic index so chunked streaming passes derive the exact
    same PRNG state as an unchunked pass.

    Returns ``(transformed_docs, stats_dict)``.
    """
    if doc_index_offset < 0:
        raise ValueError(f"doc_index_offset must be >= 0, got {doc_index_offset}")

    code_domain_set = (
        frozenset(d.strip().lower() for d in code_domains)
        if code_domains is not None
        else _DEFAULT_CODE_DOMAINS
    )

    transformed: List[Dict[str, Any] | str] = []
    total_docs = 0
    code_docs = 0
    fim_applied_docs = 0
    ast_cut_docs = 0
    fallback_cut_docs = 0
    skipped_non_code_docs = 0

    for doc_index, doc in enumerate(docs, start=doc_index_offset):
        total_docs += 1
        if isinstance(doc, str):
            code_docs += 1
            res = transform_document_ast_fim(
                doc,
                language=None,
                doc_index=doc_index,
                seed=seed,
                fim_rate=fim_rate,
                ast_node_rate=ast_node_rate,
                format_mode=format_mode,
                min_span_chars=min_span_chars,
                max_span_ratio=max_span_ratio,
                parser=parser,
            )
            if res.applied:
                fim_applied_docs += 1
                if res.cut_strategy == "ast":
                    ast_cut_docs += 1
                else:
                    fallback_cut_docs += 1
            transformed.append(res.text)
            continue

        if not _is_code_document(
            doc,
            domain_key=domain_key,
            lang_key=lang_key,
            code_domains=code_domain_set,
        ):
            skipped_non_code_docs += 1
            transformed.append(dict(doc))
            continue

        code_docs += 1
        source = str(doc.get(text_key, ""))
        lang = doc.get(lang_key) or doc.get("lang") or doc.get("ext")
        res = transform_document_ast_fim(
            source,
            language=str(lang) if lang is not None else None,
            doc_index=doc_index,
            seed=seed,
            fim_rate=fim_rate,
            ast_node_rate=ast_node_rate,
            format_mode=format_mode,
            min_span_chars=min_span_chars,
            max_span_ratio=max_span_ratio,
            parser=parser,
        )
        out_doc = dict(doc)
        if res.applied:
            out_doc[text_key] = res.text
            fim_applied_docs += 1
            if res.cut_strategy == "ast":
                ast_cut_docs += 1
            else:
                fallback_cut_docs += 1
        transformed.append(out_doc)

    stats: Dict[str, Any] = {
        "fim_mode": "ast",
        "fim_rate": float(fim_rate),
        "ast_node_rate": float(ast_node_rate),
        "fim_seed": int(seed),
        "format_mode": format_mode.lower(),
        "total_docs": total_docs,
        "code_docs": code_docs,
        "fim_applied_docs": fim_applied_docs,
        "ast_cut_docs": ast_cut_docs,
        "fallback_cut_docs": fallback_cut_docs,
        "skipped_non_code_docs": skipped_non_code_docs,
    }
    return transformed, stats

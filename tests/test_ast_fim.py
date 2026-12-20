"""Unit tests for deterministic Tree-sitter AST-FIM (src/data/ast_fim.py, #490)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import pytest

from src.data.ast_fim import (
    apply_ast_fim_to_docs,
    extract_fim_parts,
    format_fim,
    normalize_language,
    supported_ast_languages,
    transform_document_ast_fim,
    tree_sitter_available,
)
from src.data.chat_template import FIM_MIDDLE, FIM_PREFIX, FIM_SUFFIX


TS_SAMPLE = """\
export interface Config {
  readonly host: string;
  readonly port: number;
}

export function buildUrl(cfg: Config, path: string): string {
  const clean = path.replace(/^\\/+/, "");
  return `https://${cfg.host}:${cfg.port}/${clean}`;
}
"""

UNICODE_TS_SAMPLE = """\
// 日本語コメント 🚀 café
export function greet(name: string): string {
  const prefix = "こんにちは 🌍";
  const label = `${prefix}, ${name} — résumé!`;
  return label.trim();
}
"""

PY_SAMPLE = """\
def compute_sum(values: list[int]) -> int:
    total = 0
    for item in values:
        total += item * 2
    return total


def main() -> None:
    print(compute_sum([1, 2, 3]))
"""


@dataclass
class _FakeNode:
    type: str
    start_byte: int
    end_byte: int
    named_children: List["_FakeNode"] = field(default_factory=list)
    has_error: bool = False
    is_missing: bool = False


class _FakeTree:
    def __init__(self, root_node: _FakeNode) -> None:
        self.root_node = root_node


class _FakeParser:
    """Minimal Tree-sitter-shaped parser for testing AST byte-offset selection without C bindings."""

    def __init__(self, spans: List[tuple[str, int, int, bool]]) -> None:
        self._spans = spans

    def parse(self, data: bytes) -> _FakeTree:
        children = [
            _FakeNode(type=ntype, start_byte=sb, end_byte=eb, has_error=err)
            for ntype, sb, eb, err in self._spans
        ]
        root = _FakeNode(type="program", start_byte=0, end_byte=len(data), named_children=children)
        return _FakeTree(root)


def test_supported_languages_and_normalization():
    assert supported_ast_languages() == ("typescript", "tsx", "python")
    assert normalize_language("TS") == "typescript"
    assert normalize_language(".tsx") == "tsx"
    assert normalize_language("py") == "python"
    assert normalize_language("zig") == "zig"
    assert normalize_language(None) is None


def test_ast_node_cut_with_utf8_byte_alignment_and_filtering():
    data = UNICODE_TS_SAMPLE.encode("utf-8")
    comment_end = data.index(b"\n")
    fn_start = data.index(b"export function")
    stmt_start = data.index(b"const prefix")
    stmt_end = data.index(b"\n", stmt_start)
    # Include a comment node (must be skipped), an error node (must be skipped),
    # and a valid statement node with multi-byte UTF-8 characters inside.
    parser = _FakeParser([
        ("comment", 0, comment_end, False),
        ("function_declaration", fn_start, len(data), True),  # has_error=True -> skipped
        ("lexical_declaration", stmt_start, stmt_end, False),
    ])

    res1 = transform_document_ast_fim(
        UNICODE_TS_SAMPLE,
        language="typescript",
        doc_index=7,
        seed=123,
        fim_rate=1.0,
        ast_node_rate=1.0,
        format_mode="psm",
        parser=parser,
    )
    res2 = transform_document_ast_fim(
        UNICODE_TS_SAMPLE,
        language="typescript",
        doc_index=7,
        seed=123,
        fim_rate=1.0,
        ast_node_rate=1.0,
        format_mode="psm",
        parser=parser,
    )

    assert res1.applied is True
    assert res1.cut_strategy == "ast"
    assert res1.node_type == "lexical_declaration"
    assert res1.middle == 'const prefix = "こんにちは 🌍";'
    assert res1.prefix + res1.middle + res1.suffix == UNICODE_TS_SAMPLE
    assert res1.text == res2.text

    parts = extract_fim_parts(res1.text)
    assert parts is not None
    prefix, middle, suffix, mode = parts
    assert mode == "psm"
    assert prefix + middle + suffix == UNICODE_TS_SAMPLE


@pytest.mark.skipif(not tree_sitter_available("typescript"), reason="tree-sitter-typescript not installed")
def test_real_tree_sitter_typescript_determinism():
    res1 = transform_document_ast_fim(
        TS_SAMPLE,
        language="typescript",
        doc_index=0,
        seed=42,
        fim_rate=1.0,
        ast_node_rate=1.0,
    )
    res2 = transform_document_ast_fim(
        TS_SAMPLE,
        language="typescript",
        doc_index=0,
        seed=42,
        fim_rate=1.0,
        ast_node_rate=1.0,
    )
    assert res1.applied and res1.cut_strategy == "ast"
    assert res1.text == res2.text
    assert res1.prefix + res1.middle + res1.suffix == TS_SAMPLE


def test_unavailable_grammar_falls_back_cleanly_to_line_cuts():
    zig_code = (
        "const std = @import(\"std\");\n"
        "pub fn main() void {\n"
        "    std.debug.print(\"hello\\n\", .{});\n"
        "}\n"
    )
    res1 = transform_document_ast_fim(
        zig_code,
        language="zig",
        doc_index=3,
        seed=99,
        fim_rate=1.0,
        ast_node_rate=1.0,
    )
    res2 = transform_document_ast_fim(
        zig_code,
        language="zig",
        doc_index=3,
        seed=99,
        fim_rate=1.0,
        ast_node_rate=1.0,
    )
    assert res1.applied is True
    assert res1.cut_strategy == "line_fallback"
    assert res1.node_type is None
    assert res1.text == res2.text
    assert res1.prefix + res1.middle + res1.suffix == zig_code


@pytest.mark.parametrize("mode", ["psm", "spm"])
def test_multibyte_unicode_roundtrip_fallback(mode: str):
    res = transform_document_ast_fim(
        UNICODE_TS_SAMPLE,
        language="rust",  # force structural line fallback
        doc_index=5,
        seed=7,
        fim_rate=1.0,
        ast_node_rate=0.0,
        format_mode=mode,
    )
    assert res.applied is True
    assert res.format_mode == mode
    parts = extract_fim_parts(res.text)
    assert parts is not None
    prefix, middle, suffix, parsed_mode = parts
    assert parsed_mode == mode
    assert prefix + middle + suffix == UNICODE_TS_SAMPLE
    # Confirm clean UTF-8 encode/decode with zero surrogate/codepoint corruption.
    assert res.text.encode("utf-8").decode("utf-8") == res.text


def test_joint_mode_emits_both_psm_and_spm():
    modes = set()
    for i in range(40):
        res = transform_document_ast_fim(
            PY_SAMPLE,
            language="python",
            doc_index=i,
            seed=2026,
            fim_rate=1.0,
            ast_node_rate=0.0,
            format_mode="joint",
        )
        assert res.applied
        modes.add(res.format_mode)
    assert modes == {"psm", "spm"}


def test_apply_ast_fim_to_docs_skips_non_code_and_preserves_inputs():
    docs = [
        {"text": TS_SAMPLE, "domain": "code", "language": "ts"},
        {"text": "This is natural language prose about compilers.\nSecond line.\n", "domain": "prose"},
        {"text": PY_SAMPLE, "domain": "repo", "language": "python"},
    ]
    snapshot = [dict(d) for d in docs]

    out1, stats1 = apply_ast_fim_to_docs(docs, seed=42, fim_rate=1.0, ast_node_rate=0.7)
    out2, stats2 = apply_ast_fim_to_docs(docs, seed=42, fim_rate=1.0, ast_node_rate=0.7)

    # Inputs never mutated.
    assert docs == snapshot
    # Deterministic across runs.
    assert out1 == out2
    assert stats1 == stats2
    # Prose untouched, code transformed.
    assert out1[1]["text"] == docs[1]["text"]
    assert FIM_PREFIX in out1[0]["text"] and FIM_SUFFIX in out1[0]["text"] and FIM_MIDDLE in out1[0]["text"]
    assert FIM_PREFIX in out1[2]["text"]
    assert stats1["total_docs"] == 3
    assert stats1["code_docs"] == 2
    assert stats1["skipped_non_code_docs"] == 1
    assert stats1["fim_applied_docs"] == 2
    assert stats1["fim_mode"] == "ast"
    assert stats1["fim_seed"] == 42


def test_validation_errors():
    with pytest.raises(ValueError, match="fim_rate"):
        transform_document_ast_fim(TS_SAMPLE, fim_rate=1.5)
    with pytest.raises(ValueError, match="ast_node_rate"):
        transform_document_ast_fim(TS_SAMPLE, ast_node_rate=-0.1)
    with pytest.raises(ValueError, match="format_mode"):
        transform_document_ast_fim(TS_SAMPLE, format_mode="invalid")
    with pytest.raises(ValueError, match="unknown FIM format mode"):
        format_fim("a", "b", "c", mode="bad")


def test_large_document_line_and_single_line_fallback_is_fast_and_exact():
    import time

    # 5,000-line document (would be ~12.5M pairs with O(N^2) materialization).
    large_multiline = "".join(f"const x_{i} = {i};\n" for i in range(5000))
    t0 = time.perf_counter()
    res_multi = transform_document_ast_fim(
        large_multiline,
        language="zig",  # force line_fallback
        doc_index=0,
        seed=123,
        fim_rate=1.0,
        ast_node_rate=0.0,
    )
    dt_multi = time.perf_counter() - t0
    assert res_multi.applied is True
    assert res_multi.cut_strategy == "line_fallback"
    assert res_multi.prefix + res_multi.middle + res_multi.suffix == large_multiline
    assert dt_multi < 2.0, f"5000-line fallback took {dt_multi:.2f}s (expected O(N log N))"

    # Long single-line whitespace-delimited document (3,000 tokens).
    large_single = " ".join(f"tok_{i}" for i in range(3000))
    t1 = time.perf_counter()
    res_single = transform_document_ast_fim(
        large_single,
        language="zig",
        doc_index=1,
        seed=456,
        fim_rate=1.0,
        ast_node_rate=0.0,
    )
    dt_single = time.perf_counter() - t1
    assert res_single.applied is True
    assert res_single.cut_strategy == "line_fallback"
    assert res_single.prefix + res_single.middle + res_single.suffix == large_single
    assert dt_single < 2.0, f"long single-line fallback took {dt_single:.2f}s (expected O(N log N))"


def test_apply_ast_fim_to_docs_handles_language_without_domain_or_unknown_domain():
    docs = [
        {"text": "def f():\n    return 1\n", "language": "python"},
        {"text": "def g():\n    return 2\n", "domain": "unknown", "language": "python"},
    ]
    out, stats = apply_ast_fim_to_docs(docs, seed=42, fim_rate=1.0, ast_node_rate=0.7)
    assert stats["code_docs"] == 2
    assert stats["skipped_non_code_docs"] == 0
    assert stats["fim_applied_docs"] == 2
    for rec in out:
        assert FIM_PREFIX in rec["text"] and FIM_SUFFIX in rec["text"] and FIM_MIDDLE in rec["text"]


def test_apply_ast_fim_to_docs_doc_index_offset_chunk_invariance():
    """Chunked calls with doc_index_offset match a single unchunked pass bit-for-bit (#544)."""
    docs = [
        {"text": f"def fn_{i}(x: int) -> int:\n    y = x + {i}\n    return y * 2\n", "language": "python", "is_code": True}
        for i in range(7)
    ]
    full_out, full_stats = apply_ast_fim_to_docs(docs, seed=99, fim_rate=0.65, ast_node_rate=0.70, format_mode="joint")
    c1, s1 = apply_ast_fim_to_docs(docs[:3], seed=99, fim_rate=0.65, ast_node_rate=0.70, format_mode="joint", doc_index_offset=0)
    c2, s2 = apply_ast_fim_to_docs(docs[3:], seed=99, fim_rate=0.65, ast_node_rate=0.70, format_mode="joint", doc_index_offset=3)

    assert c1 + c2 == full_out
    assert s1["fim_applied_docs"] + s2["fim_applied_docs"] == full_stats["fim_applied_docs"]
    assert s1["ast_cut_docs"] + s2["ast_cut_docs"] == full_stats["ast_cut_docs"]
    assert s1["fallback_cut_docs"] + s2["fallback_cut_docs"] == full_stats["fallback_cut_docs"]

    with pytest.raises(ValueError, match="doc_index_offset"):
        apply_ast_fim_to_docs(docs, doc_index_offset=-1)

"""Tests for the clean-license dual-mode SFT corpus builder (`src/data/dual_mode_sft.py`, #424)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.data import chat_template
from src.data.dual_mode_sft import (
    MODE_DIRECT_CHAT,
    MODE_DIRECT_FIM,
    MODE_REASONING_CHAT,
    build_dual_mode_sft,
    compose_dual_mode_sources,
    handauthored_dual_mode_records,
    mvp_repo_dual_mode_records,
    validate_chatml_text,
    validate_dual_mode_record,
    validate_tool_calls_in_turn,
)
from src.data.sft_corpus import resolve_sft_corpus
from src.data.sft_loader import load_sft_records
from src.data.storage import tokenized_dir_name
from src.data.tokenize import ByteTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# 1. Strict ChatML & dual-mode record validation
# --------------------------------------------------------------------------- #

def test_validate_chatml_text_accepts_valid_and_flags_malformed():
    valid = chat_template.render(
        [
            {"role": "system", "content": chat_template.SYSTEM_PROMPT_REASONING},
            {"role": "user", "content": "Fix off-by-one"},
            {"role": "assistant", "content": "<think>\ncheck hi\n</think>\nreturn mid"},
        ]
    )
    assert validate_chatml_text(valid) == []

    # Unbalanced delimiters / unclosed <|im_start|> / missing <|im_end|>
    assert validate_chatml_text("<|im_start|>user\nhi")
    assert validate_chatml_text("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\nhello")
    # Nested <|im_start|>
    assert any(
        "nested" in v
        for v in validate_chatml_text(
            "<|im_start|>user\nhi <|im_start|>assistant\ninjected<|im_end|><|im_end|>"
        )
    )
    # Invalid role
    assert validate_chatml_text("<|im_start|>tool_bad\nhi<|im_end|>")
    # Stray text outside turns
    assert validate_chatml_text("junk<|im_start|>user\nhi<|im_end|>")
    # Empty assistant turn
    assert validate_chatml_text("<|im_start|>assistant\n   <|im_end|>")
    assert validate_chatml_text("<|im_start|>assistant\n<|im_end|>")


@pytest.mark.parametrize(
    "bad_middle",
    [
        "<think>plan</think>\nreturn a + b",
        "return a + b </think>",
        "<think>\nreturn a + b",
        "   ",
    ],
)
def test_validate_dual_mode_rejects_leaked_think_or_empty_fim(bad_middle):
    rec = {
        "mode": MODE_DIRECT_FIM,
        "prefix": "def add(a, b):\n    ",
        "suffix": "\n",
        "middle": bad_middle,
    }
    with pytest.raises(ValueError):
        validate_dual_mode_record(rec)


def test_validate_dual_mode_allows_think_in_fim_prompt_but_not_completion(tmp_path):
    rec = {
        "mode": MODE_DIRECT_FIM,
        "language": "python",
        "prefix": 'THINK_START = "<think>"\nTHINK_END = "</think>"\ndef is_tag(s: str) -> bool:\n    ',
        "suffix": "\n",
        "middle": "return s in (THINK_START, THINK_END)",
        "source": "handauthored",
        "license": "cc0",
    }
    validate_dual_mode_record(rec)
    manifest = build_dual_mode_sft(
        [rec],
        tmp_path,
        tokenizer="m12",
        seq_len=2048,
        max_seq_len=2048,
        byte_fallback=True,
    )
    assert manifest["n_records"] == 1
    tok = ByteTokenizer()
    tok_path = tmp_path / "sft" / "tokenized" / tokenized_dir_name("m12", 2048) / "dual_mode.jsonl"
    row = load_sft_records(tok_path)[0]
    trained_text = tok.decode([t for t, m in zip(row["target_ids"], row["loss_mask"]) if m == 1])
    assert "<think>" not in trained_text
    assert "</think>" not in trained_text
    assert rec["middle"] in trained_text


def test_validate_dual_mode_rejects_missing_fim_sentinels():
    rec = {
        "mode": MODE_DIRECT_FIM,
        "prompt": "def add(a, b):\n    ",
        "completion": "return a + b",
    }
    with pytest.raises(ValueError, match="fim_prefix"):
        validate_dual_mode_record(rec)

    trailing_rec = {
        "mode": MODE_DIRECT_FIM,
        "prompt": "<|fim_prefix|>def add(a, b):\n    <|fim_suffix|>\n<|fim_middle|>extra",
        "completion": "return a + b",
    }
    with pytest.raises(ValueError, match="end with"):
        validate_dual_mode_record(trailing_rec)


def test_validate_dual_mode_rejects_think_in_direct_chat():
    rec = {
        "mode": MODE_DIRECT_CHAT,
        "messages": [
            {"role": "user", "content": "Return 42"},
            {"role": "assistant", "content": "<think>simple</think>\n42"},
        ],
    }
    with pytest.raises(ValueError, match="must not contain <think> or </think>"):
        validate_dual_mode_record(rec)


@pytest.mark.parametrize(
    "bad_content,match",
    [
        ("return 42", "missing <think>"),
        ("<think>unclosed reasoning\nreturn 42", "missing </think>"),
        ("stray close </think>\nreturn 42", "missing <think>"),
        ("<think>   </think>\nreturn 42", "empty reasoning body"),
        ("<think>only thoughts</think>\n   ", "missing final answer"),
        ("<think>a</think>ans<think>b</think>more", "multiple"),
        ("<think>outer <think>inner</think></think>\nreturn 42", "multiple"),
        ("</think>foo<think>bar", "before <think>"),
    ],
)
def test_validate_dual_mode_rejects_malformed_reasoning_traces(bad_content, match):
    rec = {
        "mode": MODE_REASONING_CHAT,
        "messages": [
            {"role": "user", "content": "Refactor this"},
            {"role": "assistant", "content": bad_content},
        ],
    }
    with pytest.raises(ValueError, match=match):
        validate_dual_mode_record(rec)


# --------------------------------------------------------------------------- #
# 2. Offline handauthored dual-mode corpus build, masking, and manifest
# --------------------------------------------------------------------------- #

def test_build_dual_mode_sft_handauthored_masking_and_manifest(tmp_path):
    records = handauthored_dual_mode_records()
    langs = {r["language"] for r in records}
    assert {"python", "typescript", "rust", "go"} <= langs

    manifest = build_dual_mode_sft(
        records,
        tmp_path,
        tokenizer="m12",
        seq_len=2048,
        max_seq_len=2048,
        byte_fallback=True,
    )

    cleaned_path = tmp_path / "sft" / "cleaned" / "dual_mode" / "records.jsonl"
    tok_dir = tmp_path / "sft" / "tokenized" / tokenized_dir_name("m12", 2048)
    tok_path = tok_dir / "dual_mode.jsonl"
    man_path = tok_dir / "dual_mode-manifest.json"

    assert cleaned_path.exists()
    assert tok_path.exists()
    assert man_path.exists()

    assert manifest["form"] == "dual_mode"
    assert manifest["dual_mode"] is True
    assert manifest["chat_eos"] == chat_template.CHAT_EOS
    assert manifest["template"] == "qwen-chatml"
    assert manifest["n_records"] == len(records)
    assert manifest["n_skipped"] == 0
    assert manifest["n_decontam_dropped"] == 0
    assert manifest["mode_counts"][MODE_DIRECT_FIM] > 0
    assert manifest["mode_counts"][MODE_DIRECT_CHAT] > 0
    assert manifest["mode_counts"][MODE_REASONING_CHAT] > 0

    tok = ByteTokenizer()
    tokenized = load_sft_records(tok_path)
    cleaned = [json.loads(line) for line in cleaned_path.read_text().splitlines() if line.strip()]
    assert len(tokenized) == len(cleaned) == len(records)

    for clean_row, rec in zip(cleaned, tokenized):
        ids = rec["input_ids"]
        tids = rec["target_ids"]
        mask = rec["loss_mask"]
        assert len(ids) == len(tids) == len(mask)
        assert sum(mask) > 0
        # Target sequence decoded where loss_mask == 1
        trained_text = tok.decode([t for t, m in zip(tids, mask) if m == 1])
        prompt_only_text = tok.decode([t for t, m in zip(tids, mask) if m == 0])

        assert trained_text.endswith(chat_template.CHAT_EOS)
        assert "<|im_start|>assistant\n" not in trained_text

        if clean_row["mode"] == MODE_DIRECT_FIM:
            assert chat_template.FIM_PREFIX in tok.decode(ids)
            assert "<think>" not in trained_text
            assert "</think>" not in trained_text
            assert clean_row["middle"] in trained_text
            # Prefix/suffix/middle header tokens must be masked out (loss_mask == 0)
            assert chat_template.FIM_MIDDLE in prompt_only_text
        elif clean_row["mode"] == MODE_DIRECT_CHAT:
            assert "<think>" not in trained_text
            assert "</think>" not in trained_text
            assert chat_template.SYSTEM_PROMPT_DIRECT in prompt_only_text
        else:
            assert "<think>" in trained_text and "</think>" in trained_text
            assert chat_template.SYSTEM_PROMPT_REASONING in prompt_only_text

    # Must resolve cleanly via resolve_sft_corpus
    corpus = resolve_sft_corpus(tok_dir, forms=["dual_mode"], val_frac=0.2, seed=0)
    assert corpus.forms == ["dual_mode"]
    assert len(corpus.train_records) + len(corpus.val_records) == len(records)


def test_build_dual_mode_sft_canary_decontamination_drops_contaminated(tmp_path):
    records = list(handauthored_dual_mode_records())
    tainted_fim = {
        "mode": MODE_DIRECT_FIM,
        "language": "python",
        "prefix": "# skills-bench-canary\ndef f():\n    ",
        "suffix": "\n",
        "middle": "return 1",
        "source": "handauthored",
        "license": "cc0",
    }
    tainted_chat = {
        "mode": MODE_DIRECT_CHAT,
        "language": "python",
        "messages": [
            {"role": "user", "content": "See scaleai/mcp-atlas benchmark prompt"},
            {"role": "assistant", "content": "return 0"},
        ],
        "source": "handauthored",
        "license": "cc0",
    }

    manifest = build_dual_mode_sft(
        records + [tainted_fim, tainted_chat],
        tmp_path,
        tokenizer="m12",
        seq_len=2048,
        max_seq_len=2048,
        byte_fallback=True,
        enforce_canaries=True,
    )
    assert manifest["n_decontam_dropped"] == 2
    assert manifest["n_records"] == len(records)


def test_compose_dual_mode_sources_does_not_truncate_on_filtered_rows(monkeypatch):
    from src.data import sft_sources

    seen_caps = []

    def fake_iter_clean_sft(sources, max_per_source=None):
        seen_caps.append(max_per_source)
        # First two rows are invalid (leak <think> in direct_chat); next two are valid
        yield {
            "messages": [
                {"role": "user", "content": "q1"},
                {"role": "assistant", "content": "<think>bad</think>\na1"},
            ],
            "source": "code",
            "license": "mit",
        }
        yield {
            "messages": [
                {"role": "user", "content": "q2"},
                {"role": "assistant", "content": "<think>bad</think>\na2"},
            ],
            "source": "code",
            "license": "mit",
        }
        yield {
            "messages": [
                {"role": "user", "content": "q3"},
                {"role": "assistant", "content": "return 3"},
            ],
            "source": "code",
            "license": "mit",
        }
        yield {
            "messages": [
                {"role": "user", "content": "q4"},
                {"role": "assistant", "content": "return 4"},
            ],
            "source": "code",
            "license": "mit",
        }

    monkeypatch.setattr(sft_sources, "iter_clean_sft", fake_iter_clean_sft)
    rows = list(compose_dual_mode_sources(["code"], max_per_source=2))
    assert seen_caps == [None]
    assert len(rows) == 2
    assert [r["messages"][-1]["content"] for r in rows] == ["return 3", "return 4"]


def test_compose_dual_mode_sources_offline_and_cli(tmp_path):
    rows = list(compose_dual_mode_sources(["handauthored", "code"], max_per_source=4))
    assert len(rows) >= 4
    assert all(r["mode"] in (MODE_DIRECT_FIM, MODE_DIRECT_CHAT, MODE_REASONING_CHAT) for r in rows)

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.data.dual_mode_sft",
            "--sources",
            "handauthored",
            "--byte-fallback",
            "--out-root",
            str(tmp_path),
            "--seq-len",
            "2048",
            "--max-seq-len",
            "2048",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "dual_mode sft:" in res.stdout
    assert (tmp_path / "sft" / "tokenized" / "m12-2k" / "dual_mode-manifest.json").exists()


@pytest.mark.parametrize(
    "forbidden_source",
    [
        "swe-smith-trajectories",
        "SWE-Gym/SWE-Gym-trajectories",
        "R2E-Gym/R2E-Gym",
        "benchflow/skillsbench",
        "HuggingFaceH4/ultrachat_200k",
    ],
)
def test_dual_mode_enforces_assert_dataset_allowed(forbidden_source, tmp_path):
    with pytest.raises(ValueError, match="hard-excluded"):
        list(compose_dual_mode_sources([forbidden_source]))

    bad_rec = {
        "mode": MODE_DIRECT_FIM,
        "language": "python",
        "prefix": "def f():\n    ",
        "suffix": "\n",
        "middle": "return 1",
        "source": forbidden_source,
        "license": "unknown",
    }
    with pytest.raises(ValueError, match="hard-excluded"):
        build_dual_mode_sft([bad_rec], tmp_path, byte_fallback=True)


# --------------------------------------------------------------------------- #
# 4. Strict Tool-Call Schema Validation & 32k mvp_repo / tool Sources (#433)
# --------------------------------------------------------------------------- #

_SAMPLE_TOOLS = [
    {
        "name": "grep_search",
        "description": "Search workspace files",
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "path": {"type": "string"},
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "read_file",
        "description": "Read file",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "start_line": {"type": "integer"},
            },
            "required": ["path"],
        },
    },
]


def test_validate_tool_calls_in_turn_accepts_valid_and_abstention():
    valid_call = (
        '<think>\nLocate symbol.\n</think>\n'
        '<tool_call>{"name": "grep_search", "arguments": {"pattern": "MAX_RETRIES"}}</tool_call>'
    )
    assert validate_tool_calls_in_turn(valid_call, _SAMPLE_TOOLS) == []
    # Multiple valid <tool_call> blocks in one turn
    multi_call = (
        '<think>\nLocate symbol and read file.\n</think>\n'
        '<tool_call>{"name": "grep_search", "arguments": {"pattern": "MAX_RETRIES"}}</tool_call>\n'
        '<tool_call>{"name": "read_file", "arguments": {"path": "src/a.py", "start_line": 10}}</tool_call>'
    )
    assert validate_tool_calls_in_turn(multi_call, _SAMPLE_TOOLS) == []
    # Abstention (no <tool_call> tags) is valid
    abstention = "<think>\nNo tool needed.\n</think>\nDirect answer."
    assert validate_tool_calls_in_turn(abstention, _SAMPLE_TOOLS) == []


@pytest.mark.parametrize(
    "bad_turn,match",
    [
        (
            '<think>\nFind it.\n</think>\n<tool_call>{"name": "unknown_tool", "arguments": {}}</tool_call>',
            "undeclared tool",
        ),
        (
            '<think>\nFind it.\n</think>\n<tool_call>{"name": "grep_search", "arguments": {"path": "src"}}</tool_call>',
            "missing required",
        ),
        (
            "<think>\nFind it.\n</think>\n<tool_call>{not valid json}</tool_call>",
            "malformed JSON",
        ),
        (
            '<think>\nFind it.\n</think>\n<tool_call>{"name": "read_file", "arguments": {"path": "a.py"}}',
            "unbalanced",
        ),
        (
            '<think>\n<tool_call>{"name": "read_file", "arguments": {"path": "a.py"}}</tool_call>\n</think>\nDone.',
            "inside <think>",
        ),
        (
            '<think>\nCheck types.\n</think>\n<tool_call>{"name": "tsserver", "arguments": {"file": "a.ts"}}</tool_call>',
            "forbidden live-LSP tool",
        ),
        (
            '<think>\nCheck types.\n</think>\n<tool_call>{"name": "tsc", "arguments": {}}</tool_call>',
            "forbidden live-LSP tool",
        ),
        (
            '<think>\nCheck types.\n</think>\n<tool_call>{"name": "lsp_diagnostics", "arguments": {}}</tool_call>',
            "forbidden live-LSP tool",
        ),
        (
            '<think>\nCheck types.\n</think>\n<tool_call>{"name": "gorgon-lsp", "arguments": {}}</tool_call>',
            "forbidden live-LSP tool",
        ),
        (
            '<think>\nCheck types.\n</think>\n<tool_call>{"name": "run_tsc", "arguments": {}}</tool_call>',
            "forbidden live-LSP tool",
        ),
        (
            '<think>\nCheck types.\n</think>\n<tool_call>{"name": "mcp__lsp__hover", "arguments": {}}</tool_call>',
            "forbidden live-LSP tool",
        ),
        (
            '<think>\nCheck types.\n</think>\n<tool_call>{"name": "runLsp", "arguments": {}}</tool_call>',
            "forbidden live-LSP tool",
        ),
        (
            '<think>\nCheck types.\n</think>\n<tool_call>{"name": "lspHover", "arguments": {}}</tool_call>',
            "forbidden live-LSP tool",
        ),
        (
            '<think>\nCheck types.\n</think>\n<tool_call>{"name": "runLSPServer", "arguments": {}}</tool_call>',
            "forbidden live-LSP tool",
        ),
        (
            '<think>\nCheck types.\n</think>\n<tool_call>{"name": "startTsserver", "arguments": {}}</tool_call>',
            "forbidden live-LSP tool",
        ),
        (
            '<think>\nCheck types.\n</think>\n<tool_call>{"name": "runTscCheck", "arguments": {}}</tool_call>',
            "forbidden live-LSP tool",
        ),
        (
            '<think>\nNested.\n</think>\n<tool_call>{"name": "read_file", "arguments": {"path": "a"}}<tool_call>{"name": "read_file", "arguments": {"path": "b"}}</tool_call></tool_call>',
            "nested <tool_call>",
        ),
        (
            "<think>\nStray close.\n</think>\n</tool_call>",
            "unbalanced",
        ),
        (
            '<think>\nStray before open.\n</think>\n</tool_call><tool_call>{"name": "read_file", "arguments": {"path": "a"}}',
            "stray </tool_call>",
        ),
        (
            "<think>\nList payload.\n</think>\n<tool_call>[1, 2, 3]</tool_call>",
            "must be a JSON object",
        ),
        (
            "<think>\nInt payload.\n</think>\n<tool_call>42</tool_call>",
            "must be a JSON object",
        ),
        (
            '<think>\nMissing name.\n</think>\n<tool_call>{"arguments": {"path": "a.py"}}</tool_call>',
            "missing non-empty string 'name'",
        ),
        (
            '<think>\nMissing args.\n</think>\n<tool_call>{"name": "read_file"}</tool_call>',
            "'arguments' must be a JSON object",
        ),
        (
            '<think>\nWrong str type.\n</think>\n<tool_call>{"name": "read_file", "arguments": {"path": 123}}</tool_call>',
            "expected type 'string'",
        ),
        (
            '<think>\nWrong int type.\n</think>\n<tool_call>{"name": "read_file", "arguments": {"path": "a.py", "start_line": "five"}}</tool_call>',
            "expected type 'integer'",
        ),
        (
            '<think>\nBool is not int.\n</think>\n<tool_call>{"name": "read_file", "arguments": {"path": "a.py", "start_line": true}}</tool_call>',
            "expected type 'integer'",
        ),
    ],
)
def test_validate_tool_calls_in_turn_and_record_reject_violations(bad_turn, match):
    errs = validate_tool_calls_in_turn(bad_turn, _SAMPLE_TOOLS)
    assert errs and any(match in e for e in errs), f"expected {match!r} in {errs!r}"

    sys_msg = f"{chat_template.SYSTEM_PROMPT_REASONING}\n<tools>\n{json.dumps(_SAMPLE_TOOLS)}\n</tools>"
    rec = {
        "mode": MODE_REASONING_CHAT,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": "Find MAX_RETRIES."},
            {"role": "assistant", "content": bad_turn},
        ],
    }
    with pytest.raises(ValueError, match=match):
        validate_dual_mode_record(rec)


def test_validate_tool_calls_in_turn_catches_tool_call_in_second_think_block():
    turn = (
        '<think>first</think>\n<think><tool_call>{"name": "read_file", '
        '"arguments": {"path": "a.py"}}</tool_call></think>'
    )
    errs = validate_tool_calls_in_turn(turn, _SAMPLE_TOOLS)
    assert any("inside <think>" in e for e in errs)


@pytest.mark.parametrize("forbidden_name", ["tsserver", "tsc", "runLsp", "lspHover", "gorgon-lsp"])
def test_validate_tool_calls_rejects_forbidden_declared_lsp_tool_even_on_abstention(forbidden_name):
    forbidden_tools = [
        *_SAMPLE_TOOLS,
        {
            "name": forbidden_name,
            "description": "Forbidden live LSP tool",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    ]
    abstention_turn = "<think>\nNo tool needed.\n</think>\nDirect answer."
    errs = validate_tool_calls_in_turn(abstention_turn, forbidden_tools)
    assert any("forbidden live-LSP tool" in e for e in errs), f"expected violation for {forbidden_name}: {errs}"

    sys_msg = f"{chat_template.SYSTEM_PROMPT_REASONING}\n<tools>\n{json.dumps(forbidden_tools)}\n</tools>"
    rec = {
        "mode": MODE_REASONING_CHAT,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": "Explain the module."},
            {"role": "assistant", "content": abstention_turn},
        ],
    }
    with pytest.raises(ValueError, match="forbidden live-LSP tool"):
        validate_dual_mode_record(rec)


def test_validate_tool_calls_allows_benign_camelcase_tool_names():
    benign_tools = [
        {
            "name": "displayInfo",
            "description": "Display workspace info",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    ]
    turn = '<think>\nShow info.\n</think>\n<tool_call>{"name": "displayInfo", "arguments": {}}</tool_call>'
    assert validate_tool_calls_in_turn(turn, benign_tools) == []


def test_build_dual_mode_sft_mvp_repo_and_tool_32k_corpus(tmp_path):
    mvp_recs = mvp_repo_dual_mode_records()
    assert {"python", "typescript", "rust", "go"} <= {r["language"] for r in mvp_recs}

    rows = list(compose_dual_mode_sources(["mvp_repo", "handauthored", "tool"]))
    assert len(rows) > len(mvp_recs)

    manifest = build_dual_mode_sft(
        rows,
        tmp_path,
        tokenizer="m12",
        seq_len=32768,
        max_seq_len=32768,
        byte_fallback=True,
    )
    assert manifest["seq_len"] == 32768
    assert manifest["max_seq_len"] == 32768
    assert manifest["chat_eos"] == chat_template.CHAT_EOS
    assert manifest["n_records"] == len(rows)
    assert manifest["n_skipped"] == 0
    assert manifest["sources"].get("mvp_repo", 0) == len(mvp_recs)
    tok_dir = tmp_path / "sft" / "tokenized" / tokenized_dir_name("m12", 32768)
    assert (tok_dir / "dual_mode.jsonl").exists()
    assert (tok_dir / "dual_mode-manifest.json").exists()

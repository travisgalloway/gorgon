"""Tool-use SFT corpus tests (#102): masking, distractors, abstention, end-to-end.

Offline via ByteTokenizer + handauthored_tool_records (no network, no backend)."""

import json
import random
import sys
import types

import pytest

from src.data.chat_template import IM_END, _ROLES, render, response_spans
from src.data.instruct_sft import _effective_vocab_size
from src.data.sft_loader import SFTLoader
from src.data.tokenize import ByteTokenizer
from src.data.tool_sft import _valid_rows, build_tool_sft
from src.data.tool_sources import (
    SOURCE_LICENSES,
    TOOL_CALL_OPEN,
    TOOL_RESPONSE_OPEN,
    build_abstention_messages,
    build_tool_messages,
    handauthored_tool_records,
    iter_tool_sft,
    load_when2call,
    sample_distractors,
    toolace_row_to_messages,
    validate_call_against_tools,
    when2call_row_to_messages,
    xlam_row_to_messages,
)


# --------------------------------------------------------------------------- #
# Helper: replay the inline mask loop (mirrors build_tool_sft exactly)
# --------------------------------------------------------------------------- #

def _trained_tokens(row, tok):
    """Decode the masked (trained) target tokens for one {messages,...} row."""
    full_ids, spans = response_spans(row["messages"], tok)
    mask = [0] * (len(full_ids) - 1)
    for s, e in spans:
        for j in range(max(0, s - 1), min(e - 1, len(mask))):
            mask[j] = 1
    target_ids = full_ids[1:]
    trained = [target_ids[j] for j in range(len(mask)) if mask[j]]
    return trained, full_ids, mask


# --------------------------------------------------------------------------- #
# Masking: tool call is assistant content, trained up to <|im_end|>
# --------------------------------------------------------------------------- #

def test_tool_call_is_assistant_content_masked():
    tok = ByteTokenizer()
    weather = {"name": "get_weather", "parameters": {}}
    row = build_tool_messages([weather], "weather in Paris?",
                              [{"name": "get_weather", "arguments": {"city": "Paris"}}])
    trained, _, _ = _trained_tokens(row, tok)
    decoded = tok.decode(trained)
    assert decoded.startswith(TOOL_CALL_OPEN)        # trains the <tool_call> block
    assert decoded.endswith(IM_END)                  # ... up to and including the stop token
    assert '"city": "Paris"' in decoded or '"city":"Paris"' in decoded  # JSON verbatim, not collapsed


# --------------------------------------------------------------------------- #
# Distractors: appear in input_ids / target_ids system turn but never in loss_mask
# --------------------------------------------------------------------------- #

def test_distractor_tools_in_input_not_in_loss():
    tok = ByteTokenizer()
    weather = {"name": "get_weather", "parameters": {}}
    distractors = sample_distractors({"get_weather"}, 2, rng=random.Random(1))
    row = build_tool_messages([weather] + distractors, "weather in Paris?",
                              [{"name": "get_weather", "arguments": {"city": "Paris"}}])
    _, full_ids, mask = _trained_tokens(row, tok)
    # A distractor name appears in the token stream (it's in the system turn)
    dname = distractors[0]["name"]
    name_ids = tok.encode(dname)
    text_ids = full_ids
    assert any(text_ids[i:i + len(name_ids)] == name_ids for i in range(len(text_ids)))
    # ... but every position whose TARGET is the distractor name has loss_mask == 0
    target_ids = full_ids[1:]
    for i in range(len(mask)):
        if target_ids[i:i + len(name_ids)] == name_ids:
            assert all(m == 0 for m in mask[i:i + len(name_ids)])


# --------------------------------------------------------------------------- #
# Tool response: user turn NOT trained; assistant call + final answer ARE trained
# --------------------------------------------------------------------------- #

def test_tool_response_user_turn_not_trained():
    tok = ByteTokenizer()
    weather = {"name": "get_weather", "parameters": {}}
    row = build_tool_messages([weather], "raining in Tokyo?",
                              [{"name": "get_weather", "arguments": {"city": "Tokyo"}}],
                              results=[{"condition": "rain"}], final="Yes, it is raining.")
    trained, _, _ = _trained_tokens(row, tok)
    decoded = tok.decode(trained)
    assert TOOL_RESPONSE_OPEN not in decoded          # the user <tool_response> turn is NOT trained
    assert TOOL_CALL_OPEN in decoded                  # the assistant tool-call turn IS trained
    assert "Yes, it is raining." in decoded           # the final answer assistant turn IS trained


# --------------------------------------------------------------------------- #
# Abstention: trains a plain no-call response, no <tool_call> in trained span
# --------------------------------------------------------------------------- #

def test_abstention_example_masks_plain_no_call_response():
    tok = ByteTokenizer()
    tools = sample_distractors(set(), 2, rng=random.Random(2))
    row = build_abstention_messages(tools, "Translate hello to French.",
                                    "I don't have a translation tool, but it's 'bonjour'.")
    trained, _, _ = _trained_tokens(row, tok)
    decoded = tok.decode(trained)
    assert TOOL_CALL_OPEN not in decoded              # trains a NO-call answer
    assert "bonjour" in decoded
    assert decoded.endswith(IM_END)


# --------------------------------------------------------------------------- #
# No new chat roles
# --------------------------------------------------------------------------- #

def test_no_new_chat_roles_used():
    for row in handauthored_tool_records():
        for m in row["messages"]:
            assert m["role"] in _ROLES
        render(row["messages"])                       # must not raise


# --------------------------------------------------------------------------- #
# Cleaned output: JSON content verbatim (braces/quotes intact)
# --------------------------------------------------------------------------- #

def test_cleaned_preserves_json_verbatim(tmp_path):
    build_tool_sft(handauthored_tool_records(), tmp_path, tokenizer="qwen25",
                   byte_fallback=True, seq_len=8192)
    cleaned = tmp_path / "sft" / "cleaned" / "tool" / "records.jsonl"
    text = cleaned.read_text()
    # <tool_call> tags present in the cleaned output
    assert TOOL_CALL_OPEN in text
    # Round-trip: the call JSON inside the assistant content is preserved verbatim (braces/quotes).
    # When serialized to JSONL the inner quotes are escaped, so parse back out to verify.
    first_row = json.loads(text.splitlines()[0])
    assistant_turns = [m for m in first_row["messages"] if m["role"] == "assistant"]
    assert assistant_turns, "expected at least one assistant turn"
    content = assistant_turns[0]["content"]
    # content should be the <tool_call>...</tool_call> block with intact JSON
    assert TOOL_CALL_OPEN in content
    start = content.find(TOOL_CALL_OPEN) + len(TOOL_CALL_OPEN)
    end = content.find("</tool_call>")
    assert end > start
    # The JSON block must be valid JSON (round-trippable)
    call_json = json.loads(content[start:end].strip())
    assert "name" in call_json


# --------------------------------------------------------------------------- #
# End-to-end: artifacts written, manifest correct, SFTLoader works
# --------------------------------------------------------------------------- #

def test_build_tool_sft_end_to_end(tmp_path):
    manifest = build_tool_sft(handauthored_tool_records(), tmp_path, tokenizer="qwen25",
                              byte_fallback=True, seq_len=8192)
    cleaned = tmp_path / "sft" / "cleaned" / "tool" / "records.jsonl"
    tok_dir = tmp_path / "sft" / "tokenized" / "qwen25-8k"
    assert cleaned.exists()
    assert (tok_dir / "tool.jsonl").exists() and (tok_dir / "tool-manifest.json").exists()
    first = json.loads(cleaned.read_text().splitlines()[0])
    assert "messages" in first and "source" in first and "license" in first
    assert manifest["template"] == "qwen-chatml"
    assert manifest["format"] == "qwen-tool-call"
    assert manifest["chat_eos"] == IM_END
    assert manifest["tokenizer"] == "qwen25"
    n = len(list(handauthored_tool_records()))
    assert manifest["n_records"] == n
    assert manifest["n_tokens"] > 0
    assert manifest["sources"].get("handauthored") == n
    assert manifest["n_abstention"] >= 1
    assert manifest["n_with_distractors"] >= 1
    assert manifest["n_schema_invalid"] == 0  # handauthored set is clean
    loader = SFTLoader(tok_dir / "tool.jsonl", seq_len=8192, batch_size=2)
    inputs, targets, mask = next(loader.epoch())
    assert inputs.shape == targets.shape == mask.shape
    assert mask.sum() > 0


# --------------------------------------------------------------------------- #
# Over-length: dropped, never truncated
# --------------------------------------------------------------------------- #

def test_over_length_tool_examples_dropped(tmp_path):
    huge = build_tool_messages([{"name": "noop", "parameters": {}}], "x" * 50,
                               [{"name": "noop", "arguments": {"blob": "y" * 500}}])
    m = build_tool_sft([huge], tmp_path, tokenizer="qwen25", byte_fallback=True,
                       seq_len=8192, max_seq_len=50)
    assert m["n_records"] == 0 and m["n_skipped"] == 1


# --------------------------------------------------------------------------- #
# Schema-invalid rows: dropped and counted, not silently kept (#102 box #1)
# --------------------------------------------------------------------------- #

def test_schema_invalid_row_dropped_and_counted(tmp_path):
    weather = {"name": "get_weather", "parameters": {"type": "object",
                                                      "properties": {"city": {"type": "string"}},
                                                      "required": ["city"]}}
    # The call omits the required "city" argument -> schema-invalid.
    bad = build_tool_messages([weather], "What's the weather?",
                              [{"name": "get_weather", "arguments": {}}])
    good = build_tool_messages([weather], "Weather in Paris?",
                               [{"name": "get_weather", "arguments": {"city": "Paris"}}])
    m = build_tool_sft([bad, good], tmp_path, tokenizer="qwen25", byte_fallback=True, seq_len=8192)
    assert m["n_schema_invalid"] == 1
    assert m["n_records"] == 1


# --------------------------------------------------------------------------- #
# Offline row mapper tests (no network required)
# --------------------------------------------------------------------------- #

def test_row_mappers_offline():
    # xLAM-shape synthetic row -> valid tagged dict, no network.
    xlam_row = {
        "query": "weather in Paris?",
        "tools": json.dumps([{"name": "get_weather", "parameters": {}}]),
        "answers": json.dumps([{"name": "get_weather", "arguments": {"city": "Paris"}}]),
    }
    rec = xlam_row_to_messages(xlam_row)
    assert rec is not None
    assert rec["source"] == "xlam" and rec["messages"][0]["role"] == "system"
    assert rec["messages"][-1]["role"] == "assistant"
    assert TOOL_CALL_OPEN in rec["messages"][-1]["content"]

    # when2call -> abstention row (no tool call in the assistant turn).
    w2c = when2call_row_to_messages({
        "query": "do a thing",
        "tools": [{"name": "x", "parameters": {}}],
        "response": "I can't do that.",
    })
    assert w2c is not None and TOOL_CALL_OPEN not in w2c["messages"][-1]["content"]

    # toolace: minimal synthetic multi-turn row with tool call JSON in assistant turn.
    toolace_row = {
        "tools": json.dumps([{"name": "search", "parameters": {}}]),
        "conversations": [
            {"role": "user", "content": "Search for python tutorials."},
            {"role": "assistant",
             "content": json.dumps({"name": "search", "arguments": {"query": "python tutorials"}})},
        ],
    }
    trec = toolace_row_to_messages(toolace_row)
    assert trec is not None
    assert trec["source"] == "toolace"
    assert TOOL_CALL_OPEN in trec["messages"][-1]["content"]


# --------------------------------------------------------------------------- #
# validate_call_against_tools: name known + required args present (#102 box #1)
# --------------------------------------------------------------------------- #

def test_validate_call_against_tools_valid_call():
    tools = [{"name": "get_weather", "parameters": {"type": "object",
                                                     "properties": {"city": {"type": "string"}},
                                                     "required": ["city"]}}]
    call = {"name": "get_weather", "arguments": {"city": "Paris"}}
    assert validate_call_against_tools(call, tools) is True


def test_validate_call_against_tools_missing_required():
    tools = [{"name": "get_weather", "parameters": {"type": "object",
                                                     "properties": {"city": {"type": "string"}},
                                                     "required": ["city"]}}]
    call = {"name": "get_weather", "arguments": {}}
    assert validate_call_against_tools(call, tools) is False


def test_validate_call_against_tools_unknown_name():
    tools = [{"name": "get_weather", "parameters": {"type": "object", "required": []}}]
    call = {"name": "send_email", "arguments": {"to": "a@b.com"}}
    assert validate_call_against_tools(call, tools) is False


# --------------------------------------------------------------------------- #
# Unknown source raises ValueError
# --------------------------------------------------------------------------- #

def test_iter_tool_sft_unknown_source_raises():
    with pytest.raises(ValueError):
        list(iter_tool_sft(["bfcl"]))   # BFCL is eval-only, not a loader


def test_tool_sources_exclude_glaive_and_claude_contaminated():
    assert "glaive" not in SOURCE_LICENSES
    for blocked in ("glaive", "glaiveai/glaive-function-calling-v2"):
        with pytest.raises(ValueError, match="commercial_distilled"):
            list(iter_tool_sft([blocked]))
    for contaminated in ("SWE-bench/SWE-smith-trajectories", "SWE-Gym/SWE-Gym-trajectories"):
        with pytest.raises(ValueError, match="claude_contaminated"):
            list(iter_tool_sft([contaminated]))


def test_load_when2call_uses_nvidia_repo_id(monkeypatch):
    calls = []

    def fake_load_dataset(*args, **kwargs):
        calls.append((args, kwargs))
        return [{
            "query": "What is 2+2?",
            "tools": [{"name": "get_weather", "parameters": {}}],
            "response": "2+2 is 4, no tool needed.",
        }]

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=fake_load_dataset))
    recs = list(load_when2call(max_examples=1))
    assert len(recs) == 1
    assert recs[0]["source"] == "when2call" and recs[0]["license"] == "cc-by-4.0"
    assert calls[0][0] == ("nvidia/When2Call",)
    assert calls[0][1]["streaming"] is True


# --------------------------------------------------------------------------- #
# _valid_rows: filters non-assistant-ended rows
# --------------------------------------------------------------------------- #

def test_valid_rows_filters_correctly():
    good = {"messages": [{"role": "user", "content": "hi"},
                          {"role": "assistant", "content": "hello"}],
            "source": "handauthored", "license": "cc0"}
    bad_role = {"messages": [{"role": "user", "content": "hi"}],
                "source": "x", "license": "y"}
    bad_empty = {"messages": [{"role": "user", "content": "hi"},
                               {"role": "assistant", "content": "   "}],
                 "source": "x", "license": "y"}
    result = _valid_rows([good, bad_role, bad_empty])
    assert len(result) == 1
    assert result[0]["source"] == "handauthored"


# --------------------------------------------------------------------------- #
# Regression: effective vocab size uses len(tok), not tok.vocab_size (#153)
# --------------------------------------------------------------------------- #

def test_effective_vocab_size_uses_len_not_vocab_size():
    """_effective_vocab_size must return len(tok) when available, not vocab_size.

    Qwen3 adds <|im_start|>/<|im_end|> as special tokens whose ids sit ABOVE
    tokenizer.vocab_size. The old `getattr(tok, "vocab_size", None)` check would
    raise a spurious ValueError for any row whose tokens include those specials.
    """

    class FakeQwen3Tokenizer:
        """Stub with len(tok)=20 but vocab_size=10 — simulates Qwen3 added specials."""
        vocab_size = 10

        def __len__(self):
            return 20

    tok = FakeQwen3Tokenizer()
    assert _effective_vocab_size(tok) == 20, (
        "_effective_vocab_size should return len(tok)=20, not vocab_size=10"
    )


def test_tool_sft_does_not_raise_with_extended_vocab(tmp_path):
    """build_tool_sft must not raise when the tokenizer's len() > vocab_size.

    This was the latent bug: the old vocab-bound check used `vocab_size` directly,
    so any real Qwen3 token id in [vocab_size, len(tok)) would trigger a false
    ValueError. Byte-fallback tests masked it because ByteTokenizer.vocab_size==256
    and len(ByteTokenizer)==256 (no gap). Here we use ByteTokenizer (always safe for
    offline tests) and verify the build succeeds end-to-end with n_records >= 1.
    """
    manifest = build_tool_sft(
        handauthored_tool_records(), tmp_path,
        tokenizer="qwen25", byte_fallback=True, seq_len=8192,
    )
    assert manifest["n_records"] >= 1, "expected at least one tokenized record"


def test_coding_agent_tool_records_cover_developer_tools():
    from src.data.tool_sources import coding_agent_tool_records, CODING_AGENT_TOOLS
    recs = list(coding_agent_tool_records())
    assert len(recs) == 3
    tool_names = {t["name"] for t in CODING_AGENT_TOOLS}
    assert "execute_bash" in tool_names and "view_file" in tool_names and "edit_file" in tool_names
    for r in recs:
        assert r["source"] == "coding_agent" and r["license"] == "cc0"
        assert any(m["role"] == "system" and "execute_bash" in m["content"] for m in r["messages"])
        assert any(m["role"] == "assistant" and "<tool_call>" in m["content"] for m in r["messages"])


# --------------------------------------------------------------------------- #
# MCP naming, deferred discovery & schema-error recovery (#496)
# --------------------------------------------------------------------------- #

def test_mcp_tool_name_format_validate_and_parse():
    from src.data.tool_sources import (
        format_mcp_tool_name,
        is_mcp_tool_name,
        parse_mcp_tool_name,
        validate_mcp_tool_name,
    )

    formatted = format_mcp_tool_name("github", "create_issue")
    assert formatted == "mcp__github__create_issue"
    assert is_mcp_tool_name(formatted) is True
    assert validate_mcp_tool_name(formatted) is True
    assert parse_mcp_tool_name(formatted) == ("github", "create_issue")

    # Hyphens and digits allowed in lowercase segments
    assert validate_mcp_tool_name("mcp__linear-v2__list_issues_1") is True
    assert parse_mcp_tool_name("mcp__linear-v2__list_issues_1") == ("linear-v2", "list_issues_1")

    malformed = [
        "",
        "github__create_issue",
        "mcp__",
        "mcp__github__",
        "mcp____create_issue",
        "mcp__GitHub__create_issue",
        "mcp__github__create issue",
        "mcp__github__extra__sep",
        "mcp___leading__tool",
        "mcp__server___tool",
        "mcp__github___create_issue",
        "mcp__github__create_",
    ]
    for bad in malformed:
        assert is_mcp_tool_name(bad) is False, f"expected {bad!r} to be invalid"
        assert validate_mcp_tool_name(bad) is False
        with pytest.raises(ValueError):
            parse_mcp_tool_name(bad)

    with pytest.raises(ValueError):
        format_mcp_tool_name("BadServer", "tool")
    with pytest.raises(ValueError):
        format_mcp_tool_name("server", "bad__tool")
    with pytest.raises(ValueError):
        format_mcp_tool_name("github_", "create_issue")
    with pytest.raises(ValueError):
        format_mcp_tool_name("github", "create_")


def test_mcp_deferred_discovery_threshold_and_render_tool_system():
    from src.data.tool_sources import (
        LIST_MCP_TOOLS_TOOL,
        MCP_DEFERRED_SERVER_THRESHOLD,
        render_tool_system,
        select_mcp_tools,
    )

    assert MCP_DEFERRED_SERVER_THRESHOLD == 20
    assert LIST_MCP_TOOLS_TOOL["name"] == "list_mcp_tools"

    # Below threshold (19 servers): all tools are namespaced and inlined
    small_servers = {
        f"srv{i}": [{"name": "ping", "description": "Ping", "parameters": {"type": "object", "required": []}}]
        for i in range(19)
    }
    inlined = select_mcp_tools(small_servers)
    inlined_names = [t["name"] for t in inlined]
    assert "list_mcp_tools" not in inlined_names
    assert len(inlined_names) == 19
    assert "mcp__srv0__ping" in inlined_names
    assert "mcp__srv18__ping" in inlined_names

    # At threshold (20 servers): deferred discovery activates
    large_servers = {
        f"srv{i}": [{"name": "ping", "description": "Ping", "parameters": {"type": "object", "required": []}}]
        for i in range(20)
    }
    deferred = select_mcp_tools(large_servers)
    assert [t["name"] for t in deferred] == ["list_mcp_tools"]

    # Returned LIST_MCP_TOOLS_TOOL is a deep copy; mutating it must not mutate the module constant
    deferred[0]["name"] = "mutated_name"
    deferred[0]["parameters"]["required"].append("server")
    assert LIST_MCP_TOOLS_TOOL["name"] == "list_mcp_tools"
    assert LIST_MCP_TOOLS_TOOL["parameters"]["required"] == []

    # Loaded servers are included alongside list_mcp_tools
    partial = select_mcp_tools(large_servers, loaded_servers=["srv3", "srv7"])
    assert [t["name"] for t in partial] == ["list_mcp_tools", "mcp__srv3__ping", "mcp__srv7__ping"]

    # render_tool_system integrates deferred MCP discovery
    rendered = render_tool_system([], mcp_server_tools=large_servers, loaded_mcp_servers=["srv1"])
    assert "list_mcp_tools" in rendered
    assert "mcp__srv1__ping" in rendered
    assert "mcp__srv0__ping" not in rendered


def test_format_schema_error_response_unknown_and_missing_params():
    from src.data.tool_sources import LIST_MCP_TOOLS_TOOL, format_schema_error_response

    tools = [
        {
            "name": "mcp__github__create_issue",
            "parameters": {
                "type": "object",
                "properties": {
                    "repo": {"type": "string"},
                    "title": {"type": "string"},
                    "body": {"type": "string"},
                },
                "required": ["repo", "title"],
            },
        },
        LIST_MCP_TOOLS_TOOL,
    ]

    # Unknown tool
    err_unknown = format_schema_error_response({"name": "mcp__jira__get", "arguments": {}}, tools)
    assert err_unknown["is_error"] is True
    assert err_unknown["error_code"] == "unknown_tool"
    assert "list_mcp_tools" in err_unknown["hint"]

    # Missing required parameter
    err_missing = format_schema_error_response(
        {"name": "mcp__github__create_issue", "arguments": {"repo": "org/app"}},
        tools,
    )
    assert err_missing["is_error"] is True
    assert err_missing["error_code"] == "missing_required_parameters"
    assert err_missing["missing_parameters"] == ["title"]
    assert set(err_missing["expected_parameters"]) == {"repo", "title", "body"}
    assert "title" in err_missing["hint"]

    # Non-dict arguments
    err_args = format_schema_error_response(
        {"name": "mcp__github__create_issue", "arguments": "not-a-dict"},
        tools,
    )
    assert err_args["is_error"] is True
    assert err_args["error_code"] == "invalid_arguments"
    assert err_args["missing_parameters"] == ["repo", "title"]


# --------------------------------------------------------------------------- #
# Firecrawl-style web extraction schemas (#496)
# --------------------------------------------------------------------------- #

def test_firecrawl_extraction_schemas_in_coding_agent_tools():
    from src.data.tool_sources import (
        CODING_AGENT_TOOLS,
        EXTRACT_STRUCTURED_TOOL,
        MAP_SITE_TOOL,
        SCRAPE_URL_TOOL,
    )

    tool_names = [t["name"] for t in CODING_AGENT_TOOLS]
    for expected in ("scrape_url", "map_site", "extract_structured"):
        assert expected in tool_names

    # SSRF HTTP/HTTPS and bounded output caps
    assert SCRAPE_URL_TOOL["parameters"]["properties"]["url"]["pattern"] == "^https?://"
    assert SCRAPE_URL_TOOL["parameters"]["properties"]["max_chars"]["default"] == 12000
    assert MAP_SITE_TOOL["parameters"]["properties"]["limit"]["default"] == 50
    assert MAP_SITE_TOOL["parameters"]["properties"]["limit"]["maximum"] == 200
    assert EXTRACT_STRUCTURED_TOOL["parameters"]["properties"]["max_chars"]["default"] == 12000

    # Validation checks
    assert validate_call_against_tools(
        {"name": "scrape_url", "arguments": {"url": "https://example.com/docs"}},
        CODING_AGENT_TOOLS,
    )
    assert not validate_call_against_tools(
        {"name": "scrape_url", "arguments": {}},
        CODING_AGENT_TOOLS,
    )
    assert validate_call_against_tools(
        {"name": "map_site", "arguments": {"url": "https://example.com", "limit": 25}},
        CODING_AGENT_TOOLS,
    )
    assert not validate_call_against_tools(
        {"name": "map_site", "arguments": {"limit": 25}},
        CODING_AGENT_TOOLS,
    )
    assert validate_call_against_tools(
        {
            "name": "extract_structured",
            "arguments": {"url": "https://example.com/api", "schema": {"type": "object"}},
        },
        CODING_AGENT_TOOLS,
    )
    assert not validate_call_against_tools(
        {"name": "extract_structured", "arguments": {"url": "https://example.com/api"}},
        CODING_AGENT_TOOLS,
    )


# --------------------------------------------------------------------------- #
# SKILL.md progressive disclosure & no live-LSP tools invariant (#496)
# --------------------------------------------------------------------------- #

def test_skill_summary_block_and_render_tool_system_progressive_disclosure():
    from src.data.tool_sources import (
        SKILLS_CLOSE,
        SKILLS_OPEN,
        render_skill_summary_block,
        render_tool_system,
    )

    skills = [
        {
            "name": "openspec-apply-change",
            "description": "Implement tasks from an OpenSpec change",
            "path": ".agents/skills/openspec-apply-change/SKILL.md",
            "body": "SECRET FULL BODY THAT MUST NOT BE INLINED",
        },
    ]
    block = render_skill_summary_block(skills)
    assert block.startswith(SKILLS_OPEN)
    assert block.endswith(SKILLS_CLOSE)
    assert "openspec-apply-change" in block
    assert ".agents/skills/openspec-apply-change/SKILL.md" in block
    assert "view_file" in block
    assert "update_plan" in block
    assert "SECRET FULL BODY THAT MUST NOT BE INLINED" not in block

    rendered = render_tool_system(
        [{"name": "view_file", "parameters": {"type": "object", "required": ["path"]}}],
        preamble="You are Gorgon.",
        skills=skills,
    )
    assert SKILLS_OPEN in rendered and SKILLS_CLOSE in rendered
    assert "openspec-apply-change" in rendered
    assert "SECRET FULL BODY THAT MUST NOT BE INLINED" not in rendered
    assert render_skill_summary_block([]) == ""


def test_no_live_lsp_tools_in_coding_agent_tools():
    from src.data.tool_sources import CODING_AGENT_TOOLS

    forbidden_substrings = ("tsserver", "tsc", "lsp", "diagnostic", "language_server")
    for tool in CODING_AGENT_TOOLS:
        name = tool["name"].lower()
        desc = tool.get("description", "").lower()
        for bad in forbidden_substrings:
            assert bad not in name and bad not in desc, (
                f"Live-LSP reference {bad!r} in tool {name!r} violates AGENTS.md boundary"
            )


def test_hashline_schema_parity_in_coding_agent_tools_and_records():
    from src.data.tool_sources import CODING_AGENT_TOOLS, coding_agent_tool_records

    by_name = {t["name"]: t for t in CODING_AGENT_TOOLS}
    assert "{line_number}:{hash}| {text}" in by_name["view_file"]["description"]

    edit_schema = by_name["edit_file"]["parameters"]
    assert edit_schema["required"] == ["path"]
    assert "edits" in edit_schema["properties"]
    assert "old_str" in edit_schema["properties"]
    assert "new_str" in edit_schema["properties"]
    op_enum = edit_schema["properties"]["edits"]["items"]["properties"]["op"]["enum"]
    assert op_enum == ["replace_range", "insert_after", "delete_range"]

    # Both Hashline batch edits and legacy old_str/new_str calls validate cleanly.
    assert validate_call_against_tools(
        {
            "name": "edit_file",
            "arguments": {
                "path": "src/app.py",
                "edits": [
                    {
                        "op": "replace_range",
                        "start": {"line_number": 10, "hash": "ddc6"},
                        "new_lines": ["from typing import Iterable"],
                    }
                ],
            },
        },
        CODING_AGENT_TOOLS,
    )
    assert validate_call_against_tools(
        {
            "name": "edit_file",
            "arguments": {"path": "src/app.py", "old_str": "a", "new_str": "b"},
        },
        CODING_AGENT_TOOLS,
    )

    recs = list(coding_agent_tool_records())
    assert any(
        m["role"] == "user" and "10:ddc6| from typing import Iterator" in m["content"]
        for m in recs[2]["messages"]
    )


# --------------------------------------------------------------------------- #
# 2026 Coding Agent, MCP & SWE SFT Loaders (#494)
# --------------------------------------------------------------------------- #

def test_toucan_1_5m_mcp_namespacing_and_chatml_formatting():
    from src.data.tool_sources import (
        _LOADERS,
        TOOLS_CLOSE,
        TOOLS_OPEN,
        load_toucan_1_5m,
        toucan_row_to_messages,
        validate_mcp_tool_name,
    )

    assert SOURCE_LICENSES["toucan_1_5m"] == "apache-2.0"
    assert "toucan_1_5m" in _LOADERS

    fixture_row = {
        "server": "GitHub",
        "tools": [
            {
                "name": "createIssue",
                "description": "Create a GitHub issue",
                "parameters": {
                    "type": "object",
                    "properties": {"repo": {"type": "string"}, "title": {"type": "string"}},
                    "required": ["repo", "title"],
                },
            },
            {
                "server": "filesystem",
                "name": "read_file",
                "description": "Read file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        ],
        "messages": [
            {"role": "user", "content": "Open an issue on acme/app titled 'Fix parser'."},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "function": {
                            "name": "createIssue",
                            "arguments": json.dumps({"repo": "acme/app", "title": "Fix parser"}),
                        }
                    }
                ],
            },
            {"role": "tool", "content": json.dumps({"issue_number": 42, "status": "open"})},
            {"role": "assistant", "content": "Created issue #42 on acme/app."},
        ],
    }

    recs = list(load_toucan_1_5m(rows=[fixture_row]))
    assert len(recs) == 1
    rec = recs[0]
    assert rec["source"] == "toucan_1_5m"
    assert rec["license"] == "apache-2.0"

    sys_content = rec["messages"][0]["content"]
    assert TOOLS_OPEN in sys_content and TOOLS_CLOSE in sys_content
    tools_json = json.loads(sys_content.split(TOOLS_OPEN, 1)[1].split(TOOLS_CLOSE, 1)[0].strip())
    tool_names = [t["name"] for t in tools_json]
    assert tool_names == ["mcp__github__createissue", "mcp__filesystem__read_file"]
    assert all(validate_mcp_tool_name(n) for n in tool_names)

    # Assistant tool_call rewritten to valid mcp__<server>__<tool>
    call_turn = rec["messages"][2]["content"]
    assert TOOL_CALL_OPEN in call_turn
    call_obj = json.loads(call_turn.split(TOOL_CALL_OPEN, 1)[1].split("</tool_call>", 1)[0].strip())
    assert call_obj["name"] == "mcp__github__createissue"
    assert validate_mcp_tool_name(call_obj["name"])

    # Tool result rendered as user <tool_response>
    assert rec["messages"][3]["role"] == "user"
    assert TOOL_RESPONSE_OPEN in rec["messages"][3]["content"]
    assert rec["messages"][-1]["role"] == "assistant"
    assert toucan_row_to_messages({"messages": []}) is None

    # Mixed-case mcp__<Server>__<Tool> must normalize without double-prefixing (mcp__mcp__...)
    mixed_case_row = {
        "tools": [
            {
                "name": "mcp__GitHub__List_Issues",
                "description": "List GitHub issues",
                "parameters": {"type": "object", "properties": {"repo": {"type": "string"}}, "required": ["repo"]},
            }
        ],
        "messages": [
            {"role": "user", "content": "List issues on acme/app."},
            {
                "role": "assistant",
                "tool_calls": [
                    {"function": {"name": "mcp__GitHub__List_Issues", "arguments": json.dumps({"repo": "acme/app"})}}
                ],
            },
            {"role": "tool", "content": "[]"},
            {"role": "assistant", "content": "No open issues found."},
        ],
    }
    mc_rec = toucan_row_to_messages(mixed_case_row)
    assert mc_rec is not None
    mc_sys = mc_rec["messages"][0]["content"]
    mc_tools = json.loads(mc_sys.split(TOOLS_OPEN, 1)[1].split(TOOLS_CLOSE, 1)[0].strip())
    assert mc_tools[0]["name"] == "mcp__github__list_issues"
    mc_call = json.loads(mc_rec["messages"][2]["content"].split(TOOL_CALL_OPEN, 1)[1].split("</tool_call>", 1)[0].strip())
    assert mc_call["name"] == "mcp__github__list_issues"

    # Defensive Claude/proprietary row rejection on Toucan
    assert toucan_row_to_messages({**fixture_row, "model": "claude-3-7-sonnet"}) is None
    assert toucan_row_to_messages({**fixture_row, "metadata": json.dumps({"teacher_model": "gpt-4o"})}) is None

    # assert_dataset_allowed enforced before reading
    with pytest.raises(ValueError, match="hard-excluded"):
        list(load_toucan_1_5m(dataset="Salesforce/APIGen-MT-5k", rows=[fixture_row]))


def test_nemotron_agentic_and_swe_v1_loaders():
    from src.data.tool_sources import (
        _LOADERS,
        load_nemotron_agentic_v1,
        load_nemotron_swe_v1,
        nemotron_agentic_row_to_messages,
        nemotron_swe_row_to_messages,
    )

    assert SOURCE_LICENSES["nemotron_agentic_v1"] == "cc-by-4.0"
    assert SOURCE_LICENSES["nemotron_swe_v1"] == "cc-by-4.0"
    assert "nemotron_agentic_v1" in _LOADERS and "nemotron_swe_v1" in _LOADERS

    agentic_row = {
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "web_search",
                    "description": "Search web",
                    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
                },
            }
        ],
        "messages": [
            {"role": "system", "content": "You are a helpful coding agent."},
            {"role": "user", "content": "Find RFC 9110 status codes."},
            {"role": "assistant", "tool_calls": [{"name": "web_search", "arguments": {"query": "RFC 9110 status codes"}}]},
            {"role": "tool", "content": "200 OK, 404 Not Found"},
            {"role": "assistant", "content": "RFC 9110 defines 200 OK and 404 Not Found."},
        ],
    }
    swe_row = {
        "tools": [{"name": "execute_bash", "parameters": {"type": "object", "required": ["command"]}}],
        "conversations": [
            {"from": "human", "value": "Run pytest on tests/test_parser.py."},
            {"from": "gpt", "value": json.dumps({"name": "execute_bash", "arguments": {"command": "pytest tests/test_parser.py"}})},
            {"from": "observation", "value": "3 passed in 0.12s"},
            {"from": "gpt", "value": "All 3 parser tests passed."},
        ],
    }

    ag = list(load_nemotron_agentic_v1(rows=[agentic_row, {"messages": []}]))
    assert len(ag) == 1
    assert ag[0]["source"] == "nemotron_agentic_v1" and ag[0]["license"] == "cc-by-4.0"
    assert TOOL_CALL_OPEN in ag[0]["messages"][2]["content"]
    assert TOOL_RESPONSE_OPEN in ag[0]["messages"][3]["content"]

    sw = list(load_nemotron_swe_v1(rows=[swe_row, {"conversations": [{"from": "human", "value": "only user"}]}]))
    assert len(sw) == 1
    assert sw[0]["source"] == "nemotron_swe_v1" and sw[0]["license"] == "cc-by-4.0"
    assert TOOL_CALL_OPEN in sw[0]["messages"][2]["content"]
    assert TOOL_RESPONSE_OPEN in sw[0]["messages"][3]["content"]

    assert nemotron_agentic_row_to_messages({}) is None
    assert nemotron_swe_row_to_messages({}) is None

    # Defensive Claude/proprietary row rejection on Nemotron Agentic/SWE
    assert nemotron_agentic_row_to_messages({**agentic_row, "model": "claude-opus-4"}) is None
    assert nemotron_agentic_row_to_messages({**agentic_row, "teacher_model": "gpt-4o-2024-11-20"}) is None
    assert nemotron_swe_row_to_messages({**swe_row, "generator": "anthropic/claude-3-7-sonnet"}) is None
    assert nemotron_swe_row_to_messages({**swe_row, "metadata": json.dumps({"llm": "openai/o4-mini"})}) is None

    with pytest.raises(ValueError, match="hard-excluded"):
        list(load_nemotron_swe_v1(dataset="SWE-bench/SWE-smith-trajectories", rows=[swe_row]))
    with pytest.raises(ValueError, match="eval_only"):
        list(load_nemotron_agentic_v1(dataset="ScaleAI/MCP-Atlas", rows=[agentic_row]))


def test_open_swe_traces_strict_open_weight_provenance_filter():
    from src.data.tool_sources import (
        _LOADERS,
        is_open_weight_provenance,
        load_open_swe_traces,
        open_swe_traces_row_to_messages,
    )

    assert SOURCE_LICENSES["open_swe_traces"] == "cc-by-4.0"
    assert "open_swe_traces" in _LOADERS

    for allowed_model in (
        "Qwen/Qwen3-Coder-480B-A35B-Instruct",
        "Qwen3",
        "deepseek-ai/DeepSeek-R1",
        "MiniMax-M1-80k",
        "zai-org/GLM-4.5",
        "openai/gpt-oss-120b",
        "yi-34b",
    ):
        assert is_open_weight_provenance(allowed_model) is True

    for rejected_model in (
        "claude-3-7-sonnet-20250219",
        "anthropic/claude-opus-4",
        "claude-haiku-3.5",
        "gpt-4o-2024-11-20",
        "gpt-5-trying",
        "mystery-trying",
        "openai/o3-mini",
        "o4-mini",
        "o1-preview",
        "grok-3",
        "google/gemini-2.5-pro",
        "unknown-model",
        "",
        None,
    ):
        assert is_open_weight_provenance(rejected_model) is False

    base_msgs = [
        {"role": "user", "content": "Fix off-by-one bug in slice."},
        {"role": "assistant", "content": "Updated slice upper bound from len(xs) to len(xs) - 1."},
    ]
    mixed_rows = [
        {"model": "Qwen/Qwen3-Coder-480B-A35B-Instruct", "messages": base_msgs},
        {"teacher_model": "deepseek-ai/DeepSeek-V3", "messages": base_msgs},
        {"generator": "MiniMax-M1", "messages": base_msgs},
        {"source_model": "GLM-4.5-Air", "messages": base_msgs},
        # Must ALL be dropped:
        {"model": "claude-3-7-sonnet", "messages": base_msgs},
        {"teacher": "anthropic/claude-opus-4", "messages": base_msgs},
        {"model": "gpt-4o", "messages": base_msgs},
        {"model": "gemini-2.5-pro", "messages": base_msgs},
        {"model": "mystery-proprietary-v1", "messages": base_msgs},
        {"messages": base_msgs},  # missing provenance
        # Conflicting multi-field provenance & JSON-string metadata must be dropped:
        {"model": "Qwen3", "teacher_model": "claude-3-7-sonnet", "messages": base_msgs},
        {"model": "Qwen/Qwen3-Coder", "metadata": json.dumps({"generator": "claude-opus-4"}), "messages": base_msgs},
    ]

    recs = list(load_open_swe_traces(rows=mixed_rows))
    assert len(recs) == 4
    assert all(r["source"] == "open_swe_traces" and r["license"] == "cc-by-4.0" for r in recs)
    assert open_swe_traces_row_to_messages({"model": "claude-sonnet-4", "messages": base_msgs}) is None

    with pytest.raises(ValueError, match="hard-excluded"):
        list(load_open_swe_traces(dataset="benchflow/skillsbench", rows=mixed_rows))



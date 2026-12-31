"""Tool-use SFT sources + formatting helpers (#102) — the tool-calling skill's data.

Tool calls are **assistant** content (`<tool_call>{json}</tool_call>` blocks), tool results
come back as a **user** turn (`<tool_response>{json}</tool_response>`), available tools
(including distractors) live in the **system** turn (`<tools>[...]</tools>`). This is the
exact `<think>`/`<answer>` precedent from `reasoning_traces.py` — specialized assistant
content flows through `response_spans` unchanged. No new chat roles are introduced.

Primary sources:
- `handauthored` — CC0 checked-in set (always offline, 3 rows covering positive call,
  abstention, and multi-turn ReAct)
- `xlam` — Salesforce/xlam-function-calling-60k (CC-BY-4.0)
- `toolace` — Team-ACE/ToolACE (Apache-2.0)
- `when2call` — nvidia/When2Call restraint/abstention source (CC-BY-4.0)

BFCL is eval-only (shared/eval/), intentionally absent from _LOADERS.

Calls are schema-validated against each row's declared tools via
`validate_call_against_tools` (name known + required args present), wired into
`tool_sft.build_tool_sft`; invalid rows are dropped and counted (`n_schema_invalid`).
Mappers themselves still just return None to skip malformed/unparseable rows.

ABOVE THE SEAM — stdlib only; `datasets` is imported lazily inside the HF loaders.
Offline path: `handauthored_tool_records()` + `--byte-fallback`.
"""

from __future__ import annotations

import copy
import json
import os
import random
import re
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Sequence, Set, Tuple

from .corpus_registry import assert_dataset_allowed

TOOL_CALL_OPEN, TOOL_CALL_CLOSE = "<tool_call>", "</tool_call>"
TOOL_RESPONSE_OPEN, TOOL_RESPONSE_CLOSE = "<tool_response>", "</tool_response>"
TOOLS_OPEN, TOOLS_CLOSE = "<tools>", "</tools>"
SKILLS_OPEN, SKILLS_CLOSE = "<skills>", "</skills>"

# MCP tool naming and deferred discovery conventions (#496)
MCP_TOOL_PREFIX = "mcp__"
MCP_DEFERRED_SERVER_THRESHOLD = 20
_MCP_SEGMENT_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]|_(?=[a-z0-9-]))*$")
_MCP_TOOL_NAME_RE = re.compile(
    r"^mcp__([a-z0-9](?:[a-z0-9-]|_(?=[a-z0-9-]))*)__([a-z0-9](?:[a-z0-9-]|_(?=[a-z0-9-]))*)$"
)

# Source -> license. Design-time best-effort; reconcile against dataset cards before a real run.
SOURCE_LICENSES = {
    "xlam": "cc-by-4.0",
    "toolace": "apache-2.0",
    "when2call": "cc-by-4.0",
    "handauthored": "cc0",
    "coding_agent": "cc0",
    "toucan_1_5m": "apache-2.0",
    "nemotron_agentic_v1": "cc-by-4.0",
    "nemotron_swe_v1": "cc-by-4.0",
    "open_swe_traces": "cc-by-4.0",
    "synthetic_skills_sft": "apache-2.0",
    "synthetic_firecrawl_sft": "apache-2.0",
}


def _tag(messages: List[dict], source: str) -> dict:
    return {"messages": messages, "source": source,
            "license": SOURCE_LICENSES.get(source, "unknown")}


# --------------------------------------------------------------------------- #
# MCP naming, deferred discovery & schema-error recovery (#496)
# --------------------------------------------------------------------------- #

def is_mcp_tool_name(name: str) -> bool:
    """Return True iff `name` matches the namespaced MCP format `mcp__<server>__<tool>`."""
    return isinstance(name, str) and _MCP_TOOL_NAME_RE.match(name) is not None


def validate_mcp_tool_name(name: str) -> bool:
    """Validate that `name` conforms to `mcp__<server>__<tool>` with lowercase segments."""
    return is_mcp_tool_name(name)


def parse_mcp_tool_name(name: str) -> Tuple[str, str]:
    """Parse `mcp__<server>__<tool>` into `(server, tool)`. Raises ValueError if malformed."""
    if not isinstance(name, str):
        raise ValueError(f"Invalid MCP tool name {name!r}: expected str")
    match = _MCP_TOOL_NAME_RE.match(name)
    if match is None:
        raise ValueError(
            f"Invalid MCP tool name {name!r}: expected 'mcp__<server>__<tool>' with non-empty "
            "lowercase alphanumeric/underscore/hyphen segments and no extra '__' separators"
        )
    return match.group(1), match.group(2)


def format_mcp_tool_name(server: str, tool: str) -> str:
    """Format `(server, tool)` as `mcp__<server>__<tool>`. Raises ValueError if invalid."""
    if not isinstance(server, str) or _MCP_SEGMENT_RE.match(server) is None:
        raise ValueError(
            f"Invalid MCP server segment {server!r}: expected non-empty lowercase "
            "alphanumeric/underscore/hyphen segment without '__'"
        )
    if not isinstance(tool, str) or _MCP_SEGMENT_RE.match(tool) is None:
        raise ValueError(
            f"Invalid MCP tool segment {tool!r}: expected non-empty lowercase "
            "alphanumeric/underscore/hyphen segment without '__'"
        )
    return f"{MCP_TOOL_PREFIX}{server}__{tool}"


LIST_MCP_TOOLS_TOOL: dict = {
    "name": "list_mcp_tools",
    "description": (
        "Discover and load MCP tool schemas on demand when 20 or more MCP servers are attached. "
        "Optionally filter by server name or keyword query."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "server": {
                "type": "string",
                "description": "Optional MCP server name to load tool schemas for",
            },
            "query": {
                "type": "string",
                "description": "Optional keyword filter to search MCP tool names or descriptions",
            },
        },
        "required": [],
    },
}


def select_mcp_tools(
    server_tools: dict[str, List[dict]],
    *,
    loaded_servers: Iterable[str] = (),
    threshold: int = MCP_DEFERRED_SERVER_THRESHOLD,
) -> List[dict]:
    """Select MCP tool schemas to inline in `<tools>` with deferred discovery at `threshold` servers.

    When fewer than `threshold` MCP servers are attached, all server tool schemas are namespaced
    (`mcp__<server>__<tool>`) and returned inline. When `len(server_tools) >= threshold`, returns
    `LIST_MCP_TOOLS_TOOL` plus namespaced schemas only for servers present in `loaded_servers`.
    """
    def _namespace_server_tools(server: str, schemas: Sequence[dict]) -> List[dict]:
        out: List[dict] = []
        for schema in schemas:
            if not isinstance(schema, dict) or not schema.get("name"):
                continue
            raw_name = str(schema["name"])
            if is_mcp_tool_name(raw_name):
                namespaced = raw_name
            else:
                namespaced = format_mcp_tool_name(server, raw_name)
            entry = dict(schema)
            entry["name"] = namespaced
            out.append(entry)
        return out

    if len(server_tools) < threshold:
        selected: List[dict] = []
        for server, schemas in server_tools.items():
            selected.extend(_namespace_server_tools(server, schemas))
        return selected

    loaded_set = set(loaded_servers)
    selected = [copy.deepcopy(LIST_MCP_TOOLS_TOOL)]
    for server, schemas in server_tools.items():
        if server in loaded_set:
            selected.extend(_namespace_server_tools(server, schemas))
    return selected


def format_schema_error_response(call: dict, tools: List[dict]) -> dict:
    """Build a structured schema-error recovery payload for an invalid tool call.

    Returns a dict with `is_error`, `error_code`, `error`, `missing_parameters`,
    `expected_parameters`, and an actionable `hint` guiding the model to recover.
    """
    by_name = {t.get("name"): t for t in tools if isinstance(t, dict) and t.get("name")}
    if not isinstance(call, dict):
        return {
            "is_error": True,
            "error_code": "invalid_call_format",
            "error": "Tool call payload must be a JSON object with 'name' and 'arguments'.",
            "missing_parameters": [],
            "expected_parameters": [],
            "hint": "Emit a JSON object matching {\"name\": \"<tool_name>\", \"arguments\": {...}}.",
        }

    name = call.get("name")
    tool = by_name.get(name)
    if tool is None:
        available = sorted(str(k) for k in by_name)
        hint = (
            "Call `list_mcp_tools` to discover deferred MCP tools, or choose a declared tool name."
            if "list_mcp_tools" in by_name
            else f"Choose one of the declared tools: {', '.join(available[:10])}."
        )
        return {
            "is_error": True,
            "error_code": "unknown_tool",
            "error": f"Unknown tool {name!r}.",
            "missing_parameters": [],
            "expected_parameters": [],
            "available_tools": available,
            "hint": hint,
        }

    params = tool.get("parameters") or {}
    properties = params.get("properties") or {}
    expected_params = sorted(properties.keys()) if isinstance(properties, dict) else []
    required = params.get("required") or []
    required_list = list(required) if isinstance(required, list) else []

    arguments = call.get("arguments")
    if not isinstance(arguments, dict):
        return {
            "is_error": True,
            "error_code": "invalid_arguments",
            "error": f"Tool {name!r} requires 'arguments' to be a JSON object.",
            "missing_parameters": required_list,
            "expected_parameters": expected_params,
            "hint": f"Retry {name!r} with a JSON object for 'arguments' including required fields: {required_list}.",
        }

    missing = [r for r in required_list if r not in arguments]
    if missing:
        return {
            "is_error": True,
            "error_code": "missing_required_parameters",
            "error": f"Tool {name!r} is missing required parameter(s): {', '.join(missing)}.",
            "missing_parameters": missing,
            "expected_parameters": expected_params,
            "hint": (
                f"Retry {name!r} supplying all required parameters ({', '.join(missing)}). "
                f"Expected schema properties: {', '.join(expected_params)}."
            ),
        }

    return {
        "is_error": False,
        "error_code": None,
        "error": None,
        "missing_parameters": [],
        "expected_parameters": expected_params,
        "hint": "",
    }


def render_skill_summary_block(skills: Sequence[dict[str, str]]) -> str:
    """Render a compact `<skills>` metadata summary block for progressive SKILL.md disclosure.

    Lists only `name`, `description`, and `path` so agents load full `SKILL.md` instructions on
    demand via `view_file` and track multi-step workflows via `update_plan`.
    """
    entries: List[str] = []
    for skill in skills:
        if not isinstance(skill, dict):
            continue
        name = str(skill.get("name") or "").strip()
        description = str(skill.get("description") or "").strip()
        path = str(skill.get("path") or "").strip()
        if not name:
            continue
        line = f"- {name}: {description}" if description else f"- {name}"
        if path:
            line += f" (path: {path})"
        entries.append(line)
    if not entries:
        return ""
    header = (
        "Available skills (load full SKILL.md instructions on demand using `view_file` on the "
        "skill path, and track multi-step workflows with `update_plan`):"
    )
    return f"{SKILLS_OPEN}\n{header}\n" + "\n".join(entries) + f"\n{SKILLS_CLOSE}"


# --------------------------------------------------------------------------- #
# Formatting helpers (the tool analog of `format_trace`)
# --------------------------------------------------------------------------- #

def render_tool_system(
    tools: List[dict],
    *,
    preamble: Optional[str] = None,
    skills: Optional[Sequence[dict[str, str]]] = None,
    mcp_server_tools: Optional[dict[str, List[dict]]] = None,
    loaded_mcp_servers: Iterable[str] = (),
    mcp_deferred_threshold: int = MCP_DEFERRED_SERVER_THRESHOLD,
) -> str:
    """System content listing callable tools: optional preamble + `<tools>[{schema}, ...]</tools>`
    and optional `<skills>...</skills>` progressive disclosure block.
    Tools are JSON-serialized verbatim (sort_keys=False, no whitespace collapse)."""
    effective_tools = list(tools)
    if mcp_server_tools:
        effective_tools.extend(
            select_mcp_tools(
                mcp_server_tools,
                loaded_servers=loaded_mcp_servers,
                threshold=mcp_deferred_threshold,
            )
        )
    parts: List[str] = []
    if preamble:
        parts.append(preamble.strip())
    parts.append(f"{TOOLS_OPEN}\n{json.dumps(effective_tools)}\n{TOOLS_CLOSE}")
    if skills:
        skill_block = render_skill_summary_block(skills)
        if skill_block:
            parts.append(skill_block)
    return "\n".join(parts)


def format_tool_call(calls: List[dict]) -> str:
    """Assistant content for one or more tool calls. Each call is a dict {name, arguments};
    rendered as stacked `<tool_call>\\n{json}\\n</tool_call>` blocks (parallel calls = multiple
    blocks in ONE assistant turn, so span boundaries stay put)."""
    blocks = []
    for c in calls:
        payload = json.dumps({"name": c["name"], "arguments": c.get("arguments", {})})
        blocks.append(f"{TOOL_CALL_OPEN}\n{payload}\n{TOOL_CALL_CLOSE}")
    return "\n".join(blocks)


def format_tool_response(results: Sequence) -> str:
    """User content for one or more tool results: stacked `<tool_response>\n{json}\n</tool_response>`.
    A result that is not already a str is JSON-serialized."""
    blocks = []
    for r in results:
        if isinstance(r, str):
            payload = r
        elif hasattr(r, "to_json") and callable(r.to_json):
            payload = r.to_json()
        else:
            try:
                payload = json.dumps(r)
            except (TypeError, ValueError):
                payload = str(r)
        blocks.append(f"{TOOL_RESPONSE_OPEN}\n{payload}\n{TOOL_RESPONSE_CLOSE}")
    return "\n".join(blocks)


# --------------------------------------------------------------------------- #
# Schema validation (closes the "calls schema-validated" claim from #102 box #1)
# --------------------------------------------------------------------------- #

def validate_call_against_tools(call: dict, tools: List[dict]) -> bool:
    """True iff `call` ({"name", "arguments"}) is a legal call against `tools`:
    `call["name"]` must name a tool in `tools`, and every name in that tool's
    `parameters["required"]` must be a key of `call["arguments"]`. Lenient by
    design — JSON-level presence only, no type/value checking — so this catches
    hallucinated tool names and missing required args (the two failure modes that
    actually corrupt training signal) without rejecting a correct call over a
    string-vs-int nit. Reused by both the SFT builder (`tool_sft.py`) and the
    BFCL eval harness (`src/eval/bfcl_adapter.py`)."""
    name = call.get("name")
    by_name = {t.get("name"): t for t in tools if isinstance(t, dict)}
    tool = by_name.get(name)
    if tool is None:
        return False
    required = (tool.get("parameters") or {}).get("required") or []
    if not isinstance(required, list):
        return False
    arguments = call.get("arguments")
    if not isinstance(arguments, dict):
        return False
    return all(r in arguments for r in required)


# --------------------------------------------------------------------------- #
# Distractor pool + deterministic sampler
# --------------------------------------------------------------------------- #

# Native web search tool schema (#366)
WEB_SEARCH_TOOL: dict = {
    "name": "web_search",
    "description": "Search the web for technical documentation, API references, and error signatures",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Search query keywords or error signature",
            },
            "count": {
                "type": "integer",
                "description": "Number of search results to return (default: 5, max: 10)",
                "default": 5,
                "maximum": 10,
            },
        },
        "required": ["query"],
    },
}

# Native page extraction tool schema (#367)
FETCH_WEB_PAGE_TOOL: dict = {
    "name": "fetch_web_page",
    "description": "Fetch and extract readable markdown content from a web page URL",
    "parameters": {
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": "The web page URL to fetch and extract content from",
            },
        },
        "required": ["url"],
    },
}

# Firecrawl-style web extraction tool schemas (#496)
SCRAPE_URL_TOOL: dict = {
    "name": "scrape_url",
    "description": (
        "Scrape a public HTTP/HTTPS URL into clean markdown or structured formats. "
        "Enforces SSRF validation (blocks private/loopback/link-local hosts) and bounded output caps."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "format": "uri",
                "pattern": "^https?://",
                "description": "Public HTTP/HTTPS URL to scrape (SSRF-validated; private IPs blocked)",
            },
            "formats": {
                "type": "array",
                "items": {"type": "string", "enum": ["markdown", "html", "links"]},
                "default": ["markdown"],
                "description": "Output formats to extract (default: ['markdown'])",
            },
            "max_chars": {
                "type": "integer",
                "default": 12000,
                "maximum": 24000,
                "description": "Maximum characters returned to preserve harness context budget (default: 12000, max: 24000)",
            },
        },
        "required": ["url"],
    },
}

MAP_SITE_TOOL: dict = {
    "name": "map_site",
    "description": (
        "Discover and return bounded links from a public HTTP/HTTPS site root or documentation prefix. "
        "Enforces SSRF validation and bounded result limits."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "format": "uri",
                "pattern": "^https?://",
                "description": "Public HTTP/HTTPS base URL to map (SSRF-validated; private IPs blocked)",
            },
            "search": {
                "type": "string",
                "description": "Optional keyword filter to narrow discovered URLs",
            },
            "limit": {
                "type": "integer",
                "default": 50,
                "maximum": 200,
                "description": "Maximum number of URLs to return (default: 50, max: 200)",
            },
        },
        "required": ["url"],
    },
}

EXTRACT_STRUCTURED_TOOL: dict = {
    "name": "extract_structured",
    "description": (
        "Extract schema-validated structured JSON fields from a public HTTP/HTTPS URL. "
        "Enforces SSRF validation (HTTP/HTTPS public hosts only) and bounded output caps."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "format": "uri",
                "pattern": "^https?://",
                "description": "Public HTTP/HTTPS URL to extract structured data from (SSRF-validated)",
            },
            "schema": {
                "type": "object",
                "description": "JSON Schema object defining the structured fields to extract",
            },
            "prompt": {
                "type": "string",
                "description": "Optional extraction instructions guiding field selection",
            },
            "max_chars": {
                "type": "integer",
                "default": 12000,
                "maximum": 24000,
                "description": "Maximum characters of extracted JSON payload (default: 12000, max: 24000)",
            },
        },
        "required": ["url", "schema"],
    },
}

# Standard developer / coding agent tools (#306, #368, #496)
CODING_AGENT_TOOLS: List[dict] = [
    {
        "name": "execute_bash",
        "description": "Execute a shell command in the repository workspace",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    },
    {
        "name": "view_file",
        "description": (
            "View lines of a file in the workspace with Hashline content anchors "
            "formatted as '{line_number}:{hash}| {text}'"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "start_line": {"type": "integer"},
                "end_line": {"type": "integer"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "edit_file",
        "description": (
            "Atomically edit a file using either Hashline anchored batch operations "
            "('edits' with replace_range, insert_after, or delete_range keyed by line_number and hash) "
            "or unique 'old_str'/'new_str' fallback"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "edits": {
                    "type": "array",
                    "description": "Hashline anchored batch line edits (mutually exclusive with old_str/new_str)",
                    "items": {
                        "type": "object",
                        "properties": {
                            "op": {
                                "type": "string",
                                "enum": ["replace_range", "insert_after", "delete_range"],
                            },
                            "start": {
                                "type": "object",
                                "properties": {
                                    "line_number": {"type": "integer"},
                                    "hash": {"type": "string"},
                                },
                                "required": ["line_number", "hash"],
                            },
                            "end": {
                                "type": "object",
                                "properties": {
                                    "line_number": {"type": "integer"},
                                    "hash": {"type": "string"},
                                },
                                "required": ["line_number", "hash"],
                            },
                            "anchor": {
                                "type": "object",
                                "properties": {
                                    "line_number": {"type": "integer"},
                                    "hash": {"type": "string"},
                                },
                                "required": ["line_number", "hash"],
                            },
                            "new_lines": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                        },
                        "required": ["op"],
                    },
                },
                "old_str": {"type": "string"},
                "new_str": {"type": "string"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": "Write or overwrite content to a file in the workspace",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "grep_search",
        "description": "Search for a pattern across files in the codebase",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "path": {"type": "string"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "find_files",
        "description": "Find files matching a glob pattern",
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "dir": {"type": "string"},
            },
            "required": ["pattern"],
        },
    },
    WEB_SEARCH_TOOL,
    FETCH_WEB_PAGE_TOOL,
    SCRAPE_URL_TOOL,
    MAP_SITE_TOOL,
    EXTRACT_STRUCTURED_TOOL,
]

# Native plan state mutation tool schema (#352)
UPDATE_PLAN_TOOL: dict = {
    "name": "update_plan",
    "description": "Update plan checklist item states ([ ] -> [x]) or initialize the execution plan",
    "parameters": {
        "type": "object",
        "properties": {
            "step": {
                "type": "integer",
                "description": "1-based index of the plan step to update",
            },
            "completed": {
                "type": "boolean",
                "description": "Whether the plan step is completed (true for [x], false for [ ])",
                "default": True,
            },
            "plan": {
                "type": "string",
                "description": "Optional markdown checklist to initialize or replace the plan (- [ ] / - [x])",
            },
            "steps": {
                "type": "array",
                "description": "Optional list of step descriptions to initialize the plan",
                "items": {"type": "string"},
            },
            "updates": {
                "type": "array",
                "description": "Optional batch list of updates: [{'step': 1, 'completed': true}]",
                "items": {
                    "type": "object",
                    "properties": {
                        "step": {"type": "integer"},
                        "completed": {"type": "boolean"},
                    },
                    "required": ["step"],
                },
            },
        },
    },
}

_DISTRACTOR_POOL: List[dict] = [
    {"name": "send_email", "description": "Send an email to a recipient",
     "parameters": {"type": "object",
                    "properties": {"to": {"type": "string"}, "body": {"type": "string"}},
                    "required": ["to", "body"]}},
    {"name": "create_calendar_event", "description": "Create a calendar event",
     "parameters": {"type": "object",
                    "properties": {"title": {"type": "string"}, "date": {"type": "string"}},
                    "required": ["title", "date"]}},
    {"name": "play_music", "description": "Play a song or playlist",
     "parameters": {"type": "object",
                    "properties": {"track": {"type": "string"}}, "required": ["track"]}},
    {"name": "set_timer", "description": "Set a countdown timer",
     "parameters": {"type": "object",
                    "properties": {"seconds": {"type": "integer"}}, "required": ["seconds"]}},
    {"name": "git_blame", "description": "Show commit revision and author for each line of a file",
     "parameters": {"type": "object",
                    "properties": {"file": {"type": "string"}}, "required": ["file"]}},
    {"name": "npm_audit", "description": "Run dependency vulnerability security audit",
     "parameters": {"type": "object",
                    "properties": {"fix": {"type": "boolean"}}, "required": []}},
]


def sample_distractors(real_names: Set[str], k: int, *, rng: random.Random) -> List[dict]:
    """k distractor schemas drawn deterministically from `_DISTRACTOR_POOL`, never overlapping a
    real tool name (a distractor must never be a valid answer)."""
    pool = [t for t in _DISTRACTOR_POOL if t["name"] not in real_names]
    rng.shuffle(pool)
    return pool[:k]


# --------------------------------------------------------------------------- #
# Row builders
# --------------------------------------------------------------------------- #

def build_tool_messages(tools: List[dict], user: str, calls: List[dict], *,
                        results: Optional[Sequence] = None, final: Optional[str] = None,
                        system_preamble: Optional[str] = None,
                        source: str = "handauthored") -> dict:
    """Assemble a tagged row:
        system(render_tool_system(tools)) -> user(user) -> assistant(format_tool_call(calls))
        [-> user(format_tool_response(results)) -> assistant(final)]      # ReAct, if results+final given
    `tools` already includes any distractors. Returns {messages, source, license}."""
    messages = [
        {"role": "system", "content": render_tool_system(tools, preamble=system_preamble)},
        {"role": "user", "content": user.strip()},
        {"role": "assistant", "content": format_tool_call(calls)},
    ]
    if results is not None and final is not None:
        messages.append({"role": "user", "content": format_tool_response(results)})
        messages.append({"role": "assistant", "content": final.strip()})
    return _tag(messages, source)


def build_abstention_messages(tools: List[dict], user: str, response: str, *,
                              system_preamble: Optional[str] = None,
                              source: str = "handauthored") -> dict:
    """system(tools) -> user -> assistant(plain no-call answer). `tools` must list plausible tools
    so the model learns when NOT to call. The assistant content contains NO <tool_call> block."""
    messages = [
        {"role": "system", "content": render_tool_system(tools, preamble=system_preamble)},
        {"role": "user", "content": user.strip()},
        {"role": "assistant", "content": response.strip()},
    ]
    return _tag(messages, source)


# --------------------------------------------------------------------------- #
# Row mappers (pure, network-free, unit-tested) + lazy HF loaders
# --------------------------------------------------------------------------- #

def xlam_row_to_messages(row: dict, source: str = "xlam") -> Optional[dict]:
    """Salesforce/xlam-function-calling-60k: rows carry {query, tools, answers}. tools -> system
    <tools>; query -> user; answers (list of {name, arguments}) -> one assistant turn via
    format_tool_call (parallel calls stacked). 'tools'/'answers' may be JSON strings -> json.loads."""
    try:
        query = (row.get("query") or "").strip()
        if not query:
            return None

        tools_raw = row.get("tools", [])
        if isinstance(tools_raw, str):
            tools_raw = json.loads(tools_raw)
        tools = list(tools_raw) if tools_raw else []

        answers_raw = row.get("answers", [])
        if isinstance(answers_raw, str):
            answers_raw = json.loads(answers_raw)
        answers = list(answers_raw) if answers_raw else []

        if not answers:
            return None

        # Validate calls are JSON-serializable
        for call in answers:
            json.dumps(call)

        messages = [
            {"role": "system", "content": render_tool_system(tools)},
            {"role": "user", "content": query},
            {"role": "assistant", "content": format_tool_call(answers)},
        ]
        return _tag(messages, source)
    except Exception:
        return None


def toolace_row_to_messages(row: dict, source: str = "toolace") -> Optional[dict]:
    """Team-ACE/ToolACE: multi-turn conversation + tool defs; map roles, tool calls -> assistant
    <tool_call>, tool outputs -> user <tool_response>."""
    try:
        conversations = row.get("conversations") or row.get("messages") or []
        if not conversations:
            return None

        tools_raw = row.get("tools") or row.get("functions") or []
        if isinstance(tools_raw, str):
            tools_raw = json.loads(tools_raw)
        tools = list(tools_raw)

        messages: List[dict] = []
        if tools:
            messages.append({"role": "system", "content": render_tool_system(tools)})

        for turn in conversations:
            role = (turn.get("role") or turn.get("from") or "").lower()
            content = (turn.get("content") or turn.get("value") or "").strip()
            if not content:
                continue

            if role in ("human", "user"):
                messages.append({"role": "user", "content": content})
            elif role in ("gpt", "assistant", "bot"):
                # Check if this is a tool call
                if TOOL_CALL_OPEN in content or '"name"' in content:
                    try:
                        # Try parsing as tool call JSON
                        call_data = json.loads(content)
                        if isinstance(call_data, dict) and "name" in call_data:
                            messages.append({"role": "assistant",
                                             "content": format_tool_call([call_data])})
                            continue
                        elif isinstance(call_data, list):
                            messages.append({"role": "assistant",
                                             "content": format_tool_call(call_data)})
                            continue
                    except (json.JSONDecodeError, ValueError):
                        pass
                messages.append({"role": "assistant", "content": content})
            elif role in ("tool", "function", "observation"):
                # Tool result -> user turn
                try:
                    payload = json.loads(content)
                    result_str = json.dumps(payload)
                except (json.JSONDecodeError, ValueError):
                    result_str = content
                messages.append({"role": "user",
                                 "content": f"{TOOL_RESPONSE_OPEN}\n{result_str}\n{TOOL_RESPONSE_CLOSE}"})
            elif role == "system":
                # Skip system turns if we already set one from tools
                if not any(m["role"] == "system" for m in messages):
                    messages.append({"role": "system", "content": content})

        if not messages or messages[-1]["role"] != "assistant":
            return None
        if not any(m["role"] == "user" for m in messages):
            return None

        return _tag(messages, source)
    except Exception:
        return None


def when2call_row_to_messages(row: dict, source: str = "when2call") -> Optional[dict]:
    """When2Call (the restraint source): rows where correct behavior is NOT to call ->
    build_abstention_messages(tools=..., user=..., response=<refusal/clarification>, source=source)."""
    try:
        query = (row.get("query") or row.get("user") or "").strip()
        response = (row.get("response") or row.get("answer") or "").strip()
        if not query or not response:
            return None

        tools_raw = row.get("tools") or []
        if isinstance(tools_raw, str):
            tools_raw = json.loads(tools_raw)
        tools = list(tools_raw)

        return build_abstention_messages(tools, query, response, source=source)
    except Exception:
        return None


def load_xlam(split: str = "train", max_examples: Optional[int] = None) -> Iterator[dict]:
    """Stream Salesforce/xlam-function-calling-60k and map rows to tagged tool rows (lazy datasets)."""
    dataset = "Salesforce/xlam-function-calling-60k"
    assert_dataset_allowed(dataset)
    from datasets import load_dataset  # pragma: no cover - network/optional extra

    ds = load_dataset(dataset, split=split, streaming=True)
    n = 0
    for row in ds:
        rec = xlam_row_to_messages(row, source="xlam")
        if rec is None:
            continue
        yield rec
        n += 1
        if max_examples is not None and n >= max_examples:
            break


def load_toolace(split: str = "train", max_examples: Optional[int] = None) -> Iterator[dict]:
    """Stream Team-ACE/ToolACE and map rows to tagged tool rows (lazy datasets)."""
    dataset = "Team-ACE/ToolACE"
    assert_dataset_allowed(dataset)
    from datasets import load_dataset  # pragma: no cover - network/optional extra

    ds = load_dataset(dataset, split=split, streaming=True)
    n = 0
    for row in ds:
        rec = toolace_row_to_messages(row, source="toolace")
        if rec is None:
            continue
        yield rec
        n += 1
        if max_examples is not None and n >= max_examples:
            break


def load_when2call(split: str = "train", max_examples: Optional[int] = None) -> Iterator[dict]:
    """Stream nvidia/When2Call and map rows to tagged abstention rows (lazy datasets)."""
    dataset = "nvidia/When2Call"
    assert_dataset_allowed(dataset)
    from datasets import load_dataset  # pragma: no cover - network/optional extra

    ds = load_dataset(dataset, split=split, streaming=True)
    n = 0
    for row in ds:
        rec = when2call_row_to_messages(row, source="when2call")
        if rec is None:
            continue
        yield rec
        n += 1
        if max_examples is not None and n >= max_examples:
            break


# --------------------------------------------------------------------------- #
# 2026 Coding Agent, MCP & SWE SFT Loaders (#494)
# --------------------------------------------------------------------------- #

#: Approved open-weight teacher tokens for row-level provenance filtering (`nvidia/Open-SWE-Traces`).
OPEN_WEIGHT_TEACHER_PREFIXES: Tuple[str, ...] = (
    "qwen",
    "deepseek",
    "minimax",
    "glm",
    "gpt-oss",
    "kimi",
    "llama",
    "mistral",
    "yi",
    "gemma",
)

#: Boundary-aware regex for approved open-weight teacher tokens.
_OPEN_WEIGHT_TEACHER_RE = re.compile(
    r"(?<![a-z0-9])(?:"
    + "|".join(re.escape(tok) for tok in OPEN_WEIGHT_TEACHER_PREFIXES)
    + r")(?![a-z])",
    re.IGNORECASE,
)

#: Forbidden proprietary / Claude teacher regexes — always rejected regardless of other fields.
_FORBIDDEN_TEACHER_RE = re.compile(
    r"(?:claude|anthropic|sonnet|opus|haiku|gemini|gpt-5|gpt-4|gpt-3|chatgpt|codex|grok|(?<![a-z0-9])o[134](?![a-z0-9]))",
    re.IGNORECASE,
)

#: Provenance metadata keys inspected across row and nested metadata dicts.
_PROVENANCE_KEYS: Tuple[str, ...] = (
    "model",
    "model_name",
    "teacher",
    "teacher_model",
    "generator",
    "generator_model",
    "source_model",
    "agent_model",
    "llm",
)


def _extract_provenance_values(row: dict) -> List[str]:
    """Collect all non-empty provenance strings from `row` and `row['metadata']`."""
    if not isinstance(row, dict):
        return []
    raw_meta = row.get("metadata")
    meta: dict = {}
    if isinstance(raw_meta, dict):
        meta = raw_meta
    elif isinstance(raw_meta, str) and raw_meta.strip():
        try:
            parsed = json.loads(raw_meta)
            if isinstance(parsed, dict):
                meta = parsed
        except Exception:
            pass
    values: List[str] = []
    for container in (row, meta):
        for key in _PROVENANCE_KEYS:
            val = container.get(key)
            if isinstance(val, str) and val.strip():
                values.append(val.strip())
            elif isinstance(val, (list, tuple)):
                for item in val:
                    if isinstance(item, str) and item.strip():
                        values.append(item.strip())
    return values


def _has_forbidden_provenance(row: dict) -> bool:
    """Return True if any present provenance field in `row` or `metadata` is proprietary/forbidden."""
    for val in _extract_provenance_values(row):
        norm = val.lower()
        if _FORBIDDEN_TEACHER_RE.search(norm):
            return True
        if "openai" in norm and "gpt-oss" not in norm:
            return True
    return False


def is_open_weight_provenance(model_name: Optional[str]) -> bool:
    """Return True iff `model_name` explicitly identifies an approved open-weight teacher.

    Strictly rejects missing/empty/unknown provenance and any Claude or proprietary-model
    identifier (`claude-*`, `anthropic`, `sonnet`, `opus`, `haiku`, `gpt-5*`, `gpt-4*`, `gpt-3*`,
    `chatgpt`, `codex`, `grok`, `o1`, `o3`, `o4`, `openai` non-`gpt-oss`, `gemini`).
    Allows `openai/gpt-oss-*` open-weight models.
    """
    if not isinstance(model_name, str) or not model_name.strip():
        return False
    norm = model_name.strip().lower()
    if _FORBIDDEN_TEACHER_RE.search(norm):
        return False
    if "openai" in norm and "gpt-oss" not in norm:
        return False
    return _OPEN_WEIGHT_TEACHER_RE.search(norm) is not None


def _sanitize_mcp_segment(raw: str) -> str:
    """Normalize an arbitrary server or tool identifier into a valid `_MCP_SEGMENT_RE` token."""
    s = re.sub(r"[^a-z0-9_-]+", "-", (raw or "").strip().lower())
    s = re.sub(r"_{2,}", "_", s)
    s = re.sub(r"-{2,}", "-", s)
    s = s.strip("_-")
    if not s or _MCP_SEGMENT_RE.match(s) is None:
        return "default"
    return s


def _normalize_tool_schema(tool: dict) -> Optional[dict]:
    """Normalize OpenAI-style `{type: 'function', function: {...}}` or flat `{name, ...}` schemas."""
    if not isinstance(tool, dict):
        return None
    if isinstance(tool.get("function"), dict):
        fn = dict(tool["function"])
        name = fn.get("name")
        if not name:
            return None
        out = {
            "name": str(name),
            "description": str(fn.get("description") or ""),
            "parameters": fn.get("parameters") or {"type": "object", "properties": {}, "required": []},
        }
        for k in ("server", "server_name", "mcp_server"):
            if tool.get(k):
                out[k] = tool[k]
        return out
    name = tool.get("name")
    if not name:
        return None
    out = dict(tool)
    out["name"] = str(name)
    out.setdefault("parameters", {"type": "object", "properties": {}, "required": []})
    return out


def _parse_json_or_list(raw) -> List:
    if raw is None:
        return []
    if isinstance(raw, str):
        raw = raw.strip()
        if not raw:
            return []
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, list) else []
    if isinstance(raw, list):
        return list(raw)
    return []


def _extract_turn_tool_calls(turn: dict) -> List[dict]:
    """Extract normalized `[{name, arguments}]` calls from OpenAI or raw-JSON assistant turns."""
    calls: List[dict] = []
    raw_calls = turn.get("tool_calls")
    if isinstance(raw_calls, str):
        try:
            raw_calls = json.loads(raw_calls)
        except Exception:
            raw_calls = None
    if isinstance(raw_calls, list):
        for tc in raw_calls:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
            name = fn.get("name")
            if not name:
                continue
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {"raw": args}
            if not isinstance(args, dict):
                args = {"value": args}
            calls.append({"name": str(name), "arguments": args})
        if calls:
            return calls

    fn_call = turn.get("function_call")
    if isinstance(fn_call, dict) and fn_call.get("name"):
        args = fn_call.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {"raw": args}
        if not isinstance(args, dict):
            args = {"value": args}
        return [{"name": str(fn_call["name"]), "arguments": args}]

    content = (turn.get("content") or turn.get("value") or "").strip()
    if TOOL_CALL_OPEN in content and TOOL_CALL_CLOSE in content:
        for block in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", content, flags=re.DOTALL):
            try:
                obj = json.loads(block)
                if isinstance(obj, dict) and obj.get("name"):
                    args = obj.get("arguments", {})
                    if not isinstance(args, dict):
                        args = {"value": args}
                    calls.append({"name": str(obj["name"]), "arguments": args})
            except Exception:
                continue
        if calls:
            return calls

    if content.startswith("{") or content.startswith("["):
        try:
            obj = json.loads(content)
            if isinstance(obj, dict) and obj.get("name"):
                args = obj.get("arguments", {})
                if not isinstance(args, dict):
                    args = {"value": args}
                return [{"name": str(obj["name"]), "arguments": args}]
            if isinstance(obj, list) and all(isinstance(x, dict) and x.get("name") for x in obj):
                return [
                    {"name": str(x["name"]), "arguments": x.get("arguments") if isinstance(x.get("arguments"), dict) else {}}
                    for x in obj
                ]
        except Exception:
            pass
    return []


def _agent_conversations_to_messages(row: dict, *, source: str) -> Optional[dict]:
    """Convert multi-turn agent/SWE tool conversations into Gorgon ChatML format."""
    if not isinstance(row, dict) or _has_forbidden_provenance(row):
        return None
    try:
        conversations = _parse_json_or_list(
            row.get("messages") or row.get("conversations") or row.get("trajectory")
        )
        if not conversations:
            return None

        raw_tools = _parse_json_or_list(row.get("tools") or row.get("functions"))
        tools: List[dict] = []
        for t in raw_tools:
            norm = _normalize_tool_schema(t)
            if norm is not None:
                tools.append(norm)

        system_preamble: Optional[str] = None
        messages: List[dict] = []

        for turn in conversations:
            if not isinstance(turn, dict):
                continue
            role = str(turn.get("role") or turn.get("from") or "").strip().lower()
            content = str(turn.get("content") or turn.get("value") or "").strip()

            if role == "system":
                if system_preamble is None and content:
                    system_preamble = content
                continue

            if role in ("user", "human"):
                if content:
                    messages.append({"role": "user", "content": content})
            elif role in ("assistant", "gpt", "model", "bot"):
                calls = _extract_turn_tool_calls(turn)
                if calls:
                    messages.append({"role": "assistant", "content": format_tool_call(calls)})
                elif content:
                    messages.append({"role": "assistant", "content": content})
            elif role in ("tool", "function", "observation"):
                if content:
                    messages.append({"role": "user", "content": format_tool_response([content])})

        if tools:
            messages.insert(
                0,
                {"role": "system", "content": render_tool_system(tools, preamble=system_preamble)},
            )
        elif system_preamble:
            messages.insert(0, {"role": "system", "content": system_preamble})

        if not messages or messages[-1]["role"] != "assistant":
            return None
        if not any(m["role"] == "user" for m in messages):
            return None

        return _tag(messages, source)
    except Exception:
        return None


def toucan_row_to_messages(row: dict, source: str = "toucan_1_5m") -> Optional[dict]:
    """Convert an `Agent-Ark/Toucan-1.5M` row into MCP-namespaced Gorgon ChatML (#494).

    Every declared tool in `<tools>` and every call in `<tool_call>` is namespaced as
    `mcp__<server>__<tool>` via `format_mcp_tool_name()` and validated via
    `validate_mcp_tool_name()`. Tool outputs render inside `<tool_response>` user turns.
    """
    if not isinstance(row, dict) or _has_forbidden_provenance(row):
        return None
    try:
        conversations = _parse_json_or_list(
            row.get("messages") or row.get("conversations") or row.get("trajectory")
        )
        if not conversations:
            return None

        default_server = str(
            row.get("server") or row.get("server_name") or row.get("mcp_server") or "mcp"
        )
        raw_tools = _parse_json_or_list(
            row.get("tools") or row.get("mcp_tools") or row.get("available_tools") or row.get("functions")
        )

        def _namespace_name(raw_name: str, explicit_server: Optional[str] = None) -> str:
            if validate_mcp_tool_name(raw_name):
                return raw_name
            srv = explicit_server
            tool_part = raw_name
            if not srv:
                candidate = raw_name
                if candidate.lower().startswith(MCP_TOOL_PREFIX):
                    candidate = candidate[len(MCP_TOOL_PREFIX):]
                    tool_part = candidate
                for sep in ("__", ".", ":", "/"):
                    if sep in candidate:
                        left, right = candidate.split(sep, 1)
                        if left.strip() and right.strip():
                            srv, tool_part = left, right
                            break
            server_seg = _sanitize_mcp_segment(srv or default_server)
            tool_seg = _sanitize_mcp_segment(tool_part)
            formatted = format_mcp_tool_name(server_seg, tool_seg)
            if not validate_mcp_tool_name(formatted):
                raise ValueError(f"Failed to format valid MCP tool name from {raw_name!r}")
            return formatted

        namespaced_tools: List[dict] = []
        name_map: dict[str, str] = {}
        for t in raw_tools:
            norm = _normalize_tool_schema(t)
            if norm is None:
                continue
            raw_name = norm["name"]
            explicit_srv = (
                norm.pop("server", None)
                or norm.pop("server_name", None)
                or norm.pop("mcp_server", None)
            )
            ns_name = _namespace_name(raw_name, str(explicit_srv) if explicit_srv else None)
            norm["name"] = ns_name
            namespaced_tools.append(norm)
            name_map[raw_name] = ns_name
            name_map[raw_name.lower()] = ns_name

        system_preamble: Optional[str] = None
        messages: List[dict] = []
        for turn in conversations:
            if not isinstance(turn, dict):
                continue
            role = str(turn.get("role") or turn.get("from") or "").strip().lower()
            content = str(turn.get("content") or turn.get("value") or "").strip()

            if role == "system":
                if system_preamble is None and content:
                    system_preamble = content
                continue

            if role in ("user", "human"):
                if content:
                    messages.append({"role": "user", "content": content})
            elif role in ("assistant", "gpt", "model", "bot"):
                calls = _extract_turn_tool_calls(turn)
                if calls:
                    rewritten: List[dict] = []
                    for c in calls:
                        raw_cname = str(c["name"])
                        ns_cname = (
                            name_map.get(raw_cname)
                            or name_map.get(raw_cname.lower())
                            or _namespace_name(raw_cname)
                        )
                        if not validate_mcp_tool_name(ns_cname):
                            return None
                        rewritten.append({"name": ns_cname, "arguments": c.get("arguments", {})})
                    messages.append({"role": "assistant", "content": format_tool_call(rewritten)})
                elif content:
                    messages.append({"role": "assistant", "content": content})
            elif role in ("tool", "function", "observation"):
                if content:
                    messages.append({"role": "user", "content": format_tool_response([content])})

        if namespaced_tools:
            messages.insert(
                0,
                {"role": "system", "content": render_tool_system(namespaced_tools, preamble=system_preamble)},
            )
        elif system_preamble:
            messages.insert(0, {"role": "system", "content": system_preamble})

        if not messages or messages[-1]["role"] != "assistant":
            return None
        if not any(m["role"] == "user" for m in messages):
            return None

        return _tag(messages, source)
    except Exception:
        return None


def nemotron_agentic_row_to_messages(row: dict, source: str = "nemotron_agentic_v1") -> Optional[dict]:
    """Convert an `nvidia/Nemotron-Agentic-v1` row into Gorgon tool ChatML (#494)."""
    return _agent_conversations_to_messages(row, source=source)


def nemotron_swe_row_to_messages(row: dict, source: str = "nemotron_swe_v1") -> Optional[dict]:
    """Convert an `nvidia/Nemotron-SWE-v1` row into Gorgon tool ChatML (#494)."""
    return _agent_conversations_to_messages(row, source=source)


def open_swe_traces_row_to_messages(row: dict, source: str = "open_swe_traces") -> Optional[dict]:
    """Convert an `nvidia/Open-SWE-Traces` row into Gorgon tool ChatML with open-weight guard (#494).

    Strictly requires row-level open-weight teacher provenance (`is_open_weight_provenance`)
    and drops any row generated by Claude, proprietary models, or unknown/missing teachers.
    """
    if not isinstance(row, dict):
        return None
    provenance_values = _extract_provenance_values(row)
    if not provenance_values or not all(is_open_weight_provenance(v) for v in provenance_values):
        return None
    return _agent_conversations_to_messages(row, source=source)


def load_toucan_1_5m(
    split: str = "train",
    max_examples: Optional[int] = None,
    *,
    dataset: str = "Agent-Ark/Toucan-1.5M",
    rows: Optional[Iterable[dict]] = None,
) -> Iterator[dict]:
    """Stream `Agent-Ark/Toucan-1.5M` (Apache-2.0) into MCP-namespaced ChatML rows (#494)."""
    assert_dataset_allowed(dataset)
    if rows is None:
        from datasets import load_dataset  # pragma: no cover - network/optional extra
        rows = load_dataset(dataset, split=split, streaming=True)
    n = 0
    for row in rows:
        rec = toucan_row_to_messages(row, source="toucan_1_5m")
        if rec is None:
            continue
        yield rec
        n += 1
        if max_examples is not None and n >= max_examples:
            break


def load_nemotron_agentic_v1(
    split: str = "train",
    max_examples: Optional[int] = None,
    *,
    dataset: str = "nvidia/Nemotron-Agentic-v1",
    rows: Optional[Iterable[dict]] = None,
) -> Iterator[dict]:
    """Stream `nvidia/Nemotron-Agentic-v1` (CC-BY-4.0) into Gorgon tool ChatML rows (#494)."""
    assert_dataset_allowed(dataset)
    if rows is None:
        from datasets import load_dataset  # pragma: no cover - network/optional extra
        rows = load_dataset(dataset, split=split, streaming=True)
    n = 0
    for row in rows:
        rec = nemotron_agentic_row_to_messages(row, source="nemotron_agentic_v1")
        if rec is None:
            continue
        yield rec
        n += 1
        if max_examples is not None and n >= max_examples:
            break


def load_nemotron_swe_v1(
    split: str = "train",
    max_examples: Optional[int] = None,
    *,
    dataset: str = "nvidia/Nemotron-SWE-v1",
    rows: Optional[Iterable[dict]] = None,
) -> Iterator[dict]:
    """Stream `nvidia/Nemotron-SWE-v1` (CC-BY-4.0) into Gorgon tool ChatML rows (#494)."""
    assert_dataset_allowed(dataset)
    if rows is None:
        from datasets import load_dataset  # pragma: no cover - network/optional extra
        rows = load_dataset(dataset, split=split, streaming=True)
    n = 0
    for row in rows:
        rec = nemotron_swe_row_to_messages(row, source="nemotron_swe_v1")
        if rec is None:
            continue
        yield rec
        n += 1
        if max_examples is not None and n >= max_examples:
            break


def load_open_swe_traces(
    split: str = "train",
    max_examples: Optional[int] = None,
    *,
    dataset: str = "nvidia/Open-SWE-Traces",
    rows: Optional[Iterable[dict]] = None,
) -> Iterator[dict]:
    """Stream `nvidia/Open-SWE-Traces` (CC-BY-4.0) with strict open-weight provenance filtering (#494)."""
    assert_dataset_allowed(dataset)
    if rows is None:
        from datasets import load_dataset  # pragma: no cover - network/optional extra
        rows = load_dataset(dataset, split=split, streaming=True)
    n = 0
    for row in rows:
        rec = open_swe_traces_row_to_messages(row, source="open_swe_traces")
        if rec is None:
            continue
        yield rec
        n += 1
        if max_examples is not None and n >= max_examples:
            break


# --------------------------------------------------------------------------- #
# Handauthored offline set (checked in, CC0) — offline coverage
# --------------------------------------------------------------------------- #

def handauthored_tool_records() -> Iterator[dict]:
    """Checked-in CC0 set covering all three behaviors offline:
    (1) positive call WITH >=1 distractor in the system tools;
    (2) abstention (asked task has no matching tool -> plain no-<tool_call> answer, distractors present);
    (3) multi-turn ReAct: system -> user -> assistant(<tool_call>) -> user(<tool_response>) -> assistant(final)."""
    rng = random.Random(0)
    weather = {"name": "get_weather", "description": "Get current weather for a city",
               "parameters": {"type": "object",
                              "properties": {"city": {"type": "string"}}, "required": ["city"]}}
    # (1) positive call with distractors
    tools1 = [weather] + sample_distractors({"get_weather"}, 2, rng=rng)
    yield build_tool_messages(
        tools1, "What's the weather in Paris?",
        [{"name": "get_weather", "arguments": {"city": "Paris"}}], source="handauthored")
    # (2) abstention — no tool matches the request
    tools2 = sample_distractors(set(), 3, rng=rng)
    yield build_abstention_messages(
        tools2, "Translate 'hello' into French.",
        "I don't have a tool for translation, but 'hello' in French is 'bonjour'.",
        source="handauthored")
    # (3) ReAct
    tools3 = [weather] + sample_distractors({"get_weather"}, 1, rng=rng)
    yield build_tool_messages(
        tools3, "Is it raining in Tokyo right now?",
        [{"name": "get_weather", "arguments": {"city": "Tokyo"}}],
        results=[{"city": "Tokyo", "condition": "rain", "temp_c": 18}],
        final="Yes, it's currently raining in Tokyo, around 18 degrees Celsius.",
        source="handauthored")


def coding_agent_tool_records(max_examples: Optional[int] = None) -> Iterator[dict]:
    """Curated coding agent trajectories with developer tools and error recovery (CC0) (#306).
    Covers:
    (1) Terminal/bash execution and test verification
    (2) Tool error handling and self-correction
    (3) File inspection and line range viewing"""
    rng = random.Random(42)
    recs = [
        # (1) Test execution
        build_tool_messages(
            CODING_AGENT_TOOLS + sample_distractors({t["name"] for t in CODING_AGENT_TOOLS}, 1, rng=rng),
            "Run the test suite in the workspace.",
            [{"name": "execute_bash", "arguments": {"command": "npm test"}}],
            results=[{"exit_code": 0, "stdout": "PASS tests/tokenizer.test.ts (5 tests passed)"}],
            final="All 5 tests in tests/tokenizer.test.ts passed.",
            source="coding_agent"
        ),
        # (2) Error recovery & self-correction
        build_tool_messages(
            CODING_AGENT_TOOLS + sample_distractors({t["name"] for t in CODING_AGENT_TOOLS}, 1, rng=rng),
            "Inspect the BPE implementation file.",
            [{"name": "view_file", "arguments": {"path": "src/bpe.ts"}}],
            results=[{"error": "FileNotFoundError: src/bpe.ts does not exist"}],
            final="The file src/bpe.ts was not found. Let me search for BPE files across the repository.",
            source="coding_agent"
        ),
        # (3) Targeted file slice viewing with Hashline content anchors
        build_tool_messages(
            CODING_AGENT_TOOLS + sample_distractors({t["name"] for t in CODING_AGENT_TOOLS}, 1, rng=rng),
            "Check lines 10 to 25 of src/data/loader.py",
            [{"name": "view_file", "arguments": {"path": "src/data/loader.py", "start_line": 10, "end_line": 25}}],
            results=[{"lines": "10:ddc6| from typing import Iterator\n11:6f11| import numpy as np\n..."}],
            final="Lines 10-25 show the PackedLoader imports and initialization logic.",
            source="coding_agent"
        ),
    ]
    for i, r in enumerate(recs):
        if max_examples is not None and i >= max_examples:
            break
        yield r


def load_synthetic_sft(
    path: Optional[str | Path] = None,
    *,
    track: Optional[str] = None,
    max_examples: Optional[int] = None,
) -> Iterator[dict]:
    """Stream verified synthetic Agent Skills / Firecrawl SFT rows from a local JSONL file (#495).

    If `path` is omitted, looks up `GORGON_SYNTHETIC_SKILLS_SFT` (when `track == 'skills'`),
    `GORGON_SYNTHETIC_FIRECRAWL_SFT` (when `track == 'firecrawl'`), or `GORGON_SYNTHETIC_SFT_PATH`.
    """
    from .synthetic_sft import load_synthetic_jsonl

    resolved = path
    if resolved is None:
        if track == "skills":
            resolved = os.environ.get("GORGON_SYNTHETIC_SKILLS_SFT") or os.environ.get("GORGON_SYNTHETIC_SFT_PATH")
        elif track == "firecrawl":
            resolved = os.environ.get("GORGON_SYNTHETIC_FIRECRAWL_SFT") or os.environ.get("GORGON_SYNTHETIC_SFT_PATH")
        else:
            resolved = os.environ.get("GORGON_SYNTHETIC_SFT_PATH")
    if not resolved:
        raise ValueError(
            f"No JSONL path configured for synthetic SFT track={track!r}. "
            "Pass path=... or set GORGON_SYNTHETIC_SKILLS_SFT / GORGON_SYNTHETIC_FIRECRAWL_SFT / GORGON_SYNTHETIC_SFT_PATH."
        )
    yield from load_synthetic_jsonl(resolved, track=track, max_examples=max_examples)


# --------------------------------------------------------------------------- #
# Aggregator
# --------------------------------------------------------------------------- #

_LOADERS = {
    "handauthored": lambda n: handauthored_tool_records(),
    "coding_agent": lambda n: coding_agent_tool_records(max_examples=n),
    "xlam": lambda n: load_xlam(max_examples=n),
    "toolace": lambda n: load_toolace(max_examples=n),
    "when2call": lambda n: load_when2call(max_examples=n),
    "toucan_1_5m": lambda n: load_toucan_1_5m(max_examples=n),
    "nemotron_agentic_v1": lambda n: load_nemotron_agentic_v1(max_examples=n),
    "nemotron_swe_v1": lambda n: load_nemotron_swe_v1(max_examples=n),
    "open_swe_traces": lambda n: load_open_swe_traces(max_examples=n),
    "synthetic_skills_sft": lambda n: load_synthetic_sft(track="skills", max_examples=n),
    "synthetic_firecrawl_sft": lambda n: load_synthetic_sft(track="firecrawl", max_examples=n),
}
# NOTE: BFCL is eval-only (shared/eval/), intentionally NOT a loader here.


def iter_tool_sft(sources: Iterable[str], max_per_source: Optional[int] = None) -> Iterator[dict]:
    """Concatenate tagged tool-use rows from the named sources."""
    for name in sources:
        assert_dataset_allowed(name)
        if name not in _LOADERS:
            raise ValueError(f"unknown tool source {name!r} (have {sorted(_LOADERS)})")
        yield from _LOADERS[name](max_per_source)

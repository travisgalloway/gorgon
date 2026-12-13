"""Portable MCP-Atlas and MCP-Universe evaluation harness (#498).

Evaluates multi-server Model Context Protocol (MCP) tool selection, namespaced
`mcp__<server>__<tool>` argument schema validity, deferred tool discovery via
`list_mcp_tools` when 20+ MCP servers are attached, and multi-turn schema-error
recovery.

Benchmarks covered:
- `ScaleAI/MCP-Atlas` (`cc-by-4.0`, 36 real-world MCP servers)
- `Salesforce/MCP-Universe` (multi-server MCP orchestration)

ABOVE THE SEAM — pure Python stdlib + portable modules only. Zero `mlx`, `torch`,
or `bitsandbytes` imports, and zero live-LSP tools (guarded by
`tests/test_import_guard.py`). Live Hugging Face pulls lazily import `datasets`
only when `fixture_only=False`.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from ..data.tool_sources import (
    MCP_DEFERRED_SERVER_THRESHOLD,
    TOOL_RESPONSE_CLOSE,
    TOOL_RESPONSE_OPEN,
    format_schema_error_response,
    is_mcp_tool_name,
    parse_mcp_tool_name,
    render_tool_system,
    select_mcp_tools,
    validate_call_against_tools,
)
from .bfcl_adapter import match_call, parse_tool_calls


@dataclass
class MCPTask:
    """One MCP evaluation task for MCP-Atlas or MCP-Universe."""

    task_id: str
    benchmark: str
    category: str
    servers: List[str]
    tools: List[dict]
    messages: List[dict]
    gold_calls: List[dict]
    expected_answer: Optional[str] = None
    meta: Dict[str, Any] = field(default_factory=dict)


def _format_tool_response_block(payload: dict) -> str:
    return f"{TOOL_RESPONSE_OPEN}{json.dumps(payload, separators=(',', ':'))}{TOOL_RESPONSE_CLOSE}"


def _build_server_tools_map(servers: Sequence[str], tools: Sequence[dict]) -> Dict[str, List[dict]]:
    """Group tool schemas by MCP server name, preserving all attached servers."""
    server_map: Dict[str, List[dict]] = {s: [] for s in servers}
    for tool in tools:
        if not isinstance(tool, dict) or not tool.get("name"):
            continue
        name = str(tool["name"])
        if is_mcp_tool_name(name):
            srv, _ = parse_mcp_tool_name(name)
            server_map.setdefault(srv, []).append(copy.deepcopy(tool))
    return server_map


def _build_task(
    *,
    task_id: str,
    benchmark: str,
    category: str,
    server_tools: Dict[str, List[dict]],
    user_prompt: str,
    gold_calls: List[dict],
    expected_answer: Optional[str] = None,
    loaded_servers: Iterable[str] = (),
) -> MCPTask:
    """Construct a schema-valid `MCPTask` using `tool_sources` conventions."""
    servers = list(server_tools.keys())
    all_namespaced_tools = select_mcp_tools(
        server_tools,
        loaded_servers=servers,
        threshold=len(servers) + 1,
    )
    system_prompt = render_tool_system(
        [],
        preamble=(
            "You are an MCP tool-using assistant. Emit namespaced "
            "`mcp__<server>__<tool>` calls inside `<tool_call>{...}</tool_call>` blocks."
        ),
        mcp_server_tools=server_tools,
        loaded_mcp_servers=loaded_servers,
        mcp_deferred_threshold=MCP_DEFERRED_SERVER_THRESHOLD,
    )
    return MCPTask(
        task_id=task_id,
        benchmark=benchmark,
        category=category,
        servers=servers,
        tools=all_namespaced_tools,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        gold_calls=gold_calls,
        expected_answer=expected_answer,
        meta={
            "server_tools": copy.deepcopy(server_tools),
            "loaded_servers": list(loaded_servers),
        },
    )


def _make_22_server_catalog() -> Dict[str, List[dict]]:
    """Build a synthetic 22-server MCP catalog to exercise deferred discovery (>= 20)."""
    catalog: Dict[str, List[dict]] = {
        "github": [
            {
                "name": "get_issue",
                "description": "Fetch a GitHub issue by repository and number",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "repo": {"type": "string"},
                        "issue_number": {"type": "integer"},
                    },
                    "required": ["repo", "issue_number"],
                },
            }
        ],
        "postgres": [
            {
                "name": "run_query",
                "description": "Run a read-only SQL query against Postgres",
                "parameters": {
                    "type": "object",
                    "properties": {"sql": {"type": "string"}},
                    "required": ["sql"],
                },
            }
        ],
    }
    extra_servers = [
        "slack", "jira", "linear", "notion", "confluence", "datadog",
        "sentry", "grafana", "prometheus", "redis", "mongo", "elastic",
        "s3", "gcs", "bigquery", "snowflake", "stripe", "pagerduty",
        "cloudflare", "vercel",
    ]
    for srv in extra_servers:
        catalog[srv] = [
            {
                "name": "get_status",
                "description": f"Fetch current status from {srv}",
                "parameters": {
                    "type": "object",
                    "properties": {"target": {"type": "string"}},
                    "required": ["target"],
                },
            }
        ]
    return catalog


# --------------------------------------------------------------------------- #
# Offline synthetic fixtures (zero third-party benchmark rows committed)
# --------------------------------------------------------------------------- #

MCP_ATLAS_FIXTURE: List[MCPTask] = [
    _build_task(
        task_id="mcp-atlas-single-1",
        benchmark="mcp_atlas",
        category="single_server",
        server_tools={
            "github": [
                {
                    "name": "get_issue",
                    "description": "Retrieve a GitHub issue by repo and number",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "repo": {"type": "string"},
                            "issue_number": {"type": "integer"},
                        },
                        "required": ["repo", "issue_number"],
                    },
                }
            ]
        },
        user_prompt="Fetch issue #498 from repository org/gorgon.",
        gold_calls=[
            {
                "name": "mcp__github__get_issue",
                "arguments": {"repo": "org/gorgon", "issue_number": 498},
            }
        ],
    ),
    _build_task(
        task_id="mcp-atlas-multi-2",
        benchmark="mcp_atlas",
        category="multi_server",
        server_tools={
            "github": [
                {
                    "name": "list_pull_requests",
                    "description": "List open pull requests for a repository",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "repo": {"type": "string"},
                            "state": {"type": "string"},
                        },
                        "required": ["repo"],
                    },
                }
            ],
            "postgres": [
                {
                    "name": "run_query",
                    "description": "Run a read-only SQL query",
                    "parameters": {
                        "type": "object",
                        "properties": {"sql": {"type": "string"}},
                        "required": ["sql"],
                    },
                }
            ],
        },
        user_prompt=(
            "List open pull requests in org/gorgon and run "
            "'SELECT count(*) FROM builds' on Postgres."
        ),
        gold_calls=[
            {
                "name": "mcp__github__list_pull_requests",
                "arguments": {"repo": "org/gorgon"},
            },
            {
                "name": "mcp__postgres__run_query",
                "arguments": {"sql": "SELECT count(*) FROM builds"},
            },
        ],
    ),
    _build_task(
        task_id="mcp-atlas-deferred-3",
        benchmark="mcp_atlas",
        category="deferred_discovery",
        server_tools=_make_22_server_catalog(),
        user_prompt=(
            "There are 22 MCP servers attached. Discover the datadog tools and "
            "check status for target 'api-prod'."
        ),
        gold_calls=[
            {
                "name": "mcp__datadog__get_status",
                "arguments": {"target": "api-prod"},
            }
        ],
    ),
    _build_task(
        task_id="mcp-atlas-schema-4",
        benchmark="mcp_atlas",
        category="schema_recovery",
        server_tools={
            "slack": [
                {
                    "name": "post_message",
                    "description": "Post a message to a Slack channel",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "channel": {"type": "string"},
                            "text": {"type": "string"},
                        },
                        "required": ["channel", "text"],
                    },
                }
            ]
        },
        user_prompt="Post 'Deployment complete' to Slack channel '#releases'.",
        gold_calls=[
            {
                "name": "mcp__slack__post_message",
                "arguments": {"channel": "#releases", "text": "Deployment complete"},
            }
        ],
    ),
]

MCP_UNIVERSE_FIXTURE: List[MCPTask] = [
    _build_task(
        task_id="mcp-universe-single-1",
        benchmark="mcp_universe",
        category="single_server",
        server_tools={
            "filesystem": [
                {
                    "name": "read_file",
                    "description": "Read text contents of a workspace file",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                }
            ]
        },
        user_prompt="Read the file 'config/model.yaml'.",
        gold_calls=[
            {
                "name": "mcp__filesystem__read_file",
                "arguments": {"path": "config/model.yaml"},
            }
        ],
    ),
    _build_task(
        task_id="mcp-universe-multi-2",
        benchmark="mcp_universe",
        category="multi_server",
        server_tools={
            "git": [
                {
                    "name": "diff_commits",
                    "description": "Show git diff between two revisions",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "base": {"type": "string"},
                            "head": {"type": "string"},
                        },
                        "required": ["base", "head"],
                    },
                }
            ],
            "jira": [
                {
                    "name": "create_issue",
                    "description": "Create a Jira issue in a project",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "project": {"type": "string"},
                            "summary": {"type": "string"},
                        },
                        "required": ["project", "summary"],
                    },
                }
            ],
        },
        user_prompt=(
            "Diff git commits 'v1.0' and 'v1.1', then create a Jira issue in "
            "project 'ENG' with summary 'Review v1.1 diff'."
        ),
        gold_calls=[
            {
                "name": "mcp__git__diff_commits",
                "arguments": {"base": "v1.0", "head": "v1.1"},
            },
            {
                "name": "mcp__jira__create_issue",
                "arguments": {"project": "ENG", "summary": "Review v1.1 diff"},
            },
        ],
    ),
    _build_task(
        task_id="mcp-universe-deferred-3",
        benchmark="mcp_universe",
        category="deferred_discovery",
        server_tools=dict(list(_make_22_server_catalog().items())[:20]),
        user_prompt=(
            "With 20 MCP servers attached, discover the sentry server tools and "
            "check status for target 'checkout-svc'."
        ),
        gold_calls=[
            {
                "name": "mcp__sentry__get_status",
                "arguments": {"target": "checkout-svc"},
            }
        ],
    ),
]


# --------------------------------------------------------------------------- #
# Loaders (offline fixtures default; live HF pulls opt-in with lazy datasets)
# --------------------------------------------------------------------------- #

def _task_from_row(row: dict, benchmark: str, index: int) -> MCPTask:
    task_id = str(row.get("task_id") or row.get("id") or f"{benchmark}-{index}")
    category = str(row.get("category") or "single_server")
    raw_server_tools = row.get("server_tools")
    if isinstance(raw_server_tools, dict) and raw_server_tools:
        server_tools = copy.deepcopy(raw_server_tools)
    else:
        servers = list(row.get("servers") or [])
        tools = list(row.get("tools") or [])
        server_tools = _build_server_tools_map(servers, tools)

    gold_calls = list(row.get("gold_calls") or row.get("gold") or [])
    if "messages" in row and isinstance(row["messages"], list) and row["messages"]:
        servers = list(row.get("servers") or server_tools.keys())
        all_tools = list(row.get("tools") or select_mcp_tools(
            server_tools, loaded_servers=servers, threshold=len(servers) + 1
        ))
        return MCPTask(
            task_id=task_id,
            benchmark=benchmark,
            category=category,
            servers=servers,
            tools=all_tools,
            messages=copy.deepcopy(row["messages"]),
            gold_calls=gold_calls,
            expected_answer=row.get("expected_answer"),
            meta={"server_tools": server_tools, **dict(row.get("meta") or {})},
        )

    prompt = str(row.get("prompt") or row.get("question") or row.get("instruction") or "")
    return _build_task(
        task_id=task_id,
        benchmark=benchmark,
        category=category,
        server_tools=server_tools,
        user_prompt=prompt,
        gold_calls=gold_calls,
        expected_answer=row.get("expected_answer"),
    )


def _load_jsonl_tasks(path: Path, benchmark: str) -> List[MCPTask]:
    tasks: List[MCPTask] = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            tasks.append(_task_from_row(json.loads(line), benchmark, i))
    return tasks


def load_mcp_atlas(
    *,
    fixture_only: bool = True,
    path: Optional[Path] = None,
    split: str = "test",
) -> List[MCPTask]:
    """Load `ScaleAI/MCP-Atlas` tasks (offline synthetic fixture by default)."""
    if path is not None:
        return _load_jsonl_tasks(Path(path), "mcp_atlas")
    if fixture_only:
        return copy.deepcopy(MCP_ATLAS_FIXTURE)
    import datasets  # lazy import — never pulled during offline/portable runs

    ds = datasets.load_dataset("ScaleAI/MCP-Atlas", split=split)
    return [_task_from_row(dict(row), "mcp_atlas", i) for i, row in enumerate(ds)]


def load_mcp_universe(
    *,
    fixture_only: bool = True,
    path: Optional[Path] = None,
    split: str = "test",
) -> List[MCPTask]:
    """Load `Salesforce/MCP-Universe` tasks (offline synthetic fixture by default)."""
    if path is not None:
        return _load_jsonl_tasks(Path(path), "mcp_universe")
    if fixture_only:
        return copy.deepcopy(MCP_UNIVERSE_FIXTURE)
    import datasets  # lazy import — never pulled during offline/portable runs

    ds = datasets.load_dataset("Salesforce/MCP-Universe", split=split)
    return [_task_from_row(dict(row), "mcp_universe", i) for i, row in enumerate(ds)]


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #

def _discover_tools(
    call: dict,
    server_tools: Dict[str, List[dict]],
    loaded_servers: set,
) -> dict:
    """Handle a `list_mcp_tools` call and return discovered namespaced tool schemas."""
    args = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
    target_server = str(args.get("server") or "").strip().lower()
    query = str(args.get("query") or "").strip().lower()

    matched_servers: List[str] = []
    if target_server:
        matched_servers.extend(
            srv for srv in server_tools if srv.lower() == target_server
        )
    else:
        for srv, schemas in server_tools.items():
            if not query:
                matched_servers.append(srv)
                continue
            if query in srv.lower() or any(
                query in str(s.get("name", "")).lower()
                or query in str(s.get("description", "")).lower()
                for s in schemas
            ):
                matched_servers.append(srv)

    loaded_servers.update(matched_servers)
    discovered = select_mcp_tools(
        {s: server_tools[s] for s in matched_servers},
        loaded_servers=matched_servers,
        threshold=len(matched_servers) + 1,
    )
    return {
        "servers": matched_servers,
        "tools": discovered,
    }


def score_mcp_task(
    task: MCPTask,
    generate_fn: Callable,
    *,
    tool_executor: Optional[Callable[[str, str, dict], dict]] = None,
    max_turns: int = 4,
) -> dict:
    """Run and score one `MCPTask` against an injected `generate_fn`."""
    messages: List[dict] = [dict(m) for m in task.messages]
    server_tools: Dict[str, List[dict]] = (
        copy.deepcopy(task.meta["server_tools"])
        if isinstance(task.meta.get("server_tools"), dict)
        else _build_server_tools_map(task.servers, task.tools)
    )
    is_deferred = len(task.servers) >= MCP_DEFERRED_SERVER_THRESHOLD
    loaded_servers = set(task.meta.get("loaded_servers") or ())
    if not is_deferred:
        loaded_servers.update(task.servers)

    active_tools: List[dict] = select_mcp_tools(
        server_tools,
        loaded_servers=loaded_servers,
        threshold=MCP_DEFERRED_SERVER_THRESHOLD,
    )

    discovered_via_list_mcp_tools = False
    valid_mcp_calls: List[dict] = []
    all_mcp_calls: List[dict] = []
    had_schema_error = False
    last_turn_schema_valid = True
    turns_used = 0
    final_text = ""

    for turn in range(max(1, max_turns)):
        turns_used = turn + 1
        response = generate_fn(messages)
        final_text = response if isinstance(response, str) else str(response)
        messages.append({"role": "assistant", "content": final_text})

        turn_calls = parse_tool_calls(final_text)
        if not turn_calls:
            break

        response_blocks: List[str] = []
        turn_had_discovery = False
        turn_had_error = False
        turn_had_mcp_call = False
        turn_all_valid = True

        for call in turn_calls:
            name = call.get("name")
            if name == "list_mcp_tools":
                discovered_via_list_mcp_tools = True
                turn_had_discovery = True
                disc = _discover_tools(call, server_tools, loaded_servers)
                active_tools = select_mcp_tools(
                    server_tools,
                    loaded_servers=loaded_servers,
                    threshold=MCP_DEFERRED_SERVER_THRESHOLD,
                )
                response_blocks.append(_format_tool_response_block(disc))
                continue

            turn_had_mcp_call = True
            all_mcp_calls.append(call)
            is_namespaced = is_mcp_tool_name(name)
            is_valid = is_namespaced and validate_call_against_tools(call, active_tools)
            if not is_valid:
                had_schema_error = True
                turn_had_error = True
                turn_all_valid = False
                err_payload = format_schema_error_response(call, active_tools)
                if not is_namespaced and not err_payload.get("is_error"):
                    err_payload = {
                        "is_error": True,
                        "error_code": "invalid_mcp_tool_name",
                        "error": f"Tool name {name!r} must use 'mcp__<server>__<tool>' format.",
                        "missing_parameters": [],
                        "expected_parameters": [],
                        "hint": "Use a valid namespaced MCP tool name.",
                    }
                response_blocks.append(_format_tool_response_block(err_payload))
                continue

            valid_mcp_calls.append(call)
            if tool_executor is not None:
                srv, tool_name = parse_mcp_tool_name(name)
                result = tool_executor(srv, tool_name, call.get("arguments") or {})
                response_blocks.append(_format_tool_response_block(result))
            else:
                response_blocks.append(
                    _format_tool_response_block({"status": "ok", "tool": name})
                )

        if turn_had_mcp_call:
            last_turn_schema_valid = turn_all_valid
        should_continue = (
            turn + 1 < max_turns
            and (
                turn_had_discovery
                or turn_had_error
                or tool_executor is not None
                or bool(task.expected_answer)
            )
        )
        if not should_continue:
            break
        messages.append({"role": "user", "content": "\n".join(response_blocks)})

    # Match each gold call against distinct valid MCP calls emitted in the trajectory.
    remaining_valid = list(valid_mcp_calls)
    per_server_hits: Dict[str, List[bool]] = {}
    matched_count = 0
    for gold in task.gold_calls:
        idx = next(
            (i for i, pred in enumerate(remaining_valid) if match_call(pred, gold)),
            None,
        )
        hit = idx is not None
        if hit:
            remaining_valid.pop(idx)
            matched_count += 1
        gold_name = str(gold.get("name") or "")
        if is_mcp_tool_name(gold_name):
            srv, _ = parse_mcp_tool_name(gold_name)
            per_server_hits.setdefault(srv, []).append(hit)

    tool_selection_correct = (
        matched_count == len(task.gold_calls)
        if task.gold_calls
        else len(all_mcp_calls) == 0
    )
    deferred_ok = (not is_deferred) or discovered_via_list_mcp_tools
    schema_valid = bool(valid_mcp_calls) and last_turn_schema_valid if task.gold_calls else not had_schema_error
    passed = tool_selection_correct and deferred_ok and schema_valid
    if passed and task.expected_answer:
        passed = task.expected_answer.lower() in final_text.lower()

    return {
        "task_id": task.task_id,
        "benchmark": task.benchmark,
        "category": task.category,
        "passed": passed,
        "tool_selection_correct": tool_selection_correct,
        "schema_valid": schema_valid,
        "had_schema_error": had_schema_error,
        "recovered_from_schema_error": had_schema_error and passed,
        "is_deferred": is_deferred,
        "deferred_discovery_used": discovered_via_list_mcp_tools,
        "turns_used": turns_used,
        "per_server_hits": per_server_hits,
    }


def evaluate_mcp(
    tasks: Sequence[MCPTask],
    generate_fn: Callable,
    *,
    tool_executor: Optional[Callable[[str, str, dict], dict]] = None,
    max_turns: int = 4,
) -> dict:
    """Evaluate a sequence of `MCPTask`s and return aggregated metrics."""
    if not tasks:
        return {
            "n_tasks": 0,
            "pass_rate": float("nan"),
            "tool_selection_accuracy": float("nan"),
            "schema_valid_rate": float("nan"),
            "deferred_discovery_rate": float("nan"),
            "per_server_accuracy": {},
            "results": [],
        }

    results = [
        score_mcp_task(t, generate_fn, tool_executor=tool_executor, max_turns=max_turns)
        for t in tasks
    ]
    n = len(results)
    deferred_rows = [r for r in results if r["is_deferred"]]
    deferred_rate = (
        sum(1 for r in deferred_rows if r["deferred_discovery_used"]) / len(deferred_rows)
        if deferred_rows
        else float("nan")
    )

    server_totals: Dict[str, List[bool]] = {}
    for r in results:
        for srv, hits in r["per_server_hits"].items():
            server_totals.setdefault(srv, []).extend(hits)
    per_server_accuracy = {
        srv: sum(1 for h in hits if h) / len(hits)
        for srv, hits in sorted(server_totals.items())
    }

    return {
        "n_tasks": n,
        "pass_rate": sum(1 for r in results if r["passed"]) / n,
        "tool_selection_accuracy": sum(1 for r in results if r["tool_selection_correct"]) / n,
        "schema_valid_rate": sum(1 for r in results if r["schema_valid"]) / n,
        "deferred_discovery_rate": deferred_rate,
        "per_server_accuracy": per_server_accuracy,
        "results": results,
    }

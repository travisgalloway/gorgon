"""Portable SkillsBench paired evaluation adapter (#498).

Evaluates `benchflow/skillsbench` / `benchflow/skillsbench-data` (`apache-2.0`)
in a paired design: every task runs under both:
  1. `without_skill` — standard coding-agent tools with no `<skills>` block.
  2. `with_skill` — appends a compact `<skills>` progressive-disclosure metadata
     block (`name`, `description`, `path` only) via `tool_sources.render_tool_system`.
     When the model emits a `view_file` `<tool_call>` targeting a declared skill
     `path`, the harness serves the full `SKILL.md` content in `<tool_response>`
     and records `loaded_skill=True`.

Reports `without_skill_pass_rate`, `with_skill_pass_rate`, `skill_lift`,
`progressive_disclosure_rate`, and `per_domain` breakdowns.

ABOVE THE SEAM — pure Python stdlib + portable modules only. Zero `mlx`, `torch`,
or `bitsandbytes` imports, and zero live-LSP tools (guarded by
`tests/test_import_guard.py`).
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ..data.tool_sources import (
    TOOL_RESPONSE_CLOSE,
    TOOL_RESPONSE_OPEN,
    render_tool_system,
)
from .bfcl_adapter import parse_tool_calls


_BASE_AGENT_TOOLS: List[dict] = [
    {
        "name": "view_file",
        "description": "Read a file or SKILL.md instruction file from the workspace by path.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "update_plan",
        "description": "Record or update a concise multi-step execution plan.",
        "parameters": {
            "type": "object",
            "properties": {
                "steps": {
                    "type": "array",
                    "items": {"type": "string"},
                }
            },
            "required": ["steps"],
        },
    },
]


@dataclass
class SkillsBenchTask:
    """One paired SkillsBench evaluation task."""

    task_id: str
    domain: str
    prompt: str
    skills: List[Dict[str, str]]
    expected_patterns: List[str] = field(default_factory=list)
    expected_answer: Optional[str] = None
    meta: Dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Offline synthetic fixture (zero third-party benchmark rows committed)
# --------------------------------------------------------------------------- #

SKILLSBENCH_FIXTURE: List[SkillsBenchTask] = [
    SkillsBenchTask(
        task_id="skillsbench-repo-ops-1",
        domain="repo_ops",
        prompt="Generate the release tag command for version 2.4.0 following repository policy.",
        skills=[
            {
                "name": "release-tagging",
                "description": "Repository annotated release tag format and signing flags.",
                "path": "skills/release-tagging/SKILL.md",
                "content": (
                    "# Release Tagging Skill\n"
                    "Always create signed annotated tags with prefix `rel-v`:\n"
                    "`git tag -s rel-v<version> -m \"Release <version>\"`"
                ),
            }
        ],
        expected_patterns=[r"git tag -s rel-v2\.4\.0"],
    ),
    SkillsBenchTask(
        task_id="skillsbench-data-transform-2",
        domain="data_transform",
        prompt="Produce the canonical CSV header row for Gorgon telemetry exports.",
        skills=[
            {
                "name": "telemetry-csv-schema",
                "description": "Exact column order and naming for telemetry CSV exports.",
                "path": "skills/telemetry-csv-schema/SKILL.md",
                "content": (
                    "# Telemetry CSV Schema\n"
                    "Required header order: `ts_utc,run_id,step,loss_bpb,tokens_per_sec`"
                ),
            }
        ],
        expected_patterns=[r"ts_utc,run_id,step,loss_bpb,tokens_per_sec"],
    ),
    SkillsBenchTask(
        task_id="skillsbench-api-debug-3",
        domain="api_debug",
        prompt="Return the required retry header and backoff formula for HTTP 429 responses.",
        skills=[
            {
                "name": "rate-limit-recovery",
                "description": "Standardized HTTP 429 header inspection and jittered backoff.",
                "path": "skills/rate-limit-recovery/SKILL.md",
                "content": (
                    "# Rate Limit Recovery\n"
                    "Inspect `Retry-After` and apply exponential backoff `base * 2**attempt`."
                ),
            }
        ],
        expected_patterns=[r"Retry-After", r"2\*\*attempt"],
    ),
]


# --------------------------------------------------------------------------- #
# Loader
# --------------------------------------------------------------------------- #

def _task_from_row(row: dict, index: int) -> SkillsBenchTask:
    skills = [dict(s) for s in (row.get("skills") or []) if isinstance(s, dict)]
    patterns = list(row.get("expected_patterns") or [])
    return SkillsBenchTask(
        task_id=str(row.get("task_id") or row.get("id") or f"skillsbench-{index}"),
        domain=str(row.get("domain") or row.get("category") or "general"),
        prompt=str(row.get("prompt") or row.get("instruction") or ""),
        skills=skills,
        expected_patterns=patterns,
        expected_answer=row.get("expected_answer"),
        meta=dict(row.get("meta") or {}),
    )


def load_skillsbench(
    *,
    fixture_only: bool = True,
    path: Optional[Path] = None,
    split: str = "test",
) -> List[SkillsBenchTask]:
    """Load `benchflow/skillsbench` tasks (offline synthetic fixture by default)."""
    if path is not None:
        tasks: List[SkillsBenchTask] = []
        with open(Path(path), encoding="utf-8") as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                tasks.append(_task_from_row(json.loads(line), i))
        return tasks
    if fixture_only:
        return copy.deepcopy(SKILLSBENCH_FIXTURE)
    import datasets  # lazy import — never pulled during offline/portable runs

    ds = datasets.load_dataset("benchflow/skillsbench", split=split)
    return [_task_from_row(dict(row), i) for i, row in enumerate(ds)]


# --------------------------------------------------------------------------- #
# Paired evaluation
# --------------------------------------------------------------------------- #

def _default_verify(response: str, task: SkillsBenchTask) -> bool:
    text = response or ""
    if task.expected_answer is not None:
        if task.expected_answer.lower() not in text.lower():
            return False
    if task.expected_patterns:
        for pat in task.expected_patterns:
            if re.search(pat, text, flags=re.IGNORECASE) is None:
                return False
        return True
    if task.expected_answer is not None:
        return True
    return bool(text.strip())


def _run_condition(
    task: SkillsBenchTask,
    generate_fn: Callable,
    *,
    with_skill: bool,
    max_turns: int = 4,
) -> Tuple[str, bool, List[str]]:
    """Run one isolated condition (`without_skill` or `with_skill`) for `task`."""
    skills_metadata = (
        [
            {
                "name": str(s.get("name", "")),
                "description": str(s.get("description", "")),
                "path": str(s.get("path", "")),
            }
            for s in task.skills
        ]
        if with_skill
        else None
    )
    system_prompt = render_tool_system(
        _BASE_AGENT_TOOLS,
        preamble="You are a coding assistant. Use declared tools when helpful and answer concisely.",
        skills=skills_metadata,
    )
    messages: List[dict] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": task.prompt},
    ]

    skill_by_path = {
        str(s.get("path", "")).strip(): str(s.get("content", ""))
        for s in task.skills
        if s.get("path")
    }
    loaded_skill_paths: List[str] = []
    final_response = ""

    for turn in range(max(1, max_turns)):
        response = generate_fn(messages)
        final_response = response if isinstance(response, str) else str(response)
        messages.append({"role": "assistant", "content": final_response})

        calls = parse_tool_calls(final_response)
        if not calls or turn + 1 >= max_turns:
            break

        tool_blocks: List[str] = []
        for call in calls:
            name = call.get("name")
            args = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
            if name == "view_file":
                req_path = str(args.get("path") or "").strip()
                if with_skill and req_path in skill_by_path:
                    if req_path not in loaded_skill_paths:
                        loaded_skill_paths.append(req_path)
                    payload = {"path": req_path, "content": skill_by_path[req_path]}
                else:
                    payload = {"is_error": True, "error": f"File not found: {req_path}"}
            elif name == "update_plan":
                payload = {"status": "ok", "steps": args.get("steps", [])}
            else:
                payload = {"is_error": True, "error": f"Unknown tool: {name!r}"}
            tool_blocks.append(
                f"{TOOL_RESPONSE_OPEN}{json.dumps(payload, separators=(',', ':'))}{TOOL_RESPONSE_CLOSE}"
            )
        messages.append({"role": "user", "content": "\n".join(tool_blocks)})

    return final_response, bool(loaded_skill_paths), loaded_skill_paths


def evaluate_skillsbench(
    tasks: Sequence[SkillsBenchTask],
    generate_fn: Callable,
    *,
    verify_fn: Optional[Callable[[str, SkillsBenchTask], bool]] = None,
    max_turns: int = 4,
) -> dict:
    """Evaluate SkillsBench tasks in paired `without_skill` vs `with_skill` mode."""
    if not tasks:
        return {
            "n_tasks": 0,
            "without_skill_pass_rate": float("nan"),
            "with_skill_pass_rate": float("nan"),
            "skill_lift": float("nan"),
            "progressive_disclosure_rate": float("nan"),
            "per_domain": {},
            "results": [],
        }

    verifier = verify_fn or _default_verify
    results: List[dict] = []
    by_domain: Dict[str, List[dict]] = {}

    for task in tasks:
        resp_without, _, _ = _run_condition(
            task, generate_fn, with_skill=False, max_turns=max_turns
        )
        resp_with, loaded_skill, loaded_paths = _run_condition(
            task, generate_fn, with_skill=True, max_turns=max_turns
        )
        passed_without = bool(verifier(resp_without, task))
        passed_with = bool(verifier(resp_with, task))

        row = {
            "task_id": task.task_id,
            "domain": task.domain,
            "without_skill_passed": passed_without,
            "with_skill_passed": passed_with,
            "loaded_skill": loaded_skill,
            "loaded_skill_paths": loaded_paths,
        }
        results.append(row)
        by_domain.setdefault(task.domain, []).append(row)

    n = len(results)
    without_rate = sum(1 for r in results if r["without_skill_passed"]) / n
    with_rate = sum(1 for r in results if r["with_skill_passed"]) / n
    prog_rate = sum(1 for r in results if r["loaded_skill"]) / n

    per_domain: Dict[str, dict] = {}
    for dom, rows in sorted(by_domain.items()):
        m = len(rows)
        dom_without = sum(1 for r in rows if r["without_skill_passed"]) / m
        dom_with = sum(1 for r in rows if r["with_skill_passed"]) / m
        per_domain[dom] = {
            "n_tasks": m,
            "without_skill_pass_rate": dom_without,
            "with_skill_pass_rate": dom_with,
            "skill_lift": dom_with - dom_without,
            "progressive_disclosure_rate": sum(1 for r in rows if r["loaded_skill"]) / m,
        }

    return {
        "n_tasks": n,
        "without_skill_pass_rate": without_rate,
        "with_skill_pass_rate": with_rate,
        "skill_lift": with_rate - without_rate,
        "progressive_disclosure_rate": prog_rate,
        "per_domain": per_domain,
        "results": results,
    }

"""Portable Firecrawl `scrape-content-dataset-v1` web content extraction eval (#498).

Evaluates clean-markdown extraction from noisy real-world-style HTML (cookie
banners, navigation bars, sidebar advertisements, footers) against gold clean
markdown and explicit boilerplate noise exclusion lists.

Metrics computed (pure stdlib, deterministic):
- `content_precision`, `content_recall`, `content_f1`: bag-of-tokens F1 against
  `gold_markdown`.
- `noise_leakage_rate`: fraction of `noise_snippets` appearing in the predicted
  markdown (`0.0` if `noise_snippets` is empty).
- `noise_rejection_rate`: `1.0 - noise_leakage_rate`.
- `structure_preservation`: fraction of required headings and fenced code blocks
  preserved in predicted markdown.
- `passed`: `content_f1 >= min_f1` and `noise_rejection_rate >= min_noise_rejection`.

ABOVE THE SEAM — pure Python stdlib only. Zero `mlx`, `torch`, or `bitsandbytes`
imports, and zero live-LSP tools (guarded by `tests/test_import_guard.py`).
"""

from __future__ import annotations

import copy
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence


_TOKEN_RE = re.compile(r"[a-z0-9_]+")


@dataclass
class WebExtractTask:
    """One web content extraction evaluation task."""

    task_id: str
    url: str
    raw_html: str
    gold_markdown: str
    noise_snippets: List[str] = field(default_factory=list)
    required_headings: List[str] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Offline synthetic fixture (zero third-party benchmark rows committed)
# --------------------------------------------------------------------------- #

FIRECRAWL_SCRAPE_FIXTURE: List[WebExtractTask] = [
    WebExtractTask(
        task_id="firecrawl-docs-1",
        url="https://docs.example.dev/guides/ssm-hybrid",
        raw_html=(
            "<html><body>"
            "<div class='cookie-banner'>Accept all cookies to personalize ads and analytics.</div>"
            "<nav>Home | Pricing | Sign In | Enterprise</nav>"
            "<main>"
            "<h1>Hybrid SSM Architecture</h1>"
            "<p>Gorgon interleaves selective state-space layers with grouped-query attention.</p>"
            "<h2>Configuration Example</h2>"
            "<pre><code>d_model: 1024\nchunk_size: 64</code></pre>"
            "<ul><li>Linear-time recurrent state</li><li>Exact document boundary resets</li></ul>"
            "</main>"
            "<aside>Sponsored: Upgrade to Cloud Pro for 50% off today!</aside>"
            "<footer>Copyright 2026 Example Corp. All rights reserved. Privacy Policy.</footer>"
            "</body></html>"
        ),
        gold_markdown=(
            "# Hybrid SSM Architecture\n\n"
            "Gorgon interleaves selective state-space layers with grouped-query attention.\n\n"
            "## Configuration Example\n\n"
            "```yaml\n"
            "d_model: 1024\n"
            "chunk_size: 64\n"
            "```\n\n"
            "- Linear-time recurrent state\n"
            "- Exact document boundary resets\n"
        ),
        noise_snippets=[
            "Accept all cookies to personalize ads and analytics.",
            "Home | Pricing | Sign In | Enterprise",
            "Upgrade to Cloud Pro for 50% off today!",
            "Copyright 2026 Example Corp. All rights reserved.",
        ],
        required_headings=["Hybrid SSM Architecture", "Configuration Example"],
    ),
    WebExtractTask(
        task_id="firecrawl-changelog-2",
        url="https://docs.example.dev/changelog/v2",
        raw_html=(
            "<html><body>"
            "<header>Subscribe to our newsletter for weekly updates!</header>"
            "<article>"
            "<h1>Release v2.1 Notes</h1>"
            "<p>Added deferred MCP tool discovery when twenty or more servers are attached.</p>"
            "<h2>Breaking Changes</h2>"
            "<p>Removed legacy unnamespaced MCP tool aliases.</p>"
            "</article>"
            "<footer>Terms of Service | Cookie Preferences | Status Page</footer>"
            "</body></html>"
        ),
        gold_markdown=(
            "# Release v2.1 Notes\n\n"
            "Added deferred MCP tool discovery when twenty or more servers are attached.\n\n"
            "## Breaking Changes\n\n"
            "Removed legacy unnamespaced MCP tool aliases.\n"
        ),
        noise_snippets=[
            "Subscribe to our newsletter for weekly updates!",
            "Terms of Service | Cookie Preferences | Status Page",
        ],
        required_headings=["Release v2.1 Notes", "Breaking Changes"],
    ),
    WebExtractTask(
        task_id="firecrawl-tutorial-3",
        url="https://blog.example.dev/mcp-routing",
        raw_html=(
            "<html><body>"
            "<div id='consent'>We use essential and marketing cookies. Manage preferences.</div>"
            "<nav>Docs | Blog | Community | Careers</nav>"
            "<main>"
            "<h1>Deterministic Tool Schema Validation</h1>"
            "<p>Validate every tool call against its JSON schema before execution.</p>"
            "<pre><code>validate_call_against_tools(call, tools)</code></pre>"
            "</main>"
            "<div class='promo'>Book a free demo with our sales team now!</div>"
            "</body></html>"
        ),
        gold_markdown=(
            "# Deterministic Tool Schema Validation\n\n"
            "Validate every tool call against its JSON schema before execution.\n\n"
            "```python\n"
            "validate_call_against_tools(call, tools)\n"
            "```\n"
        ),
        noise_snippets=[
            "We use essential and marketing cookies. Manage preferences.",
            "Docs | Blog | Community | Careers",
            "Book a free demo with our sales team now!",
        ],
        required_headings=["Deterministic Tool Schema Validation"],
    ),
]


# --------------------------------------------------------------------------- #
# Loader
# --------------------------------------------------------------------------- #

def _task_from_row(row: dict, index: int) -> WebExtractTask:
    return WebExtractTask(
        task_id=str(row.get("task_id") or row.get("id") or f"firecrawl-{index}"),
        url=str(row.get("url") or f"https://example.invalid/{index}"),
        raw_html=str(row.get("raw_html") or row.get("html") or ""),
        gold_markdown=str(row.get("gold_markdown") or row.get("markdown") or row.get("content") or ""),
        noise_snippets=[str(s) for s in (row.get("noise_snippets") or []) if str(s).strip()],
        required_headings=[str(h) for h in (row.get("required_headings") or []) if str(h).strip()],
        meta=dict(row.get("meta") or {}),
    )


def load_firecrawl_scrape_v1(
    *,
    fixture_only: bool = True,
    path: Optional[Path] = None,
    split: str = "test",
) -> List[WebExtractTask]:
    """Load `firecrawl/scrape-content-dataset-v1` tasks (offline fixture by default)."""
    if path is not None:
        tasks: List[WebExtractTask] = []
        with open(Path(path), encoding="utf-8") as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                tasks.append(_task_from_row(json.loads(line), i))
        return tasks
    if fixture_only:
        return copy.deepcopy(FIRECRAWL_SCRAPE_FIXTURE)
    import datasets  # lazy import — never pulled during offline/portable runs

    ds = datasets.load_dataset("firecrawl/scrape-content-dataset-v1", split=split)
    return [_task_from_row(dict(row), i) for i, row in enumerate(ds)]


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #

def _tokenize(text: str) -> Counter:
    return Counter(_TOKEN_RE.findall((text or "").lower()))


def score_web_extraction(
    predicted_markdown: str,
    task: WebExtractTask,
    *,
    min_f1: float = 0.70,
    min_noise_rejection: float = 0.90,
) -> dict:
    """Score extracted clean markdown against gold markdown and boilerplate noise."""
    pred = predicted_markdown or ""
    pred_tokens = _tokenize(pred)
    gold_tokens = _tokenize(task.gold_markdown)

    pred_total = sum(pred_tokens.values())
    gold_total = sum(gold_tokens.values())

    if pred_total == 0 and gold_total == 0:
        precision = recall = f1 = 1.0
    elif pred_total == 0 or gold_total == 0:
        precision = recall = f1 = 0.0
    else:
        overlap = sum((pred_tokens & gold_tokens).values())
        precision = overlap / pred_total
        recall = overlap / gold_total
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    pred_lower = pred.lower()
    if task.noise_snippets:
        leaked = [s for s in task.noise_snippets if s.lower() in pred_lower]
        noise_leakage_rate = len(leaked) / len(task.noise_snippets)
    else:
        leaked = []
        noise_leakage_rate = 0.0
    noise_rejection_rate = 1.0 - noise_leakage_rate

    struct_checks: List[bool] = []
    for heading in task.required_headings:
        struct_checks.append(heading.lower() in pred_lower)
    if "```" in task.gold_markdown:
        struct_checks.append("```" in pred)
    structure_preservation = (
        sum(1 for ok in struct_checks if ok) / len(struct_checks)
        if struct_checks
        else 1.0
    )

    passed = (f1 >= min_f1) and (noise_rejection_rate >= min_noise_rejection)
    return {
        "task_id": task.task_id,
        "url": task.url,
        "content_precision": precision,
        "content_recall": recall,
        "content_f1": f1,
        "noise_leakage_rate": noise_leakage_rate,
        "noise_rejection_rate": noise_rejection_rate,
        "leaked_noise_snippets": leaked,
        "structure_preservation": structure_preservation,
        "passed": passed,
    }


def evaluate_web_extract(
    tasks: Sequence[WebExtractTask],
    generate_fn: Callable,
    *,
    min_f1: float = 0.70,
    min_noise_rejection: float = 0.90,
) -> dict:
    """Run web content extraction evaluation over `tasks` using `generate_fn`."""
    if not tasks:
        return {
            "n_tasks": 0,
            "mean_content_f1": float("nan"),
            "mean_noise_leakage_rate": float("nan"),
            "mean_noise_rejection_rate": float("nan"),
            "mean_structure_preservation": float("nan"),
            "pass_rate": float("nan"),
            "results": [],
        }

    results: List[dict] = []
    for task in tasks:
        messages = [
            {
                "role": "system",
                "content": (
                    "Extract the main article content from the provided HTML as clean Markdown. "
                    "Strip cookie banners, navigation bars, sidebar ads, and footers while "
                    "preserving headings, lists, and fenced code blocks."
                ),
            },
            {
                "role": "user",
                "content": f"URL: {task.url}\n\nHTML:\n{task.raw_html}",
            },
        ]
        pred = generate_fn(messages)
        pred_text = pred if isinstance(pred, str) else str(pred)
        results.append(
            score_web_extraction(
                pred_text,
                task,
                min_f1=min_f1,
                min_noise_rejection=min_noise_rejection,
            )
        )

    n = len(results)
    return {
        "n_tasks": n,
        "mean_content_f1": sum(r["content_f1"] for r in results) / n,
        "mean_noise_leakage_rate": sum(r["noise_leakage_rate"] for r in results) / n,
        "mean_noise_rejection_rate": sum(r["noise_rejection_rate"] for r in results) / n,
        "mean_structure_preservation": sum(r["structure_preservation"] for r in results) / n,
        "pass_rate": sum(1 for r in results if r["passed"]) / n,
        "results": results,
    }

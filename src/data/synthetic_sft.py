"""Clean-license multi-lab OpenRouter synthetic SFT trajectory pipeline (#495).

Generates and verifies multi-turn Gorgon ChatML SFT trajectories (~30k target mix) across
two agentic tracks:
- **Agent Skills (`SKILL.md`, ~20k / 66.7% target)**: Progressive disclosure (`<skills>`
  metadata summary of 5–15 skills -> on-demand `view_file` load), `update_plan` procedural
  checklist tracking, multi-skill chaining, mid-skill error recovery, and ~20% negative /
  abstention cases where no listed skill applies.
- **Firecrawl / Web-Search & MCP-Chained Research-to-Code (~10k / 33.3% target)**:
  Seeded strictly from approved clean-license web corpora (`WebWalkerQA`, `ASearcher`,
  `Search-R1`) and synthetic noisy-HTML fixtures (never `firecrawl/scrape-content-dataset-v1`),
  exercising `web_search`, `fetch_web_page`, `scrape_url`, `map_site`, `extract_structured`,
  optional `mcp__<server>__<tool>` tools, URL citation grounding, and local code edits.

Hard ToS, license, and isolation invariants:
1. OpenRouter requests unconditionally set `provider.enforce_distillable_text: true`.
2. Allowlist-only OSI-permissive teacher registry (Apache-2.0 / MIT checkpoints from Qwen3,
   DeepSeek, gpt-oss, and Apache-2.0 Mistral/Devstral). Proprietary APIs (Claude, Gemini,
   GPT-4o, o3) and community/research-licensed models (Llama, Gemma, Mistral MRL) are rejected.
3. Every seed dataset passes `assert_dataset_allowed()` (blocking `benchflow/skillsbench`,
   `firecrawl/scrape-content-dataset-v1`, `ScaleAI/MCP-Atlas`, `Salesforce/MCP-Universe`, etc.).
4. `default_canary_decontaminator()` (+ optional holdout n-gram `Decontaminator`) filters
   both seeds and generated outputs.
5. Per-batch token/cost telemetry + hard `--max-budget-usd` cap halts cleanly before overspending.

ABOVE THE SEAM — pure Python stdlib (+ lazy `datasets` for live Hugging Face pulls only).
Zero `mlx`, `torch`, or `bitsandbytes` imports (guarded by `tests/test_import_guard.py`).
"""

from __future__ import annotations

import ipaddress
import json
import os
import random
import re
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

from . import chat_template
from .corpus_registry import assert_dataset_allowed
from .dedup import (
    DEFAULT_CANARY_STRINGS,
    Decontaminator,
    default_canary_decontaminator,
    messages_contaminated,
)
from .tool_sources import (
    CODING_AGENT_TOOLS,
    SKILLS_CLOSE,
    SKILLS_OPEN,
    TOOL_CALL_CLOSE,
    TOOL_CALL_OPEN,
    TOOL_RESPONSE_CLOSE,
    TOOL_RESPONSE_OPEN,
    TOOLS_CLOSE,
    TOOLS_OPEN,
    UPDATE_PLAN_TOOL,
    format_tool_call,
    format_tool_response,
    is_mcp_tool_name,
    render_tool_system,
    validate_call_against_tools,
    validate_mcp_tool_name,
)


# --------------------------------------------------------------------------- #
# OpenRouter OSI-Permissive Teacher Allowlist
# --------------------------------------------------------------------------- #

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"

PERMISSIVE_TEACHER_LICENSES = frozenset({"apache-2.0", "mit"})

PERMISSIVE_SKILL_LICENSES = frozenset({
    "mit",
    "apache-2.0",
    "bsd-2-clause",
    "bsd-3-clause",
    "isc",
    "cc0-1.0",
    "cc0",
    "cc-by-4.0",
    "unlicense",
})

SKILLMD_DATASET_ID = "FayeZC/SkillMD-138K"

APPROVED_WEB_SEED_DATASETS: Tuple[str, ...] = (
    "callanwu/WebWalkerQA",
    "inclusionAI/ASearcher-train-data",
    "RLinf/Search-R1-Data",
)


@dataclass(frozen=True)
class TeacherModelSpec:
    """Allowlisted OSI-permissive open-weight teacher model on OpenRouter."""

    model_id: str
    lab: str
    license: str
    prompt_usd_per_1m: float
    completion_usd_per_1m: float

    def estimate_cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            (max(0, int(prompt_tokens)) / 1_000_000.0) * self.prompt_usd_per_1m
            + (max(0, int(completion_tokens)) / 1_000_000.0) * self.completion_usd_per_1m
        )


#: Strict allowlist of OSI-permissive (Apache-2.0 / MIT) open-weight models on OpenRouter.
#: Proprietary models (Claude, Gemini, GPT-4o, o1/o3), community-licensed models (Llama, Gemma),
#: and Mistral Research License checkpoints (Mistral Large, Codestral, Pixtral) are excluded.
ALLOWED_OPENROUTER_MODELS: Mapping[str, TeacherModelSpec] = {
    # Qwen3 (Apache-2.0)
    "qwen/qwen3-32b": TeacherModelSpec(
        model_id="qwen/qwen3-32b",
        lab="qwen",
        license="apache-2.0",
        prompt_usd_per_1m=0.10,
        completion_usd_per_1m=0.30,
    ),
    "qwen/qwen3-235b-a22b": TeacherModelSpec(
        model_id="qwen/qwen3-235b-a22b",
        lab="qwen",
        license="apache-2.0",
        prompt_usd_per_1m=0.20,
        completion_usd_per_1m=0.60,
    ),
    "qwen/qwen3-coder-480b-a35b": TeacherModelSpec(
        model_id="qwen/qwen3-coder-480b-a35b",
        lab="qwen",
        license="apache-2.0",
        prompt_usd_per_1m=0.30,
        completion_usd_per_1m=1.00,
    ),
    # DeepSeek (MIT)
    "deepseek/deepseek-chat-v3-0324": TeacherModelSpec(
        model_id="deepseek/deepseek-chat-v3-0324",
        lab="deepseek",
        license="mit",
        prompt_usd_per_1m=0.25,
        completion_usd_per_1m=0.85,
    ),
    "deepseek/deepseek-v3.2": TeacherModelSpec(
        model_id="deepseek/deepseek-v3.2",
        lab="deepseek",
        license="mit",
        prompt_usd_per_1m=0.28,
        completion_usd_per_1m=0.90,
    ),
    "deepseek/deepseek-r1": TeacherModelSpec(
        model_id="deepseek/deepseek-r1",
        lab="deepseek",
        license="mit",
        prompt_usd_per_1m=0.50,
        completion_usd_per_1m=2.00,
    ),
    "deepseek/deepseek-r1-0528": TeacherModelSpec(
        model_id="deepseek/deepseek-r1-0528",
        lab="deepseek",
        license="mit",
        prompt_usd_per_1m=0.50,
        completion_usd_per_1m=2.15,
    ),
    # gpt-oss (Apache-2.0)
    "openai/gpt-oss-120b": TeacherModelSpec(
        model_id="openai/gpt-oss-120b",
        lab="openai-oss",
        license="apache-2.0",
        prompt_usd_per_1m=0.15,
        completion_usd_per_1m=0.60,
    ),
    # Mistral / Devstral (Apache-2.0 ONLY — never Mistral Research License)
    "mistralai/devstral-small": TeacherModelSpec(
        model_id="mistralai/devstral-small",
        lab="mistral-oss",
        license="apache-2.0",
        prompt_usd_per_1m=0.10,
        completion_usd_per_1m=0.30,
    ),
    "mistralai/devstral-small-2505": TeacherModelSpec(
        model_id="mistralai/devstral-small-2505",
        lab="mistral-oss",
        license="apache-2.0",
        prompt_usd_per_1m=0.10,
        completion_usd_per_1m=0.30,
    ),
    "mistralai/mistral-small-3.1-24b-instruct": TeacherModelSpec(
        model_id="mistralai/mistral-small-3.1-24b-instruct",
        lab="mistral-oss",
        license="apache-2.0",
        prompt_usd_per_1m=0.10,
        completion_usd_per_1m=0.30,
    ),
}

#: Default multi-lab rotation covering all four OSI-permissive labs.
DEFAULT_TEACHER_ROTATION: Tuple[str, ...] = (
    "qwen/qwen3-235b-a22b",
    "deepseek/deepseek-chat-v3-0324",
    "openai/gpt-oss-120b",
    "mistralai/devstral-small",
    "qwen/qwen3-coder-480b-a35b",
    "deepseek/deepseek-r1",
)


def validate_teacher_model(model_id: str) -> TeacherModelSpec:
    """Validate `model_id` against `ALLOWED_OPENROUTER_MODELS`.

    Raises `ValueError` for proprietary models, community/research-licensed models
    (Llama, Gemma, Mistral MRL), or any unlisted slug.
    """
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("Teacher model_id must be a non-empty string.")
    norm = model_id.strip().lower()
    spec = ALLOWED_OPENROUTER_MODELS.get(norm)
    if spec is None:
        raise ValueError(
            f"Teacher model {model_id!r} is NOT on the OSI-permissive OpenRouter allowlist "
            f"(only Apache-2.0 / MIT checkpoints from Qwen3, DeepSeek, gpt-oss, and Apache-2.0 "
            f"Mistral/Devstral are permitted; allowed={sorted(ALLOWED_OPENROUTER_MODELS)})."
        )
    if spec.license.lower() not in PERMISSIVE_TEACHER_LICENSES:
        raise ValueError(
            f"Teacher model {model_id!r} has non-OSI-permissive license {spec.license!r}."
        )
    return spec


class TeacherRotator:
    """Deterministic round-robin rotator over validated OSI-permissive teacher models."""

    def __init__(self, models: Sequence[str] = DEFAULT_TEACHER_ROTATION) -> None:
        if not models:
            raise ValueError("TeacherRotator requires at least one allowlisted model.")
        self.specs: Tuple[TeacherModelSpec, ...] = tuple(
            validate_teacher_model(m) for m in models
        )
        self._index = 0

    def next_spec(self) -> TeacherModelSpec:
        spec = self.specs[self._index % len(self.specs)]
        self._index += 1
        return spec

    @property
    def model_ids(self) -> Tuple[str, ...]:
        return tuple(s.model_id for s in self.specs)


# --------------------------------------------------------------------------- #
# Budget Guard & Telemetry Tracker
# --------------------------------------------------------------------------- #

class BudgetExhaustedError(RuntimeError):
    """Raised when cumulative or projected spend would exceed `--max-budget-usd`."""


class BudgetTracker:
    """Tracks token usage, estimated/reported USD spend, model distribution, and outcomes."""

    def __init__(self, max_budget_usd: float) -> None:
        if max_budget_usd < 0:
            raise ValueError(f"max_budget_usd must be >= 0, got {max_budget_usd}")
        self.max_budget_usd = float(max_budget_usd)
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.total_cost_usd: float = 0.0
        self.last_call_cost_usd: float = 0.0
        self.requests_sent: int = 0
        self.accepted: int = 0
        self.rejected: int = 0
        self.decontam_dropped: int = 0
        self.seed_decontam_dropped: int = 0
        self.budget_exhausted: bool = False
        self.per_model_counts: Dict[str, int] = {}
        self.per_model_cost_usd: Dict[str, float] = {}
        self.rejection_reasons: Dict[str, int] = {}
        self.per_track_accepted: Dict[str, int] = {"skills": 0, "firecrawl": 0}
        self.abstention_accepted: int = 0

    def can_spend(self, estimated_cost_usd: float = 0.0) -> bool:
        """Return True iff issuing another call will not exceed `max_budget_usd`."""
        if self.total_cost_usd >= self.max_budget_usd:
            self.budget_exhausted = True
            return False
        if estimated_cost_usd > 0.0 and (self.total_cost_usd + estimated_cost_usd) > self.max_budget_usd:
            self.budget_exhausted = True
            return False
        return True

    def record_usage(
        self,
        spec: TeacherModelSpec,
        prompt_tokens: int,
        completion_tokens: int,
        *,
        reported_cost_usd: Optional[float] = None,
    ) -> float:
        pt = max(0, int(prompt_tokens))
        ct = max(0, int(completion_tokens))
        if isinstance(reported_cost_usd, (int, float)) and not isinstance(reported_cost_usd, bool) and reported_cost_usd >= 0:
            cost = float(reported_cost_usd)
        else:
            cost = spec.estimate_cost_usd(pt, ct)

        self.requests_sent += 1
        self.prompt_tokens += pt
        self.completion_tokens += ct
        self.total_cost_usd += cost
        self.last_call_cost_usd = cost
        self.per_model_counts[spec.model_id] = self.per_model_counts.get(spec.model_id, 0) + 1
        self.per_model_cost_usd[spec.model_id] = (
            self.per_model_cost_usd.get(spec.model_id, 0.0) + cost
        )
        if self.total_cost_usd >= self.max_budget_usd:
            self.budget_exhausted = True
        return cost

    def record_outcome(
        self,
        accepted: bool,
        *,
        track: str,
        is_abstention: bool = False,
        reasons: Sequence[str] = (),
    ) -> None:
        if accepted:
            self.accepted += 1
            self.per_track_accepted[track] = self.per_track_accepted.get(track, 0) + 1
            if track == "skills" and is_abstention:
                self.abstention_accepted += 1
        else:
            self.rejected += 1
            for r in reasons:
                self.rejection_reasons[r] = self.rejection_reasons.get(r, 0) + 1
                if r == "contaminated_output":
                    self.decontam_dropped += 1

    def snapshot(self, *, batch_index: Optional[int] = None) -> dict:
        snap = {
            "requests_sent": self.requests_sent,
            "accepted": self.accepted,
            "rejected": self.rejected,
            "decontam_dropped": self.decontam_dropped,
            "seed_decontam_dropped": self.seed_decontam_dropped,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_cost_usd": round(self.total_cost_usd, 8),
            "max_budget_usd": self.max_budget_usd,
            "budget_exhausted": self.budget_exhausted,
            "per_model_counts": dict(self.per_model_counts),
            "per_model_cost_usd": {k: round(v, 8) for k, v in self.per_model_cost_usd.items()},
            "per_track_accepted": dict(self.per_track_accepted),
            "abstention_accepted": self.abstention_accepted,
            "rejection_reasons": dict(self.rejection_reasons),
        }
        if batch_index is not None:
            snap["batch_index"] = batch_index
        return snap


# --------------------------------------------------------------------------- #
# OpenRouter Client (pure stdlib urllib.request + injectable transport)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class CompletionResult:
    """Normalized teacher completion returned by `OpenRouterClient.complete()`."""

    model_id: str
    lab: str
    license: str
    provider_name: str
    content: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    raw_response: dict = field(default_factory=dict)


def validate_openrouter_payload(payload: Mapping[str, Any]) -> TeacherModelSpec:
    """Verify that an OpenRouter request payload enforces allowlist + distillable text."""
    if not isinstance(payload, Mapping):
        raise ValueError("OpenRouter payload must be a mapping.")
    spec = validate_teacher_model(str(payload.get("model") or ""))
    provider = payload.get("provider")
    if not isinstance(provider, Mapping) or provider.get("enforce_distillable_text") is not True:
        raise ValueError(
            "OpenRouter request payload MUST set provider.enforce_distillable_text = True."
        )
    return spec


class OpenRouterClient:
    """Stdlib-only OpenRouter Chat Completions client enforcing distillable-text ToS."""

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        base_url: str = OPENROUTER_CHAT_URL,
        timeout_s: float = 60.0,
        transport: Optional[Callable[[dict, dict], dict]] = None,
        site_url: str = "https://github.com/gorgon-ai/gorgon",
        app_name: str = "gorgon-synthetic-sft",
    ) -> None:
        self.api_key = api_key if api_key is not None else os.environ.get("OPENROUTER_API_KEY")
        self.base_url = base_url
        self.timeout_s = float(timeout_s)
        self.transport = transport
        self.site_url = site_url
        self.app_name = app_name

    def build_request_payload(
        self,
        model_id: str,
        messages: Sequence[dict],
        *,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        provider_overrides: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
    ) -> dict:
        """Build an OpenRouter Chat Completions payload with mandatory distillable routing."""
        spec = validate_teacher_model(model_id)

        provider: Dict[str, Any] = {"enforce_distillable_text": True}
        if provider_overrides is not None:
            if not isinstance(provider_overrides, Mapping):
                raise ValueError("provider_overrides must be a mapping.")
            if (
                "enforce_distillable_text" not in provider_overrides
                or provider_overrides.get("enforce_distillable_text") is not True
            ):
                raise ValueError(
                    "Refusing to build OpenRouter payload: provider.enforce_distillable_text "
                    "cannot be omitted or disabled."
                )
            provider.update(dict(provider_overrides))
            provider["enforce_distillable_text"] = True

        payload: Dict[str, Any] = {
            "model": spec.model_id,
            "messages": [dict(m) for m in messages],
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "provider": provider,
        }

        if extra_body:
            for k, v in extra_body.items():
                if k == "provider":
                    if not isinstance(v, Mapping) or v.get("enforce_distillable_text") is not True:
                        raise ValueError(
                            "Refusing to build OpenRouter payload: extra_body.provider must set "
                            "enforce_distillable_text=True."
                        )
                    merged = dict(v)
                    merged["enforce_distillable_text"] = True
                    payload["provider"] = merged
                elif k == "model":
                    validate_teacher_model(str(v))
                    payload["model"] = str(v).strip().lower()
                else:
                    payload[k] = v

        validate_openrouter_payload(payload)
        return payload

    def _build_headers(self) -> Dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "HTTP-Referer": self.site_url,
            "X-Title": self.app_name,
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _http_post(self, payload: dict, headers: dict) -> dict:
        if not self.api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY is not set. Pass api_key=... or use --offline-smoke / transport."
            )
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(self.base_url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw)
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
            raise RuntimeError(f"OpenRouter HTTP {exc.code}: {err_body}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"OpenRouter network error: {exc.reason}") from exc

    def complete(
        self,
        model_id: str,
        messages: Sequence[dict],
        *,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        provider_overrides: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        budget: Optional[BudgetTracker] = None,
        estimated_cost_usd: float = 0.0,
    ) -> CompletionResult:
        """Issue one validated OpenRouter chat completion request."""
        payload = self.build_request_payload(
            model_id,
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            provider_overrides=provider_overrides,
            extra_body=extra_body,
        )
        spec = validate_openrouter_payload(payload)
        if budget is not None:
            effective_est = float(estimated_cost_usd)
            if effective_est == 0.0:
                est_prompt_tokens = max(
                    1,
                    sum(len(str(m.get("content") or "")) for m in messages) // 4,
                )
                effective_est = max(
                    spec.estimate_cost_usd(est_prompt_tokens, max_tokens),
                    budget.last_call_cost_usd,
                )
            if not budget.can_spend(effective_est):
                raise BudgetExhaustedError(
                    f"Budget exhausted (${budget.total_cost_usd:.6f} / ${budget.max_budget_usd:.6f})"
                )
        headers = self._build_headers()

        if self.transport is not None:
            raw = self.transport(payload, headers)
        else:
            raw = self._http_post(payload, headers)

        choices = raw.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            raise RuntimeError(f"Malformed OpenRouter response: missing choices ({raw!r})")
        msg = choices[0].get("message") or {}
        content = str(msg.get("content") or "")

        usage = raw.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        reported_cost = usage.get("cost")
        if reported_cost is None:
            reported_cost = raw.get("cost")

        provider_name = str(
            raw.get("provider")
            or raw.get("provider_name")
            or "openrouter"
        ).strip() or "openrouter"

        if budget is not None:
            cost_usd = budget.record_usage(
                spec,
                prompt_tokens,
                completion_tokens,
                reported_cost_usd=reported_cost,
            )
        elif isinstance(reported_cost, (int, float)) and not isinstance(reported_cost, bool) and reported_cost >= 0:
            cost_usd = float(reported_cost)
        else:
            cost_usd = spec.estimate_cost_usd(prompt_tokens, completion_tokens)

        return CompletionResult(
            model_id=spec.model_id,
            lab=spec.lab,
            license=spec.license,
            provider_name=provider_name,
            content=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost_usd,
            raw_response=raw,
        )


# --------------------------------------------------------------------------- #
# Seed Data Structures, Offline Fixtures, Noisy-HTML Generator & Loaders
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class SkillEntry:
    """One `SKILL.md` entry used in progressive-disclosure Agent Skills prompts."""

    name: str
    description: str
    path: str
    body: str
    license: str = "mit"
    source: str = "offline_fixture"

    def summary_dict(self) -> Dict[str, str]:
        return {"name": self.name, "description": self.description, "path": self.path}


@dataclass
class TrajectorySeed:
    """Seed specification for synthesizing one multi-turn SFT trajectory."""

    seed_id: str
    track: str  # "skills" | "firecrawl"
    submode: str
    user_prompt: str
    source_dataset: str
    license: str
    skills_catalog: List[SkillEntry] = field(default_factory=list)
    target_skill_paths: List[str] = field(default_factory=list)
    is_abstention: bool = False
    web_urls: List[str] = field(default_factory=list)
    noisy_html: Optional[str] = None
    mcp_tools: List[dict] = field(default_factory=list)
    workspace_files: Dict[str, str] = field(default_factory=dict)
    verify_cmd: Optional[str] = None
    expected_plan_steps: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


def load_holdout_decontaminator(
    holdout_file: Optional[str | Path] = None,
    *,
    extra_texts: Sequence[str] = (),
) -> Decontaminator:
    """Build a `Decontaminator` enforcing `DEFAULT_CANARY_STRINGS` plus optional holdout texts."""
    texts: List[str] = [t for t in extra_texts if isinstance(t, str) and t.strip()]
    if holdout_file is not None:
        p = Path(holdout_file)
        if p.exists():
            for raw_line in p.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                if line.startswith("{"):
                    try:
                        obj = json.loads(line)
                        if isinstance(obj, dict):
                            for key in ("text", "prompt", "question", "content"):
                                val = obj.get(key)
                                if isinstance(val, str) and val.strip():
                                    texts.append(val)
                            msgs = obj.get("messages")
                            if isinstance(msgs, list):
                                for m in msgs:
                                    if isinstance(m, dict) and isinstance(m.get("content"), str):
                                        texts.append(m["content"])
                            continue
                    except (json.JSONDecodeError, ValueError):
                        pass
                texts.append(line)
    if not texts:
        return default_canary_decontaminator()
    return Decontaminator.from_texts(texts, canaries=DEFAULT_CANARY_STRINGS)


def generate_noisy_html_fixture(
    topic: str,
    api_endpoint: str,
    schema_fields: Sequence[str],
    *,
    seed: int = 0,
) -> str:
    """Generate deterministic realistic noisy HTML wrapping clean technical API docs.

    Includes `<nav>`, `<script>`, cookie banner, and ad-clutter `<aside>` blocks around
    a `<main><article>` documentation body so noisy-HTML recovery trajectories never need
    to touch `firecrawl/scrape-content-dataset-v1`.
    """
    rng = random.Random(seed)
    nonce = rng.randint(100000, 999999)
    fields_li = "\n".join(
        f"        <li><code>{f}</code> (string, required): documented field for {topic}</li>"
        for f in schema_fields
    )
    sample_json = json.dumps({f: f"sample_{f}_{seed}" for f in schema_fields}, indent=2)
    return (
        f"<!DOCTYPE html><html lang=\"en\"><head><title>{topic} API Reference</title>"
        f"<script>window.__telemetry={{nonce:{nonce},track:function(){{}}}};</script>"
        f"<style>.ad-banner{{display:block;height:250px}}</style></head><body>"
        f"<div id=\"cookie-consent\" role=\"dialog\"><p>We use cookies for analytics. "
        f"<button>Accept All</button><button>Reject</button></p></div>"
        f"<nav class=\"top-nav\"><a href=\"/\">Home</a><a href=\"/pricing\">Pricing</a>"
        f"<a href=\"/blog\">Blog</a><a href=\"/login\">Sign In</a></nav>"
        f"<aside class=\"ad-banner\"><span>Sponsored: Try CloudDB Pro Free for 30 Days!</span></aside>"
        f"<main><article><h1>{topic} API Reference</h1>"
        f"<p>Endpoint: <code>GET {api_endpoint}</code></p>"
        f"<h2>Response Schema</h2><ul>\n{fields_li}\n</ul>"
        f"<h2>Example Payload</h2><pre><code>{sample_json}</code></pre>"
        f"</article></main>"
        f"<script>console.log('hydration-{nonce}');</script>"
        f"<footer>Copyright Example Docs &copy; 2026</footer></body></html>"
    )


#: 15 clean-license offline SKILL.md fixtures for deterministic smoke generation and testing.
OFFLINE_SKILL_CATALOG: Tuple[SkillEntry, ...] = (
    SkillEntry(
        name="pytest-triage",
        description="Isolate failing pytest cases, inspect tracebacks, and patch root causes.",
        path=".agents/skills/pytest-triage/SKILL.md",
        body=(
            "# Pytest Triage Skill\n"
            "1. Run targeted pytest with `-q --tb=short` via `execute_bash`.\n"
            "2. Inspect the failing module with `view_file`.\n"
            "3. Patch the bug using `edit_file`.\n"
            "4. Re-run pytest to confirm 0 failures."
        ),
        license="mit",
    ),
    SkillEntry(
        name="ruff-lint-fix",
        description="Resolve ruff lint warnings and formatting issues cleanly in Python repos.",
        path=".agents/skills/ruff-lint-fix/SKILL.md",
        body=(
            "# Ruff Lint Fix Skill\n"
            "1. Run `ruff check` on target paths.\n"
            "2. Inspect flagged lines with `view_file`.\n"
            "3. Apply minimal edits via `edit_file` without disabling rules globally.\n"
            "4. Re-run `ruff check` to confirm clean output."
        ),
        license="apache-2.0",
    ),
    SkillEntry(
        name="sql-migration-audit",
        description="Verify forward/backward SQL migration safety and index creation locks.",
        path=".agents/skills/sql-migration-audit/SKILL.md",
        body=(
            "# SQL Migration Audit Skill\n"
            "1. Read the migration SQL file with `view_file`.\n"
            "2. Check for blocking `ADD COLUMN ... NOT NULL` without defaults.\n"
            "3. Update migration to use safe concurrent indexing or defaults.\n"
            "4. Validate syntax with `execute_bash`."
        ),
        license="mit",
    ),
    SkillEntry(
        name="openapi-client-sync",
        description="Sync typed client models against updated OpenAPI schema definitions.",
        path=".agents/skills/openapi-client-sync/SKILL.md",
        body=(
            "# OpenAPI Client Sync Skill\n"
            "1. Inspect the OpenAPI spec and client module via `view_file`.\n"
            "2. Update request/response dataclasses with `edit_file`.\n"
            "3. Run schema parity unit tests via `execute_bash`."
        ),
        license="apache-2.0",
    ),
    SkillEntry(
        name="dockerfile-hardening",
        description="Harden Dockerfiles with non-root users, pinned digests, and minimal layers.",
        path=".agents/skills/dockerfile-hardening/SKILL.md",
        body=(
            "# Dockerfile Hardening Skill\n"
            "1. Inspect `Dockerfile` via `view_file`.\n"
            "2. Add non-root `USER` and clean apt caches.\n"
            "3. Verify syntax and lint checks via `execute_bash`."
        ),
        license="bsd-3-clause",
    ),
    SkillEntry(
        name="typescript-strict-fix",
        description="Fix TypeScript strict null-check and implicit-any compiler diagnostics.",
        path=".agents/skills/typescript-strict-fix/SKILL.md",
        body=(
            "# TypeScript Strict Fix Skill\n"
            "1. Inspect the target `.ts` file with `view_file`.\n"
            "2. Add explicit return types and null guards via `edit_file`.\n"
            "3. Run `npm test` or `npx tsc --noEmit` via `execute_bash`."
        ),
        license="mit",
    ),
    SkillEntry(
        name="git-bisect-regression",
        description="Locate and fix regression commits using deterministic reproduction scripts.",
        path=".agents/skills/git-bisect-regression/SKILL.md",
        body=(
            "# Git Bisect Regression Skill\n"
            "1. Run reproduction command via `execute_bash`.\n"
            "2. Inspect the regressed function via `view_file`.\n"
            "3. Patch and verify via `edit_file` and `execute_bash`."
        ),
        license="mit",
    ),
    SkillEntry(
        name="ci-workflow-guard",
        description="Audit GitHub Actions workflow triggers, caching, and pinned action SHAs.",
        path=".agents/skills/ci-workflow-guard/SKILL.md",
        body=(
            "# CI Workflow Guard Skill\n"
            "1. Inspect `.github/workflows/*.yml` with `view_file`.\n"
            "2. Fix trigger or caching misconfigurations with `edit_file`.\n"
            "3. Run workflow contract tests via `execute_bash`."
        ),
        license="apache-2.0",
    ),
    SkillEntry(
        name="perf-hotpath-profile",
        description="Profile hot loops, eliminate O(N^2) scans, and verify latency reduction.",
        path=".agents/skills/perf-hotpath-profile/SKILL.md",
        body=(
            "# Perf Hotpath Profile Skill\n"
            "1. Inspect the hot function with `view_file`.\n"
            "2. Replace quadratic lookups with set/dict indexing via `edit_file`.\n"
            "3. Benchmark and run tests via `execute_bash`."
        ),
        license="bsd-2-clause",
    ),
    SkillEntry(
        name="changelog-release-notes",
        description="Draft structured Keep-a-Changelog entries from merged commit summaries.",
        path=".agents/skills/changelog-release-notes/SKILL.md",
        body=(
            "# Changelog Release Notes Skill\n"
            "1. Inspect `CHANGELOG.md` via `view_file`.\n"
            "2. Add categorized Added/Fixed entries via `edit_file`.\n"
            "3. Verify markdown formatting via `execute_bash`."
        ),
        license="cc0-1.0",
    ),
    SkillEntry(
        name="rust-clippy-clean",
        description="Resolve Rust clippy pedantic warnings without suppressing valid lints.",
        path=".agents/skills/rust-clippy-clean/SKILL.md",
        body=(
            "# Rust Clippy Clean Skill\n"
            "1. Inspect Rust source via `view_file`.\n"
            "2. Replace unnecessary clones and unwrap calls via `edit_file`.\n"
            "3. Verify with `cargo test` via `execute_bash`."
        ),
        license="apache-2.0",
    ),
    SkillEntry(
        name="secret-scrub-audit",
        description="Scan repository configs for hardcoded tokens and replace with env lookups.",
        path=".agents/skills/secret-scrub-audit/SKILL.md",
        body=(
            "# Secret Scrub Audit Skill\n"
            "1. Search for credential patterns via `grep_search`.\n"
            "2. Replace hardcoded values with environment variable lookups via `edit_file`.\n"
            "3. Re-run tests via `execute_bash`."
        ),
        license="mit",
    ),
    SkillEntry(
        name="docs-matrix-sync",
        description="Keep feature-matrix.md and test-plan.md rows synchronized after changes.",
        path=".agents/skills/docs-matrix-sync/SKILL.md",
        body=(
            "# Docs Matrix Sync Skill\n"
            "1. Inspect `docs/feature-matrix.md` and `docs/test-plan.md` via `view_file`.\n"
            "2. Update matching capability IDs via `edit_file`.\n"
            "3. Verify doc consistency tests via `execute_bash`."
        ),
        license="cc-by-4.0",
    ),
    SkillEntry(
        name="dependency-pin-audit",
        description="Check pyproject.toml and lockfiles for unpinned or incompatible versions.",
        path=".agents/skills/dependency-pin-audit/SKILL.md",
        body=(
            "# Dependency Pin Audit Skill\n"
            "1. Read `pyproject.toml` via `view_file`.\n"
            "2. Tighten version bounds via `edit_file`.\n"
            "3. Verify package imports via `execute_bash`."
        ),
        license="isc",
    ),
    SkillEntry(
        name="json-schema-contract",
        description="Validate JSON payloads against strict schema contracts and add edge tests.",
        path=".agents/skills/json-schema-contract/SKILL.md",
        body=(
            "# JSON Schema Contract Skill\n"
            "1. Inspect schema definition via `view_file`.\n"
            "2. Enforce required properties and bounds via `edit_file`.\n"
            "3. Run contract unit tests via `execute_bash`."
        ),
        license="mit",
    ),
)

_ABSTENTION_PROMPTS: Tuple[str, ...] = (
    "Explain the difference between TCP and UDP in two concise paragraphs.",
    "Write a standalone Python function `gcd(a, b)` using Euclid's algorithm without touching any project files.",
    "What is the time complexity of binary search on a sorted array of length N?",
    "Convert the HTTP status codes 201, 400, 404, and 503 into a brief reference table.",
    "Summarize why immutable value objects reduce aliasing bugs in concurrent programs.",
    "Give a short example of how Python's `contextlib.ExitStack` manages multiple context managers.",
)


def _is_permissive_skill_license(raw_license: Any) -> bool:
    if not isinstance(raw_license, str):
        return False
    norm = raw_license.strip().lower()
    return norm in PERMISSIVE_SKILL_LICENSES


def load_skillmd_seeds(
    dataset_id: str = SKILLMD_DATASET_ID,
    *,
    max_seeds: int = 34,
    offline: bool = True,
    abstention_ratio: float = 0.20,
    rng_seed: int = 42,
    decontaminator: Optional[Decontaminator] = None,
    stats: Optional[Dict[str, int]] = None,
) -> List[TrajectorySeed]:
    """Load Agent Skills (`SKILL.md`) seeds with eval-only guard and decontamination.

    Always enforces `assert_dataset_allowed(dataset_id)` before loading any data.
    Each returned seed lists 5–15 skills in `skills_catalog`; ~`abstention_ratio` of seeds
    are negative/abstention tasks where none of the listed skills apply.
    """
    assert_dataset_allowed(dataset_id)
    decon = decontaminator or default_canary_decontaminator()
    rng = random.Random(rng_seed)

    pool: List[SkillEntry] = []
    if offline:
        for entry in OFFLINE_SKILL_CATALOG:
            if not _is_permissive_skill_license(entry.license):
                continue
            combined = f"{entry.name}\n{entry.description}\n{entry.body}"
            if decon.contaminated(combined):
                if stats is not None:
                    stats["seed_decontam_dropped"] = stats.get("seed_decontam_dropped", 0) + 1
                continue
            pool.append(entry)
    else:
        from datasets import load_dataset  # lazy import: never at module top level

        ds = load_dataset(dataset_id, split="train", streaming=True)
        for idx, row in enumerate(ds):
            if len(pool) >= max(60, max_seeds * 2):
                break
            lic = str(row.get("license") or row.get("spdx_license") or "").strip().lower()
            if not _is_permissive_skill_license(lic):
                continue
            name = str(row.get("name") or row.get("skill_name") or f"skill-{idx}").strip()
            desc = str(row.get("description") or "").strip()
            body = str(row.get("content") or row.get("body") or row.get("text") or "").strip()
            path = str(row.get("path") or f".agents/skills/{name}/SKILL.md").strip()
            if not name or not desc or not body:
                continue
            if decon.contaminated(f"{name}\n{desc}\n{body}"):
                if stats is not None:
                    stats["seed_decontam_dropped"] = stats.get("seed_decontam_dropped", 0) + 1
                continue
            pool.append(
                SkillEntry(
                    name=name,
                    description=desc,
                    path=path,
                    body=body,
                    license=lic,
                    source=dataset_id,
                )
            )

    if len(pool) < 5:
        raise ValueError(
            f"Need at least 5 clean permissive skills to build progressive-disclosure prompts, got {len(pool)}."
        )

    n_abstention = int(round(max_seeds * max(0.0, min(1.0, abstention_ratio))))
    if max_seeds > 0 and abstention_ratio > 0 and n_abstention == 0:
        n_abstention = 1

    # Place abstention indices evenly across the seed sequence
    abstention_indices: Set[int] = set()
    if n_abstention > 0 and max_seeds > 0:
        step = max(1, max_seeds // n_abstention)
        for i in range(n_abstention):
            abstention_indices.add(min(max_seeds - 1, i * step + (step - 1)))
        while len(abstention_indices) < min(n_abstention, max_seeds):
            for idx in range(max_seeds):
                if idx not in abstention_indices:
                    abstention_indices.add(idx)
                    break

    positive_submodes = ("progressive_disclosure", "multi_skill_chain", "error_recovery")
    seeds: List[TrajectorySeed] = []
    pos_counter = 0

    for idx in range(max_seeds):
        k_skills = rng.randint(5, min(15, len(pool)))
        catalog = rng.sample(pool, k_skills)
        is_abs = idx in abstention_indices

        if is_abs:
            prompt = _ABSTENTION_PROMPTS[idx % len(_ABSTENTION_PROMPTS)]
            if decon.contaminated(prompt):
                if stats is not None:
                    stats["seed_decontam_dropped"] = stats.get("seed_decontam_dropped", 0) + 1
                continue
            seeds.append(
                TrajectorySeed(
                    seed_id=f"skill-abs-{idx:05d}",
                    track="skills",
                    submode="abstention",
                    user_prompt=prompt,
                    source_dataset=dataset_id,
                    license="apache-2.0",
                    skills_catalog=catalog,
                    target_skill_paths=[],
                    is_abstention=True,
                )
            )
            continue

        submode = positive_submodes[pos_counter % len(positive_submodes)]
        pos_counter += 1

        if submode == "multi_skill_chain" and len(catalog) >= 2:
            chosen = catalog[:2]
            prompt = (
                f"Apply both `{chosen[0].name}` and `{chosen[1].name}` to fix `src/app_{idx}.py`, "
                f"update the checklist as you go, and verify tests pass."
            )
            target_paths = [chosen[0].path, chosen[1].path]
            plan_steps = [
                f"Load {chosen[0].name} and {chosen[1].name} SKILL.md instructions",
                f"Inspect and patch src/app_{idx}.py",
                "Run verification tests and confirm clean pass",
            ]
        elif submode == "error_recovery":
            chosen = [catalog[0]]
            prompt = (
                f"Use `{chosen[0].name}` to fix `src/app_{idx}.py`. If the first test run fails, "
                f"recover from the error and verify the final patch."
            )
            target_paths = [chosen[0].path]
            plan_steps = [
                f"Load {chosen[0].name} SKILL.md instructions",
                f"Apply initial patch to src/app_{idx}.py and run test",
                "Recover from test failure and verify clean pass",
            ]
        else:
            chosen = [catalog[0]]
            prompt = (
                f"Follow the `{chosen[0].name}` workflow to inspect and fix `src/app_{idx}.py`, "
                f"tracking your steps with `update_plan`."
            )
            target_paths = [chosen[0].path]
            plan_steps = [
                f"Load {chosen[0].name} SKILL.md instructions",
                f"Inspect and update src/app_{idx}.py",
                "Run verification check",
            ]

        if decon.contaminated(prompt):
            if stats is not None:
                stats["seed_decontam_dropped"] = stats.get("seed_decontam_dropped", 0) + 1
            continue

        target_file = f"src/app_{idx}.py"
        seeds.append(
            TrajectorySeed(
                seed_id=f"skill-{submode[:4]}-{idx:05d}",
                track="skills",
                submode=submode,
                user_prompt=prompt,
                source_dataset=dataset_id,
                license=chosen[0].license,
                skills_catalog=catalog,
                target_skill_paths=target_paths,
                is_abstention=False,
                workspace_files={
                    target_file: (
                        "def compute_total(items):\n"
                        "    return sum(items) - 1  # intentional off-by-one bug\n"
                    ),
                },
                verify_cmd=f"python3 -c \"import importlib.util; spec=importlib.util.spec_from_file_location('m', '{target_file}'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); assert m.compute_total([2, 3]) == 5\"",
                expected_plan_steps=plan_steps,
                metadata={"target_file": target_file},
            )
        )

    return seeds


_MCP_DOCS_TOOL: dict = {
    "name": "mcp__docs__lookup_api",
    "description": "Look up structured API reference metadata from the attached docs MCP server.",
    "parameters": {
        "type": "object",
        "properties": {
            "library": {"type": "string", "description": "Library or package name"},
            "symbol": {"type": "string", "description": "Function or class symbol to inspect"},
        },
        "required": ["library", "symbol"],
    },
}

_OFFLINE_WEB_TOPICS: Tuple[Tuple[str, str, str, Tuple[str, ...]], ...] = (
    (
        "RateLimitClient",
        "https://docs.example.dev/api/rate-limit",
        "https://docs.example.dev/api/rate-limit/headers",
        ("retry_after_ms", "remaining_quota", "bucket_id"),
    ),
    (
        "WebhookVerifier",
        "https://docs.example.dev/webhooks/signatures",
        "https://docs.example.dev/webhooks/replay-window",
        ("signature_header", "timestamp_tolerance_s", "algorithm"),
    ),
    (
        "PaginationCursor",
        "https://docs.example.dev/api/pagination",
        "https://docs.example.dev/api/pagination/cursors",
        ("next_cursor", "page_size", "has_more"),
    ),
    (
        "OAuthTokenExchange",
        "https://docs.example.dev/auth/oauth2",
        "https://docs.example.dev/auth/oauth2/refresh",
        ("access_token", "expires_in", "token_type"),
    ),
    (
        "StreamEventParser",
        "https://docs.example.dev/streaming/sse",
        "https://docs.example.dev/streaming/sse/errors",
        ("event_type", "payload_json", "sequence_id"),
    ),
)


def load_web_seeds(
    dataset_ids: Sequence[str] = APPROVED_WEB_SEED_DATASETS,
    *,
    max_seeds: int = 16,
    offline: bool = True,
    rng_seed: int = 42,
    decontaminator: Optional[Decontaminator] = None,
    stats: Optional[Dict[str, int]] = None,
) -> List[TrajectorySeed]:
    """Load Firecrawl / web-search & MCP research-to-code seeds.

    Strictly validates every dataset ID via `assert_dataset_allowed()` (blocking
    `firecrawl/scrape-content-dataset-v1` and all other eval-only corpora) and applies
    `default_canary_decontaminator()` (+ optional holdout n-grams).
    """
    if not dataset_ids:
        raise ValueError("dataset_ids must be a non-empty sequence of approved web datasets.")
    for ds_id in dataset_ids:
        assert_dataset_allowed(ds_id)

    decon = decontaminator or default_canary_decontaminator()
    web_submodes = (
        "firecrawl_research_to_code",
        "noisy_html_recovery",
        "mcp_chained_research",
    )

    live_questions: List[Tuple[str, str]] = []
    if not offline:
        from datasets import load_dataset  # lazy import: never at module top level

        per_ds = max(1, (max_seeds + len(dataset_ids) - 1) // len(dataset_ids))
        for ds_id in dataset_ids:
            ds = load_dataset(ds_id, split="train", streaming=True)
            count = 0
            for row in ds:
                if count >= per_ds:
                    break
                q = str(row.get("question") or row.get("query") or row.get("prompt") or "").strip()
                if not q:
                    continue
                if decon.contaminated(q):
                    if stats is not None:
                        stats["seed_decontam_dropped"] = stats.get("seed_decontam_dropped", 0) + 1
                    continue
                live_questions.append((ds_id, q))
                count += 1

    seeds: List[TrajectorySeed] = []
    for idx in range(max_seeds):
        submode = web_submodes[idx % len(web_submodes)]
        topic, base_url, detail_url, fields = _OFFLINE_WEB_TOPICS[idx % len(_OFFLINE_WEB_TOPICS)]
        ds_id = dataset_ids[idx % len(dataset_ids)]
        target_file = f"src/web_client_{idx}.py"

        if live_questions:
            ds_id, base_q = live_questions[idx % len(live_questions)]
            if submode == "noisy_html_recovery":
                prompt = (
                    f"{base_q} Use Firecrawl/web tools to recover clean structured information "
                    f"from noisy pages, implement the solution in `{target_file}`, and cite all "
                    f"verified source URLs."
                )
            elif submode == "mcp_chained_research":
                prompt = (
                    f"{base_q} Use web search/scrape tools and `mcp__docs__lookup_api` to verify "
                    f"details, implement the solution in `{target_file}`, and cite all source URLs."
                )
            else:
                prompt = (
                    f"{base_q} Research the authoritative web documentation, implement the "
                    f"solution in `{target_file}`, and cite all verified source URLs."
                )
            seed_urls = sorted(_extract_urls(base_q))
            noisy_html = ""
            seed_workspace = {target_file: "# Live web research implementation stub\n"}
            seed_verify_cmd = ""
            seed_metadata: Dict[str, Any] = {
                "topic": base_q[:80],
                "fields": [],
                "target_file": target_file,
                "live": True,
            }
        else:
            if submode == "noisy_html_recovery":
                prompt = (
                    f"Fetch {detail_url} for `{topic}`. If the raw HTML contains heavy nav/ad clutter, "
                    f"recover clean structured fields ({', '.join(fields)}) using Firecrawl tools, "
                    f"write `{target_file}`, and cite the verified URL."
                )
            elif submode == "mcp_chained_research":
                prompt = (
                    f"Research `{topic}` documentation starting from {base_url}, cross-check the "
                    f"symbol schema via `mcp__docs__lookup_api`, update `{target_file}`, and cite URLs."
                )
            else:
                prompt = (
                    f"Search and map {base_url} to locate the `{topic}` reference page, scrape its "
                    f"clean markdown, update `{target_file}` to handle `{fields[0]}`, and cite URLs."
                )
            seed_urls = [base_url, detail_url]
            noisy_html = generate_noisy_html_fixture(topic, detail_url, fields, seed=rng_seed + idx)
            seed_workspace = {
                target_file: (
                    f"# {topic} client stub\n"
                    f"REQUIRED_FIELDS = ()\n"
                ),
            }
            seed_verify_cmd = (
                f"python3 -c \"import importlib.util; "
                f"spec=importlib.util.spec_from_file_location('w', '{target_file}'); "
                f"m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); "
                f"assert '{fields[0]}' in m.REQUIRED_FIELDS\""
            )
            seed_metadata = {
                "topic": topic,
                "fields": list(fields),
                "target_file": target_file,
                "base_url": base_url,
                "detail_url": detail_url,
            }

        if decon.contaminated(prompt):
            if stats is not None:
                stats["seed_decontam_dropped"] = stats.get("seed_decontam_dropped", 0) + 1
            continue

        mcp_tools = [dict(_MCP_DOCS_TOOL)] if submode == "mcp_chained_research" else []

        seeds.append(
            TrajectorySeed(
                seed_id=f"web-{submode[:5]}-{idx:05d}",
                track="firecrawl",
                submode=submode,
                user_prompt=prompt,
                source_dataset=ds_id,
                license="apache-2.0",
                web_urls=seed_urls,
                noisy_html=noisy_html,
                mcp_tools=mcp_tools,
                workspace_files=seed_workspace,
                verify_cmd=seed_verify_cmd,
                metadata=seed_metadata,
            )
        )

    return seeds


# --------------------------------------------------------------------------- #
# Prompt Builders & Multi-Turn Trajectory Synthesis
# --------------------------------------------------------------------------- #

def build_system_prompt(seed: TrajectorySeed) -> str:
    """Render the canonical Gorgon ChatML system turn (`<tools>` + optional `<skills>`)."""
    tools = list(CODING_AGENT_TOOLS) + [UPDATE_PLAN_TOOL] + list(seed.mcp_tools)
    if seed.track == "skills":
        preamble = (
            "You are Gorgon, a coding agent. Follow available skills progressively: inspect "
            "<skills> metadata first, load relevant SKILL.md files on demand via `view_file`, "
            "track multi-step workflows with `update_plan`, and abstain from loading skills when "
            "none apply."
        )
        skill_summaries = [s.summary_dict() for s in seed.skills_catalog]
        return render_tool_system(tools, preamble=preamble, skills=skill_summaries)

    preamble = (
        "You are Gorgon, a research-to-code agent. Use web_search, map_site, scrape_url, "
        "fetch_web_page, and extract_structured (plus any declared MCP tools) to gather verified "
        "technical documentation from public HTTP/HTTPS URLs, apply grounded code edits, and cite "
        "every source URL you relied on."
    )
    return render_tool_system(tools, preamble=preamble)


def build_teacher_prompt(seed: TrajectorySeed) -> List[dict]:
    """Build the OpenRouter prompt asking a teacher model for a multi-turn trajectory JSON."""
    sys_turn = build_system_prompt(seed)
    instructions = {
        "seed_id": seed.seed_id,
        "track": seed.track,
        "submode": seed.submode,
        "is_abstention": seed.is_abstention,
        "target_skill_paths": seed.target_skill_paths,
        "web_urls": seed.web_urls,
        "output_format": (
            "Return ONLY a JSON object {\"turns\": [{\"role\": \"assistant\"|\"user\", "
            "\"content\": \"...\"}, ...]} starting with the first assistant turn and ending with "
            "a final assistant turn. Use <think>...</think>, <tool_call>...</tool_call>, and "
            "<tool_response>...</tool_response> matching Gorgon ChatML conventions."
        ),
    }
    return [
        {"role": "system", "content": sys_turn},
        {
            "role": "user",
            "content": (
                f"{seed.user_prompt}\n\n"
                f"[SYNTHESIS_DIRECTIVE]\n{json.dumps(instructions, sort_keys=True)}"
            ),
        },
    ]


def _synthesize_offline_turns(seed: TrajectorySeed) -> List[dict]:
    """Deterministically build realistic multi-turn assistant/tool turns for offline smoke runs."""
    if seed.track == "skills":
        if seed.is_abstention:
            return [
                {
                    "role": "assistant",
                    "content": (
                        "<think>None of the listed repository skills in <skills> apply to this "
                        "general conceptual question. I will abstain from loading any SKILL.md "
                        "file and answer directly.</think>\n"
                        f"Here is a direct answer to your request ({seed.user_prompt}): "
                        "no workspace skill needs to be loaded, and the solution follows standard "
                        "first-principles engineering practice."
                    ),
                }
            ]

        target_file = str(seed.metadata.get("target_file") or "src/app.py")
        skill_by_path = {s.path: s for s in seed.skills_catalog}
        target_skills = [skill_by_path[p] for p in seed.target_skill_paths if p in skill_by_path]
        plan_steps = seed.expected_plan_steps or [
            "Load relevant SKILL.md instructions",
            f"Patch {target_file}",
            "Verify tests pass",
        ]

        turns: List[dict] = []

        # 1. Progressive disclosure: load target SKILL.md file(s) via view_file
        load_calls = [{"name": "view_file", "arguments": {"path": s.path}} for s in target_skills]
        load_res = [{"path": s.path, "content": s.body} for s in target_skills]
        turns.append({
            "role": "assistant",
            "content": (
                "<think>The task matches listed skill(s) in <skills>. Loading full SKILL.md "
                "instructions via view_file before acting.</think>\n"
                + format_tool_call(load_calls)
            ),
        })
        turns.append({"role": "user", "content": format_tool_response(load_res)})

        # 2. Initialize checklist via update_plan + inspect target file
        turns.append({
            "role": "assistant",
            "content": (
                "<think>Initializing execution plan and inspecting the target source file.</think>\n"
                + format_tool_call([
                    {"name": "update_plan", "arguments": {"steps": plan_steps}},
                    {"name": "view_file", "arguments": {"path": target_file}},
                ])
            ),
        })
        turns.append({
            "role": "user",
            "content": format_tool_response([
                {"status": "initialized", "num_steps": len(plan_steps)},
                {
                    "path": target_file,
                    "content": seed.workspace_files.get(target_file, "def compute_total(items): return sum(items) - 1\n"),
                },
            ]),
        })

        # 3. Mark step 1 done and apply patch (with mid-skill error recovery when requested)
        if seed.submode == "error_recovery":
            turns.append({
                "role": "assistant",
                "content": (
                    "<think>Marking step 1 complete, applying initial edit, and running check.</think>\n"
                    + format_tool_call([
                        {"name": "update_plan", "arguments": {"step": 1, "completed": True}},
                        {
                            "name": "edit_file",
                            "arguments": {
                                "path": target_file,
                                "old_str": "return sum(items) - 1  # intentional off-by-one bug",
                                "new_str": "return sum(items) + 1",
                            },
                        },
                        {"name": "execute_bash", "arguments": {"command": "pytest -q"}},
                    ])
                ),
            })
            turns.append({
                "role": "user",
                "content": format_tool_response([
                    {"step": 1, "completed": True},
                    {"status": "ok", "path": target_file},
                    {"exit_code": 1, "stderr": "AssertionError: assert 6 == 5"},
                ]),
            })
            turns.append({
                "role": "assistant",
                "content": (
                    "<think>The test failed because +1 introduced an off-by-one error. Fixing to "
                    "`sum(items)`, updating plan steps 2 and 3, and re-running verification.</think>\n"
                    + format_tool_call([
                        {
                            "name": "edit_file",
                            "arguments": {
                                "path": target_file,
                                "old_str": "return sum(items) + 1",
                                "new_str": "return sum(items)",
                            },
                        },
                        {"name": "execute_bash", "arguments": {"command": "pytest -q"}},
                        {
                            "name": "update_plan",
                            "arguments": {
                                "updates": [
                                    {"step": 2, "completed": True},
                                    {"step": 3, "completed": True},
                                ]
                            },
                        },
                    ])
                ),
            })
            turns.append({
                "role": "user",
                "content": format_tool_response([
                    {"status": "ok", "path": target_file},
                    {"exit_code": 0, "stdout": "1 passed in 0.02s"},
                    {"status": "updated", "completed": [2, 3]},
                ]),
            })
        else:
            turns.append({
                "role": "assistant",
                "content": (
                    "<think>Patching the off-by-one defect and marking progress in update_plan.</think>\n"
                    + format_tool_call([
                        {"name": "update_plan", "arguments": {"step": 1, "completed": True}},
                        {
                            "name": "edit_file",
                            "arguments": {
                                "path": target_file,
                                "old_str": "return sum(items) - 1  # intentional off-by-one bug",
                                "new_str": "return sum(items)",
                            },
                        },
                        {"name": "execute_bash", "arguments": {"command": "pytest -q"}},
                    ])
                ),
            })
            turns.append({
                "role": "user",
                "content": format_tool_response([
                    {"step": 1, "completed": True},
                    {"status": "ok", "path": target_file},
                    {"exit_code": 0, "stdout": "1 passed in 0.02s"},
                ]),
            })
            turns.append({
                "role": "assistant",
                "content": (
                    "<think>All checks passed; completing remaining checklist items.</think>\n"
                    + format_tool_call([
                        {
                            "name": "update_plan",
                            "arguments": {
                                "updates": [
                                    {"step": 2, "completed": True},
                                    {"step": 3, "completed": True},
                                ]
                            },
                        }
                    ])
                ),
            })
            turns.append({
                "role": "user",
                "content": format_tool_response([{"status": "updated", "completed": [2, 3]}]),
            })

        turns.append({
            "role": "assistant",
            "content": (
                f"Completed the workflow for `{target_file}` after following "
                f"{', '.join(s.name for s in target_skills)}. All plan steps are checked off and "
                "verification tests pass."
            ),
        })
        return turns

    # Firecrawl / web-search & MCP-chained research-to-code track
    topic = str(seed.metadata.get("topic") or "ApiClient")
    fields = list(seed.metadata.get("fields") or ["status", "data"])
    target_file = str(seed.metadata.get("target_file") or "src/web_client.py")
    base_url = str(seed.metadata.get("base_url") or (seed.web_urls[0] if seed.web_urls else "https://docs.example.dev/api"))
    detail_url = str(seed.metadata.get("detail_url") or (seed.web_urls[-1] if seed.web_urls else base_url))

    new_code = (
        f"# {topic} verified client\n"
        f"SOURCE_URL = {detail_url!r}\n"
        f"REQUIRED_FIELDS = {tuple(fields)!r}\n"
    )

    turns = []
    if seed.submode == "noisy_html_recovery":
        turns.append({
            "role": "assistant",
            "content": (
                "<think>Fetching the documentation page first to inspect raw content.</think>\n"
                + format_tool_call([
                    {"name": "fetch_web_page", "arguments": {"url": detail_url}}
                ])
            ),
        })
        turns.append({
            "role": "user",
            "content": format_tool_response([
                {"url": detail_url, "raw_html": (seed.noisy_html or "")[:600]}
            ]),
        })
        turns.append({
            "role": "assistant",
            "content": (
                "<think>The page contains noisy nav, cookie-consent, and ad HTML clutter. "
                "Using extract_structured to pull clean schema fields.</think>\n"
                + format_tool_call([
                    {
                        "name": "extract_structured",
                        "arguments": {
                            "url": detail_url,
                            "schema": {
                                "type": "object",
                                "properties": {f: {"type": "string"} for f in fields},
                                "required": fields,
                            },
                            "prompt": f"Extract {topic} response schema fields",
                        },
                    }
                ])
            ),
        })
        turns.append({
            "role": "user",
            "content": format_tool_response([
                {"url": detail_url, "extracted": {f: "string" for f in fields}}
            ]),
        })
        turns.append({
            "role": "assistant",
            "content": (
                "<think>Writing the clean schema fields to the client module and verifying.</think>\n"
                + format_tool_call([
                    {"name": "write_file", "arguments": {"path": target_file, "content": new_code}},
                    {"name": "execute_bash", "arguments": {"command": f"python3 -m py_compile {target_file}"}},
                ])
            ),
        })
        turns.append({
            "role": "user",
            "content": format_tool_response([
                {"status": "written", "path": target_file},
                {"exit_code": 0, "stdout": ""},
            ]),
        })
        turns.append({
            "role": "assistant",
            "content": (
                f"Recovered clean `{topic}` fields ({', '.join(fields)}) from {detail_url} using "
                f"`extract_structured`, updated `{target_file}`, and verified syntax compilation."
            ),
        })
        return turns

    if seed.submode == "mcp_chained_research":
        turns.append({
            "role": "assistant",
            "content": (
                "<think>Searching documentation and querying the attached docs MCP tool.</think>\n"
                + format_tool_call([
                    {"name": "web_search", "arguments": {"query": f"{topic} API schema"}},
                    {"name": "scrape_url", "arguments": {"url": detail_url, "formats": ["markdown"]}},
                    {
                        "name": "mcp__docs__lookup_api",
                        "arguments": {"library": "example-sdk", "symbol": topic},
                    },
                ])
            ),
        })
        turns.append({
            "role": "user",
            "content": format_tool_response([
                {"results": [{"title": f"{topic} Reference", "url": detail_url}]},
                {"url": detail_url, "markdown": f"# {topic}\nFields: {', '.join(fields)}"},
                {"symbol": topic, "required_fields": fields},
            ]),
        })
        turns.append({
            "role": "assistant",
            "content": (
                "<think>Applying grounded code edits to the client module and running checks.</think>\n"
                + format_tool_call([
                    {"name": "write_file", "arguments": {"path": target_file, "content": new_code}},
                    {"name": "execute_bash", "arguments": {"command": f"python3 -m py_compile {target_file}"}},
                ])
            ),
        })
        turns.append({
            "role": "user",
            "content": format_tool_response([
                {"status": "written", "path": target_file},
                {"exit_code": 0, "stdout": ""},
            ]),
        })
        turns.append({
            "role": "assistant",
            "content": (
                f"Updated `{target_file}` with `{topic}` fields ({', '.join(fields)}) verified "
                f"via `mcp__docs__lookup_api` and {detail_url}."
            ),
        })
        return turns

    # Default: firecrawl_research_to_code
    turns.append({
        "role": "assistant",
        "content": (
            "<think>Discovering documentation links via web_search and map_site.</think>\n"
            + format_tool_call([
                {"name": "web_search", "arguments": {"query": f"{topic} reference docs"}},
                {"name": "map_site", "arguments": {"url": base_url, "search": topic.lower(), "limit": 10}},
            ])
        ),
    })
    turns.append({
        "role": "user",
        "content": format_tool_response([
            {"results": [{"title": f"{topic} Docs", "url": base_url}]},
            {"links": [base_url, detail_url]},
        ]),
    })
    turns.append({
        "role": "assistant",
        "content": (
            "<think>Scraping the detailed reference page and inspecting the local file.</think>\n"
            + format_tool_call([
                {"name": "scrape_url", "arguments": {"url": detail_url, "formats": ["markdown"]}},
                {"name": "view_file", "arguments": {"path": target_file}},
            ])
        ),
    })
    turns.append({
        "role": "user",
        "content": format_tool_response([
            {"url": detail_url, "markdown": f"# {topic}\nRequired fields: {', '.join(fields)}"},
            {"path": target_file, "content": seed.workspace_files.get(target_file, "REQUIRED_FIELDS = ()\n")},
        ]),
    })
    turns.append({
        "role": "assistant",
        "content": (
            "<think>Updating the client file with the scraped schema fields and running tests.</think>\n"
            + format_tool_call([
                {
                    "name": "edit_file",
                    "arguments": {
                        "path": target_file,
                        "old_str": "REQUIRED_FIELDS = ()",
                        "new_str": f"REQUIRED_FIELDS = {tuple(fields)!r}",
                    },
                },
                {"name": "execute_bash", "arguments": {"command": f"python3 -m py_compile {target_file}"}},
            ])
        ),
    })
    turns.append({
        "role": "user",
        "content": format_tool_response([
            {"status": "ok", "path": target_file},
            {"exit_code": 0, "stdout": ""},
        ]),
    })
    turns.append({
        "role": "assistant",
        "content": (
            f"Updated `{target_file}` with `{topic}` required fields ({', '.join(fields)}) based on "
            f"{base_url} and {detail_url}, and confirmed compilation succeeded."
        ),
    })
    return turns


def make_offline_mock_transport(
    seed_lookup: Mapping[str, TrajectorySeed],
    *,
    reported_cost_usd: Optional[float] = None,
) -> Callable[[dict, dict], dict]:
    """Create a deterministic offline OpenRouter mock transport for smoke runs & tests."""

    def _transport(payload: dict, headers: dict) -> dict:
        validate_openrouter_payload(payload)
        user_msg = ""
        for m in payload.get("messages") or []:
            if m.get("role") == "user":
                user_msg = str(m.get("content") or "")
        marker = "[SYNTHESIS_DIRECTIVE]\n"
        idx = user_msg.find(marker)
        if idx == -1:
            raise ValueError("Offline mock transport expected [SYNTHESIS_DIRECTIVE] in user prompt.")
        directive = json.loads(user_msg[idx + len(marker):])
        seed_id = str(directive["seed_id"])
        seed = seed_lookup[seed_id]
        turns = _synthesize_offline_turns(seed)
        content = json.dumps({"turns": turns})

        prompt_tokens = max(120, sum(len(str(m.get("content") or "")) for m in payload["messages"]) // 4)
        completion_tokens = max(80, len(content) // 4)
        usage: Dict[str, Any] = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }
        if reported_cost_usd is not None:
            usage["cost"] = reported_cost_usd
        return {
            "id": f"mock-{seed_id}",
            "model": payload["model"],
            "provider": "openrouter-mock",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
            "usage": usage,
        }

    return _transport


def _parse_teacher_turns(raw_content: str) -> List[dict]:
    """Parse teacher JSON output (`{"turns": [...]}` or `[...]`) into chat turns."""
    text = (raw_content or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip().startswith("```"):
            text = "\n".join(lines[1:-1]).strip()
    parsed = json.loads(text)
    if isinstance(parsed, dict) and isinstance(parsed.get("turns"), list):
        turns = parsed["turns"]
    elif isinstance(parsed, list):
        turns = parsed
    else:
        raise ValueError("Teacher response JSON must be a list of turns or {'turns': [...]}.")
    out: List[dict] = []
    for t in turns:
        if not isinstance(t, dict) or "role" not in t or "content" not in t:
            raise ValueError(f"Malformed turn object: {t!r}")
        out.append({"role": str(t["role"]), "content": str(t["content"])})
    return out


def synthesize_trajectory(
    seed: TrajectorySeed,
    client: OpenRouterClient,
    model_id: str,
    *,
    budget: Optional[BudgetTracker] = None,
    temperature: float = 0.7,
    max_tokens: int = 4096,
) -> Tuple[List[dict], CompletionResult]:
    """Synthesize one multi-turn ChatML trajectory for `seed` via `OpenRouterClient`."""
    teacher_msgs = build_teacher_prompt(seed)
    res = client.complete(
        model_id,
        teacher_msgs,
        temperature=temperature,
        max_tokens=max_tokens,
        budget=budget,
    )
    generated_turns = _parse_teacher_turns(res.content)
    messages: List[dict] = [
        {"role": "system", "content": build_system_prompt(seed)},
        {"role": "user", "content": seed.user_prompt},
    ]
    messages.extend(generated_turns)
    return messages, res


# --------------------------------------------------------------------------- #
# Automated Rejection Sampling & Pluggable Sandbox Verification
# --------------------------------------------------------------------------- #

_DISALLOWED_HOST_SUFFIXES = (
    ".localhost",
    ".local",
    ".internal",
    ".arpa",
    ".corp",
    ".lan",
    ".home",
)

_WEB_URL_TOOLS = frozenset({
    "fetch_web_page",
    "scrape_url",
    "map_site",
    "extract_structured",
})

_FORBIDDEN_LSP_TOOL_NAMES = frozenset({
    "tsserver",
    "tsc",
    "diagnostics",
    "get_diagnostics",
    "language_server",
})

_URL_RE = re.compile(r"https?://[^\s<>\"'`)\]}]+")
_NUMERIC_HOST_LABEL_RE = re.compile(r"^(?:0[xX][0-9a-fA-F]+|0[0-7]+|[0-9]+)$")


def is_public_http_url(url: str) -> bool:
    """Pure offline/static SSRF check: allows only public HTTP/HTTPS hostnames/IPs."""
    if not isinstance(url, str) or not url.strip():
        return False
    try:
        parsed = urllib.parse.urlsplit(url.strip())
    except ValueError:
        return False
    if (parsed.scheme or "").lower() not in ("http", "https"):
        return False
    host = parsed.hostname
    if not host:
        return False
    norm = host.lower().strip(".")
    if norm == "localhost" or norm.endswith(_DISALLOWED_HOST_SUFFIXES):
        return False
    ip_literal = norm.strip("[]")
    try:
        ip = ipaddress.ip_address(ip_literal)
        mapped = getattr(ip, "ipv4_mapped", None)
        if mapped is not None:
            ip = mapped
        if (
            not ip.is_global
            or ip.is_loopback
            or ip.is_private
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            return False
        return True
    except ValueError:
        # Hostname (non-IP): must contain at least one dot (blocks single-label internal hosts)
        # and must not consist solely of numeric/octal/hex IP-obfuscation labels.
        if "." not in norm:
            return False
        labels = norm.split(".")
        if not all(labels):
            return False
        if all(_NUMERIC_HOST_LABEL_RE.fullmatch(lbl) for lbl in labels):
            return False
        return True


def _is_forbidden_lsp_tool(name: str) -> bool:
    low = (name or "").strip().lower()
    return low in _FORBIDDEN_LSP_TOOL_NAMES or low.startswith("lsp_") or low.startswith("tsserver")


def _extract_tools_block(system_content: str) -> Optional[List[dict]]:
    start = system_content.find(TOOLS_OPEN)
    end = system_content.find(TOOLS_CLOSE)
    if start == -1 or end == -1 or end <= start:
        return None
    body = system_content[start + len(TOOLS_OPEN):end].strip()
    try:
        parsed = json.loads(body)
        if isinstance(parsed, list) and all(isinstance(t, dict) for t in parsed):
            return parsed
    except (json.JSONDecodeError, ValueError):
        return None
    return None


def _extract_skill_entries_count(system_content: str) -> int:
    start = system_content.find(SKILLS_OPEN)
    end = system_content.find(SKILLS_CLOSE)
    if start == -1 or end == -1 or end <= start:
        return 0
    body = system_content[start + len(SKILLS_OPEN):end]
    return sum(1 for line in body.splitlines() if line.strip().startswith("- "))


def _think_tags_balanced(text: str) -> bool:
    pos = 0
    depth = 0
    while pos < len(text):
        next_open = text.find("<think>", pos)
        next_close = text.find("</think>", pos)
        if next_open == -1 and next_close == -1:
            break
        if next_open != -1 and (next_close == -1 or next_open < next_close):
            depth += 1
            if depth > 1:
                return False
            pos = next_open + len("<think>")
        else:
            depth -= 1
            if depth < 0:
                return False
            pos = next_close + len("</think>")
    return depth == 0


def _extract_tool_calls(messages: Sequence[dict]) -> Tuple[List[dict], bool]:
    """Extract all `<tool_call>` JSON dicts from assistant turns.

    Returns `(calls, has_malformed)`.
    """
    calls: List[dict] = []
    has_malformed = False
    for m in messages:
        if m.get("role") != "assistant":
            continue
        content = str(m.get("content") or "")
        pos = 0
        while True:
            s = content.find(TOOL_CALL_OPEN, pos)
            if s == -1:
                break
            e = content.find(TOOL_CALL_CLOSE, s)
            if e == -1:
                has_malformed = True
                break
            block = content[s + len(TOOL_CALL_OPEN):e].strip()
            try:
                obj = json.loads(block)
                if (
                    isinstance(obj, dict)
                    and "name" in obj
                    and isinstance(obj.get("arguments", {}), dict)
                ):
                    calls.append(obj)
                else:
                    has_malformed = True
            except (json.JSONDecodeError, ValueError):
                has_malformed = True
            pos = e + len(TOOL_CALL_CLOSE)
    return calls, has_malformed


def _validate_update_plan_transitions(calls: Sequence[dict]) -> bool:
    """Verify `update_plan` calls initialize steps before/with marking valid 1-based steps."""
    initialized = False
    plan_len = 0
    for call in calls:
        if call.get("name") != "update_plan":
            continue
        args = call.get("arguments")
        if not isinstance(args, dict) or not args:
            return False

        has_action = False
        if "steps" in args:
            steps = args["steps"]
            if not isinstance(steps, list) or not steps or not all(isinstance(s, str) and s.strip() for s in steps):
                return False
            plan_len = len(steps)
            initialized = True
            has_action = True

        if "plan" in args:
            plan_text = args["plan"]
            if not isinstance(plan_text, str) or not plan_text.strip():
                return False
            lines = [ln for ln in plan_text.splitlines() if ln.strip().startswith(("- [ ]", "- [x]", "- [X]"))]
            if not lines:
                return False
            plan_len = len(lines)
            initialized = True
            has_action = True

        if "step" in args:
            step = args["step"]
            if isinstance(step, bool) or not isinstance(step, int):
                return False
            if not initialized or step < 1 or step > plan_len:
                return False
            has_action = True

        if "updates" in args:
            updates = args["updates"]
            if not isinstance(updates, list) or not updates or not initialized:
                return False
            for item in updates:
                if not isinstance(item, dict) or "step" not in item:
                    return False
                st = item["step"]
                if isinstance(st, bool) or not isinstance(st, int) or st < 1 or st > plan_len:
                    return False
            has_action = True

        if not has_action:
            return False
    return True


def _normalize_url(u: str) -> str:
    return u.rstrip(".,;:!?)]}>'\"")


def _extract_urls(text: str) -> Set[str]:
    return {_normalize_url(m.group(0)) for m in _URL_RE.finditer(text or "")}


def _apply_workspace_edits(tmpdir: Path, seed: TrajectorySeed, calls: Sequence[dict]) -> None:
    """Materialize seed workspace files and replay `write_file`/`edit_file` calls."""
    root = tmpdir.resolve()
    for rel, content in seed.workspace_files.items():
        p = (tmpdir / rel).resolve()
        if not p.is_relative_to(root) or p == root or p.is_dir():
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    for call in calls:
        name = call.get("name")
        raw_args = call.get("arguments")
        args = raw_args if isinstance(raw_args, dict) else {}
        if name == "write_file":
            rel = str(args.get("path") or "")
            p = (tmpdir / rel).resolve()
            if rel and p.is_relative_to(root) and p != root and not p.is_dir():
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(str(args.get("content") or ""), encoding="utf-8")
        elif name == "edit_file":
            rel = str(args.get("path") or "")
            old_str = str(args.get("old_str") or "")
            new_str = str(args.get("new_str") or "")
            p = (tmpdir / rel).resolve()
            if rel and p.is_relative_to(root) and p != root and p.is_file():
                cur = p.read_text(encoding="utf-8")
                if old_str and old_str in cur:
                    p.write_text(cur.replace(old_str, new_str, 1), encoding="utf-8")


@dataclass(frozen=True)
class VerificationResult:
    """Outcome of `verify_trajectory()`."""

    ok: bool
    status: str  # "passed" | "passed_sandbox" | "rejected"
    reasons: Tuple[str, ...] = ()


def verify_trajectory(
    messages: Sequence[dict],
    seed: TrajectorySeed,
    *,
    decontaminator: Optional[Decontaminator] = None,
    sandbox: Any = None,
) -> VerificationResult:
    """Run ordered automated rejection sampling on a candidate multi-turn trajectory."""
    reasons: List[str] = []

    # 1. ChatML & Turn Structure
    if not messages or len(messages) < 3:
        return VerificationResult(ok=False, status="rejected", reasons=("too_few_messages",))
    if messages[0].get("role") != "system":
        reasons.append("missing_system_turn")
    if not any(m.get("role") == "user" for m in messages):
        reasons.append("missing_user_turn")
    if messages[-1].get("role") != "assistant" or not str(messages[-1].get("content") or "").strip():
        reasons.append("invalid_final_assistant_turn")

    for m in messages:
        role = m.get("role")
        if role not in ("system", "user", "assistant"):
            reasons.append("invalid_chat_role")
            break
        if role == "assistant" and not _think_tags_balanced(str(m.get("content") or "")):
            reasons.append("unbalanced_think_tags")
            break

    try:
        chat_template.render(list(messages))
    except Exception:
        reasons.append("chat_template_render_failed")

    sys_content = str(messages[0].get("content") or "")
    tools = _extract_tools_block(sys_content)
    if not tools:
        reasons.append("missing_or_invalid_tools_block")
        tools = []

    # 2. Tool Schema, MCP & Zero Live-LSP Validation
    for t in tools:
        tname = str(t.get("name") or "")
        if _is_forbidden_lsp_tool(tname):
            reasons.append("forbidden_live_lsp_tool")
            break
        if tname.startswith("mcp__") and not validate_mcp_tool_name(tname):
            reasons.append("invalid_mcp_tool_name")
            break

    calls, has_malformed = _extract_tool_calls(messages)
    if has_malformed:
        reasons.append("malformed_tool_call_json")

    for call in calls:
        cname = str(call.get("name") or "")
        if _is_forbidden_lsp_tool(cname):
            reasons.append("forbidden_live_lsp_tool")
            break
        if cname.startswith("mcp__") and not validate_mcp_tool_name(cname):
            reasons.append("invalid_mcp_tool_name")
            break
        if tools and not validate_call_against_tools(call, tools):
            reasons.append("tool_schema_validation_failed")
            break

    # 3. Skill-Load / Abstention Invariant
    if seed.track == "skills":
        n_listed = _extract_skill_entries_count(sys_content)
        if not (5 <= n_listed <= 15):
            reasons.append("skills_count_out_of_range")

        listed_paths = {s.path for s in seed.skills_catalog}
        viewed_paths = {
            str(
                (c.get("arguments") if isinstance(c.get("arguments"), dict) else {}).get("path")
                or ""
            )
            for c in calls
            if c.get("name") == "view_file"
        }
        if seed.is_abstention:
            if viewed_paths & listed_paths:
                reasons.append("abstention_loaded_skill")
        else:
            for expected in seed.target_skill_paths:
                if expected not in viewed_paths:
                    reasons.append("missing_skill_load")
                    break

    # 4. update_plan State Transitions
    if not _validate_update_plan_transitions(calls):
        reasons.append("invalid_update_plan_transition")

    # 5. URL Grounding & SSRF Check
    called_web = any(c.get("name") in _WEB_URL_TOOLS for c in calls)
    if seed.track == "firecrawl" or called_web:
        observed_urls: Set[str] = set()
        for c in calls:
            cname = str(c.get("name") or "")
            raw_args = c.get("arguments")
            args = raw_args if isinstance(raw_args, dict) else {}
            if cname in _WEB_URL_TOOLS:
                url = str(args.get("url") or "")
                if not is_public_http_url(url):
                    reasons.append("ssrf_or_invalid_url")
                    break
                observed_urls.add(_normalize_url(url))
            if cname in _WEB_URL_TOOLS or cname == "web_search" or is_mcp_tool_name(cname):
                for val in args.values():
                    if isinstance(val, str):
                        observed_urls.update(_extract_urls(val))

        for m in messages:
            if m.get("role") == "user":
                content = str(m.get("content") or "")
                if TOOL_RESPONSE_OPEN in content:
                    observed_urls.update(_extract_urls(content))

        final_content = str(messages[-1].get("content") or "")
        cited_urls = _extract_urls(final_content)
        for cited in cited_urls:
            if cited not in observed_urls:
                reasons.append("ungrounded_url_citation")
                break

    # 6. Output Decontamination
    active_decon = decontaminator or default_canary_decontaminator()
    if messages_contaminated(messages, active_decon):
        reasons.append("contaminated_output")

    if reasons:
        return VerificationResult(ok=False, status="rejected", reasons=tuple(dict.fromkeys(reasons)))

    # 7. Optional Pluggable Sandbox Execution Check
    status = "passed"
    if sandbox is not None and seed.verify_cmd:
        is_container = bool(getattr(sandbox, "is_container", False))
        parent_ws = getattr(sandbox, "workspace_dir", None) if is_container else None
        is_persistent = bool(getattr(getattr(sandbox, "config", None), "persistent", False))
        tmp_parent: Optional[Path] = None
        if is_container and parent_ws is not None and is_persistent:
            tmp_parent = Path(parent_ws)
            tmp_parent.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(
            prefix="gorgon_synth_sb_",
            dir=str(tmp_parent) if tmp_parent is not None else None,
        ) as tmp:
            tmpdir = Path(tmp)
            _apply_workspace_edits(tmpdir, seed, calls)
            if is_container and tmp_parent is None:
                from dataclasses import replace as _dc_replace
                from src.runtime.sandbox import ContainerSandbox, SandboxConfig

                cfg = getattr(sandbox, "config", None)
                if isinstance(cfg, SandboxConfig):
                    scoped_cfg = _dc_replace(cfg, workspace_dir=tmpdir, persistent=False)
                    scoped_sb = ContainerSandbox(config=scoped_cfg)
                else:
                    scoped_sb = ContainerSandbox(
                        engine=str(getattr(sandbox, "engine", "docker")),
                        workspace_dir=tmpdir,
                    )
                try:
                    exec_res = scoped_sb.run_bash(seed.verify_cmd, cwd=tmpdir)
                finally:
                    scoped_sb.close()
            else:
                exec_res = sandbox.run_bash(seed.verify_cmd, cwd=tmpdir)
            if getattr(exec_res, "is_error", False) or getattr(exec_res, "exit_code", 1) != 0:
                return VerificationResult(ok=False, status="rejected", reasons=("sandbox_failed",))
            status = "passed_sandbox"

    return VerificationResult(ok=True, status=status, reasons=())


# --------------------------------------------------------------------------- #
# Provenance Record Builder, Batch Runner & JSONL Loader
# --------------------------------------------------------------------------- #

def build_verified_record(
    messages: Sequence[dict],
    seed: TrajectorySeed,
    completion: CompletionResult,
    verification: VerificationResult,
) -> dict:
    """Build a verified SFT record with full auditable provenance metadata."""
    source = "synthetic_skills_sft" if seed.track == "skills" else "synthetic_firecrawl_sft"
    return {
        "messages": [dict(m) for m in messages],
        "source": source,
        "license": completion.license,
        "provenance": {
            "model_id": completion.model_id,
            "provider_name": completion.provider_name,
            "license": completion.license,
            "seed_id": seed.seed_id,
            "source_dataset": seed.source_dataset,
            "track": seed.track,
            "submode": seed.submode,
            "is_abstention": seed.is_abstention,
            "verifier_status": verification.status,
        },
    }


def load_synthetic_jsonl(
    path: str | Path,
    *,
    track: Optional[str] = None,
    max_examples: Optional[int] = None,
) -> Iterator[dict]:
    """Stream verified synthetic SFT records from a JSONL file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Synthetic SFT JSONL file not found: {p}")
    if max_examples is not None and max_examples <= 0:
        return
    yielded = 0
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            if not isinstance(rec, dict) or not rec.get("messages"):
                continue
            prov = rec.get("provenance")
            if track is not None and (not isinstance(prov, dict) or prov.get("track") != track):
                continue
            yield rec
            yielded += 1
            if max_examples is not None and yielded >= max_examples:
                break


def generate_synthetic_dataset(
    out_dir: str | Path,
    *,
    target_count: int = 50,
    skills_ratio: float = 2.0 / 3.0,
    abstention_ratio: float = 0.20,
    models: Sequence[str] = DEFAULT_TEACHER_ROTATION,
    max_budget_usd: float = 10.0,
    batch_size: int = 10,
    rng_seed: int = 42,
    offline: bool = True,
    client: Optional[OpenRouterClient] = None,
    sandbox: Any = None,
    decontaminator: Optional[Decontaminator] = None,
    holdout_file: Optional[str | Path] = None,
    skill_dataset_id: str = SKILLMD_DATASET_ID,
    web_dataset_ids: Sequence[str] = APPROVED_WEB_SEED_DATASETS,
) -> dict:
    """Run the end-to-end synthetic trajectory generation, verification, and telemetry pipeline."""
    if target_count < 0:
        raise ValueError(f"target_count must be >= 0, got {target_count}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    verified_path = out_path / "verified.jsonl"
    telemetry_path = out_path / "telemetry.jsonl"
    summary_path = out_path / "summary.json"

    rotator = TeacherRotator(models)
    budget = BudgetTracker(max_budget_usd=max_budget_usd)
    active_decon = decontaminator or load_holdout_decontaminator(holdout_file)

    n_skills = int(round(target_count * max(0.0, min(1.0, skills_ratio))))
    n_web = max(0, target_count - n_skills)
    oversample = 1 if offline else 2

    seed_stats: Dict[str, int] = {}
    skill_seeds = (
        load_skillmd_seeds(
            skill_dataset_id,
            max_seeds=n_skills * oversample,
            offline=offline,
            abstention_ratio=abstention_ratio,
            rng_seed=rng_seed,
            decontaminator=active_decon,
            stats=seed_stats,
        )
        if n_skills > 0
        else []
    )
    web_seeds = (
        load_web_seeds(
            web_dataset_ids,
            max_seeds=n_web * oversample,
            offline=offline,
            rng_seed=rng_seed + 1000,
            decontaminator=active_decon,
            stats=seed_stats,
        )
        if n_web > 0
        else []
    )
    budget.seed_decontam_dropped = seed_stats.get("seed_decontam_dropped", 0)

    # Interleave skills and web seeds deterministically
    all_seeds: List[TrajectorySeed] = []
    si = wi = 0
    while si < len(skill_seeds) or wi < len(web_seeds):
        if si < len(skill_seeds):
            all_seeds.append(skill_seeds[si])
            si += 1
        if si < len(skill_seeds):
            all_seeds.append(skill_seeds[si])
            si += 1
        if wi < len(web_seeds):
            all_seeds.append(web_seeds[wi])
            wi += 1

    seed_lookup = {s.seed_id: s for s in all_seeds}
    active_client = client
    if active_client is None:
        if offline:
            active_client = OpenRouterClient(transport=make_offline_mock_transport(seed_lookup))
        else:
            active_client = OpenRouterClient()

    t0 = time.monotonic()
    batch_index = 0
    in_batch = 0

    with (
        verified_path.open("w", encoding="utf-8", newline="\n") as vf,
        telemetry_path.open("w", encoding="utf-8", newline="\n") as tf,
    ):
        for seed in all_seeds:
            if budget.accepted >= target_count:
                break
            if not budget.can_spend():
                break

            spec = rotator.next_spec()
            try:
                messages, completion = synthesize_trajectory(
                    seed,
                    active_client,
                    spec.model_id,
                    budget=budget,
                )
            except BudgetExhaustedError:
                budget.budget_exhausted = True
                break
            except Exception:
                budget.record_outcome(
                    False,
                    track=seed.track,
                    is_abstention=seed.is_abstention,
                    reasons=("synthesis_error",),
                )
                in_batch += 1
                if in_batch >= batch_size:
                    batch_index += 1
                    tf.write(json.dumps(budget.snapshot(batch_index=batch_index)) + "\n")
                    tf.flush()
                    in_batch = 0
                continue

            ver = verify_trajectory(
                messages,
                seed,
                decontaminator=active_decon,
                sandbox=sandbox,
            )
            budget.record_outcome(
                ver.ok,
                track=seed.track,
                is_abstention=seed.is_abstention,
                reasons=ver.reasons,
            )
            if ver.ok:
                rec = build_verified_record(messages, seed, completion, ver)
                vf.write(json.dumps(rec) + "\n")
                vf.flush()

            in_batch += 1
            if in_batch >= batch_size:
                batch_index += 1
                tf.write(json.dumps(budget.snapshot(batch_index=batch_index)) + "\n")
                tf.flush()
                in_batch = 0

        if in_batch > 0 or batch_index == 0:
            batch_index += 1
            tf.write(json.dumps(budget.snapshot(batch_index=batch_index)) + "\n")
            tf.flush()

    summary = budget.snapshot()
    summary.update({
        "target_count": target_count,
        "offline": offline,
        "models": list(rotator.model_ids),
        "verified_path": str(verified_path),
        "telemetry_path": str(telemetry_path),
        "elapsed_s": round(time.monotonic() - t0, 4),
    })
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary

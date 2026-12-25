"""Central 2026 clean-license corpus registry and hard-exclusion enforcement (#469, #494).

Single source of truth for:
- Hard-excluded datasets (Claude-contaminated trajectories, commercial-model-distilled corpora,
  license-restricted/non-commercial splits, and eval-only held-out benchmarks).
- All-language Stack-v3 pretraining configuration (plus backward-compatible Stack-v2 constants).
- Stage A (Base Pretraining, ~85-88%) and Stage B (WSD Annealing, final 12-15%) curriculum blends.
- Canonical domain-to-uint8 ID mapping for `.domains` shard sidecars.

ABOVE THE SEAM — pure Python stdlib only, zero `mlx`/`torch` or heavy data dependencies
(guarded by `tests/test_import_guard.py`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Collection, Dict, FrozenSet, Mapping, Sequence, Tuple, Union


#: Canonical permissive SPDX license allowlist for row-level multi-repo filtering.
PERMISSIVE_SPDX_LICENSES: FrozenSet[str] = frozenset({
    "mit",
    "apache-2.0",
    "apache2.0",
    "apache 2.0",
    "apache",
    "apache-2.0-with-llvm-exception",
    "bsd",
    "bsd-2-clause",
    "bsd-3-clause",
    "isc",
    "unlicense",
    "0bsd",
    "cc0-1.0",
    "cc0",
    "cc-by-4.0",
    "cc-by-3.0",
    "cc-by",
    "odc-by",
    "odc-by-1.0",
    "zlib",
    "mpl-2.0",
    "wtfpl",
    "psfl",
    "artistic-2.0",
    "bsl-1.0",
    "mit-or-apache-2.0",
})


_SPDX_OP_SPLIT_RE = re.compile(r"\s+(?:and|or)\s+")


def _has_balanced_parens(text: str) -> bool:
    depth = 0
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _is_permissive_spdx_atom(raw: str) -> bool:
    atom = raw.strip().lower()
    if not atom or atom in ("noassertion", "unknown", "other", "none"):
        return False
    if atom in PERMISSIVE_SPDX_LICENSES:
        return True
    hyphenated = re.sub(r"\s+", "-", atom)
    return hyphenated in PERMISSIVE_SPDX_LICENSES


def _is_permissive_spdx_str(raw: str) -> bool:
    norm = raw.strip().lower()
    if not norm or norm in ("noassertion", "unknown", "other", "none"):
        return False
    if _is_permissive_spdx_atom(norm):
        return True
    if not _has_balanced_parens(norm):
        return False
    if "(" in norm or ")" in norm or _SPDX_OP_SPLIT_RE.search(norm):
        parts = _SPDX_OP_SPLIT_RE.split(norm)
        cleaned: list[str] = []
        for part in parts:
            atom = part.strip().strip("()").strip()
            if not atom or "(" in atom or ")" in atom:
                return False
            cleaned.append(atom)
        return bool(cleaned) and all(_is_permissive_spdx_atom(a) for a in cleaned)
    return False


def is_permissive_spdx(license_value: Union[str, Collection[str], None]) -> bool:
    """Return True iff `license_value` is a permissive SPDX license (or contains only permissive entries)."""
    if license_value is None:
        return False
    if isinstance(license_value, str):
        return _is_permissive_spdx_str(license_value)
    if not isinstance(license_value, (list, tuple, set, frozenset)):
        return False
    if not license_value:
        return False
    items: list[str] = []
    for v in license_value:
        if not isinstance(v, str):
            return False
        s = v.strip()
        if not s:
            return False
        items.append(s)
    return bool(items) and all(_is_permissive_spdx_str(item) for item in items)


def normalize_spdx_label(raw_lic: object) -> str:
    """Return a deterministic normalized SPDX label string from a validated license field."""
    if isinstance(raw_lic, (list, tuple)):
        for v in raw_lic:
            if isinstance(v, str) and v.strip():
                return v.strip().lower()
        return ""
    if isinstance(raw_lic, (set, frozenset)):
        cleaned = sorted(v.strip().lower() for v in raw_lic if isinstance(v, str) and v.strip())
        return cleaned[0] if cleaned else ""
    if isinstance(raw_lic, str):
        return raw_lic.strip().lower()
    return ""


#: Hard-excluded dataset identifiers (lowercased) mapped to exclusion category + reason.
#: Every corpus, SFT, tool, reasoning, DPO, and RLVR loader MUST call `assert_dataset_allowed()`
#: before downloading or iterating rows.
HARD_EXCLUDED_DATASETS: Mapping[str, Tuple[str, str]] = {
    # Claude-contaminated trajectory sets
    "swe-bench/swe-smith-trajectories": (
        "claude_contaminated",
        "contains Claude-generated agent trajectories",
    ),
    "swe-smith-trajectories": (
        "claude_contaminated",
        "contains Claude-generated agent trajectories",
    ),
    "swe-gym/swe-gym-trajectories": (
        "claude_contaminated",
        "contains Claude-generated agent trajectories",
    ),
    "swe-gym-trajectories": (
        "claude_contaminated",
        "contains Claude-generated agent trajectories",
    ),
    "nuprl/agentpack": (
        "claude_contaminated",
        "contains PRs and edits co-authored by Claude Code, Cursor Agent, and OpenAI Codex",
    ),
    "agentpack": (
        "claude_contaminated",
        "contains PRs and edits co-authored by Claude Code, Cursor Agent, and OpenAI Codex",
    ),
    "salt-nlp/swe-chat": (
        "claude_contaminated",
        "contains Claude Code / Codex / Gemini CLI trajectories",
    ),
    "swe-chat": (
        "claude_contaminated",
        "contains Claude Code / Codex / Gemini CLI trajectories",
    ),
    "r2e-gym/r2e-gym-trajectories": (
        "claude_contaminated",
        "contains Claude-generated agent trajectories",
    ),
    "r2e-gym-trajectories": (
        "claude_contaminated",
        "contains Claude-generated agent trajectories",
    ),
    "r2e-gym": (
        "claude_contaminated",
        "R2E-Gym trajectories and SWE-GEN problem statements are Claude/LLM-contaminated",
    ),
    # License-restricted / non-commercial splits
    "allenai/llama-3.1-tulu-3-8b-preference-mixture": (
        "license_restricted",
        "Llama 3.1 Community License restricted",
    ),
    "llama-3.1-tulu-3-8b-preference-mixture": (
        "license_restricted",
        "Llama 3.1 Community License restricted",
    ),
    "allenai/tulu-3-sft-mixture": (
        "license_restricted",
        "contains non-commercial / unverified sub-splits",
    ),
    "tulu-3-sft-mixture": (
        "license_restricted",
        "contains non-commercial / unverified sub-splits",
    ),
    "facebook/natural_reasoning": (
        "license_restricted",
        "CC-BY-NC-4.0 non-commercial license",
    ),
    "natural_reasoning": (
        "license_restricted",
        "CC-BY-NC-4.0 non-commercial license",
    ),
    "logiqa2": (
        "license_restricted",
        "CC-BY-NC-SA-4.0 non-commercial license",
    ),
    "logiqa 2.0": (
        "license_restricted",
        "CC-BY-NC-SA-4.0 non-commercial license",
    ),
    "logiqa-2.0": (
        "license_restricted",
        "CC-BY-NC-SA-4.0 non-commercial license",
    ),
    "nvidia/nemotron-cc-v2": (
        "license_restricted",
        "gated training-only terms",
    ),
    "nemotron-cc-v2": (
        "license_restricted",
        "gated training-only terms",
    ),
    "nvidia/nemotron-cc-math-v1": (
        "license_restricted",
        "gated training-only terms",
    ),
    "nemotron-cc-math-v1": (
        "license_restricted",
        "gated training-only terms",
    ),
    "salesforce/apigen-mt-5k": (
        "license_restricted",
        "CC-BY-NC-4.0 non-commercial license",
    ),
    "apigen-mt-5k": (
        "license_restricted",
        "CC-BY-NC-4.0 non-commercial license",
    ),
    "nvidia/nemotron-pretraining-code-v2": (
        "license_restricted",
        "gated/restricted pretraining code terms",
    ),
    "nemotron-pretraining-code-v2": (
        "license_restricted",
        "gated/restricted pretraining code terms",
    ),
    "nvidia/nemotron-pretraining-code-v3": (
        "license_restricted",
        "gated/restricted pretraining code terms",
    ),
    "nemotron-pretraining-code-v3": (
        "license_restricted",
        "gated/restricted pretraining code terms",
    ),
    "nvidia/nemotron-aiq-agentic-safety-dataset": (
        "license_restricted",
        "safety eval/restricted dataset",
    ),
    "nemotron-aiq-agentic-safety-dataset": (
        "license_restricted",
        "safety eval/restricted dataset",
    ),
    # Eval-only held-out benchmarks (never train on these)
    "benchflow/skillsbench": (
        "eval_only",
        "held-out SkillsBench evaluation benchmark",
    ),
    "skillsbench": (
        "eval_only",
        "held-out SkillsBench evaluation benchmark",
    ),
    "benchflow/skillsbench-data": (
        "eval_only",
        "held-out SkillsBench evaluation data",
    ),
    "skillsbench-data": (
        "eval_only",
        "held-out SkillsBench evaluation data",
    ),
    "scaleai/mcp-atlas": (
        "eval_only",
        "held-out ScaleAI MCP-Atlas evaluation benchmark",
    ),
    "mcp-atlas": (
        "eval_only",
        "held-out ScaleAI MCP-Atlas evaluation benchmark",
    ),
    "salesforce/mcp-universe": (
        "eval_only",
        "held-out MCP-Universe evaluation benchmark",
    ),
    "mcp-universe": (
        "eval_only",
        "held-out MCP-Universe evaluation benchmark",
    ),
    "firecrawl/scrape-content-dataset-v1": (
        "eval_only",
        "held-out Firecrawl scrape-content-v1 evaluation benchmark",
    ),
    "scrape-content-dataset-v1": (
        "eval_only",
        "held-out Firecrawl scrape-content-v1 evaluation benchmark",
    ),
    "bytedance-seed/multi-swe-bench": (
        "eval_only",
        "held-out Multi-SWE-bench evaluation benchmark (use Multi-SWE-RL for training)",
    ),
    "multi-swe-bench": (
        "eval_only",
        "held-out Multi-SWE-bench evaluation benchmark (use Multi-SWE-RL for training)",
    ),
    "westenfelder/nl2sh-alfa:test": (
        "eval_only",
        "held-out 600-row NL2SH-ALFA CLI evaluation test split (train split only for Stage 4.1 SFT)",
    ),
    "westenfelder/nl2sh-alfa/test": (
        "eval_only",
        "held-out 600-row NL2SH-ALFA CLI evaluation test split (train split only for Stage 4.1 SFT)",
    ),
    "nl2sh-alfa:test": (
        "eval_only",
        "held-out 600-row NL2SH-ALFA CLI evaluation test split (train split only for Stage 4.1 SFT)",
    ),
    "nl2sh-alfa/test": (
        "eval_only",
        "held-out 600-row NL2SH-ALFA CLI evaluation test split (train split only for Stage 4.1 SFT)",
    ),
    "nl2sh_alfa:test": (
        "eval_only",
        "held-out 600-row NL2SH-ALFA CLI evaluation test split (train split only for Stage 4.1 SFT)",
    ),
    "nl2sh_alfa/test": (
        "eval_only",
        "held-out 600-row NL2SH-ALFA CLI evaluation test split (train split only for Stage 4.1 SFT)",
    ),
    "nl2sh_alfa_test": (
        "eval_only",
        "held-out 600-row NL2SH-ALFA CLI evaluation test split (train split only for Stage 4.1 SFT)",
    ),
    "nl2sh-alfa-test": (
        "eval_only",
        "held-out 600-row NL2SH-ALFA CLI evaluation test split (train split only for Stage 4.1 SFT)",
    ),
    # Commercial-model-distilled corpora
    "anthropic/hh-rlhf": (
        "commercial_distilled",
        "contains Anthropic commercial-model responses despite MIT license",
    ),
    "hh-rlhf": (
        "commercial_distilled",
        "contains Anthropic commercial-model responses despite MIT license",
    ),
    "huggingfaceh4/ultrachat_200k": (
        "commercial_distilled",
        "distilled from commercial models (GPT-3.5-Turbo)",
    ),
    "ultrachat_200k": (
        "commercial_distilled",
        "distilled from commercial models (GPT-3.5-Turbo)",
    ),
    "ultrachat": (
        "commercial_distilled",
        "distilled from commercial models (GPT-3.5-Turbo)",
    ),
    "glaiveai/glaive-function-calling-v2": (
        "commercial_distilled",
        "distilled from commercial models",
    ),
    "glaive-function-calling-v2": (
        "commercial_distilled",
        "distilled from commercial models",
    ),
    "glaive": (
        "commercial_distilled",
        "distilled from commercial models",
    ),
}

#: Canonical alias for `HARD_EXCLUDED_DATASETS`.
FORBIDDEN_DATASETS: Mapping[str, Tuple[str, str]] = HARD_EXCLUDED_DATASETS

#: Canonical eval-only agentic benchmark dataset identifiers that must remain hard-excluded.
AGENTIC_EVAL_ONLY_DATASETS: Tuple[str, ...] = (
    "ScaleAI/MCP-Atlas",
    "Salesforce/MCP-Universe",
    "benchflow/skillsbench",
    "benchflow/skillsbench-data",
    "firecrawl/scrape-content-dataset-v1",
    "westenfelder/NL2SH-ALFA:test",
)

#: Datasets whose train split is approved for training, while specific eval splits are hard-excluded.
HELD_OUT_EVAL_SPLITS: Mapping[str, Tuple[str, ...]] = {
    "westenfelder/nl2sh-alfa": ("test",),
    "nl2sh-alfa": ("test",),
    "nl2sh_alfa": ("test",),
}

#: Substring markers that always indicate a forbidden dataset.
_FORBIDDEN_SUBSTRINGS: Tuple[Tuple[str, str, str], ...] = (
    ("swe-smith-trajectories", "claude_contaminated", "contains Claude-generated agent trajectories"),
    ("swe-gym-trajectories", "claude_contaminated", "SWE-Gym trajectories are Claude-contaminated"),
    ("r2e-gym", "claude_contaminated", "R2E-Gym trajectories and SWE-GEN problem statements are Claude/LLM-contaminated"),
    ("nuprl/agentpack", "claude_contaminated", "contains PRs and edits co-authored by Claude Code, Cursor Agent, and OpenAI Codex"),
    ("salt-nlp/swe-chat", "claude_contaminated", "contains Claude Code / Codex / Gemini CLI trajectories"),
    ("llama-3.1-tulu-3", "license_restricted", "Llama 3.1 Community License restricted"),
    ("tulu-3-sft-mixture", "license_restricted", "contains non-commercial / unverified sub-splits"),
    ("natural_reasoning", "license_restricted", "CC-BY-NC-4.0 non-commercial license"),
    ("logiqa 2.0", "license_restricted", "CC-BY-NC-SA-4.0 non-commercial license"),
    ("logiqa-2.0", "license_restricted", "CC-BY-NC-SA-4.0 non-commercial license"),
    ("nemotron-cc-v2", "license_restricted", "gated training-only terms"),
    ("nemotron-cc-math-v1", "license_restricted", "gated training-only terms"),
    ("apigen-mt-5k", "license_restricted", "CC-BY-NC-4.0 non-commercial license"),
    ("nemotron-pretraining-code-v2", "license_restricted", "gated/restricted pretraining code terms"),
    ("nemotron-pretraining-code-v3", "license_restricted", "gated/restricted pretraining code terms"),
    ("nemotron-aiq-agentic-safety-dataset", "license_restricted", "safety eval/restricted dataset"),
    ("skillsbench", "eval_only", "held-out SkillsBench evaluation benchmark"),
    ("mcp-atlas", "eval_only", "held-out ScaleAI MCP-Atlas evaluation benchmark"),
    ("mcp-universe", "eval_only", "held-out MCP-Universe evaluation benchmark"),
    ("scrape-content-dataset-v1", "eval_only", "held-out Firecrawl scrape-content-v1 evaluation benchmark"),
    ("multi-swe-bench", "eval_only", "held-out Multi-SWE-bench evaluation benchmark (use Multi-SWE-RL for training)"),
    ("multi_swe_bench", "eval_only", "held-out Multi-SWE-bench evaluation benchmark (use Multi-SWE-RL for training)"),
    ("nl2sh-alfa:test", "eval_only", "held-out 600-row NL2SH-ALFA CLI evaluation test split"),
    ("nl2sh-alfa/test", "eval_only", "held-out 600-row NL2SH-ALFA CLI evaluation test split"),
    ("nl2sh_alfa:test", "eval_only", "held-out 600-row NL2SH-ALFA CLI evaluation test split"),
    ("nl2sh_alfa/test", "eval_only", "held-out 600-row NL2SH-ALFA CLI evaluation test split"),
    ("nl2sh_alfa_test", "eval_only", "held-out 600-row NL2SH-ALFA CLI evaluation test split"),
    ("nl2sh-alfa-test", "eval_only", "held-out 600-row NL2SH-ALFA CLI evaluation test split"),
    ("ultrachat_200k", "commercial_distilled", "distilled from commercial models (GPT-3.5-Turbo)"),
    ("glaive-function-calling-v2", "commercial_distilled", "distilled from commercial models"),
    ("hh-rlhf", "commercial_distilled", "contains Anthropic commercial-model responses despite MIT license"),
    ("hh_rlhf", "commercial_distilled", "contains Anthropic commercial-model responses despite MIT license"),
)


def _check_held_out_split(norm_ds: str, norm_split: str) -> Tuple[str, str] | None:
    """Return `(category, reason)` if `norm_split` references a held-out eval split for `norm_ds`."""
    blocked_splits = HELD_OUT_EVAL_SPLITS.get(norm_ds, ())
    if not blocked_splits or not norm_split:
        return None
    tokens = re.findall(r"[a-z0-9]+", norm_split)
    for b in blocked_splits:
        if norm_split == b or b in tokens:
            return (
                "eval_only",
                f"split {b!r} is reserved for held-out evaluation",
            )
    return None


def check_dataset_exclusion(dataset_id: str) -> Tuple[str, str] | None:
    """Return `(category, reason)` if `dataset_id` is hard-excluded, else `None`."""
    norm = (dataset_id or "").strip().lower()
    if not norm:
        return None
    if norm in HARD_EXCLUDED_DATASETS:
        return HARD_EXCLUDED_DATASETS[norm]
    for needle, category, reason in _FORBIDDEN_SUBSTRINGS:
        if needle in norm:
            return (category, reason)
    if ":" in norm:
        ds_part, split_part = norm.split(":", 1)
        hit = _check_held_out_split(ds_part.strip(), split_part.strip())
        if hit is not None:
            return hit
    return None


def assert_dataset_allowed(dataset_id: str) -> None:
    """Raise `ValueError` if `dataset_id` is on the hard-exclusion list."""
    hit = check_dataset_exclusion(dataset_id)
    if hit is not None:
        category, reason = hit
        raise ValueError(
            f"Dataset {dataset_id!r} is hard-excluded ({category}): {reason}"
        )


def assert_dataset_split_allowed(dataset_id: str, split: str | None = None) -> None:
    """Raise `ValueError` if `dataset_id` or its requested `split` is hard-excluded."""
    assert_dataset_allowed(dataset_id)
    if split is None:
        return
    if not isinstance(split, str):
        raise ValueError(f"Dataset {dataset_id!r} split must be a string, got {type(split).__name__}")
    norm_ds = (dataset_id or "").strip().lower()
    norm_split = split.strip().lower()
    if not norm_split:
        return
    assert_dataset_allowed(f"{norm_ds}:{norm_split}")
    hit = _check_held_out_split(norm_ds, norm_split)
    if hit is not None:
        category, reason = hit
        raise ValueError(
            f"Dataset {dataset_id!r} split {split!r} is hard-excluded ({category}): {reason}"
        )


#: Multi-language Stack-v2 configs: (HF config / directory name, normalized Record.lang).
STACK_V2_LANGUAGES: Tuple[Tuple[str, str], ...] = (
    ("TypeScript", "typescript"),
    ("Python", "python"),
    ("Rust", "rust"),
    ("Go", "go"),
    ("Java", "java"),
    ("C++", "cpp"),
    ("SQL", "sql"),
    ("Bash", "bash"),
)

STACK_V2_CONFIG_TO_LANG: Dict[str, str] = dict(STACK_V2_LANGUAGES)

#: All 15 language configs on `HuggingFaceTB/stack-edu`.
STACK_EDU_LANGUAGES: Tuple[str, ...] = (
    "Python",
    "TypeScript",
    "JavaScript",
    "Rust",
    "Go",
    "Cpp",
    "C",
    "Java",
    "CSharp",
    "Shell",
    "SQL",
    "Markdown",
    "PHP",
    "Ruby",
    "Swift",
)

#: Canonical uint8 domain IDs written into `.domains` shard sidecars and `manifest.json`.
DOMAIN_IDS: Dict[str, int] = {
    "unknown": 0,
    "code": 1,
    "code_docs": 2,
    "web_prose": 3,
    "math_reasoning": 4,
    "sft_qa": 5,
    "official_docs": 6,
}

#: Reverse lookup from uint8 ID to domain name.
ID_TO_DOMAIN: Dict[int, str] = {v: k for k, v in DOMAIN_IDS.items()}


def domain_id_for(domain: str | int | None, *, is_code: bool = False) -> int:
    """Normalize a domain name or integer to its canonical uint8 ID (0..255).

    When ``is_code=True``, any non-empty language or source tag that does not
    explicitly name another canonical domain maps to ``DOMAIN_IDS["code"]`` so
    all-language code corpora (e.g. Zig, Elixir, Haskell, OCaml) are supported
    without a static language allowlist.
    """
    if domain is None:
        return DOMAIN_IDS["code"] if is_code else DOMAIN_IDS["unknown"]
    if isinstance(domain, int):
        if 0 <= domain <= 255:
            return domain
        raise ValueError(f"domain id out of uint8 range [0, 255]: {domain}")
    key = str(domain).strip().lower()
    if key in DOMAIN_IDS:
        return DOMAIN_IDS[key]
    # Map common source/lang aliases to canonical domain buckets.
    if key in (
        "typescript",
        "python",
        "rust",
        "go",
        "java",
        "cpp",
        "c++",
        "sql",
        "bash",
        "stack-v2",
        "stack-v3",
        "stack-v3-train",
        "stack-edu",
        "commitpack",
        "commitpackft",
    ):
        return DOMAIN_IDS["code"]
    if key in ("fineweb", "fineweb-edu", "finepdfs", "finepdfs-edu", "finewiki", "essential-web", "dolma3", "en", "prose"):
        return DOMAIN_IDS["web_prose"]
    if key in ("finemath", "megamath", "math", "logic", "folio", "proofwriter", "musr", "reasoning"):
        return DOMAIN_IDS["math_reasoning"]
    if key in ("docs", "architecture", "stackexchange", "peps", "irc", "skillmd", "skillmd-138k", "stack-github-issues"):
        return DOMAIN_IDS["code_docs"]
    if key in ("sft", "qa", "instruct", "opencodeinstruct", "smoltalk2", "dolci"):
        return DOMAIN_IDS["sft_qa"]
    if is_code and key:
        return DOMAIN_IDS["code"]
    return DOMAIN_IDS["unknown"]


@dataclass(frozen=True)
class SourceSpec:
    """Declarative specification for one clean-license corpus source."""

    name: str
    dataset: str
    license: str
    domain: str
    slice_name: str
    weight: float
    subset: str | None = None
    split: str = "train"
    is_code: bool = False
    data_files: Union[str, Tuple[str, ...], None] = None
    subsets: Tuple[str, ...] | None = None
    splits: Tuple[str, ...] | None = None


#: Verified latest Common Crawl snapshot on `HuggingFaceFW/fineweb`.
FINEWEB_DEFAULT_SNAPSHOT: str = "CC-MAIN-2025-26"

#: Stage A — Base Pretraining (~85-88% of tokens).
#: Slice weights sum to 1.0:
#:   filtered_repo_code (0.45) + code_web_docs (0.10) + recent_web_prose (0.28) + math_logic (0.17)
BASE_PRETRAIN_SLICE_WEIGHTS: Dict[str, float] = {
    "filtered_repo_code": 0.45,
    "code_web_docs": 0.10,
    "recent_web_prose": 0.28,
    "math_logic": 0.17,
}

BASE_PRETRAIN_BLEND: Tuple[SourceSpec, ...] = (
    # Filtered & Repo Code (45%) — full-dataset all-language permissive-filtered Stack v3
    SourceSpec(
        "stack-edu",
        "HuggingFaceTB/stack-edu",
        "odc-by",
        "code",
        "filtered_repo_code",
        0.22,
        is_code=True,
        subsets=STACK_EDU_LANGUAGES,
    ),
    SourceSpec("stack-v3-train", "HuggingFaceCode/stack-v3-train", "odc-by", "code", "filtered_repo_code", 0.18, is_code=True),
    SourceSpec("common-pile-stackv2-edu", "common-pile/stackv2_edu_filtered", "odc-by", "code", "filtered_repo_code", 0.05, is_code=True),
    # Code Web, Docs & Architecture (10%)
    SourceSpec("opc-fineweb-code", "OpenCoder-LLM/opc-fineweb-code-corpus", "odc-by", "code_docs", "code_web_docs", 0.03, is_code=False),
    SourceSpec("common-pile-stackexchange", "common-pile/stackexchange_filtered", "cc-by-sa-4.0", "code_docs", "code_web_docs", 0.01, is_code=False),
    SourceSpec("common-pile-peps", "common-pile/python_enhancement_proposals_filtered", "cc0-1.0", "code_docs", "code_web_docs", 0.01, is_code=False),
    SourceSpec("common-pile-ubuntu-irc", "common-pile/ubuntu_irc", "cc-by-sa-4.0", "code_docs", "code_web_docs", 0.01, is_code=False),
    SourceSpec("official-docs", "upstream/official-docs", "per-source", "official_docs", "code_web_docs", 0.02, is_code=False),
    SourceSpec("stack-github-issues", "bigcode/the-stack-github-issues", "per-source", "code_docs", "code_web_docs", 0.02, is_code=False),
    # Recent Web & English Prose (28%)
    SourceSpec("fineweb-v1.4", "HuggingFaceFW/fineweb", "odc-by", "web_prose", "recent_web_prose", 0.06, subset=FINEWEB_DEFAULT_SNAPSHOT),
    SourceSpec("fineweb-edu", "HuggingFaceFW/fineweb-edu", "odc-by", "web_prose", "recent_web_prose", 0.05),
    SourceSpec("finepdfs-edu", "HuggingFaceFW/finepdfs-edu", "odc-by", "web_prose", "recent_web_prose", 0.04, subset="finepdfs_edu_100BT"),
    SourceSpec(
        "essential-web",
        "EssentialAI/essential-web-v1.0",
        "odc-by",
        "web_prose",
        "recent_web_prose",
        0.05,
        data_files="data/crawl=CC-MAIN-2024-38/*.parquet",
    ),
    SourceSpec("finewiki", "HuggingFaceFW/finewiki", "odc-by", "web_prose", "recent_web_prose", 0.02),
    SourceSpec(
        "dolma3",
        "allenai/dolma3_mix-6T-1025",
        "odc-by",
        "web_prose",
        "recent_web_prose",
        0.04,
        data_files="data/common_crawl-education_and_jobs-0015/*.jsonl.zst",
    ),
    SourceSpec("common-pile-comma", "common-pile/comma_v0.1_training_dataset", "odc-by", "web_prose", "recent_web_prose", 0.02),
    # Math, Logic & English Reasoning (17%)
    SourceSpec("finemath", "HuggingFaceTB/finemath", "odc-by", "math_reasoning", "math_logic", 0.06, subset="finemath-3plus"),
    SourceSpec(
        "megamath",
        "LLM360/MegaMath",
        "odc-by",
        "math_reasoning",
        "math_logic",
        0.05,
        data_files="megamath-web-pro/*.parquet",
    ),
    SourceSpec("cosmopedia-v2", "HuggingFaceTB/cosmopedia-v2", "apache-2.0", "math_reasoning", "math_logic", 0.03, subset="cosmopedia-v2"),
    SourceSpec("folio", "yale-nlp/FOLIO", "mit", "math_reasoning", "math_logic", 0.01),
    SourceSpec("proofwriter", "tasksource/proofwriter", "cc-by-4.0", "math_reasoning", "math_logic", 0.01),
    SourceSpec(
        "musr",
        "TAUR-Lab/MuSR",
        "cc-by-4.0",
        "math_reasoning",
        "math_logic",
        0.01,
        split="murder_mysteries",
        splits=("murder_mysteries", "object_placements", "team_allocation"),
    ),
)

#: Stage B — WSD Mid-Training / Annealing (final 12-15% of tokens).
#: Slice weights sum to 1.0:
#:   anneal_code (0.45) + anneal_web_anchor (0.20) + anneal_math_reasoning (0.20) + anneal_sft_qa (0.15)
WSD_ANNEAL_SLICE_WEIGHTS: Dict[str, float] = {
    "anneal_code": 0.45,
    "anneal_web_anchor": 0.20,
    "anneal_math_reasoning": 0.20,
    "anneal_sft_qa": 0.15,
}

WSD_ANNEAL_BLEND: Tuple[SourceSpec, ...] = (
    # Top-tier repo-DAG packed code + permissive CommitPackFT diffs & SkillMD docs (45%)
    SourceSpec(
        "stack-edu-anneal",
        "HuggingFaceTB/stack-edu",
        "odc-by",
        "code",
        "anneal_code",
        0.20,
        is_code=True,
        subsets=STACK_EDU_LANGUAGES,
    ),
    SourceSpec("official-docs-anneal", "upstream/official-docs", "per-source", "official_docs", "anneal_code", 0.08, is_code=False),
    SourceSpec(
        "opc-annealing",
        "OpenCoder-LLM/opc-annealing-corpus",
        "odc-by",
        "code",
        "anneal_code",
        0.10,
        subset="synthetic_code_snippet",
        is_code=True,
        subsets=("synthetic_code_snippet", "synthetic_qa", "algorithmic_corpus"),
    ),
    SourceSpec("skillmd-138k", "FayeZC/SkillMD-138K", "cc-by-4.0", "code_docs", "anneal_code", 0.03, is_code=False),
    SourceSpec("commitpackft", "bigcode/commitpackft", "mit", "code", "anneal_code", 0.04, is_code=True),
    # High-purity web & docs forgetting anchor (20%)
    SourceSpec("fineweb-edu-anneal", "HuggingFaceFW/fineweb-edu", "odc-by", "web_prose", "anneal_web_anchor", 0.08),
    SourceSpec("finewiki-anneal", "HuggingFaceFW/finewiki", "odc-by", "web_prose", "anneal_web_anchor", 0.06),
    SourceSpec(
        "essential-web-stem",
        "EssentialAI/essential-web-v1.0",
        "odc-by",
        "web_prose",
        "anneal_web_anchor",
        0.06,
        data_files="data/crawl=CC-MAIN-2024-38/*.parquet",
    ),
    # FineMath-4+ + open non-Claude reasoning traces (20%)
    SourceSpec("finemath-4plus", "HuggingFaceTB/finemath", "odc-by", "math_reasoning", "anneal_math_reasoning", 0.08, subset="finemath-4plus"),
    SourceSpec("openr1-math-220k", "open-r1/OpenR1-Math-220k", "apache-2.0", "math_reasoning", "anneal_math_reasoning", 0.06),
    SourceSpec("openthoughts3", "open-thoughts/OpenThoughts3-1.2M", "apache-2.0", "math_reasoning", "anneal_math_reasoning", 0.06),
    # Clean QA & code instruction formatting (15%)
    SourceSpec("opencodeinstruct", "nvidia/OpenCodeInstruct", "cc-by-4.0", "sft_qa", "anneal_sft_qa", 0.06),
    SourceSpec(
        "smoltalk2-qwen",
        "HuggingFaceTB/smoltalk2",
        "apache-2.0",
        "sft_qa",
        "anneal_sft_qa",
        0.05,
        subset="SFT",
        split="smoltalk_everyday_convs_reasoning_Qwen3_32B_think",
    ),
    SourceSpec("dolci-instruct-sft", "allenai/Dolci-Instruct-SFT", "odc-by", "sft_qa", "anneal_sft_qa", 0.04),
)

#: Approved direct upstream official documentation sources (2026 snapshots).
UPSTREAM_OFFICIAL_DOCS: Tuple[Tuple[str, str, str], ...] = (
    ("typescript-website", "https://github.com/microsoft/TypeScript-Website", "cc-by-4.0"),
    ("mdn-content", "https://github.com/mdn/content", "cc-by-sa-4.0"),
    ("rust-book", "https://github.com/rust-lang/book", "mit-or-apache-2.0"),
    ("cargo-book", "https://github.com/rust-lang/cargo", "mit-or-apache-2.0"),
    ("kubernetes-website", "https://github.com/kubernetes/website", "cc-by-4.0"),
    ("python-docs", "https://github.com/python/cpython", "psfl"),
    ("rfcs", "https://www.rfc-editor.org", "ietf-trust"),
    ("mcp-spec", "https://github.com/modelcontextprotocol/modelcontextprotocol", "mit"),
    ("agent-skills-spec", "https://github.com/agentskills/agentskills", "apache-2.0"),
    ("firecrawl-docs", "https://github.com/mendableai/firecrawl-docs", "mit"),
    ("nodejs-docs", "https://github.com/nodejs/node", "mit"),
    ("nextjs-docs", "https://github.com/vercel/next.js", "mit"),
    ("docker-docs", "https://github.com/docker/docs", "apache-2.0"),
    ("llvm-docs", "https://github.com/llvm/llvm-project", "apache-2.0-with-llvm-exception"),
)

#: Programmatic per-source license lookup for `UPSTREAM_OFFICIAL_DOCS`.
UPSTREAM_OFFICIAL_DOCS_LICENSES: Dict[str, str] = {
    name: lic for name, _url, lic in UPSTREAM_OFFICIAL_DOCS
}


#: Approved Stage 4.1 SFT clean-license dataset specifications (#603).
NL2SH_ALFA_TRAIN_SPEC = SourceSpec(
    name="nl2sh_alfa",
    dataset="westenfelder/NL2SH-ALFA",
    license="mit",
    domain="sft_cli",
    slice_name="stage4_sft_cli",
    weight=1.0,
    split="train",
    is_code=True,
)

STAGE4_APPROVED_SFT_SPECS: Tuple[SourceSpec, ...] = (
    NL2SH_ALFA_TRAIN_SPEC,
)


def validate_blend_specs(specs: Sequence[SourceSpec]) -> None:
    """Validate that every source in a blend passes hard-exclusion and weights sum to ~1.0."""
    for spec in specs:
        assert_dataset_split_allowed(spec.dataset, spec.split)
        for sp in spec.splits or ():
            assert_dataset_split_allowed(spec.dataset, sp)
        if spec.weight <= 0:
            raise ValueError(f"Blend source {spec.name!r} has non-positive weight {spec.weight}")
    total = sum(s.weight for s in specs)
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Blend weights must sum to 1.0, got {total:.6f}")

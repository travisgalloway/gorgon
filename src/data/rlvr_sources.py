"""Clean-license 2026 verifiable RLVR & Docker-only SWE task environment loaders (#469).

Supplies normalized verifiable problem records for GSPO RLVR training (`scripts/rlvr.py`):
- Coding: `agentica-org/DeepCoder-Preview-Dataset` (MIT),
  `PrimeIntellect/verifiable-coding-problems` (Apache-2.0)
- Math: `BytedTsinghua-SIA/DAPO-Math-17k` (Apache-2.0),
  `agentica-org/DeepScaleR-Preview-Dataset` (MIT)
- Docker-only SWE task environments (on-policy rollouts ONLY; zero trajectory solutions):
  `SWE-bench/SWE-smith`, `nebius/SWE-rebench`

Hard-excludes all Claude-contaminated trajectory datasets (`SWE-smith-trajectories`,
`SWE-Gym`, `R2E-Gym`) via `corpus_registry.assert_dataset_allowed()`.

ABOVE THE SEAM — pure Python stdlib only; `datasets` imported lazily inside loaders
(guarded by `tests/test_import_guard.py`).
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Iterator, Optional

from .corpus_registry import assert_dataset_allowed

SOURCE_LICENSES = {
    "deepcoder": "mit",
    "verifiable_coding": "apache-2.0",
    "dapo_math_17k": "apache-2.0",
    "deepscaler": "mit",
    "swe_smith_env": "mit",
    "swe_rebench_env": "apache-2.0",
    "asearcher": "apache-2.0",
    "search_r1": "apache-2.0",
    "webwalker_qa": "apache-2.0",
}

#: Gorgon's on-policy search and browsing tools declared for web-search RLVR prompts (#494).
WEB_SEARCH_RLVR_TOOLS = ("web_search", "fetch_web_page", "scrape_url")

#: Trajectory/rollout keys strictly stripped/forbidden from Docker-only SWE task records.
_FORBIDDEN_TRAJECTORY_KEYS = frozenset({
    "trajectory", "trajectories", "messages", "conversations",
    "assistant_rollout", "rollout", "model_patch", "claude_patch",
    "solution_trace", "completion",
})


def load_deepcoder_preview(
    split: str = "train",
    max_examples: Optional[int] = None,
    *,
    rows: Optional[Iterable[Dict[str, Any]]] = None,
) -> Iterator[Dict[str, Any]]:
    """Stream `agentica-org/DeepCoder-Preview-Dataset` (MIT) verifiable coding prompts."""
    dataset = "agentica-org/DeepCoder-Preview-Dataset"
    assert_dataset_allowed(dataset)
    if rows is None:
        from datasets import load_dataset
        rows = load_dataset(dataset, split=split, streaming=True)
    n = 0
    for i, row in enumerate(rows):
        prompt = str(row.get("prompt") or row.get("problem") or row.get("question") or "").strip()
        if not prompt:
            continue
        tests = row.get("tests") or row.get("test_cases") or row.get("verification_info") or ""
        rid = str(row.get("id") or row.get("task_id") or f"deepcoder-{i}")
        yield {
            "id": rid,
            "prompt": prompt,
            "answer": str(row.get("answer") or row.get("solution") or ""),
            "tests": tests,
            "domain": "code",
            "source": "deepcoder",
            "license": SOURCE_LICENSES["deepcoder"],
        }
        n += 1
        if max_examples is not None and n >= max_examples:
            return


def load_verifiable_coding_problems(
    split: str = "train",
    max_examples: Optional[int] = None,
    *,
    rows: Optional[Iterable[Dict[str, Any]]] = None,
) -> Iterator[Dict[str, Any]]:
    """Stream `PrimeIntellect/verifiable-coding-problems` (Apache-2.0) verifiable coding prompts."""
    dataset = "PrimeIntellect/verifiable-coding-problems"
    assert_dataset_allowed(dataset)
    if rows is None:
        from datasets import load_dataset
        rows = load_dataset(dataset, split=split, streaming=True)
    n = 0
    for i, row in enumerate(rows):
        prompt = str(row.get("prompt") or row.get("problem") or row.get("question") or "").strip()
        if not prompt:
            continue
        tests = row.get("verification_info") or row.get("tests") or row.get("test_cases") or ""
        rid = str(row.get("id") or row.get("problem_id") or f"vcp-{i}")
        yield {
            "id": rid,
            "prompt": prompt,
            "answer": str(row.get("gold_standard_solution") or row.get("answer") or ""),
            "tests": tests,
            "domain": "code",
            "source": "verifiable_coding",
            "license": SOURCE_LICENSES["verifiable_coding"],
        }
        n += 1
        if max_examples is not None and n >= max_examples:
            return


def load_dapo_math_17k(
    split: str = "train",
    max_examples: Optional[int] = None,
    *,
    rows: Optional[Iterable[Dict[str, Any]]] = None,
) -> Iterator[Dict[str, Any]]:
    """Stream `BytedTsinghua-SIA/DAPO-Math-17k` (Apache-2.0) verifiable math prompts."""
    dataset = "BytedTsinghua-SIA/DAPO-Math-17k"
    assert_dataset_allowed(dataset)
    if rows is None:
        from datasets import load_dataset
        rows = load_dataset(dataset, split=split, streaming=True)
    n = 0
    for i, row in enumerate(rows):
        prompt = str(row.get("prompt") or row.get("problem") or row.get("question") or "").strip()
        rm = row.get("reward_model") if isinstance(row.get("reward_model"), dict) else {}
        answer = str(row.get("answer") or rm.get("ground_truth") or row.get("solution") or "").strip()
        if not prompt or not answer:
            continue
        rid = str(row.get("id") or f"dapo-math-{i}")
        yield {
            "id": rid,
            "prompt": prompt,
            "answer": answer,
            "error_class": "math",
            "domain": "math",
            "source": "dapo_math_17k",
            "license": SOURCE_LICENSES["dapo_math_17k"],
        }
        n += 1
        if max_examples is not None and n >= max_examples:
            return


def load_deepscaler_preview(
    split: str = "train",
    max_examples: Optional[int] = None,
    *,
    rows: Optional[Iterable[Dict[str, Any]]] = None,
) -> Iterator[Dict[str, Any]]:
    """Stream `agentica-org/DeepScaleR-Preview-Dataset` (MIT) verifiable math prompts."""
    dataset = "agentica-org/DeepScaleR-Preview-Dataset"
    assert_dataset_allowed(dataset)
    if rows is None:
        from datasets import load_dataset
        rows = load_dataset(dataset, split=split, streaming=True)
    n = 0
    for i, row in enumerate(rows):
        prompt = str(row.get("problem") or row.get("prompt") or row.get("question") or "").strip()
        answer = str(row.get("answer") or row.get("solution") or "").strip()
        if not prompt or not answer:
            continue
        rid = str(row.get("id") or f"deepscaler-{i}")
        yield {
            "id": rid,
            "prompt": prompt,
            "answer": answer,
            "error_class": "math",
            "domain": "math",
            "source": "deepscaler",
            "license": SOURCE_LICENSES["deepscaler"],
        }
        n += 1
        if max_examples is not None and n >= max_examples:
            return


def _extract_docker_task_env(
    row: Dict[str, Any],
    *,
    source: str,
    idx: int,
    strict_reject_trajectories: bool = False,
) -> Optional[Dict[str, Any]]:
    """Extract Docker-only task environment fields, strictly excluding trajectory solutions."""
    if strict_reject_trajectories:
        present = _FORBIDDEN_TRAJECTORY_KEYS.intersection(row.keys())
        if present:
            raise ValueError(
                f"Docker-only SWE loader {source!r} encountered forbidden trajectory fields: {sorted(present)}"
            )
    prompt = str(row.get("problem_statement") or row.get("prompt") or row.get("issue_text") or "").strip()
    if not prompt:
        return None
    rid = str(row.get("instance_id") or row.get("id") or f"{source}-{idx}")
    return {
        "id": rid,
        "prompt": prompt,
        "repo": str(row.get("repo") or ""),
        "base_commit": str(row.get("base_commit") or ""),
        "docker_image": str(row.get("image_name") or row.get("docker_image") or row.get("environment_setup_commit") or ""),
        "test_patch": str(row.get("test_patch") or ""),
        "test_cmd": str(row.get("test_cmd") or ""),
        "fail_to_pass": row.get("FAIL_TO_PASS") or row.get("fail_to_pass") or [],
        "pass_to_pass": row.get("PASS_TO_PASS") or row.get("pass_to_pass") or [],
        "domain": "code",
        "source": source,
        "license": SOURCE_LICENSES[source],
        "docker_only": True,
    }


def load_swe_smith_tasks(
    split: str = "train",
    max_examples: Optional[int] = None,
    *,
    rows: Optional[Iterable[Dict[str, Any]]] = None,
    strict_reject_trajectories: bool = False,
) -> Iterator[Dict[str, Any]]:
    """Stream Docker-only task environments from `SWE-bench/SWE-smith` (NO trajectories)."""
    dataset = "SWE-bench/SWE-smith"
    assert_dataset_allowed(dataset)
    if rows is None:
        from datasets import load_dataset
        rows = load_dataset(dataset, split=split, streaming=True)
    n = 0
    for i, row in enumerate(rows):
        rec = _extract_docker_task_env(
            row, source="swe_smith_env", idx=i,
            strict_reject_trajectories=strict_reject_trajectories,
        )
        if rec is None:
            continue
        yield rec
        n += 1
        if max_examples is not None and n >= max_examples:
            return


def load_swe_rebench_tasks(
    split: str = "train",
    max_examples: Optional[int] = None,
    *,
    rows: Optional[Iterable[Dict[str, Any]]] = None,
    strict_reject_trajectories: bool = False,
) -> Iterator[Dict[str, Any]]:
    """Stream Docker-only task environments from `nebius/SWE-rebench` (NO trajectories)."""
    dataset = "nebius/SWE-rebench"
    assert_dataset_allowed(dataset)
    if rows is None:
        from datasets import load_dataset
        rows = load_dataset(dataset, split=split, streaming=True)
    n = 0
    for i, row in enumerate(rows):
        rec = _extract_docker_task_env(
            row, source="swe_rebench_env", idx=i,
            strict_reject_trajectories=strict_reject_trajectories,
        )
        if rec is None:
            continue
        yield rec
        n += 1
        if max_examples is not None and n >= max_examples:
            return


def _extract_web_search_record(
    row: Dict[str, Any],
    *,
    source: str,
    idx: int,
) -> Optional[Dict[str, Any]]:
    """Extract a normalized verifiable web-search/browse RLVR record (#494)."""
    raw_prompt = None
    for key in ("question", "prompt", "query", "problem"):
        val = row.get(key)
        if val is not None and val != "" and val != []:
            raw_prompt = val
            break
    if isinstance(raw_prompt, list):
        user_parts = [
            str(m.get("content") or m.get("value") or "").strip()
            for m in raw_prompt
            if isinstance(m, dict)
            and str(m.get("role") or m.get("from") or "").strip().lower() in ("user", "human")
        ]
        user_parts = [p for p in user_parts if p]
        if user_parts:
            prompt = "\n".join(user_parts)
        else:
            fallback_parts = [
                str(m.get("content") or m.get("value") or "").strip()
                if isinstance(m, dict)
                else (str(m).strip() if m is not None else "")
                for m in raw_prompt
            ]
            prompt = "\n".join(p for p in fallback_parts if p)
    elif raw_prompt is not None:
        prompt = str(raw_prompt).strip()
    else:
        prompt = ""
    if not prompt:
        return None
    rm = row.get("reward_model") if isinstance(row.get("reward_model"), dict) else {}
    raw_answer = None
    for candidate in (
        row.get("answer"),
        row.get("golden_answers"),
        row.get("answers"),
        rm.get("ground_truth"),
        row.get("ground_truth"),
        row.get("target"),
    ):
        if candidate is not None and candidate != "" and candidate != []:
            raw_answer = candidate
            break
    if isinstance(raw_answer, dict):
        gt_val = None
        for k in ("target", "answer"):
            v = raw_answer.get(k)
            if v is not None and v != "" and v != []:
                gt_val = v
                break
        raw_answer = gt_val
    if isinstance(raw_answer, list):
        answers_list = [
            str(a).strip() for a in raw_answer
            if a is not None and str(a).strip()
        ]
        answer = answers_list[0] if answers_list else ""
    elif raw_answer is not None:
        answer = str(raw_answer).strip()
        answers_list = [answer] if answer else []
    else:
        answer = ""
        answers_list = []
    if not answer:
        return None
    rid = str(row.get("id") or row.get("qid") or row.get("question_id") or f"{source}-{idx}")
    rec: Dict[str, Any] = {
        "id": rid,
        "prompt": prompt,
        "answer": answer,
        "answers": answers_list,
        "domain": "web_search",
        "tools": list(WEB_SEARCH_RLVR_TOOLS),
        "source": source,
        "license": SOURCE_LICENSES[source],
    }
    root_url = row.get("root_url") or row.get("url")
    if root_url:
        rec["root_url"] = str(root_url)
    return rec


def load_asearcher(
    split: str = "train",
    max_examples: Optional[int] = None,
    *,
    dataset: str = "inclusionAI/ASearcher-train-data",
    rows: Optional[Iterable[Dict[str, Any]]] = None,
) -> Iterator[Dict[str, Any]]:
    """Stream `inclusionAI/ASearcher-train-data` (Apache-2.0) web-search RLVR prompts (#494)."""
    assert_dataset_allowed(dataset)
    if rows is None:
        from datasets import load_dataset
        rows = load_dataset(dataset, split=split, streaming=True)
    n = 0
    for i, row in enumerate(rows):
        rec = _extract_web_search_record(row, source="asearcher", idx=i)
        if rec is None:
            continue
        yield rec
        n += 1
        if max_examples is not None and n >= max_examples:
            return


def load_search_r1(
    split: str = "train",
    max_examples: Optional[int] = None,
    *,
    dataset: str = "RLinf/Search-R1-Data",
    rows: Optional[Iterable[Dict[str, Any]]] = None,
) -> Iterator[Dict[str, Any]]:
    """Stream `RLinf/Search-R1-Data` (Apache-2.0) web-search RLVR prompts (#494)."""
    assert_dataset_allowed(dataset)
    if rows is None:
        from datasets import load_dataset
        rows = load_dataset(dataset, split=split, streaming=True)
    n = 0
    for i, row in enumerate(rows):
        rec = _extract_web_search_record(row, source="search_r1", idx=i)
        if rec is None:
            continue
        yield rec
        n += 1
        if max_examples is not None and n >= max_examples:
            return


def load_webwalker_qa(
    split: str = "train",
    max_examples: Optional[int] = None,
    *,
    dataset: str = "callanwu/WebWalkerQA",
    rows: Optional[Iterable[Dict[str, Any]]] = None,
) -> Iterator[Dict[str, Any]]:
    """Stream `callanwu/WebWalkerQA` (Apache-2.0) multi-hop web-browsing RLVR prompts (#494)."""
    assert_dataset_allowed(dataset)
    if rows is None:
        from datasets import load_dataset
        rows = load_dataset(dataset, split=split, streaming=True)
    n = 0
    for i, row in enumerate(rows):
        rec = _extract_web_search_record(row, source="webwalker_qa", idx=i)
        if rec is None:
            continue
        yield rec
        n += 1
        if max_examples is not None and n >= max_examples:
            return


_LOADERS = {
    "deepcoder": lambda n: load_deepcoder_preview(max_examples=n),
    "verifiable_coding": lambda n: load_verifiable_coding_problems(max_examples=n),
    "dapo_math_17k": lambda n: load_dapo_math_17k(max_examples=n),
    "deepscaler": lambda n: load_deepscaler_preview(max_examples=n),
    "swe_smith_env": lambda n: load_swe_smith_tasks(max_examples=n),
    "swe_rebench_env": lambda n: load_swe_rebench_tasks(max_examples=n),
    "asearcher": lambda n: load_asearcher(max_examples=n),
    "search_r1": lambda n: load_search_r1(max_examples=n),
    "webwalker_qa": lambda n: load_webwalker_qa(max_examples=n),
}


def iter_rlvr_sources(
    sources: Iterable[str],
    max_per_source: Optional[int] = None,
) -> Iterator[Dict[str, Any]]:
    """Iterate normalized verifiable RLVR records from approved 2026 clean-license sources."""
    for name in sources:
        assert_dataset_allowed(name)
        if name not in _LOADERS:
            raise ValueError(f"unknown RLVR source {name!r} (have {sorted(_LOADERS)})")
        yield from _LOADERS[name](max_per_source)

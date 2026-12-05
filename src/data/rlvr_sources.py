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
}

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


_LOADERS = {
    "deepcoder": lambda n: load_deepcoder_preview(max_examples=n),
    "verifiable_coding": lambda n: load_verifiable_coding_problems(max_examples=n),
    "dapo_math_17k": lambda n: load_dapo_math_17k(max_examples=n),
    "deepscaler": lambda n: load_deepscaler_preview(max_examples=n),
    "swe_smith_env": lambda n: load_swe_smith_tasks(max_examples=n),
    "swe_rebench_env": lambda n: load_swe_rebench_tasks(max_examples=n),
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

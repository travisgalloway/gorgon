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

import re
from typing import Any, Callable, Dict, Iterable, Iterator, Optional

from .corpus_registry import assert_dataset_allowed, is_permissive_spdx, normalize_spdx_label

SOURCE_LICENSES = {
    "deepcoder": "mit",
    "verifiable_coding": "apache-2.0",
    "dapo_math_17k": "apache-2.0",
    "deepscaler": "mit",
    "swe_smith_env": "mit",
    "swe_rebench_env": "apache-2.0",
    "swe_rebench_v2": "cc-by-4.0",
    "multi_swe_rl": "cc0-1.0",
    "swe_gym_env": "mit",
    "commit0": "mit",
    "ultraterminal": "per-task",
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
    config: str = "primeintellect",
    rows: Optional[Iterable[Dict[str, Any]]] = None,
) -> Iterator[Dict[str, Any]]:
    """Stream `agentica-org/DeepCoder-Preview-Dataset` (MIT) verifiable coding prompts."""
    dataset = "agentica-org/DeepCoder-Preview-Dataset"
    assert_dataset_allowed(dataset)
    if rows is None:
        from datasets import load_dataset
        rows = load_dataset(dataset, config, split=split, streaming=True)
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


def _extract_row_license(row: Dict[str, Any]) -> Any:
    """Return the first non-empty license field from a multi-repo task row."""
    for key in ("license", "repo_license", "repository_license", "spdx_license", "license_spdx", "detected_licenses"):
        val = row.get(key)
        if val is not None and val != "" and val != []:
            return val
    return None


def _normalize_spdx_label(raw_lic: Any) -> str:
    return normalize_spdx_label(raw_lic)


_LM_STRATEGY_RE = re.compile(r"(?:^|[._-])lm[_-]")


def _is_llm_synthesized_bug(row: Dict[str, Any]) -> bool:
    """Return True if a SWE-smith task row indicates LLM-synthesized bug injection."""
    for key in ("bug_type", "generation_method", "strategy", "bug_source"):
        val = str(row.get(key) or "").strip().lower()
        if any(marker in val for marker in ("llm", "synth", "gpt", "claude", "lm_modify", "lm_rewrite")):
            return True
        if val and _LM_STRATEGY_RE.search(val):
            return True
    rid = str(row.get("instance_id") or row.get("id") or "").strip().lower()
    if rid and any(marker in rid for marker in (".lm_modify.", ".lm_rewrite.", "_lm_modify", "_lm_rewrite")):
        return True
    return False


def _is_truthy_synthetic_flag(raw_synth: Any) -> bool:
    if raw_synth is True:
        return True
    if isinstance(raw_synth, (int, float)) and not isinstance(raw_synth, bool):
        return raw_synth == 1
    if isinstance(raw_synth, str):
        return raw_synth.strip().lower() in ("true", "1", "yes")
    return False


def _check_forbidden_trajectory_keys(row: Dict[str, Any], source: str) -> None:
    present = _FORBIDDEN_TRAJECTORY_KEYS.intersection(row.keys())
    if present:
        raise ValueError(
            f"Docker-only SWE loader {source!r} encountered forbidden trajectory fields: {sorted(present)}"
        )


def _extract_docker_task_env(
    row: Dict[str, Any],
    *,
    source: str,
    idx: int,
    strict_reject_trajectories: bool = False,
) -> Optional[Dict[str, Any]]:
    """Extract Docker-only task environment fields, strictly excluding trajectory solutions."""
    if strict_reject_trajectories:
        _check_forbidden_trajectory_keys(row, source)
    prompt = str(row.get("problem_statement") or row.get("prompt") or row.get("issue_text") or "").strip()
    if not prompt:
        return None
    rid = str(row.get("instance_id") or row.get("id") or f"{source}-{idx}")
    rec: Dict[str, Any] = {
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
    raw_lang = row.get("language") or row.get("lang")
    if raw_lang:
        rec["language"] = str(raw_lang).strip().lower()
    return rec


def load_swe_smith_tasks(
    split: str = "train",
    max_examples: Optional[int] = None,
    *,
    lang: Optional[str] = None,
    procedural_only: bool = True,
    rows: Optional[Iterable[Dict[str, Any]]] = None,
    strict_reject_trajectories: bool = False,
    on_license_drop: Optional[Callable[[], None]] = None,
) -> Iterator[Dict[str, Any]]:
    """Stream Docker-only task environments from `SWE-bench/SWE-smith` (or `SWE-smith-{lang}`, NO trajectories)."""
    if lang is not None and lang.strip():
        norm_lang = lang.strip().lower()
        dataset = f"SWE-bench/SWE-smith-{norm_lang}"
        assert_dataset_allowed(dataset)
        if not re.fullmatch(r"[a-z0-9][a-z0-9_+-]*", norm_lang) or "trajector" in norm_lang:
            raise ValueError(f"Invalid SWE-smith language suffix: {lang!r}")
    else:
        dataset = "SWE-bench/SWE-smith"
        assert_dataset_allowed(dataset)
    if max_examples is not None and max_examples <= 0:
        return
    if rows is None:
        from datasets import load_dataset
        rows = load_dataset(dataset, split=split, streaming=True)
    n = 0
    for i, row in enumerate(rows):
        if strict_reject_trajectories:
            _check_forbidden_trajectory_keys(row, "swe_smith_env")
        explicit_lic = _extract_row_license(row)
        if explicit_lic is not None and not is_permissive_spdx(explicit_lic):
            if on_license_drop is not None:
                on_license_drop()
            continue
        if procedural_only and _is_llm_synthesized_bug(row):
            continue
        rec = _extract_docker_task_env(
            row, source="swe_smith_env", idx=i,
            strict_reject_trajectories=strict_reject_trajectories,
        )
        if rec is None:
            continue
        if explicit_lic is not None:
            rec["repo_license"] = _normalize_spdx_label(explicit_lic)
        if lang and "language" not in rec:
            rec["language"] = lang.strip().lower()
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


def load_swe_rebench_v2_tasks(
    split: str = "train",
    max_examples: Optional[int] = None,
    *,
    rows: Optional[Iterable[Dict[str, Any]]] = None,
    strict_reject_trajectories: bool = False,
    on_license_drop: Optional[Callable[[], None]] = None,
) -> Iterator[Dict[str, Any]]:
    """Stream SPDX-filtered multilingual Docker-only task environments from `nebius/SWE-rebench-V2`."""
    dataset = "nebius/SWE-rebench-V2"
    assert_dataset_allowed(dataset)
    if max_examples is not None and max_examples <= 0:
        return
    if rows is None:
        from datasets import load_dataset
        rows = load_dataset(dataset, split=split, streaming=True)
    n = 0
    for i, row in enumerate(rows):
        if strict_reject_trajectories:
            _check_forbidden_trajectory_keys(row, "swe_rebench_v2")
        raw_lic = _extract_row_license(row)
        if not is_permissive_spdx(raw_lic):
            if on_license_drop is not None:
                on_license_drop()
            continue
        rec = _extract_docker_task_env(
            row, source="swe_rebench_v2", idx=i,
            strict_reject_trajectories=strict_reject_trajectories,
        )
        if rec is None:
            continue
        rec["repo_license"] = _normalize_spdx_label(raw_lic)
        yield rec
        n += 1
        if max_examples is not None and n >= max_examples:
            return


def load_multi_swe_rl_tasks(
    split: str = "train",
    max_examples: Optional[int] = None,
    *,
    rows: Optional[Iterable[Dict[str, Any]]] = None,
    strict_reject_trajectories: bool = False,
    on_license_drop: Optional[Callable[[], None]] = None,
) -> Iterator[Dict[str, Any]]:
    """Stream SPDX-filtered multilingual Docker-only tasks from `ByteDance-Seed/Multi-SWE-RL` (eval-decontaminated)."""
    dataset = "ByteDance-Seed/Multi-SWE-RL"
    assert_dataset_allowed(dataset)
    if max_examples is not None and max_examples <= 0:
        return
    if rows is None:
        from datasets import load_dataset
        rows = load_dataset(dataset, split=split, streaming=True)
    n = 0
    for i, row in enumerate(rows):
        if strict_reject_trajectories:
            _check_forbidden_trajectory_keys(row, "multi_swe_rl")
        # Drop any row tagged as belonging to the held-out Multi-SWE-bench evaluation benchmark.
        origin_blob = " ".join(
            str(row.get(k) or "").lower()
            for k in ("split", "source", "benchmark", "origin", "dataset", "instance_id", "id")
        )
        normalized_origin = re.sub(r"[\s_]+", "-", origin_blob)
        if "multi-swe-bench" in normalized_origin:
            continue
        raw_lic = _extract_row_license(row)
        if not is_permissive_spdx(raw_lic):
            if on_license_drop is not None:
                on_license_drop()
            continue
        rec = _extract_docker_task_env(
            row, source="multi_swe_rl", idx=i,
            strict_reject_trajectories=strict_reject_trajectories,
        )
        if rec is None:
            continue
        rec["repo_license"] = _normalize_spdx_label(raw_lic)
        yield rec
        n += 1
        if max_examples is not None and n >= max_examples:
            return


def load_swe_gym_tasks(
    split: str = "train",
    max_examples: Optional[int] = None,
    *,
    rows: Optional[Iterable[Dict[str, Any]]] = None,
    strict_reject_trajectories: bool = True,
    on_license_drop: Optional[Callable[[], None]] = None,
) -> Iterator[Dict[str, Any]]:
    """Stream Docker-only task environments from `SWE-Gym/SWE-Gym` (strictly rejecting trajectories)."""
    dataset = "SWE-Gym/SWE-Gym"
    assert_dataset_allowed(dataset)
    if max_examples is not None and max_examples <= 0:
        return
    if rows is None:
        from datasets import load_dataset
        rows = load_dataset(dataset, split=split, streaming=True)
    n = 0
    for i, row in enumerate(rows):
        if strict_reject_trajectories:
            _check_forbidden_trajectory_keys(row, "swe_gym_env")
        explicit_lic = _extract_row_license(row)
        if explicit_lic is not None and not is_permissive_spdx(explicit_lic):
            if on_license_drop is not None:
                on_license_drop()
            continue
        rec = _extract_docker_task_env(
            row, source="swe_gym_env", idx=i,
            strict_reject_trajectories=strict_reject_trajectories,
        )
        if rec is None:
            continue
        if explicit_lic is not None:
            rec["repo_license"] = _normalize_spdx_label(explicit_lic)
        yield rec
        n += 1
        if max_examples is not None and n >= max_examples:
            return


def load_commit0_tasks(
    split: str = "test",
    max_examples: Optional[int] = None,
    *,
    rows: Optional[Iterable[Dict[str, Any]]] = None,
    strict_reject_trajectories: bool = False,
    on_license_drop: Optional[Callable[[], None]] = None,
) -> Iterator[Dict[str, Any]]:
    """Stream MIT greenfield library build environments from `commit0/commit0`."""
    dataset = "commit0/commit0"
    assert_dataset_allowed(dataset)
    if max_examples is not None and max_examples <= 0:
        return
    if rows is None:
        from datasets import load_dataset
        rows = load_dataset(dataset, split=split, streaming=True)
    n = 0
    for i, row in enumerate(rows):
        if strict_reject_trajectories:
            _check_forbidden_trajectory_keys(row, "commit0")
        explicit_lic = _extract_row_license(row)
        if explicit_lic is not None and not is_permissive_spdx(explicit_lic):
            if on_license_drop is not None:
                on_license_drop()
            continue
        prompt = str(
            row.get("spec")
            or row.get("prompt")
            or row.get("problem_statement")
            or row.get("instructions")
            or ""
        ).strip()
        repo = str(row.get("repo") or "").strip()
        if not prompt and not repo:
            continue
        rid = str(row.get("instance_id") or row.get("id") or repo or f"commit0-{i}")
        rec: Dict[str, Any] = {
            "id": rid,
            "prompt": prompt or f"Implement the `{repo}` Python library from scratch to pass its test suite.",
            "repo": repo,
            "base_commit": str(row.get("base_commit") or ""),
            "docker_image": str(row.get("docker_image") or row.get("image_name") or ""),
            "test_cmd": str(row.get("test_cmd") or "pytest"),
            "domain": "code",
            "source": "commit0",
            "license": SOURCE_LICENSES["commit0"],
            "docker_only": True,
        }
        if explicit_lic is not None:
            rec["repo_license"] = _normalize_spdx_label(explicit_lic)
        yield rec
        n += 1
        if max_examples is not None and n >= max_examples:
            return


def load_ultraterminal_tasks(
    split: str = "coding",
    max_examples: Optional[int] = None,
    *,
    rows: Optional[Iterable[Dict[str, Any]]] = None,
    strict_reject_trajectories: bool = False,
    on_license_drop: Optional[Callable[[], None]] = None,
) -> Iterator[Dict[str, Any]]:
    """Stream permissive, non-synthetic Harbor terminal tasks from `harness-hub/UltraTerminal`."""
    dataset = "harness-hub/UltraTerminal"
    assert_dataset_allowed(dataset)
    if max_examples is not None and max_examples <= 0:
        return
    if rows is None:
        from datasets import load_dataset
        rows = load_dataset(dataset, split=split, streaming=True)
    n = 0
    for i, row in enumerate(rows):
        if strict_reject_trajectories:
            _check_forbidden_trajectory_keys(row, "ultraterminal")
        if _is_truthy_synthetic_flag(row.get("is_synthetic")):
            continue
        origin = str(row.get("origin") or row.get("source_type") or "").strip().lower()
        if any(marker in origin for marker in ("synthetic", "llm", "distill")):
            continue
        raw_lic = _extract_row_license(row)
        if not is_permissive_spdx(raw_lic):
            if on_license_drop is not None:
                on_license_drop()
            continue
        prompt = str(row.get("instruction") or row.get("prompt") or row.get("task") or "").strip()
        if not prompt:
            continue
        rid = str(row.get("task_id") or row.get("id") or f"ultraterminal-{i}")
        repo = str(row.get("repo") or row.get("repository") or "").strip()
        rec: Dict[str, Any] = {
            "id": rid,
            "prompt": prompt,
            "docker_image": str(row.get("docker_image") or row.get("image") or "cr.hf.co/harness-hub/uth-base"),
            "test_cmd": str(row.get("test_cmd") or row.get("verifier_cmd") or ""),
            "domain": "terminal",
            "source": "ultraterminal",
            "license": _normalize_spdx_label(raw_lic),
            "docker_only": True,
        }
        if repo:
            rec["repo"] = repo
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
    "swe_rebench_v2": lambda n: load_swe_rebench_v2_tasks(max_examples=n),
    "multi_swe_rl": lambda n: load_multi_swe_rl_tasks(max_examples=n),
    "swe_gym_env": lambda n: load_swe_gym_tasks(max_examples=n),
    "commit0": lambda n: load_commit0_tasks(max_examples=n),
    "ultraterminal": lambda n: load_ultraterminal_tasks(max_examples=n),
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

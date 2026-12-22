"""Portable RLVR 0.1.0-569 prompt-set materializer, decontamination auditor & R2 publisher (#572).

Materializes normalized clean-license RLVR prompt sets from the #569 multilingual and CLI
task environments (`swe_rebench_v2`, `multi_swe_rl`, `swe_gym_env`, multilingual procedural
`swe_smith_env`, `commit0`, `ultraterminal`), decontaminates against all five held-out
Stage 6 eval benchmark families (`ByteDance-Seed/Multi-SWE-bench`, `SWE-bench Verified/Lite`,
`SkillsBench`, `MCP-Atlas`, `MCP-Universe`), runs stratified Docker/Podman sandbox verifier
pre-flight and quarantine filtering (`src.runtime.sandbox_preflight`), and atomically
publishes payloads strictly before `manifest.json` to `s3://gorgon-training/data/rlvr/0.1.0-569/`
(or local / `memory://` URIs).

ABOVE THE SEAM — pure Python stdlib + portable `src.data.*` / `src.runtime.sandbox_preflight`.
Zero `mlx`/`torch`/`bitsandbytes` imports (guarded by `tests/test_import_guard.py`).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from ..runtime.sandbox_preflight import (
    ImageInspectorFn,
    PreflightConfig,
    PreflightReport,
    SandboxFactoryFn,
    SandboxPreflightRunner,
    normalize_language,
    write_preflight_report,
    write_quarantine_jsonl,
)
from . import r2_sync, rlvr_sources
from .corpus_registry import assert_dataset_allowed, is_permissive_spdx, normalize_spdx_label
from .dedup import DEFAULT_CANARY_STRINGS, Decontaminator

RELEASE_ID = "0.1.0-569"
DEFAULT_RLVR_569_OUT_URI = "s3://gorgon-training/data/rlvr/0.1.0-569"
DEFAULT_RLVR_569_SOURCES: tuple[str, ...] = (
    "swe_rebench_v2",
    "multi_swe_rl",
    "swe_gym_env",
    "swe_smith_env",
    "commit0",
    "ultraterminal",
)
DEFAULT_SWE_SMITH_LANGS: tuple[str, ...] = ("python", "typescript", "rust")

#: Five held-out Stage 6 eval benchmark families audited for zero overlap.
STAGE6_EVAL_BENCHMARKS: dict[str, dict[str, Any]] = {
    "multi_swe_bench": {
        "display_name": "ByteDance-Seed/Multi-SWE-bench",
        "canaries": (
            "multi-swe-bench",
            "bytedance-seed/multi-swe-bench",
        ),
        "repos": (
            "bytedance-seed/multi-swe-bench",
        ),
    },
    "swe_bench_verified_lite": {
        "display_name": "SWE-bench Verified/Lite",
        "canaries": (
            "swe-bench-verified",
            "swe-bench-lite",
            "princeton-nlp/swe-bench",
        ),
        "repos": (
            "astropy/astropy",
            "django/django",
            "matplotlib/matplotlib",
            "mwaskom/seaborn",
            "pallets/flask",
            "psf/requests",
            "pydata/xarray",
            "pylint-dev/pylint",
            "pytest-dev/pytest",
            "scikit-learn/scikit-learn",
            "sphinx-doc/sphinx",
            "sympy/sympy",
        ),
    },
    "skillsbench": {
        "display_name": "SkillsBench",
        "canaries": (
            "skills-bench-canary",
            "benchflow/skillsbench",
            "firecrawl/scrape-content-dataset-v1",
        ),
        "repos": (
            "benchflow/skillsbench",
        ),
    },
    "mcp_atlas": {
        "display_name": "MCP-Atlas",
        "canaries": (
            "scaleai/mcp-atlas",
            "mcp-atlas",
        ),
        "repos": (
            "scaleai/mcp-atlas",
        ),
    },
    "mcp_universe": {
        "display_name": "MCP-Universe",
        "canaries": (
            "mcp-universe",
            "salesforce/mcp-universe",
        ),
        "repos": (
            "salesforce/mcp-universe",
        ),
    },
}

_FORBIDDEN_TRAJECTORY_KEYS = rlvr_sources._FORBIDDEN_TRAJECTORY_KEYS


def _is_remote_uri(uri: str | Path) -> bool:
    return isinstance(uri, str) and "://" in uri


def normalize_instance_id(raw: Any) -> str:
    """Normalize a task/instance identifier for cross-benchmark overlap matching."""
    text = str(raw or "").strip().lower()
    if not text:
        return ""
    return re.sub(r"[\s_]+", "-", text)


_REPO_URL_PREFIX_RE = re.compile(
    r"^(?:(?:https?|ssh|git)://(?:[^/@]+@)?[^/]+/|git@[^:]+:)",
    re.IGNORECASE,
)
_REPO_HOST_PREFIX_RE = re.compile(
    r"^(?:github\.com|gitlab\.com|bitbucket\.org|codeberg\.org|huggingface\.co)/",
    re.IGNORECASE,
)


def normalize_repo(raw: Any) -> str:
    """Normalize an `owner/repo` string or git URL for blocklist matching."""
    text = str(raw or "").strip().lower()
    if not text:
        return ""
    text = _REPO_URL_PREFIX_RE.sub("", text)
    text = _REPO_HOST_PREFIX_RE.sub("", text)
    text = text.strip("/")
    if text.endswith(".git"):
        text = text[:-4]
    return text.strip("/")


def _canonical_benchmark_key(raw: str) -> str:
    norm = re.sub(r"[\s\-/]+", "_", raw.strip().lower())
    aliases = {
        "multi_swe_bench": "multi_swe_bench",
        "bytedance_seed_multi_swe_bench": "multi_swe_bench",
        "swe_bench_verified": "swe_bench_verified_lite",
        "swe_bench_lite": "swe_bench_verified_lite",
        "swe_bench_verified_lite": "swe_bench_verified_lite",
        "swebench": "swe_bench_verified_lite",
        "skillsbench": "skillsbench",
        "benchflow_skillsbench": "skillsbench",
        "mcp_atlas": "mcp_atlas",
        "scaleai_mcp_atlas": "mcp_atlas",
        "mcp_universe": "mcp_universe",
        "salesforce_mcp_universe": "mcp_universe",
    }
    if norm in aliases:
        return aliases[norm]
    raise ValueError(
        f"Unknown Stage 6 eval benchmark {raw!r}; expected one of {sorted(STAGE6_EVAL_BENCHMARKS)}"
    )


@dataclass
class EvalDecontaminationIndex:
    """Multi-layer (instance ID, `owner/repo`, canary + n-gram) Stage 6 eval decontaminator."""

    instance_ids: dict[str, set[str]] = field(default_factory=dict)
    repos: dict[str, set[str]] = field(default_factory=dict)
    decontaminators: dict[str, Decontaminator] = field(default_factory=dict)
    external_blocklist_loaded: bool = False
    _global_canary_decon: Decontaminator = field(
        default_factory=lambda: Decontaminator(set(), canaries=DEFAULT_CANARY_STRINGS)
    )

    @property
    def blocklist_coverage(self) -> str:
        """Describe whether decontamination used an external held-out blocklist or built-in seeds/canaries only."""
        return "full_blocklist" if self.external_blocklist_loaded else "builtin_seeds_and_canaries"

    @classmethod
    def from_blocklist(
        cls,
        blocklist: str | Path | Mapping[str, Any] | None = None,
    ) -> "EvalDecontaminationIndex":
        """Build an `EvalDecontaminationIndex` from built-in repo/canary seeds and an optional JSON/JSONL blocklist."""
        instance_ids: dict[str, set[str]] = {k: set() for k in STAGE6_EVAL_BENCHMARKS}
        repos: dict[str, set[str]] = {
            k: {normalize_repo(r) for r in meta.get("repos", ()) if normalize_repo(r)}
            for k, meta in STAGE6_EVAL_BENCHMARKS.items()
        }
        texts: dict[str, list[str]] = {k: [] for k in STAGE6_EVAL_BENCHMARKS}
        extra_canaries: dict[str, list[str]] = {
            k: list(meta["canaries"]) for k, meta in STAGE6_EVAL_BENCHMARKS.items()
        }
        external_entries = 0

        if blocklist is not None:
            if isinstance(blocklist, (str, Path)):
                p = Path(blocklist)
                raw_text = p.read_text(encoding="utf-8")
                if p.suffix.lower() == ".jsonl":
                    payload: Any = [
                        json.loads(line) for line in raw_text.splitlines() if line.strip()
                    ]
                else:
                    payload = json.loads(raw_text)
            elif isinstance(blocklist, Mapping):
                payload = blocklist
            else:
                raise TypeError(f"Unsupported eval blocklist type: {type(blocklist)!r}")

            if isinstance(payload, Mapping):
                bench_map = payload.get("benchmarks") if isinstance(payload.get("benchmarks"), Mapping) else payload
                for raw_bench, entry in bench_map.items():
                    if not isinstance(entry, Mapping):
                        continue
                    bench = _canonical_benchmark_key(str(raw_bench))
                    for iid in entry.get("instance_ids") or ():
                        norm_id = normalize_instance_id(iid)
                        if norm_id:
                            instance_ids[bench].add(norm_id)
                            external_entries += 1
                    for repo in entry.get("repos") or ():
                        norm_repo = normalize_repo(repo)
                        if norm_repo:
                            repos[bench].add(norm_repo)
                            external_entries += 1
                    for txt in entry.get("texts") or ():
                        if isinstance(txt, str) and txt.strip():
                            texts[bench].append(txt)
                            external_entries += 1
                    for canary in entry.get("canaries") or ():
                        if isinstance(canary, str) and canary.strip():
                            extra_canaries[bench].append(canary.strip().lower())
                            external_entries += 1
            elif isinstance(payload, list):
                for item in payload:
                    if not isinstance(item, Mapping):
                        continue
                    bench = _canonical_benchmark_key(
                        str(item.get("benchmark") or "swe_bench_verified_lite")
                    )
                    iid = normalize_instance_id(item.get("instance_id") or item.get("id"))
                    if iid:
                        instance_ids[bench].add(iid)
                        external_entries += 1
                    repo = normalize_repo(item.get("repo"))
                    if repo:
                        repos[bench].add(repo)
                        external_entries += 1
                    txt = item.get("text") or item.get("prompt") or item.get("problem_statement")
                    if isinstance(txt, str) and txt.strip():
                        texts[bench].append(txt)
                        external_entries += 1
                    canary = item.get("canary")
                    if isinstance(canary, str) and canary.strip():
                        extra_canaries[bench].append(canary.strip().lower())
                        external_entries += 1
            else:
                raise ValueError("eval blocklist must be a JSON object or list of objects")

        decontaminators = {
            bench: Decontaminator.from_texts(texts[bench], canaries=extra_canaries[bench])
            for bench in STAGE6_EVAL_BENCHMARKS
        }
        return cls(
            instance_ids=instance_ids,
            repos=repos,
            decontaminators=decontaminators,
            external_blocklist_loaded=external_entries > 0,
        )

    def validate(self) -> None:
        """Validate that this index covers all 5 Stage 6 eval benchmarks and built-in seeds/canaries."""
        missing_benches: list[str] = []
        for bench, meta in STAGE6_EVAL_BENCHMARKS.items():
            if bench not in self.decontaminators or not isinstance(
                self.decontaminators[bench], Decontaminator
            ):
                missing_benches.append(bench)
                continue
            if bench not in self.repos or bench not in self.instance_ids:
                missing_benches.append(bench)
                continue
            required_repos = {
                normalize_repo(r) for r in meta.get("repos", ()) if normalize_repo(r)
            }
            actual_repos = {
                normalize_repo(r) for r in self.repos[bench] if normalize_repo(r)
            }
            missing_repos = sorted(required_repos - actual_repos)
            if missing_repos:
                raise ValueError(
                    f"EvalDecontaminationIndex missing required built-in repo seed(s) for "
                    f"{bench!r}: {missing_repos}"
                )
            required_canaries = {
                c.strip().lower() for c in meta.get("canaries", ()) if c.strip()
            }
            actual_canaries = set(self.decontaminators[bench].canaries)
            missing_canaries = sorted(required_canaries - actual_canaries)
            if missing_canaries:
                raise ValueError(
                    f"EvalDecontaminationIndex missing required built-in canary marker(s) for "
                    f"{bench!r}: {missing_canaries}"
                )
        if missing_benches:
            raise ValueError(
                f"EvalDecontaminationIndex missing required Stage 6 benchmark(s): "
                f"{sorted(missing_benches)}"
            )
        if not isinstance(self._global_canary_decon, Decontaminator):
            raise ValueError(
                "EvalDecontaminationIndex missing required global canary decontaminator"
            )
        required_global = {
            c.strip().lower() for c in DEFAULT_CANARY_STRINGS if c.strip()
        }
        missing_global = sorted(required_global - set(self._global_canary_decon.canaries))
        if missing_global:
            raise ValueError(
                f"EvalDecontaminationIndex missing required global canary marker(s): "
                f"{missing_global}"
            )

    def match_record(self, record: Mapping[str, Any]) -> tuple[str, str] | None:
        """Return `(benchmark_key, layer)` if `record` overlaps any Stage 6 eval benchmark, else `None`."""
        rec_id = normalize_instance_id(record.get("id") or record.get("instance_id"))
        rec_repo = normalize_repo(record.get("repo"))
        text_blob = "\n".join(
            str(record.get(k) or "")
            for k in ("id", "repo", "prompt", "test_cmd", "test_patch")
            if record.get(k)
        )

        for bench in STAGE6_EVAL_BENCHMARKS:
            if rec_id and rec_id in self.instance_ids.get(bench, ()):
                return (bench, "instance_id")
            if rec_repo and rec_repo in self.repos.get(bench, ()):
                return (bench, "repo")
            decon = self.decontaminators.get(bench)
            if decon is not None and text_blob and decon.contaminated(text_blob):
                return (bench, "canary_or_ngram")

        if text_blob and self._global_canary_decon.contaminated(text_blob):
            return ("skillsbench", "canary_or_ngram")
        return None


def _assert_no_forbidden_trajectory_keys(row: Mapping[str, Any], source: str) -> None:
    present = _FORBIDDEN_TRAJECTORY_KEYS.intersection(row.keys())
    if present:
        raise ValueError(
            f"RLVR source {source!r} encountered forbidden trajectory field(s): {sorted(present)}"
        )


def _iter_source_records(
    source: str,
    *,
    max_per_source: int | None,
    swe_smith_langs: Sequence[str],
    source_rows: Mapping[str, Iterable[Mapping[str, Any]]] | None,
    license_drop_counter: list[int] | None = None,
) -> Iterable[dict[str, Any]]:
    """Invoke the canonical clean-license loader for `source` with strict trajectory/procedural guards."""
    assert_dataset_allowed(source)

    def _on_license_drop() -> None:
        if license_drop_counter is not None:
            license_drop_counter[0] += 1

    def _checked_rows(raw_rows: Iterable[Mapping[str, Any]] | None) -> Iterable[dict[str, Any]] | None:
        if raw_rows is None:
            return None

        def _gen() -> Iterable[dict[str, Any]]:
            for r in raw_rows:
                row_dict = dict(r)
                _assert_no_forbidden_trajectory_keys(row_dict, source)
                yield row_dict

        return _gen()

    injected = source_rows.get(source) if source_rows is not None else None

    if source == "swe_rebench_v2":
        yield from rlvr_sources.load_swe_rebench_v2_tasks(
            max_examples=max_per_source,
            rows=_checked_rows(injected),
            strict_reject_trajectories=True,
            on_license_drop=_on_license_drop,
        )
        return
    if source == "multi_swe_rl":
        yield from rlvr_sources.load_multi_swe_rl_tasks(
            max_examples=max_per_source,
            rows=_checked_rows(injected),
            strict_reject_trajectories=True,
            on_license_drop=_on_license_drop,
        )
        return
    if source == "swe_gym_env":
        yield from rlvr_sources.load_swe_gym_tasks(
            max_examples=max_per_source,
            rows=_checked_rows(injected),
            strict_reject_trajectories=True,
            on_license_drop=_on_license_drop,
        )
        return
    if source == "swe_smith_env":
        if not swe_smith_langs:
            raise ValueError("swe_smith_langs must contain at least one language when swe_smith_env is enabled")
        injected_list = list(injected) if injected is not None else None
        has_any_smith_injection = source_rows is not None and any(
            k == "swe_smith_env" or k.startswith("swe_smith_env:") for k in source_rows
        )
        emitted = 0
        for lang in swe_smith_langs:
            norm_lang = lang.strip().lower()
            assert_dataset_allowed(f"SWE-bench/SWE-smith-{norm_lang}")
            lang_rows = None
            if source_rows is not None:
                if f"swe_smith_env:{norm_lang}" in source_rows:
                    lang_rows = source_rows[f"swe_smith_env:{norm_lang}"]
                elif injected_list is not None and len(swe_smith_langs) == 1:
                    lang_rows = injected_list
                elif injected_list is not None:
                    # Partition flat injected `swe_smith_env` rows by language if provided once.
                    lang_rows = [
                        r for r in injected_list
                        if normalize_language(r.get("language") or r.get("lang"), "swe_smith_env") == norm_lang
                    ]
                elif has_any_smith_injection:
                    lang_rows = ()
            remaining = None if max_per_source is None else max(0, max_per_source - emitted)
            if remaining == 0:
                break
            for rec in rlvr_sources.load_swe_smith_tasks(
                lang=norm_lang,
                procedural_only=True,
                max_examples=remaining,
                rows=_checked_rows(lang_rows),
                strict_reject_trajectories=True,
                on_license_drop=_on_license_drop,
            ):
                yield rec
                emitted += 1
        return
    if source == "commit0":
        for rec in rlvr_sources.load_commit0_tasks(
            max_examples=max_per_source,
            rows=_checked_rows(injected),
            strict_reject_trajectories=True,
            on_license_drop=_on_license_drop,
        ):
            _assert_no_forbidden_trajectory_keys(rec, source)
            yield rec
        return
    if source == "ultraterminal":
        for rec in rlvr_sources.load_ultraterminal_tasks(
            max_examples=max_per_source,
            rows=_checked_rows(injected),
            strict_reject_trajectories=True,
            on_license_drop=_on_license_drop,
        ):
            _assert_no_forbidden_trajectory_keys(rec, source)
            yield rec
        return

    raise ValueError(
        f"Unsupported RLVR 0.1.0-569 source {source!r}; expected subset of {DEFAULT_RLVR_569_SOURCES}"
    )


def _resolve_decontamination_index(
    decontamination_index: EvalDecontaminationIndex | None,
    eval_blocklist: str | Path | Mapping[str, Any] | None,
    *,
    require_external_blocklist: bool,
) -> EvalDecontaminationIndex:
    """Resolve and validate a Stage 6 `EvalDecontaminationIndex` covering all 5 benchmark families."""
    if decontamination_index is not None:
        if not isinstance(decontamination_index, EvalDecontaminationIndex):
            raise TypeError(
                f"decontamination_index must be an EvalDecontaminationIndex, "
                f"got {type(decontamination_index)!r}"
            )
        decon_index = decontamination_index
    else:
        decon_index = EvalDecontaminationIndex.from_blocklist(eval_blocklist)
    decon_index.validate()
    if require_external_blocklist and not decon_index.external_blocklist_loaded:
        raise ValueError(
            "external Stage 6 eval blocklist is required when require_external_blocklist=True"
        )
    return decon_index


def _publish_staged_tree(stage_dir: Path, out_uri: str | Path) -> list[str]:
    staged_source_names = {
        p.name
        for p in (stage_dir / "sources").glob("*.jsonl")
        if p.is_file()
    }
    if _is_remote_uri(out_uri):
        # Prune stale `sources/*.jsonl` omitted by the new staged tree BEFORE `upload_dir()`
        # publishes the new `manifest.json` commit marker. Enumerate directly via `fs.glob()`
        # rather than gating on `fs.exists(sources_prefix)`, because virtual prefixes on S3/R2
        # may return False for `exists()` even when child objects are present.
        fs, root = r2_sync._fs_for(str(out_uri))
        sources_prefix = f"{root.rstrip('/')}/sources"
        try:
            existing_remote = list(fs.glob(f"{sources_prefix}/*.jsonl"))
        except FileNotFoundError:
            existing_remote = []
        for remote_path in sorted(existing_remote):
            rel = r2_sync._relpath(remote_path, sources_prefix)
            if "/" not in rel and rel.endswith(".jsonl") and rel not in staged_source_names:
                fs.rm(remote_path)
        return r2_sync.upload_dir(stage_dir, str(out_uri))

    dst_root = Path(out_uri)
    all_files = sorted(
        (p for p in stage_dir.rglob("*") if p.is_file()),
        key=lambda p: p.relative_to(stage_dir).as_posix(),
    )
    payloads = [p for p in all_files if p.relative_to(stage_dir).as_posix() != "manifest.json"]
    manifests = [p for p in all_files if p.relative_to(stage_dir).as_posix() == "manifest.json"]

    def _atomic_write_file(src_path: Path) -> str:
        rel = src_path.relative_to(stage_dir)
        dst_path = dst_root / rel
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{dst_path.name}.",
            suffix=".tmp",
            dir=dst_path.parent,
        )
        tmp_path = Path(tmp_name)
        try:
            os.close(fd)
            shutil.copyfile(src_path, tmp_path)
            os.replace(tmp_path, dst_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        return str(dst_path)

    written: list[str] = [_atomic_write_file(src_path) for src_path in payloads]

    # Remove stale `sources/*.jsonl` files BEFORE publishing `manifest.json` so readers
    # observing the new manifest never see omitted source files.
    dst_sources_dir = dst_root / "sources"
    if dst_sources_dir.is_dir():
        for existing in sorted(dst_sources_dir.glob("*.jsonl")):
            if existing.is_file() and existing.name not in staged_source_names:
                existing.unlink()

    for src_path in manifests:
        written.append(_atomic_write_file(src_path))

    return written


def _record_spdx_license(rec: Mapping[str, Any]) -> str:
    raw = rec.get("repo_license") or rec.get("license")
    return normalize_spdx_label(raw)


def materialize_rlvr_569(
    out_uri: str | Path,
    *,
    sources: Sequence[str] = DEFAULT_RLVR_569_SOURCES,
    swe_smith_langs: Sequence[str] = DEFAULT_SWE_SMITH_LANGS,
    max_per_source: int | None = None,
    eval_blocklist: str | Path | Mapping[str, Any] | None = None,
    decontamination_index: EvalDecontaminationIndex | None = None,
    require_external_blocklist: bool = False,
    source_rows: Mapping[str, Iterable[Mapping[str, Any]]] | None = None,
    preflight_config: PreflightConfig | None = None,
    skip_preflight: bool = False,
    image_inspector: ImageInspectorFn | None = None,
    sandbox_factory: SandboxFactoryFn | None = None,
    release_id: str = RELEASE_ID,
) -> dict[str, Any]:
    """Materialize, decontaminate, pre-flight verify, and atomically publish RLVR 0.1.0-569 prompt sets."""
    if not sources:
        raise ValueError("at least one RLVR source is required")
    if max_per_source is not None and (
        isinstance(max_per_source, bool)
        or not isinstance(max_per_source, int)
        or max_per_source < 1
    ):
        raise ValueError(
            f"max_per_source must be an int >= 1 (or None), got {max_per_source!r}"
        )
    ordered_sources: list[str] = []
    seen_src: set[str] = set()
    for raw_src in sources:
        src = str(raw_src).strip()
        assert_dataset_allowed(src)
        if src not in DEFAULT_RLVR_569_SOURCES:
            raise ValueError(
                f"unknown RLVR 0.1.0-569 source {src!r} (expected subset of {DEFAULT_RLVR_569_SOURCES})"
            )
        if src not in seen_src:
            ordered_sources.append(src)
            seen_src.add(src)

    decon_index = _resolve_decontamination_index(
        decontamination_index,
        eval_blocklist,
        require_external_blocklist=require_external_blocklist,
    )

    # 1. Ingest, enforce permissive SPDX & zero-trajectory hygiene, deduplicate, and decontaminate.
    candidates: list[dict[str, Any]] = []
    seen_task_keys: set[tuple[str, str]] = set()
    decontam_by_benchmark: dict[str, int] = {k: 0 for k in STAGE6_EVAL_BENCHMARKS}
    decontam_by_layer: dict[str, int] = {"instance_id": 0, "repo": 0, "canary_or_ngram": 0}
    license_drop_counter = [0]
    n_dedup_dropped = 0

    for src in ordered_sources:
        for rec in _iter_source_records(
            src,
            max_per_source=max_per_source,
            swe_smith_langs=swe_smith_langs,
            source_rows=source_rows,
            license_drop_counter=license_drop_counter,
        ):
            _assert_no_forbidden_trajectory_keys(rec, src)
            raw_lic = rec.get("repo_license") or rec.get("license")
            if not is_permissive_spdx(raw_lic):
                license_drop_counter[0] += 1
                continue
            norm_rec = dict(rec)
            norm_rec["source"] = src
            norm_rec["language"] = normalize_language(norm_rec.get("language"), src)
            norm_rec["license"] = normalize_spdx_label(raw_lic)
            if norm_rec.get("repo_license"):
                norm_rec["repo_license"] = normalize_spdx_label(norm_rec["repo_license"])

            dedup_key = (src, normalize_instance_id(norm_rec.get("id")))
            if dedup_key in seen_task_keys:
                n_dedup_dropped += 1
                continue
            seen_task_keys.add(dedup_key)

            overlap = decon_index.match_record(norm_rec)
            if overlap is not None:
                bench, layer = overlap
                decontam_by_benchmark[bench] = decontam_by_benchmark.get(bench, 0) + 1
                decontam_by_layer[layer] = decontam_by_layer.get(layer, 0) + 1
                continue

            candidates.append(norm_rec)

    # 2. Stratified sandbox verifier pre-flight & quarantine filtering.
    preflight_report: PreflightReport | None = None
    quarantined_keys: set[tuple[str, str]] = set()
    if not skip_preflight and candidates:
        runner = SandboxPreflightRunner(
            config=preflight_config or PreflightConfig(),
            image_inspector=image_inspector,
            sandbox_factory=sandbox_factory,
        )
        preflight_report = runner.run(candidates)
        quarantined_keys = {
            (str(res.source).strip(), normalize_instance_id(res.task_id))
            for res in preflight_report.results
            if res.quarantined
        }

    n_license_dropped = license_drop_counter[0]
    verified_records = [
        r
        for r in candidates
        if (str(r.get("source") or "").strip(), normalize_instance_id(r.get("id")))
        not in quarantined_keys
    ]
    n_decontam_dropped = sum(decontam_by_benchmark.values())
    if not verified_records:
        raise ValueError(
            f"refusing to publish empty RLVR {release_id} prompt set "
            f"(candidates={len(candidates)}, quarantined={len(quarantined_keys)}, "
            f"decontam_dropped={n_decontam_dropped}, license_dropped={n_license_dropped}) "
            f"to {out_uri}"
        )

    # 3. Stage per-source JSONLs, quarantine.jsonl, preflight_report.json, and manifest.json.
    by_source: dict[str, list[dict[str, Any]]] = {src: [] for src in ordered_sources}
    language_counts: dict[str, int] = {}
    license_counts: dict[str, int] = {}
    for rec in verified_records:
        by_source[rec["source"]].append(rec)
        lang = str(rec["language"])
        lic = _record_spdx_license(rec)
        language_counts[lang] = language_counts.get(lang, 0) + 1
        license_counts[lic] = license_counts.get(lic, 0) + 1

    with tempfile.TemporaryDirectory(prefix="gorgon-rlvr-569-") as tmp_dir:
        stage_dir = Path(tmp_dir)
        sources_dir = stage_dir / "sources"
        sources_dir.mkdir(parents=True, exist_ok=True)

        files_meta: dict[str, dict[str, Any]] = {}
        source_counts: dict[str, int] = {}
        for src in ordered_sources:
            src_rows = by_source[src]
            source_counts[src] = len(src_rows)
            rel = f"sources/{src}.jsonl"
            fpath = stage_dir / rel
            with open(fpath, "w", encoding="utf-8", newline="\n") as fh:
                for row in src_rows:
                    fh.write(json.dumps(row, sort_keys=True) + "\n")
            files_meta[rel] = {
                "bytes": fpath.stat().st_size,
                "sha256": r2_sync.sha256_file(fpath),
                "n_records": len(src_rows),
            }

        q_path = stage_dir / "quarantine.jsonl"
        pf_path = stage_dir / "preflight_report.json"
        if preflight_report is not None:
            write_quarantine_jsonl(preflight_report, q_path)
            write_preflight_report(preflight_report, pf_path)
            preflight_summary: dict[str, Any] = {
                "executed": True,
                "engine": preflight_report.engine,
                "sampled_count": preflight_report.sampled_count,
                "healthy_count": preflight_report.healthy_count,
                "quarantined_count": preflight_report.quarantined_count,
                "strata_counts": dict(preflight_report.strata_counts),
                "quarantine_by_reason": dict(preflight_report.quarantine_by_reason),
                "quarantine_by_source": dict(preflight_report.quarantine_by_source),
            }
        else:
            q_path.write_text("", encoding="utf-8")
            skipped_payload = {
                "executed": False,
                "reason": "skip_preflight",
                "total_candidates": len(candidates),
                "sampled_count": 0,
                "healthy_count": 0,
                "quarantined_count": 0,
                "quarantined_ids": [],
            }
            pf_path.write_text(json.dumps(skipped_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            preflight_summary = {
                "executed": False,
                "engine": None,
                "sampled_count": 0,
                "healthy_count": 0,
                "quarantined_count": 0,
                "strata_counts": {},
                "quarantine_by_reason": {},
                "quarantine_by_source": {},
            }

        files_meta["quarantine.jsonl"] = {
            "bytes": q_path.stat().st_size,
            "sha256": r2_sync.sha256_file(q_path),
        }
        files_meta["preflight_report.json"] = {
            "bytes": pf_path.stat().st_size,
            "sha256": r2_sync.sha256_file(pf_path),
        }

        manifest: dict[str, Any] = {
            "kind": "rlvr_prompts",
            "release_id": release_id,
            "n_records": len(verified_records),
            "n_decontam_dropped": n_decontam_dropped,
            "n_license_dropped": n_license_dropped,
            "n_dedup_dropped": n_dedup_dropped,
            "n_quarantined": len(quarantined_keys),
            "sources": source_counts,
            "languages": dict(sorted(language_counts.items())),
            "licenses": dict(sorted(license_counts.items())),
            "decontamination": {
                "zero_overlap_verified": True,
                "blocklist_coverage": decon_index.blocklist_coverage,
                "external_blocklist_loaded": decon_index.external_blocklist_loaded,
                "indexed_counts": {
                    "instance_ids": sum(len(v) for v in decon_index.instance_ids.values()),
                    "repos": sum(len(v) for v in decon_index.repos.values()),
                },
                "benchmarks": {
                    bench: {
                        "display_name": STAGE6_EVAL_BENCHMARKS[bench]["display_name"],
                        "dropped": decontam_by_benchmark[bench],
                    }
                    for bench in STAGE6_EVAL_BENCHMARKS
                },
                "total_dropped": n_decontam_dropped,
                "dropped_by_layer": decontam_by_layer,
            },
            "preflight": preflight_summary,
            "files": files_meta,
        }
        (stage_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        _publish_staged_tree(stage_dir, out_uri)
        return manifest


def verify_rlvr_569_uri(
    uri: str | Path,
    *,
    eval_blocklist: str | Path | Mapping[str, Any] | None = None,
    decontamination_index: EvalDecontaminationIndex | None = None,
    require_external_blocklist: bool = False,
    expected_release_id: str = RELEASE_ID,
) -> dict[str, Any]:
    """Verify a published RLVR 0.1.0-569 URI (manifest schema, SHA-256, SPDX, zero-overlap, zero-quarantine)."""
    remote = _is_remote_uri(uri)
    tmp_ctx = tempfile.TemporaryDirectory(prefix="gorgon-verify-rlvr569-") if remote else None
    try:
        if tmp_ctx is not None:
            local_root = Path(tmp_ctx.name)
            downloaded = r2_sync.download_dir(str(uri), local_root)
            if not downloaded:
                raise ValueError(f"no files found at RLVR 0.1.0-569 URI: {uri}")
        else:
            local_root = Path(uri)

        mf_path = local_root / "manifest.json"
        if not mf_path.is_file():
            raise ValueError(f"missing manifest.json under {local_root}")
        try:
            manifest = json.loads(mf_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"malformed manifest.json at {mf_path}: {exc}") from exc
        if not isinstance(manifest, dict):
            raise ValueError(f"manifest.json at {mf_path} must be a JSON object")

        if manifest.get("kind") != "rlvr_prompts":
            raise ValueError(
                f"{mf_path}: expected kind='rlvr_prompts', got {manifest.get('kind')!r}"
            )
        if manifest.get("release_id") != expected_release_id:
            raise ValueError(
                f"{mf_path}: expected release_id={expected_release_id!r}, got {manifest.get('release_id')!r}"
            )
        n_records = manifest.get("n_records")
        if isinstance(n_records, bool) or not isinstance(n_records, int) or n_records <= 0:
            raise ValueError(f"{mf_path}: expected n_records > 0, got {n_records!r}")

        decontam = manifest.get("decontamination")
        if not isinstance(decontam, dict) or decontam.get("zero_overlap_verified") is not True:
            raise ValueError(f"{mf_path}: decontamination.zero_overlap_verified must be True")
        benchmarks = decontam.get("benchmarks")
        if not isinstance(benchmarks, dict):
            raise ValueError(f"{mf_path}: missing decontamination.benchmarks mapping")
        missing_benches = [b for b in STAGE6_EVAL_BENCHMARKS if b not in benchmarks]
        if missing_benches:
            raise ValueError(
                f"{mf_path}: decontamination.benchmarks missing required Stage 6 benchmark(s): {missing_benches}"
            )

        sources_map = manifest.get("sources")
        if not isinstance(sources_map, dict) or not sources_map:
            raise ValueError(f"{mf_path}: missing non-empty 'sources' mapping")
        for raw_src_name in sources_map:
            if not isinstance(raw_src_name, str) or not raw_src_name:
                raise ValueError(
                    f"{mf_path}: invalid source name {raw_src_name!r} in manifest.sources"
                )
            if "/" in raw_src_name or "\\" in raw_src_name or ".." in raw_src_name:
                raise ValueError(
                    f"{mf_path}: invalid source name {raw_src_name!r} in manifest.sources"
                )
            assert_dataset_allowed(raw_src_name)
            if raw_src_name not in DEFAULT_RLVR_569_SOURCES:
                raise ValueError(
                    f"{mf_path}: unknown RLVR 0.1.0-569 source {raw_src_name!r} in manifest.sources"
                )
            rel_check = f"sources/{raw_src_name}.jsonl"
            if Path(rel_check).parts != ("sources", f"{raw_src_name}.jsonl"):
                raise ValueError(
                    f"{mf_path}: invalid source payload path {rel_check!r} for source {raw_src_name!r}"
                )

        files_meta = manifest.get("files")
        if not isinstance(files_meta, dict):
            raise ValueError(f"{mf_path}: missing 'files' digest mapping")
        for required_rel in ("quarantine.jsonl", "preflight_report.json"):
            if required_rel not in files_meta:
                raise ValueError(f"{mf_path}: missing required file entry {required_rel!r}")
        for src_name in sources_map:
            rel = f"sources/{src_name}.jsonl"
            if rel not in files_meta:
                raise ValueError(f"{mf_path}: missing source payload entry {rel!r}")

        def _validate_int_map(raw_map: Any, field_name: str) -> dict[str, int]:
            if not isinstance(raw_map, dict):
                raise ValueError(f"{mf_path}: {field_name!r} must be a JSON object")
            parsed: dict[str, int] = {}
            for k, v in raw_map.items():
                if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                    raise ValueError(
                        f"{mf_path}: {field_name}[{k!r}] must be a non-negative int, got {v!r}"
                    )
                parsed[str(k)] = v
            return parsed

        expected_sources_map = _validate_int_map(sources_map, "sources")
        expected_langs_map = _validate_int_map(manifest.get("languages"), "languages")
        expected_lics_map = _validate_int_map(manifest.get("licenses"), "licenses")
        for lic_key in expected_lics_map:
            if not is_permissive_spdx(lic_key):
                raise ValueError(
                    f"{mf_path}: non-permissive SPDX license {lic_key!r} in manifest.licenses"
                )

        # Verify byte sizes & SHA-256 digests for every registered file.
        resolved_root = local_root.resolve()
        for rel, meta in files_meta.items():
            if not isinstance(meta, dict) or not meta.get("sha256"):
                raise ValueError(f"{mf_path}: missing SHA-256 entry for {rel!r}")
            rel_path = Path(rel)
            if rel_path.is_absolute():
                raise ValueError(f"{mf_path}: file path {rel!r} must be relative")
            fpath = (local_root / rel_path).resolve()
            if not fpath.is_relative_to(resolved_root):
                raise ValueError(f"{mf_path}: file path {rel!r} escapes artifact root")
            if not fpath.is_file():
                raise ValueError(f"{mf_path}: missing published file {rel!r}")
            actual_bytes = fpath.stat().st_size
            expected_bytes = meta.get("bytes")
            if (
                isinstance(expected_bytes, bool)
                or not isinstance(expected_bytes, int)
                or expected_bytes < 0
            ):
                raise ValueError(
                    f"{rel}: missing or invalid bytes metadata {expected_bytes!r} (expected non-negative int)"
                )
            if actual_bytes != expected_bytes:
                raise ValueError(
                    f"{rel}: byte size mismatch — expected {expected_bytes}, got {actual_bytes}"
                )
            actual_sha = r2_sync.sha256_file(fpath)
            if actual_sha != meta["sha256"]:
                raise ValueError(
                    f"{rel}: SHA-256 mismatch — expected {meta['sha256']}, got {actual_sha}"
                )

        # Verify preflight_report.json is valid JSON object.
        pf_path = local_root / "preflight_report.json"
        try:
            pf_obj = json.loads(pf_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"preflight_report.json: malformed JSON: {exc}") from exc
        if not isinstance(pf_obj, dict):
            raise ValueError("preflight_report.json: expected JSON object")

        # Load quarantine.jsonl (source, normalized_id) keys.
        quarantined_keys: set[tuple[str, str]] = set()
        q_path = local_root / "quarantine.jsonl"
        for lineno, line in enumerate(q_path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                q_row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"quarantine.jsonl:{lineno}: malformed JSON: {exc}") from exc
            if not isinstance(q_row, dict) or not q_row.get("id") or not q_row.get("source"):
                raise ValueError(f"quarantine.jsonl:{lineno}: missing 'source' or 'id'")
            q_src = str(q_row["source"]).strip()
            q_id = normalize_instance_id(q_row["id"])
            if not q_src or not q_id:
                raise ValueError(f"quarantine.jsonl:{lineno}: empty 'source' or 'id'")
            quarantined_keys.add((q_src, q_id))

        manifest_n_quarantined = manifest.get("n_quarantined")
        if (
            isinstance(manifest_n_quarantined, bool)
            or not isinstance(manifest_n_quarantined, int)
            or manifest_n_quarantined < 0
            or len(quarantined_keys) != manifest_n_quarantined
        ):
            raise ValueError(
                f"{mf_path}: n_quarantined mismatch — manifest={manifest_n_quarantined!r}, "
                f"quarantine.jsonl={len(quarantined_keys)}"
            )

        decon_index = _resolve_decontamination_index(
            decontamination_index,
            eval_blocklist,
            require_external_blocklist=require_external_blocklist,
        )

        actual_source_counts: dict[str, int] = {}
        actual_lang_counts: dict[str, int] = {}
        actual_lic_counts: dict[str, int] = {}
        total_actual = 0

        for src_name in expected_sources_map:
            rel = f"sources/{src_name}.jsonl"
            fpath = local_root / rel
            count = 0
            with open(fpath, "r", encoding="utf-8") as fh:
                for lineno, line in enumerate(fh, start=1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"{rel}:{lineno}: malformed JSON: {exc}") from exc
                    if not isinstance(row, dict):
                        raise ValueError(f"{rel}:{lineno}: expected JSON object")
                    _assert_no_forbidden_trajectory_keys(row, str(src_name))
                    rid = str(row.get("id") or "")
                    if not rid:
                        raise ValueError(f"{rel}:{lineno}: missing task 'id'")
                    norm_rid = normalize_instance_id(rid)
                    raw_row_src = str(row.get("source") or "").strip()
                    if raw_row_src != str(src_name):
                        raise ValueError(
                            f"{rel}:{lineno}: row source {raw_row_src!r} does not match expected source {src_name!r}"
                        )
                    if (str(src_name), norm_rid) in quarantined_keys:
                        raise ValueError(
                            f"{rel}:{lineno}: quarantined task id {rid!r} found in active prompt set"
                        )
                    raw_lic = row.get("repo_license") or row.get("license")
                    if not is_permissive_spdx(raw_lic):
                        raise ValueError(
                            f"{rel}:{lineno}: non-permissive SPDX license {raw_lic!r}"
                        )
                    overlap = decon_index.match_record(row)
                    if overlap is not None:
                        bench, layer = overlap
                        raise ValueError(
                            f"{rel}:{lineno}: Stage 6 eval overlap detected "
                            f"(benchmark={bench}, layer={layer}, id={rid!r})"
                        )
                    lang = str(row.get("language") or "unknown")
                    lic = normalize_spdx_label(raw_lic)
                    actual_lang_counts[lang] = actual_lang_counts.get(lang, 0) + 1
                    actual_lic_counts[lic] = actual_lic_counts.get(lic, 0) + 1
                    count += 1
            file_n_records = files_meta[rel].get("n_records")
            if (
                isinstance(file_n_records, bool)
                or not isinstance(file_n_records, int)
                or file_n_records < 0
            ):
                raise ValueError(
                    f"{rel}: missing or invalid files.n_records metadata {file_n_records!r} (expected non-negative int)"
                )
            if file_n_records != count:
                raise ValueError(
                    f"{rel}: files.n_records mismatch — manifest={file_n_records!r}, actual={count}"
                )
            actual_source_counts[str(src_name)] = count
            total_actual += count

        if total_actual != n_records:
            raise ValueError(
                f"{mf_path}: n_records mismatch — manifest={n_records}, actual={total_actual}"
            )
        if actual_source_counts != expected_sources_map:
            raise ValueError(
                f"{mf_path}: sources count mismatch — manifest={sources_map}, actual={actual_source_counts}"
            )
        if actual_lang_counts != expected_langs_map:
            raise ValueError(
                f"{mf_path}: languages count mismatch — manifest={manifest.get('languages')}, actual={actual_lang_counts}"
            )
        if actual_lic_counts != expected_lics_map:
            raise ValueError(
                f"{mf_path}: licenses count mismatch — manifest={manifest.get('licenses')}, actual={actual_lic_counts}"
            )

        return {
            "kind": "rlvr_prompts",
            "release_id": expected_release_id,
            "uri": str(uri),
            "n_records": total_actual,
            "n_quarantined": len(quarantined_keys),
            "sources": actual_source_counts,
            "languages": dict(sorted(actual_lang_counts.items())),
            "licenses": dict(sorted(actual_lic_counts.items())),
            "verified_files": sorted(files_meta.keys()),
            "zero_overlap_verified": True,
            "blocklist_coverage": decon_index.blocklist_coverage,
            "external_blocklist_loaded": decon_index.external_blocklist_loaded,
        }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Materialize, decontaminate, pre-flight verify, and publish RLVR 0.1.0-569 prompt sets."
    )
    ap.add_argument(
        "--sources",
        nargs="+",
        default=list(DEFAULT_RLVR_569_SOURCES),
        help="RLVR sources to materialize (default: all 6 #569 sources).",
    )
    ap.add_argument(
        "--swe-smith-langs",
        nargs="+",
        default=list(DEFAULT_SWE_SMITH_LANGS),
        help="Language suffixes for multilingual procedural SWE-smith-[lang] splits.",
    )
    ap.add_argument(
        "--out",
        default=DEFAULT_RLVR_569_OUT_URI,
        help=f"Output directory or fsspec/R2 URI (default: {DEFAULT_RLVR_569_OUT_URI}).",
    )
    ap.add_argument("--max-per-source", type=int, default=None, help="Optional per-source row cap.")
    ap.add_argument(
        "--eval-blocklist",
        default=None,
        help="Optional JSON or JSONL Stage 6 eval decontamination blocklist path.",
    )
    ap.add_argument(
        "--preflight-engine",
        choices=("docker", "podman", "auto"),
        default="auto",
        help="Container engine for sandbox pre-flight (default: auto).",
    )
    ap.add_argument(
        "--preflight-sample-per-stratum",
        type=int,
        default=5,
        help="Stratified sample count per (source, language) bucket (default: 5).",
    )
    ap.add_argument(
        "--preflight-repeats",
        type=int,
        default=2,
        help="Repeated baseline verifier runs per sampled task for flake detection (default: 2).",
    )
    ap.add_argument(
        "--preflight-timeout-s",
        type=float,
        default=60.0,
        help="Per-run container timeout in seconds during pre-flight (default: 60.0).",
    )
    ap.add_argument(
        "--pull-missing-images",
        action="store_true",
        default=False,
        help="Attempt to pull missing container images once during pre-flight.",
    )
    ap.add_argument(
        "--skip-preflight",
        action="store_true",
        default=False,
        help="Skip container pre-flight execution (recorded explicitly in manifest.json).",
    )
    ap.add_argument(
        "--verify",
        action="store_true",
        default=False,
        help="Run verify_rlvr_569_uri() immediately after publication.",
    )
    ap.add_argument(
        "--verify-only",
        action="store_true",
        default=False,
        help="Only verify an existing published RLVR 0.1.0-569 URI without materializing.",
    )
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = _build_arg_parser()
    args = ap.parse_args(argv)

    if args.verify_only:
        summary = verify_rlvr_569_uri(args.out, eval_blocklist=args.eval_blocklist)
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    pf_cfg = PreflightConfig(
        engine=args.preflight_engine,
        sample_per_stratum=args.preflight_sample_per_stratum,
        repeat_runs=args.preflight_repeats,
        timeout_s=args.preflight_timeout_s,
        pull_missing=args.pull_missing_images,
    )
    manifest = materialize_rlvr_569(
        args.out,
        sources=args.sources,
        swe_smith_langs=args.swe_smith_langs,
        max_per_source=args.max_per_source,
        eval_blocklist=args.eval_blocklist,
        preflight_config=pf_cfg,
        skip_preflight=args.skip_preflight,
    )
    result: dict[str, Any] = {"manifest": manifest}
    if args.verify:
        result["verification"] = verify_rlvr_569_uri(args.out, eval_blocklist=args.eval_blocklist)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Portable snapshot stager for `UPSTREAM_OFFICIAL_DOCS` (#570).

Shallow-clones (via `git clone --depth 1 --filter=blob:none --sparse`) or reads local
mirrors of registered `UPSTREAM_OFFICIAL_DOCS` repositories, extracts documentation
subtrees only, tags every record with its exact `doc_source` and license from
`UPSTREAM_OFFICIAL_DOCS_LICENSES`, and writes normalized `.jsonl.gz` partitions plus
`manifest.json` directly consumable by `--official-docs-dir` / `iter_official_docs_records`.

ABOVE THE SEAM — pure Python stdlib + `src.data.corpus_registry` / `src.data.r2_sync`,
zero `mlx`, `torch`, `bitsandbytes`, or `datatrove` imports (guarded by
`tests/test_import_guard.py`).
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .corpus_registry import UPSTREAM_OFFICIAL_DOCS, UPSTREAM_OFFICIAL_DOCS_LICENSES
from .r2_sync import _atomic_write_text_local, _fs_for, upload_json_atomic

#: Registered documentation subtrees per `UPSTREAM_OFFICIAL_DOCS` repository.
OFFICIAL_DOCS_SUBPATHS: Dict[str, Tuple[str, ...]] = {
    "typescript-website": ("packages/documentation/copy/en",),
    "mdn-content": ("files/en-us",),
    "rust-book": ("src",),
    "cargo-book": ("src/doc/src",),
    "kubernetes-website": ("content/en/docs",),
    "python-docs": ("Doc",),
    "rfcs": (".",),
    "mcp-spec": ("docs",),
    "agent-skills-spec": ("docs", "specification"),
    "firecrawl-docs": (".",),
    "nodejs-docs": ("doc/api",),
    "nextjs-docs": ("docs",),
    "docker-docs": ("content",),
    "llvm-docs": ("llvm/docs", "clang/docs"),
}

#: Allowed documentation file extensions extracted from upstream repositories.
DOC_FILE_EXTENSIONS: Tuple[str, ...] = (".md", ".mdx", ".rst", ".txt", ".adoc")

#: Canonical lookup from doc source name -> `(name, repo_url, license)`.
_OFFICIAL_DOCS_BY_NAME: Dict[str, Tuple[str, str, str]] = {
    name: (name, url, lic) for name, url, lic in UPSTREAM_OFFICIAL_DOCS
}


def _is_git_repo_url(url: str) -> bool:
    """Return True if `url` is a Git-cloneable repository URL."""
    u = url.strip().lower()
    return (
        u.endswith(".git")
        or u.startswith(("https://github.com/", "https://gitlab.com/", "https://codeberg.org/", "git@", "ssh://"))
    )


#: Non-Git `UPSTREAM_OFFICIAL_DOCS` sources that require `--local-mirror` (e.g. `rfcs`).
NON_GIT_OFFICIAL_DOCS: Tuple[str, ...] = tuple(
    name for name, url, _lic in UPSTREAM_OFFICIAL_DOCS if not _is_git_repo_url(url)
)

#: Default Git-backed `UPSTREAM_OFFICIAL_DOCS` sources staged when `--only-doc-sources` is omitted.
DEFAULT_GIT_OFFICIAL_DOCS: Tuple[str, ...] = tuple(
    name for name, url, _lic in UPSTREAM_OFFICIAL_DOCS if _is_git_repo_url(url)
)


def parse_only_doc_sources(raw: Optional[str | Sequence[str]]) -> Optional[Tuple[str, ...]]:
    """Parse a comma-separated string or sequence of official-docs source names."""
    if raw is None:
        return None
    if isinstance(raw, str):
        items = [part.strip() for part in raw.split(",") if part.strip()]
    else:
        items = [str(part).strip() for part in raw if str(part).strip()]
    if not items:
        raise ValueError("--only-doc-sources must specify at least one official-docs source name")
    seen: List[str] = []
    for item in items:
        if item not in seen:
            seen.append(item)
    return tuple(seen)


def validate_only_doc_sources(only_doc_sources: Sequence[str] | str) -> Tuple[str, ...]:
    """Validate `--only-doc-sources` names against `UPSTREAM_OFFICIAL_DOCS` before cloning."""
    parsed = parse_only_doc_sources(only_doc_sources)
    assert parsed is not None
    valid_names = sorted(UPSTREAM_OFFICIAL_DOCS_LICENSES.keys())
    unknown = [name for name in parsed if name not in UPSTREAM_OFFICIAL_DOCS_LICENSES]
    if unknown:
        raise ValueError(
            f"Unknown --only-doc-sources entries: {unknown}. "
            f"Valid UPSTREAM_OFFICIAL_DOCS names: {', '.join(valid_names)}"
        )
    return parsed


def _sparse_shallow_clone(
    repo_url: str,
    subpaths: Sequence[str],
    dst_dir: Path,
    *,
    timeout: int = 300,
) -> None:
    """Shallow-clone `repo_url`, using blobless sparse checkout when `subpaths` is non-empty."""
    clean_subpaths = [p.strip("/") for p in subpaths if p and p.strip("/") and p.strip() != "."]
    if not clean_subpaths:
        clone_cmd = [
            "git",
            "clone",
            "--depth",
            "1",
            "--",
            repo_url,
            str(dst_dir),
        ]
        res = subprocess.run(clone_cmd, capture_output=True, text=True, timeout=timeout)
        if res.returncode != 0:
            raise RuntimeError(
                f"git clone failed for {repo_url!r}: {res.stderr.strip() or res.stdout.strip()}"
            )
        return

    clone_cmd = [
        "git",
        "clone",
        "--depth",
        "1",
        "--filter=blob:none",
        "--sparse",
        "--",
        repo_url,
        str(dst_dir),
    ]
    res = subprocess.run(clone_cmd, capture_output=True, text=True, timeout=timeout)
    if res.returncode != 0:
        # Local file:// / bare repos may not support --filter=blob:none on older git; retry plain sparse clone.
        shutil.rmtree(dst_dir, ignore_errors=True)
        fallback_cmd = [
            "git",
            "clone",
            "--depth",
            "1",
            "--sparse",
            "--",
            repo_url,
            str(dst_dir),
        ]
        res = subprocess.run(fallback_cmd, capture_output=True, text=True, timeout=timeout)
        if res.returncode != 0:
            raise RuntimeError(
                f"git clone failed for {repo_url!r}: {res.stderr.strip() or res.stdout.strip()}"
            )

    sp_cmd = ["git", "-C", str(dst_dir), "sparse-checkout", "set", "--", *clean_subpaths]
    sp_res = subprocess.run(sp_cmd, capture_output=True, text=True, timeout=timeout)
    if sp_res.returncode != 0:
        raise RuntimeError(
            f"git sparse-checkout set {clean_subpaths} failed for {repo_url!r}: "
            f"{sp_res.stderr.strip() or sp_res.stdout.strip()}"
        )


def _collect_doc_files(repo_root: Path, subpaths: Sequence[str]) -> List[Tuple[str, Path]]:
    """Collect sorted `(rel_posix_path, abs_path)` documentation files under configured `subpaths`."""
    roots: List[Path] = []
    clean_subpaths = [p.strip("/") for p in subpaths if p and p.strip()]
    if not clean_subpaths or clean_subpaths == ["."]:
        roots = [repo_root]
    else:
        for sp in clean_subpaths:
            cand = repo_root / sp
            if cand.exists():
                roots.append(cand)

    found: Dict[str, Path] = {}
    for base in roots:
        if base.is_file():
            if base.suffix.lower() in DOC_FILE_EXTENSIONS:
                rel = base.relative_to(repo_root).as_posix()
                found[rel] = base
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
            for fname in sorted(filenames):
                p = Path(dirpath) / fname
                if p.suffix.lower() not in DOC_FILE_EXTENSIONS:
                    continue
                rel = p.relative_to(repo_root).as_posix()
                found[rel] = p

    return sorted(found.items(), key=lambda item: item[0])


def _is_bare_git_repo(path: Path) -> bool:
    return path.is_dir() and (path / "HEAD").is_file() and (path / "objects").is_dir() and not (path / ".git").exists()


def stage_official_docs(
    out_uri: str | Path,
    *,
    only_doc_sources: Optional[Sequence[str] | str] = None,
    local_mirrors: Optional[Mapping[str, str | Path]] = None,
    max_files_per_source: int = -1,
    min_chars: int = 1,
    git_timeout: int = 300,
) -> Dict[str, Any]:
    """Stage `UPSTREAM_OFFICIAL_DOCS` snapshots into `.jsonl.gz` partitions + `manifest.json`.

    Supports both local directories and fsspec/R2 URIs (`s3://`, `memory://`). When
    `local_mirrors` maps a doc source name to a local directory or bare git repository,
    reads from that mirror with zero network access.
    """
    if only_doc_sources is not None:
        selected_names = validate_only_doc_sources(only_doc_sources)
    else:
        mirror_keys = set(local_mirrors.keys()) if local_mirrors else set()
        selected_names = tuple(
            name
            for name, url, _lic in UPSTREAM_OFFICIAL_DOCS
            if _is_git_repo_url(url) or name in mirror_keys
        )

    out_uri_str = str(out_uri).rstrip("/")
    is_remote = out_uri_str.startswith(("s3://", "memory://"))
    fs, root = _fs_for(out_uri_str)
    root = root.rstrip("/")
    if root:
        fs.makedirs(root, exist_ok=True)

    sources_meta: Dict[str, Dict[str, Any]] = {}
    partitions: List[str] = []
    total_docs = 0
    total_bytes = 0

    for name in selected_names:
        _src_name, repo_url, expected_license = _OFFICIAL_DOCS_BY_NAME[name]
        subpaths = OFFICIAL_DOCS_SUBPATHS.get(name, (".",))

        with tempfile.TemporaryDirectory(prefix=f"gorgon_docs_{name}_") as tmp_str:
            tmp_dir = Path(tmp_str)
            if local_mirrors is not None and name in local_mirrors:
                mirror_path = Path(local_mirrors[name])
                if not mirror_path.exists():
                    raise FileNotFoundError(f"Local mirror for {name!r} not found: {mirror_path}")
                if _is_bare_git_repo(mirror_path):
                    repo_root = tmp_dir / "repo"
                    _sparse_shallow_clone(str(mirror_path), subpaths, repo_root, timeout=git_timeout)
                else:
                    repo_root = mirror_path
            else:
                if not _is_git_repo_url(repo_url):
                    raise ValueError(
                        f"Official-docs source {name!r} uses non-Git URL {repo_url!r} and cannot be "
                        f"git-cloned directly; pass --local-mirror {name}=<path> to stage it locally"
                    )
                repo_root = tmp_dir / "repo"
                _sparse_shallow_clone(repo_url, subpaths, repo_root, timeout=git_timeout)

            doc_files = _collect_doc_files(repo_root, subpaths)
            if max_files_per_source >= 0:
                doc_files = doc_files[:max_files_per_source]

            part_name = f"{name}.jsonl.gz"
            local_gz = tmp_dir / part_name
            src_docs = 0
            src_bytes = 0

            with gzip.open(local_gz, "wt", encoding="utf-8") as gz:
                for rel_path, abs_path in doc_files:
                    text = abs_path.read_text(encoding="utf-8", errors="replace")
                    if len(text.strip()) < min_chars:
                        continue
                    record = {
                        "text": text,
                        "id": f"{name}/{rel_path}",
                        "doc_source": name,
                        "source": name,
                        "license": expected_license,
                        "lang": "en",
                        "path": rel_path,
                        "metadata": {
                            "doc_source": name,
                            "official_source": name,
                            "source": name,
                            "license": expected_license,
                            "domain": "official_docs",
                            "dataset": "upstream/official-docs",
                            "repo_url": repo_url,
                            "path": rel_path,
                            "is_code": False,
                        },
                    }
                    line = json.dumps(record, ensure_ascii=False) + "\n"
                    gz.write(line)
                    src_docs += 1
                    src_bytes += len(line.encode("utf-8"))

            dst_part = f"{root}/{part_name}" if root else part_name
            fs.put_file(str(local_gz), dst_part)

            partitions.append(part_name)
            total_docs += src_docs
            total_bytes += src_bytes
            sources_meta[name] = {
                "url": repo_url,
                "license": expected_license,
                "subpaths": list(subpaths),
                "document_count": src_docs,
                "total_bytes": src_bytes,
                "partition": part_name,
            }

    # Remove stale .jsonl.gz partitions left from prior staging runs in the same output directory.
    selected_parts = set(partitions)
    try:
        existing_entries = fs.ls(root, detail=False) if root and fs.exists(root) else []
    except Exception:
        existing_entries = []
    for entry in existing_entries:
        entry_str = str(entry).rstrip("/")
        fname = entry_str.rsplit("/", 1)[-1]
        if fname.endswith(".jsonl.gz") and fname not in selected_parts:
            try:
                if fs.isfile(entry_str):
                    fs.rm(entry_str)
            except FileNotFoundError:
                pass

    manifest: Dict[str, Any] = {
        "dataset": "upstream/official-docs",
        "destination_uri": out_uri_str,
        "document_count": total_docs,
        "total_documents": total_docs,
        "total_bytes": total_bytes,
        "sources": sources_meta,
        "partitions": partitions,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    if is_remote:
        upload_json_atomic(manifest, f"{out_uri_str}/manifest.json")
    else:
        _atomic_write_text_local(Path(root) / "manifest.json", json.dumps(manifest, indent=2))

    return manifest


def _parse_local_mirrors(entries: Optional[Sequence[str]]) -> Optional[Dict[str, Path]]:
    if not entries:
        return None
    mirrors: Dict[str, Path] = {}
    for entry in entries:
        if "=" not in entry:
            raise ValueError(f"--local-mirror must be <doc_source>=<path>, got {entry!r}")
        name, path_str = entry.split("=", 1)
        name = name.strip()
        path_str = path_str.strip()
        if not name or not path_str:
            raise ValueError(f"--local-mirror must be <doc_source>=<path>, got {entry!r}")
        mirrors[name] = Path(path_str)
    return mirrors


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out",
        required=True,
        help="Destination directory or R2/fsspec URI for staged official-docs snapshots",
    )
    ap.add_argument(
        "--only-doc-sources",
        default=None,
        help="Comma-separated subset of UPSTREAM_OFFICIAL_DOCS sources (e.g. nodejs-docs,nextjs-docs,docker-docs,llvm-docs)",
    )
    ap.add_argument(
        "--max-files-per-source",
        type=int,
        default=-1,
        help="Optional cap on documentation files extracted per repository (-1 = no cap)",
    )
    ap.add_argument(
        "--local-mirror",
        action="append",
        default=None,
        help="Repeatable <doc_source>=<local_path> mirror override for offline staging",
    )
    args = ap.parse_args(argv)

    mirrors = _parse_local_mirrors(args.local_mirror)
    manifest = stage_official_docs(
        args.out,
        only_doc_sources=args.only_doc_sources,
        local_mirrors=mirrors,
        max_files_per_source=args.max_files_per_source,
    )
    print(
        f"Staged official docs -> {args.out} "
        f"({manifest['document_count']} docs across {len(manifest['sources'])} source(s))"
    )


if __name__ == "__main__":
    main()

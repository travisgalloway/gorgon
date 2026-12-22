"""Unit tests for incremental `--only-sources`, atomic R2 delta manifest merge, and priority token caps (#576)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from unittest import mock

import pytest

from src.data import datatrove_pipeline as dt


def test_only_sources_validation_and_blend_filtering() -> None:
    """--only-sources filters canonical registry sources and rejects unknown names before execution (#576)."""
    validated = dt.validate_only_sources(
        ["stack-github-issues", "finepdfs-edu", "commitpackft", "official-docs"]
    )
    assert validated == ("stack-github-issues", "finepdfs-edu", "commitpackft", "official-docs")

    specs, _ = dt.resolve_stage_blend(
        "base",
        only_sources=["stack-github-issues", "finepdfs-edu"],
        skip_official_docs=False,
    )
    assert [s.name for s in specs] == ["stack-github-issues", "finepdfs-edu"]
    assert sum(s.weight for s in specs) == pytest.approx(1.0)

    with pytest.raises(ValueError, match="Unknown --only-sources"):
        dt.validate_only_sources(["stack-github-issues", "nonexistent-source-xyz"])


def test_atomic_delta_manifest_merge_and_priority_token_cap(tmp_path: Path) -> None:
    """Delta merge appends SHA-256 shards untouched and enforces priority ordering under token_cap (#576)."""
    stage_dir = tmp_path / "stage1-8k"
    stage_dir.mkdir()
    base_bin = stage_dir / "part-00000.bin"
    base_bin.write_bytes(b"\x01\x00" * 50)
    base_sha = hashlib.sha256(base_bin.read_bytes()).hexdigest()
    base_manifest = {
        "dtype": "uint16",
        "n_tokens": 1000,
        "shards": [
            {"name": "part-00000", "source": "fineweb-v1.4", "n_tokens": 600, "sha256": base_sha},
            {"name": "part-00001", "source": "stack-edu", "n_tokens": 400, "sha256": base_sha},
        ],
    }
    (stage_dir / "manifest.json").write_text(json.dumps(base_manifest), encoding="utf-8")

    delta_dir = tmp_path / "delta_out"
    delta_dir.mkdir()
    d1_bin = delta_dir / "delta-stack-github-issues-00000.bin"
    d1_bin.write_bytes(b"\x02\x00" * 250)
    (delta_dir / "delta-stack-github-issues-00000.bounds").write_bytes(b"\x00" * 250)
    (delta_dir / "delta-stack-github-issues-00000.domains").write_bytes(b"\x02" * 250)
    d2_bin = delta_dir / "delta-official-docs-00000.bin"
    d2_bin.write_bytes(b"\x03\x00" * 250)
    (delta_dir / "delta-official-docs-00000.bounds").write_bytes(b"\x00" * 250)
    (delta_dir / "delta-official-docs-00000.domains").write_bytes(b"\x06" * 250)
    delta_manifest = {
        "dtype": "uint16",
        "n_tokens": 500,
        "has_domains": True,
        "shards": [
            {"name": "delta-stack-github-issues-00000", "source": "stack-github-issues", "n_tokens": 250},
            {"name": "delta-official-docs-00000", "source": "official-docs", "n_tokens": 250},
        ],
    }
    (delta_dir / "manifest.json").write_text(json.dumps(delta_manifest), encoding="utf-8")

    merged = dt.publish_delta_shards_atomic(
        delta_dir,
        str(stage_dir),
        stage_name="stage1-8k",
        token_cap=900,
    )
    assert merged["n_tokens"] == 1500
    assert len(merged["shards"]) == 4
    assert merged["shards"][0]["name"] == "part-00000"
    assert merged["shards"][0]["sha256"] == base_sha
    assert (stage_dir / "delta-stack-github-issues-00000.bin").is_file()
    assert (stage_dir / "delta-official-docs-00000.bin").is_file()
    assert merged["shards"][2]["sha256"] == hashlib.sha256(d1_bin.read_bytes()).hexdigest()
    assert merged["selected_shards"] == [
        "part-00001",
        "delta-official-docs-00000",
        "delta-stack-github-issues-00000",
    ]
    assert merged["selected_n_tokens"] == 900
    assert "part-00000" not in merged["selected_shards"]
    assert merged["stage_token_cap"] == 900

    # Idempotent retry of the exact same delta directory must not duplicate shards or fail
    merged_retry = dt.publish_delta_shards_atomic(
        delta_dir,
        str(stage_dir),
        stage_name="stage1-8k",
        token_cap=900,
    )
    assert merged_retry["n_tokens"] == 1500
    assert len(merged_retry["shards"]) == 4

    with pytest.raises(ValueError, match="collision"):
        dt.merge_delta_manifest(
            merged,
            [{"name": "part-00000", "n_tokens": 10, "sha256": "abc"}],
            stage_name="stage1-8k",
        )


def test_build_corpus_cli_delta_merge_and_unknown_source_rejection(tmp_path: Path) -> None:
    """scripts/build_corpus.py validates --only-sources upfront and runs atomic delta merges (#576)."""
    import scripts.build_corpus as build_corpus

    stage_dir = tmp_path / "stage2-32k"
    stage_dir.mkdir()
    (stage_dir / "manifest.json").write_text(
        json.dumps({"dtype": "uint16", "n_tokens": 200, "shards": [
            {"name": "part-00000", "source": "fineweb-v1.4", "n_tokens": 200, "sha256": "aaa"}
        ]}),
        encoding="utf-8",
    )
    delta_dir = tmp_path / "delta"
    delta_dir.mkdir()
    (delta_dir / "delta-commitpackft-00000.bin").write_bytes(b"\x05\x00" * 150)
    (delta_dir / "delta-commitpackft-00000.bounds").write_bytes(b"\x00" * 150)
    (delta_dir / "delta-commitpackft-00000.domains").write_bytes(b"\x01" * 150)
    (delta_dir / "manifest.json").write_text(
        json.dumps({"dtype": "uint16", "n_tokens": 150, "has_domains": True, "shards": [
            {"name": "delta-commitpackft-00000", "source": "commitpackft", "n_tokens": 150}
        ]}),
        encoding="utf-8",
    )

    with mock.patch.object(
        sys,
        "argv",
        [
            "build_corpus.py",
            "--out", str(tmp_path / "unused"),
            "--only-sources", "commitpackft",
            "--shards-out", str(delta_dir),
            "--delta-merge-uri", str(stage_dir),
            "--delta-stage-name", "stage2-32k",
            "--stage-token-cap", "150",
        ],
    ):
        build_corpus.main()

    updated = json.loads((stage_dir / "manifest.json").read_text(encoding="utf-8"))
    assert updated["n_tokens"] == 350
    assert updated["selected_shards"] == ["delta-commitpackft-00000"]

    with mock.patch.object(
        sys,
        "argv",
        ["build_corpus.py", "--out", str(tmp_path / "unused"), "--only-sources", "bad-source-name"],
    ):
        with pytest.raises(ValueError, match="Unknown --only-sources"):
            build_corpus.main()


def test_build_corpus_cli_threads_only_sources_and_combined_delta_merge(tmp_path: Path) -> None:
    """--stage ... --only-sources threads into build_stage_shards and combined --delta-merge-uri merges atomically."""
    import scripts.build_corpus as build_corpus

    stage_out = tmp_path / "stage_delta_out"
    target_stage = tmp_path / "stage1-8k"
    target_stage.mkdir()
    (target_stage / "manifest.json").write_text(
        json.dumps({"dtype": "uint16", "n_tokens": 100, "shards": [
            {"name": "part-00000", "source": "fineweb-v1.4", "n_tokens": 100, "sha256": "aaa"}
        ]}),
        encoding="utf-8",
    )

    captured: dict = {}

    def _fake_build_stage_shards(stage, out_dir, **kwargs):
        captured["stage"] = stage
        captured["out_dir"] = out_dir
        captured["only_sources"] = kwargs.get("only_sources")
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "delta-stack-edu-00000.bin").write_bytes(b"\x01\x00" * 64)
        (out_p / "delta-stack-edu-00000.bounds").write_bytes(b"\x00" * 64)
        (out_p / "delta-stack-edu-00000.domains").write_bytes(b"\x01" * 64)
        manifest = {
            "dtype": "uint16",
            "n_tokens": 64,
            "has_domains": True,
            "shards": [{"name": "delta-stack-edu-00000", "source": "stack-edu", "n_tokens": 64}],
        }
        (out_p / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return manifest

    with mock.patch.object(dt, "build_stage_shards", side_effect=_fake_build_stage_shards), mock.patch.object(
        sys,
        "argv",
        [
            "build_corpus.py",
            "--stage", "base",
            "--skip-official-docs",
            "--only-sources", "stack-edu",
            "--out", str(stage_out),
            "--delta-merge-uri", str(target_stage),
            "--delta-stage-name", "stage1-8k",
            "--no-decontam",
        ],
    ):
        build_corpus.main()

    assert captured["stage"] == "base"
    assert captured["only_sources"] == ("stack-edu",)
    merged = json.loads((target_stage / "manifest.json").read_text(encoding="utf-8"))
    assert merged["n_tokens"] == 164
    assert any(s["name"] == "delta-stack-edu-00000" for s in merged["shards"])

    # Also verify build_stage_shards itself filters records when only_sources is supplied
    rows_by_source = {
        "stack-edu": [{"text": "def f(x):\n    return x + 1\n", "language": "python", "license": "mit"}],
        "fineweb-edu": [{"text": "This source should be excluded by only_sources.\n", "license": "odc-by"}],
    }
    direct_out = tmp_path / "direct_only"
    m = dt.build_stage_shards(
        "base",
        direct_out,
        rows_by_source=rows_by_source,
        only_sources=["stack-edu"],
        seq_len=16,
        shard_size_mb=1,
        enforce_canaries=False,
        quality=False,
        license_filter=False,
        code_syntax_filter=False,
        scrub=False,
    )
    assert list(m["blend_weights"].keys()) == ["stack-edu"]


def test_delta_merge_fsspec_memory_sidecars_metadata_and_multistage(tmp_path: Path) -> None:
    """publish_delta_shards_atomic supports memory:// URIs, validates sidecars, preserves metadata,
    fails safely before manifest replacement, and merges Stage B into stage2-32k + stage3-64k (#570)."""
    import uuid
    import fsspec
    import scripts.build_corpus as build_corpus

    mem = fsspec.filesystem("memory")
    ns = f"delta570_{uuid.uuid4().hex}"
    s2_uri = f"memory://{ns}/stage2-32k"
    s3_uri = f"memory://{ns}/stage3-64k"
    delta_uri = f"memory://{ns}/delta-b"

    def _put_shard(root_uri: str, name: str, n_tokens: int, dom_val: int) -> dict:
        fs_root = root_uri.replace("memory://", "")
        mem.makedirs(fs_root, exist_ok=True)
        bin_bytes = b"\x04\x00" * n_tokens
        bounds_bytes = b"\x00" * n_tokens
        domains_bytes = bytes([dom_val]) * n_tokens
        with mem.open(f"{fs_root}/{name}.bin", "wb") as f:
            f.write(bin_bytes)
        with mem.open(f"{fs_root}/{name}.bounds", "wb") as f:
            f.write(bounds_bytes)
        with mem.open(f"{fs_root}/{name}.domains", "wb") as f:
            f.write(domains_bytes)
        return {
            "name": name,
            "n_tokens": n_tokens,
            "bytes": len(bin_bytes),
            "size_bytes": len(bin_bytes),
            "sha256": hashlib.sha256(bin_bytes).hexdigest(),
            "bounds_sha256": hashlib.sha256(bounds_bytes).hexdigest(),
            "domains_sha256": hashlib.sha256(domains_bytes).hexdigest(),
        }

    for st_name, st_uri in (("stage2-32k", s2_uri), ("stage3-64k", s3_uri)):
        base_entry = _put_shard(st_uri, "part-00000", 128, 1)
        base_entry["source"] = "stack-edu-anneal"
        base_manifest = {
            "dtype": "uint16",
            "seq_len": 32768 if st_name == "stage2-32k" else 65536,
            "n_tokens": 128,
            "has_domains": True,
            "domain_map": {"code": 1},
            "fim_metadata": {"fim_mode": "ast", "total_docs": 10, "fim_applied_docs": 5},
            "decontamination": {"applied": True, "overlap_count": 0, "zero_overlap_verified": True},
            "blend_weights": {"stack-edu-anneal": 1.0},
            "shards": [base_entry],
        }
        with mem.open(f"{st_uri.replace('memory://', '')}/manifest.json", "wb") as f:
            f.write(json.dumps(base_manifest).encode("utf-8"))

    delta_entry = _put_shard(delta_uri, "delta-569-stageb-part-00000", 64, 6)
    delta_entry["source"] = "commitpackft,official-docs-anneal"
    delta_manifest = {
        "dtype": "uint16",
        "n_tokens": 64,
        "has_domains": True,
        "domain_map": {"official_docs": 6},
        "fim_metadata": {"fim_mode": "ast", "total_docs": 4, "fim_applied_docs": 2},
        "decontamination": {"applied": True, "overlap_count": 0, "zero_overlap_verified": True},
        "blend_weights": {"commitpackft": 0.5, "official-docs-anneal": 0.5},
        "shards": [delta_entry],
    }
    with mem.open(f"{delta_uri.replace('memory://', '')}/manifest.json", "wb") as f:
        f.write(json.dumps(delta_manifest).encode("utf-8"))

    # Multi-stage publish via repeatable --delta-merge-target
    with mock.patch.object(
        sys,
        "argv",
        [
            "build_corpus.py",
            "--out", str(tmp_path / "unused"),
            "--shards-out", delta_uri,
            "--delta-merge-target", f"stage2-32k={s2_uri}",
            "--delta-merge-target", f"stage3-64k={s3_uri}",
        ],
    ):
        build_corpus.main()

    for st_name, st_uri in (("stage2-32k", s2_uri), ("stage3-64k", s3_uri)):
        m = json.loads(mem.cat(f"{st_uri.replace('memory://', '')}/manifest.json").decode("utf-8"))
        assert m["n_tokens"] == 192
        assert [s["name"] for s in m["shards"]] == ["part-00000", "delta-569-stageb-part-00000"]
        assert m["has_domains"] is True
        assert m["domain_map"]["code"] == 1 and m["domain_map"]["official_docs"] == 6
        assert m["fim_metadata"]["total_docs"] == 14
        assert m["fim_metadata"]["fim_applied_docs"] == 7
        assert m["decontamination"]["zero_overlap_verified"] is True
        assert sum(m["blend_weights"].values()) == pytest.approx(1.0)
        assert m["delta_merges"][-1]["stage_name"] == st_name
        appended = m["shards"][1]
        assert appended["bytes"] == 128 and appended["size_bytes"] == 128
        assert appended["bounds_sha256"] == delta_entry["bounds_sha256"]
        assert appended["domains_sha256"] == delta_entry["domains_sha256"]

    # Manifest-last safety: simulated upload error must leave target manifest.json untouched
    bad_delta = tmp_path / "bad_delta"
    bad_delta.mkdir()
    (bad_delta / "delta-569-fail-part-00000.bin").write_bytes(b"\x07\x00" * 32)
    (bad_delta / "delta-569-fail-part-00000.bounds").write_bytes(b"\x00" * 32)
    (bad_delta / "delta-569-fail-part-00000.domains").write_bytes(b"\x01" * 32)
    (bad_delta / "manifest.json").write_text(
        json.dumps({"dtype": "uint16", "n_tokens": 32, "has_domains": True, "shards": [
            {"name": "delta-569-fail-part-00000", "n_tokens": 32}
        ]}),
        encoding="utf-8",
    )
    before_bytes = mem.cat(f"{s2_uri.replace('memory://', '')}/manifest.json")
    with mock.patch("shutil.copyfileobj", side_effect=OSError("simulated R2 upload interruption")):
        with pytest.raises(OSError, match="simulated R2 upload interruption"):
            dt.publish_delta_shards_atomic(bad_delta, s2_uri, stage_name="stage2-32k")
    assert mem.cat(f"{s2_uri.replace('memory://', '')}/manifest.json") == before_bytes

    # Missing sidecar fails before touching target manifest
    missing_sc = tmp_path / "missing_sc"
    missing_sc.mkdir()
    (missing_sc / "delta-569-miss-part-00000.bin").write_bytes(b"\x07\x00" * 16)
    (missing_sc / "delta-569-miss-part-00000.bounds").write_bytes(b"\x00" * 16)
    (missing_sc / "manifest.json").write_text(
        json.dumps({"dtype": "uint16", "n_tokens": 16, "shards": [{"name": "delta-569-miss-part-00000", "n_tokens": 16}]}),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match=r"\.domains"):
        dt.publish_delta_shards_atomic(missing_sc, s2_uri, stage_name="stage2-32k")

    # Out-of-range .bounds flag (> 1) fails pre-upload validation even without bounds_sha256
    bad_bounds = tmp_path / "bad_bounds"
    bad_bounds.mkdir()
    (bad_bounds / "delta-569-oob-part-00000.bin").write_bytes(b"\x07\x00" * 16)
    (bad_bounds / "delta-569-oob-part-00000.bounds").write_bytes(b"\x00" * 15 + b"\x02")
    (bad_bounds / "delta-569-oob-part-00000.domains").write_bytes(b"\x01" * 16)
    (bad_bounds / "manifest.json").write_text(
        json.dumps({"dtype": "uint16", "n_tokens": 16, "shards": [{"name": "delta-569-oob-part-00000", "n_tokens": 16}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"out-of-range flag value"):
        dt.publish_delta_shards_atomic(bad_bounds, s2_uri, stage_name="stage2-32k")

    # Sidecar digest collision (same bin sha256 + n_tokens, different bounds_sha256) and missing sidecar checksum rejected
    base_m = json.loads(mem.cat(f"{s2_uri.replace('memory://', '')}/manifest.json").decode("utf-8"))
    conflicting = dict(base_m["shards"][1])
    conflicting["bounds_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="collision"):
        dt.merge_delta_manifest(base_m, [conflicting], stage_name="stage2-32k")
    # Existing shard lacking sidecar checksums cannot silently match an incoming shard with the same name
    import copy
    legacy_base_m = copy.deepcopy(base_m)
    legacy_base_m["shards"][1].pop("bounds_sha256", None)
    with pytest.raises(ValueError, match="collision"):
        dt.merge_delta_manifest(legacy_base_m, [dict(base_m["shards"][1])], stage_name="stage2-32k")
    with pytest.raises(ValueError, match="shard_prefix"):
        dt.merge_delta_manifest(
            base_m,
            [{"name": "../evil-00000", "n_tokens": 16, "sha256": "a" * 64}],
            stage_name="stage2-32k",
        )
    # seq_len mismatch between target stage and delta manifest rejected before uploading payloads
    seq_base_m = copy.deepcopy(base_m)
    seq_base_m["seq_len"] = 32768
    seq_base_m["n_sequences"] = 1
    with pytest.raises(ValueError, match="seq_len"):
        dt.merge_delta_manifest(
            seq_base_m,
            [{"name": "delta-569-seq-part-00000", "n_tokens": 32768, "n_sequences": 1, "sha256": "c" * 64}],
            stage_name="stage2-32k",
            delta_manifest_meta={"dtype": "uint16", "seq_len": 8192},
        )
    merged_seq = dt.merge_delta_manifest(
        seq_base_m,
        [{"name": "delta-569-seq-part-00000", "n_tokens": 32768, "n_sequences": 1, "sha256": "c" * 64}],
        stage_name="stage2-32k",
        delta_manifest_meta={"dtype": "uint16", "seq_len": 32768},
    )
    assert merged_seq["seq_len"] == 32768
    assert merged_seq["n_sequences"] == 1
    # Dtype mismatch (uint32 delta into uint16 target) rejected before uploading payloads
    with pytest.raises(ValueError, match="dtype"):
        dt.merge_delta_manifest(
            base_m,
            [{"name": "delta-569-u32-part-00000", "n_tokens": 16, "sha256": "b" * 64}],
            stage_name="stage2-32k",
            delta_manifest_meta={"dtype": "uint32"},
        )
    u32_dir = tmp_path / "u32_delta"
    u32_dir.mkdir()
    (u32_dir / "delta-569-u32-part-00000.bin").write_bytes(b"\x07\x00\x00\x00" * 16)
    (u32_dir / "delta-569-u32-part-00000.bounds").write_bytes(b"\x00" * 16)
    (u32_dir / "delta-569-u32-part-00000.domains").write_bytes(b"\x01" * 16)
    (u32_dir / "manifest.json").write_text(
        json.dumps({"dtype": "uint32", "n_tokens": 16, "shards": [{"name": "delta-569-u32-part-00000", "n_tokens": 16}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="dtype"):
        dt.publish_delta_shards_atomic(u32_dir, s2_uri, stage_name="stage2-32k")
    assert not mem.exists(f"{s2_uri.replace('memory://', '')}/delta-569-u32-part-00000.bin")

    # CLI fail-fast on invalid --shard-prefix and invalid --delta-merge-target stage name
    with mock.patch.object(sys, "argv", ["build_corpus.py", "--out", str(tmp_path / "u"), "--shard-prefix", "bad;rm"]):
        with pytest.raises(ValueError, match="shard_prefix"):
            build_corpus.main()
    with mock.patch.object(
        sys,
        "argv",
        ["build_corpus.py", "--out", str(tmp_path / "u"), "--delta-merge-target", "stage9-bad=memory://x/y"],
    ):
        with pytest.raises(SystemExit):
            build_corpus.main()


def test_official_docs_stager_local_mirrors_and_cli_hook(tmp_path: Path) -> None:
    """official_docs_stager extracts doc subtrees with exact UPSTREAM_OFFICIAL_DOCS_LICENSES (#570)."""
    from src.data.corpus_registry import UPSTREAM_OFFICIAL_DOCS_LICENSES
    from src.data.official_docs_stager import stage_official_docs, validate_only_doc_sources

    mirrors: dict[str, Path] = {}
    layout = {
        "nodejs-docs": ("doc/api/fs.md", "src/node_file.cc"),
        "nextjs-docs": ("docs/routing.mdx", "packages/next/index.ts"),
        "docker-docs": ("content/engine/cli.md", "cmd/docker/main.go"),
        "llvm-docs": ("llvm/docs/LangRef.rst", "llvm/lib/IR/Module.cpp"),
    }
    for name, (doc_rel, code_rel) in layout.items():
        repo_dir = tmp_path / "mirrors" / name
        doc_file = repo_dir / doc_rel
        doc_file.parent.mkdir(parents=True, exist_ok=True)
        doc_file.write_text(f"# {name} Documentation\nDetailed reference guide for {name} APIs.\n" * 3, encoding="utf-8")
        code_file = repo_dir / code_rel
        code_file.parent.mkdir(parents=True, exist_ok=True)
        code_file.write_text("// non-doc source file that must be ignored\n", encoding="utf-8")
        mirrors[name] = repo_dir

    staged_dir = tmp_path / "staged_docs"
    manifest = stage_official_docs(
        staged_dir,
        only_doc_sources="nodejs-docs,nextjs-docs,docker-docs,llvm-docs",
        local_mirrors=mirrors,
    )
    assert manifest["document_count"] == 4
    assert set(manifest["sources"].keys()) == {"nodejs-docs", "nextjs-docs", "docker-docs", "llvm-docs"}
    for name in ("nodejs-docs", "nextjs-docs", "docker-docs", "llvm-docs"):
        assert manifest["sources"][name]["license"] == UPSTREAM_OFFICIAL_DOCS_LICENSES[name]
        assert manifest["sources"][name]["document_count"] == 1

    # Directly consumable by iter_official_docs_records (--official-docs-dir)
    recs = list(dt.iter_official_docs_records(staged_dir))
    assert len(recs) == 4
    by_src = {r.meta["doc_source"]: r for r in recs}
    assert by_src["nodejs-docs"].license == "mit"
    assert by_src["nextjs-docs"].license == "mit"
    assert by_src["docker-docs"].license == "apache-2.0"
    assert by_src["llvm-docs"].license == "apache-2.0-with-llvm-exception"
    assert all("non-doc source file" not in r.text for r in recs)

    with pytest.raises(ValueError, match="Unknown --only-doc-sources"):
        validate_only_doc_sources(["nodejs-docs", "nonexistent-doc-repo"])

    # Empty repo / missing configured subpath handled gracefully with document_count == 0
    empty_repo = tmp_path / "mirrors" / "empty_nodejs"
    empty_repo.mkdir(parents=True)
    empty_out = tmp_path / "staged_empty"
    empty_m = stage_official_docs(
        empty_out,
        only_doc_sources="nodejs-docs",
        local_mirrors={"nodejs-docs": empty_repo},
    )
    assert empty_m["document_count"] == 0
    assert empty_m["sources"]["nodejs-docs"]["document_count"] == 0
    assert empty_m["sources"]["nodejs-docs"]["license"] == "mit"

    # Re-staging a subset into the same directory removes stale partitions and honors manifest.json
    subset_m = stage_official_docs(
        staged_dir,
        only_doc_sources="nodejs-docs",
        local_mirrors=mirrors,
    )
    assert subset_m["partitions"] == ["nodejs-docs.jsonl.gz"]
    assert (staged_dir / "nodejs-docs.jsonl.gz").exists()
    assert not (staged_dir / "nextjs-docs.jsonl.gz").exists()
    assert not (staged_dir / "docker-docs.jsonl.gz").exists()
    # Even if an unselected .jsonl.gz is dropped into staged_dir later, iter_official_docs_records honors manifest partitions
    import gzip
    with gzip.open(staged_dir / "docker-docs.jsonl.gz", "wt", encoding="utf-8") as gz:
        gz.write(json.dumps({"text": "stale docker doc", "doc_source": "docker-docs", "license": "apache-2.0"}) + "\n")
    subset_recs = list(dt.iter_official_docs_records(staged_dir))
    assert [r.meta["doc_source"] for r in subset_recs] == ["nodejs-docs"]

    # Non-Git source `rfcs` is excluded from default Git selection and requires --local-mirror
    from src.data.official_docs_stager import DEFAULT_GIT_OFFICIAL_DOCS, NON_GIT_OFFICIAL_DOCS
    assert "rfcs" in NON_GIT_OFFICIAL_DOCS
    assert "rfcs" not in DEFAULT_GIT_OFFICIAL_DOCS
    with pytest.raises(ValueError, match="non-Git URL"):
        stage_official_docs(tmp_path / "rfcs_no_mirror", only_doc_sources="rfcs")
    rfc_mirror = tmp_path / "mirrors" / "rfcs"
    rfc_mirror.mkdir(parents=True)
    (rfc_mirror / "rfc9110.txt").write_text("HTTP Semantics RFC 9110 specification text.\n", encoding="utf-8")
    rfc_m = stage_official_docs(
        tmp_path / "rfcs_staged",
        only_doc_sources="rfcs",
        local_mirrors={"rfcs": rfc_mirror},
    )
    assert rfc_m["document_count"] == 1
    assert rfc_m["sources"]["rfcs"]["license"] == "ietf-trust"


def test_sparse_shallow_clone_preserves_subdirs_for_dot_subpaths(tmp_path: Path) -> None:
    """`_sparse_shallow_clone` preserves nested subdirectories for `(".",)` repos (e.g. rfcs, firecrawl-docs)."""
    import subprocess
    from src.data.official_docs_stager import _sparse_shallow_clone

    src_repo = tmp_path / "src_repo"
    (src_repo / "text").mkdir(parents=True)
    (src_repo / "other").mkdir(parents=True)
    (src_repo / "README.md").write_text("# Root RFCs\n", encoding="utf-8")
    (src_repo / "text" / "0001-example.md").write_text("# RFC 0001\nNested doc content.\n", encoding="utf-8")
    (src_repo / "other" / "ignored.md").write_text("# Other\n", encoding="utf-8")

    env = {
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "init", str(src_repo)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(src_repo), "add", "."], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(src_repo), "commit", "-m", "init"],
        check=True,
        capture_output=True,
        env=env,
    )

    # Whole-repo (".",) subpath must preserve nested subdirectories (not root-only sparse checkout)
    dst_full = tmp_path / "clone_full"
    _sparse_shallow_clone(src_repo.as_uri(), (".",), dst_full)
    assert (dst_full / "README.md").exists()
    assert (dst_full / "text" / "0001-example.md").exists()

    # Non-empty subpath uses sparse checkout restricted to requested subtree
    dst_sparse = tmp_path / "clone_sparse"
    _sparse_shallow_clone(src_repo.as_uri(), ("text",), dst_sparse)
    assert (dst_sparse / "text" / "0001-example.md").exists()
    assert not (dst_sparse / "other" / "ignored.md").exists()


def test_stage_official_docs_defaults_to_subdir_when_combined_with_pipeline(tmp_path: Path) -> None:
    """`--stage-official-docs` without `--official-docs-dir` uses `<out>/official-docs` when combined with pipeline flags."""
    from scripts import build_corpus

    staged_targets: list[str] = []
    extract_calls: list[dict] = []

    def _fake_stage(out_uri, *, only_doc_sources=None, **kwargs):
        staged_targets.append(str(out_uri))
        return {"document_count": 2, "sources": {"nodejs-docs": {"document_count": 2}}}

    def _fake_extract(**kwargs):
        extract_calls.append(dict(kwargs))
        return {"document_count": 2}

    run_out = tmp_path / "combined_run"
    with (
        mock.patch("src.data.official_docs_stager.stage_official_docs", side_effect=_fake_stage),
        mock.patch.object(dt, "run_raw_extraction", side_effect=_fake_extract),
        mock.patch.object(
            sys,
            "argv",
            [
                "build_corpus.py",
                "--stage-official-docs",
                "--stage",
                "anneal",
                "--extract-raw",
                "--out",
                str(run_out),
            ],
        ),
    ):
        build_corpus.main()

    expected_subdir = str(run_out / "official-docs")
    assert staged_targets == [expected_subdir]
    assert len(extract_calls) == 1
    assert extract_calls[0]["official_docs_uri"] == expected_subdir
    assert extract_calls[0]["out_uri"] == str(run_out)

    # Standalone `--stage-official-docs` without pipeline flags still stages directly into `--out`
    standalone_out = tmp_path / "standalone_docs"
    staged_targets.clear()
    with (
        mock.patch("src.data.official_docs_stager.stage_official_docs", side_effect=_fake_stage),
        mock.patch.object(
            sys,
            "argv",
            ["build_corpus.py", "--stage-official-docs", "--out", str(standalone_out)],
        ),
    ):
        build_corpus.main()

    assert staged_targets == [str(standalone_out)]


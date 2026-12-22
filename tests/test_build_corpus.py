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
    d1_bin.write_bytes(b"\x02\x00" * 30)
    d2_bin = delta_dir / "delta-official-docs-00000.bin"
    d2_bin.write_bytes(b"\x03\x00" * 30)
    delta_manifest = {
        "dtype": "uint16",
        "n_tokens": 500,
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
    (delta_dir / "delta-commitpackft-00000.bin").write_bytes(b"\x05\x00" * 16)
    (delta_dir / "manifest.json").write_text(
        json.dumps({"dtype": "uint16", "n_tokens": 150, "shards": [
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
        (out_p / "delta-stack-edu-00000.bin").write_bytes(b"\x01\x00" * 16)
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

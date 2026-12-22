"""Hermetic unit and integration tests for `src.data.rlvr_569` (#572)."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from src.data import r2_sync, rlvr_569
from src.data.rlvr_569 import (
    DEFAULT_RLVR_569_SOURCES,
    RELEASE_ID,
    STAGE6_EVAL_BENCHMARKS,
    EvalDecontaminationIndex,
    materialize_rlvr_569,
    verify_rlvr_569_uri,
)
from src.runtime.sandbox import ExecutionResult, SandboxConfig, SandboxProvider
from src.runtime.sandbox_preflight import ImageInspectResult, PreflightConfig


class _FakeSandbox(SandboxProvider):
    is_local = False
    is_container = True

    def __init__(self, config: SandboxConfig, handler: Any) -> None:
        self.config = config
        self._handler = handler

    def run_command(
        self,
        cmd: list[str] | str,
        *,
        cwd: str | Path | None = None,
        timeout: float | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecutionResult:
        return self._handler(self.config, cmd, timeout)


def _clean_six_source_rows() -> dict[str, list[dict[str, Any]]]:
    return {
        "swe_rebench_v2": [
            {
                "instance_id": "rebench-ts-101",
                "problem_statement": "Fix strict null check in TypeScript parser module.",
                "repo": "acme/ts-parser",
                "language": "TypeScript",
                "license": "MIT",
                "docker_image": "ghcr.io/nebius/rebench-ts:v2",
                "test_cmd": "npm test",
            },
            {
                "instance_id": "rebench-gpl-drop",
                "problem_statement": "Should be dropped because GPL-3.0 is non-permissive.",
                "repo": "copyleft/gpl-tool",
                "language": "Python",
                "license": "GPL-3.0-only",
                "docker_image": "ghcr.io/nebius/rebench-py:v2",
                "test_cmd": "pytest",
            },
        ],
        "multi_swe_rl": [
            {
                "instance_id": "multiswe-rs-201",
                "problem_statement": "Resolve lifetime borrow error in Rust iterator crate.",
                "repo": "acme/rust-iter",
                "language": "Rust",
                "license": "Apache-2.0",
                "docker_image": "ghcr.io/bytedance/multiswe-rust:v1",
                "test_cmd": "cargo test",
            },
        ],
        "swe_gym_env": [
            {
                "instance_id": "swegym-py-301",
                "problem_statement": "Fix edge-case timezone conversion in Python datetime helper.",
                "repo": "acme/py-dates",
                "docker_image": "ghcr.io/swegym/py:v1",
                "test_cmd": "pytest -q tests/test_dates.py",
            },
            {
                "instance_id": "swegym-flaky-302",
                "problem_statement": "Flaky timing-sensitive test harness in SWE-Gym.",
                "repo": "acme/py-flaky",
                "docker_image": "ghcr.io/swegym/py:v1",
                "test_cmd": "pytest -q tests/test_flaky.py",
            },
        ],
        "swe_smith_env:python": [
            {
                "instance_id": "swesmith-py-401",
                "problem_statement": "Fix procedural AST bug injected into Python serializer.",
                "repo": "acme/py-serde",
                "bug_type": "func_pm_op_swap",
                "docker_image": "ghcr.io/swesmith/py:v1",
                "test_cmd": "pytest",
            },
            {
                "instance_id": "swesmith-py-llm-drop",
                "problem_statement": "Should be dropped because bug_type is LLM-synthesized.",
                "repo": "acme/py-serde",
                "bug_type": "lm_modify",
                "docker_image": "ghcr.io/swesmith/py:v1",
                "test_cmd": "pytest",
            },
        ],
        "swe_smith_env:typescript": [
            {
                "instance_id": "swesmith-ts-402",
                "problem_statement": "Fix procedural AST bug injected into TypeScript bundler.",
                "repo": "acme/ts-bundler",
                "bug_type": "func_pm_remove_stmt",
                "docker_image": "ghcr.io/swesmith/ts:v1",
                "test_cmd": "pnpm test",
            },
        ],
        "swe_smith_env:rust": [
            {
                "instance_id": "swesmith-rs-403",
                "problem_statement": "Fix procedural AST bug injected into Rust CLI parser.",
                "repo": "acme/rs-cli",
                "bug_type": "func_pm_invert_cond",
                "docker_image": "ghcr.io/swesmith/rs:v1",
                "test_cmd": "cargo test",
            },
        ],
        "commit0": [
            {
                "instance_id": "commit0-py-501",
                "spec": "Implement lightweight HTTP router library passing all unit specs.",
                "repo": "acme/mini-router",
                "docker_image": "ghcr.io/commit0/py:v1",
                "test_cmd": "pytest",
            },
        ],
        "ultraterminal": [
            {
                "task_id": "ultraterm-bash-601",
                "instruction": "Configure nginx reverse proxy config and verify reload script.",
                "license": "MIT",
                "is_synthetic": False,
                "docker_image": "cr.hf.co/harness-hub/uth-base",
                "test_cmd": "bash /tests/check_nginx.sh",
            },
            {
                "task_id": "ultraterm-timeout-602",
                "instruction": "Run hanging daemon check in UltraTerminal.",
                "license": "Apache-2.0",
                "is_synthetic": False,
                "docker_image": "cr.hf.co/harness-hub/uth-base",
                "test_cmd": "sleep 999",
            },
        ],
    }


def _make_fake_preflight_runner_hooks():
    flaky_count = 0

    def inspector(_engine: str, _image: str, _pull: bool) -> ImageInspectResult:
        return ImageInspectResult(available=True)

    def handler(cfg: SandboxConfig, cmd: list[str] | str, _timeout: float | None) -> ExecutionResult:
        nonlocal flaky_count
        cmd_str = " ".join(cmd) if isinstance(cmd, list) else cmd
        if "ro_mount_ok" in cmd_str:
            return ExecutionResult(exit_code=0, stdout="ro_mount_ok\n")
        if "test_flaky" in cmd_str:
            flaky_count += 1
            return ExecutionResult(exit_code=0 if flaky_count == 1 else 1, stdout="flaky")
        if "sleep 999" in cmd_str:
            return ExecutionResult(exit_code=-1, timed_out=True, error="timed out")
        return ExecutionResult(exit_code=0, stdout="ok")

    return inspector, lambda cfg: _FakeSandbox(cfg, handler)


def test_materialize_and_verify_rlvr_569_e2e_memory_r2_atomic_manifest_last() -> None:
    uri = f"memory://gorgon-test-rlvr-569-{uuid.uuid4().hex}/0.1.0-569"
    inspector, sb_factory = _make_fake_preflight_runner_hooks()
    uploaded_order: list[str] = []
    real_upload_dir = r2_sync.upload_dir

    def spy_upload_dir(local_dir: Path, dst_uri: str) -> list[str]:
        written = real_upload_dir(local_dir, dst_uri)
        uploaded_order.extend(written)
        return written

    with mock.patch("src.data.r2_sync.upload_dir", side_effect=spy_upload_dir):
        manifest = materialize_rlvr_569(
            uri,
            source_rows=_clean_six_source_rows(),
            preflight_config=PreflightConfig(engine="docker", sample_per_stratum=5, repeat_runs=2),
            image_inspector=inspector,
            sandbox_factory=sb_factory,
        )

    assert uploaded_order, "expected files uploaded to memory:// URI"
    assert uploaded_order[-1].endswith("/manifest.json"), (
        f"manifest.json must be uploaded strictly last, got {uploaded_order}"
    )

    assert manifest["kind"] == "rlvr_prompts"
    assert manifest["release_id"] == RELEASE_ID
    assert manifest["n_records"] == 8  # 10 clean rows - 2 quarantined (swegym-flaky-302, ultraterm-timeout-602)
    assert manifest["n_quarantined"] == 2
    assert manifest["sources"] == {
        "swe_rebench_v2": 1,
        "multi_swe_rl": 1,
        "swe_gym_env": 1,
        "swe_smith_env": 3,
        "commit0": 1,
        "ultraterminal": 1,
    }
    assert set(manifest["languages"].keys()) == {"typescript", "rust", "python", "bash"}
    assert manifest["decontamination"]["zero_overlap_verified"] is True
    assert set(manifest["decontamination"]["benchmarks"].keys()) == set(STAGE6_EVAL_BENCHMARKS.keys())
    assert manifest["preflight"]["executed"] is True
    assert manifest["preflight"]["quarantined_count"] == 2

    summary = verify_rlvr_569_uri(uri)
    assert summary["release_id"] == RELEASE_ID
    assert summary["n_records"] == 8
    assert summary["n_quarantined"] == 2
    assert summary["zero_overlap_verified"] is True


def test_five_benchmark_decontamination_drops_id_repo_canary_and_ngram(tmp_path: Path) -> None:
    blocklist_path = tmp_path / "eval_blocklist.json"
    blocklist_path.write_text(
        json.dumps(
            {
                "multi_swe_bench": {"instance_ids": ["msb-rust-999"]},
                "swe_bench_verified_lite": {"repos": ["django/django.git"]},
                "skillsbench": {
                    "texts": [
                        "build a deterministic skill evaluation harness for multi step coding agents in production"
                    ]
                },
                "mcp_atlas": {},
                "mcp_universe": {},
            }
        ),
        encoding="utf-8",
    )

    rows = {
        "swe_rebench_v2": [
            {
                "instance_id": "msb_rust_999",  # matches multi_swe_bench normalized ID
                "problem_statement": "Rust task overlapping Multi-SWE-bench.",
                "repo": "acme/rs-overlap",
                "language": "rust",
                "license": "MIT",
                "docker_image": "img:1",
                "test_cmd": "cargo test",
            },
            {
                "instance_id": "swebench-repo-1",
                "problem_statement": "Django ORM fix.",
                "repo": "Django/Django",  # matches swe_bench_verified_lite repo blocklist
                "language": "python",
                "license": "BSD-3-Clause",
                "docker_image": "img:1",
                "test_cmd": "pytest",
            },
            {
                "instance_id": "skillsbench-ngram-1",
                "problem_statement": "Please build a deterministic skill evaluation harness for multi step coding agents in production now.",
                "repo": "acme/skills",
                "language": "python",
                "license": "MIT",
                "docker_image": "img:1",
                "test_cmd": "pytest",
            },
            {
                "instance_id": "mcp-atlas-canary-1",
                "problem_statement": "Evaluate tool against ScaleAI/MCP-Atlas benchmark.",
                "repo": "acme/mcp1",
                "language": "typescript",
                "license": "MIT",
                "docker_image": "img:1",
                "test_cmd": "npm test",
            },
            {
                "instance_id": "mcp-universe-canary-1",
                "problem_statement": "Benchmark prompt containing mcp-universe marker.",
                "repo": "acme/mcp2",
                "language": "typescript",
                "license": "MIT",
                "docker_image": "img:1",
                "test_cmd": "npm test",
            },
            {
                "instance_id": "clean-task-1",
                "problem_statement": "Implement clean UTF-8 line wrapper in TypeScript.",
                "repo": "acme/clean-wrap",
                "language": "typescript",
                "license": "MIT",
                "docker_image": "img:1",
                "test_cmd": "npm test",
            },
        ]
    }

    out_dir = tmp_path / "rlvr_out"
    manifest = materialize_rlvr_569(
        out_dir,
        sources=("swe_rebench_v2",),
        source_rows=rows,
        eval_blocklist=blocklist_path,
        skip_preflight=True,
    )

    assert manifest["n_records"] == 1
    assert manifest["n_decontam_dropped"] == 5
    benches = manifest["decontamination"]["benchmarks"]
    assert benches["multi_swe_bench"]["dropped"] == 1
    assert benches["swe_bench_verified_lite"]["dropped"] == 1
    assert benches["skillsbench"]["dropped"] == 1
    assert benches["mcp_atlas"]["dropped"] == 1
    assert benches["mcp_universe"]["dropped"] == 1
    assert manifest["decontamination"]["zero_overlap_verified"] is True

    summary = verify_rlvr_569_uri(out_dir, eval_blocklist=blocklist_path)
    assert summary["n_records"] == 1


@pytest.mark.parametrize(
    "excluded",
    [
        "ByteDance-Seed/Multi-SWE-bench",
        "SWE-smith-trajectories",
        "SWE-Gym-trajectories",
        "R2E-Gym",
    ],
)
def test_hard_excluded_datasets_rejected_before_io(excluded: str, tmp_path: Path) -> None:
    out_dir = tmp_path / "should_not_exist"
    with pytest.raises(ValueError, match="hard-excluded"):
        materialize_rlvr_569(out_dir, sources=(excluded,), skip_preflight=True)
    assert not out_dir.exists()


def test_trajectory_fields_and_empty_corpus_fail_fast(tmp_path: Path) -> None:
    out_traj = tmp_path / "traj_out"
    with pytest.raises(ValueError, match="forbidden trajectory"):
        materialize_rlvr_569(
            out_traj,
            sources=("swe_gym_env",),
            source_rows={
                "swe_gym_env": [
                    {
                        "instance_id": "bad-traj-1",
                        "problem_statement": "Fix bug",
                        "trajectory": [{"role": "assistant", "content": "patch"}],
                    }
                ]
            },
            skip_preflight=True,
        )
    assert not (out_traj / "manifest.json").exists()

    out_empty = tmp_path / "empty_out"
    with pytest.raises(ValueError, match="refusing to publish empty"):
        materialize_rlvr_569(
            out_empty,
            sources=("swe_rebench_v2",),
            source_rows={
                "swe_rebench_v2": [
                    {
                        "instance_id": "gpl-only",
                        "problem_statement": "Non-permissive",
                        "license": "GPL-3.0-only",
                    }
                ]
            },
            skip_preflight=True,
        )
    assert not (out_empty / "manifest.json").exists()


def test_verify_rlvr_569_uri_rejects_corruption_canary_trajectory_and_quarantined_leak(tmp_path: Path) -> None:
    def _build_base(target: Path) -> None:
        inspector, sb_factory = _make_fake_preflight_runner_hooks()
        materialize_rlvr_569(
            target,
            sources=("swe_gym_env",),
            source_rows={"swe_gym_env": _clean_six_source_rows()["swe_gym_env"]},
            preflight_config=PreflightConfig(engine="docker", sample_per_stratum=5, repeat_runs=2),
            image_inspector=inspector,
            sandbox_factory=sb_factory,
        )

    def _rehash_file(root: Path, rel: str) -> None:
        mf_path = root / "manifest.json"
        mf = json.loads(mf_path.read_text(encoding="utf-8"))
        fpath = root / rel
        mf["files"][rel]["bytes"] = fpath.stat().st_size
        mf["files"][rel]["sha256"] = r2_sync.sha256_file(fpath)
        mf_path.write_text(json.dumps(mf, indent=2) + "\n", encoding="utf-8")

    # 1. Corrupted SHA-256
    d1 = tmp_path / "bad_sha"
    _build_base(d1)
    (d1 / "sources" / "swe_gym_env.jsonl").write_text('{"id":"tampered"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="(byte size|SHA-256) mismatch"):
        verify_rlvr_569_uri(d1)

    # 2. Missing benchmark in decontamination.benchmarks
    d2 = tmp_path / "bad_bench"
    _build_base(d2)
    mf = json.loads((d2 / "manifest.json").read_text(encoding="utf-8"))
    del mf["decontamination"]["benchmarks"]["mcp_atlas"]
    (d2 / "manifest.json").write_text(json.dumps(mf, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required Stage 6 benchmark"):
        verify_rlvr_569_uri(d2)

    # 3. Leaked canary in active JSONL (with updated SHA-256)
    d3 = tmp_path / "bad_canary"
    _build_base(d3)
    p3 = d3 / "sources" / "swe_gym_env.jsonl"
    rec = json.loads(p3.read_text(encoding="utf-8").strip())
    rec["prompt"] = "This contains skills-bench-canary leak"
    p3.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    _rehash_file(d3, "sources/swe_gym_env.jsonl")
    with pytest.raises(ValueError, match="Stage 6 eval overlap"):
        verify_rlvr_569_uri(d3)

    # 4. Forbidden trajectory key in active JSONL
    d4 = tmp_path / "bad_traj"
    _build_base(d4)
    p4 = d4 / "sources" / "swe_gym_env.jsonl"
    rec = json.loads(p4.read_text(encoding="utf-8").strip())
    rec["model_patch"] = "diff --git a/x b/x"
    p4.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    _rehash_file(d4, "sources/swe_gym_env.jsonl")
    with pytest.raises(ValueError, match="forbidden trajectory"):
        verify_rlvr_569_uri(d4)

    # 5. Quarantined ID leaked into active JSONL
    d5 = tmp_path / "bad_quarantine"
    _build_base(d5)
    p5 = d5 / "sources" / "swe_gym_env.jsonl"
    rec = json.loads(p5.read_text(encoding="utf-8").strip())
    rec["id"] = "swegym-flaky-302"
    p5.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    _rehash_file(d5, "sources/swe_gym_env.jsonl")
    with pytest.raises(ValueError, match="quarantined task id"):
        verify_rlvr_569_uri(d5)


def test_rlvr_569_cli_verify_and_verify_only(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_dir = tmp_path / "cli_out"
    clean_rows = _clean_six_source_rows()["swe_rebench_v2"]

    with mock.patch(
        "src.data.rlvr_sources.load_swe_rebench_v2_tasks",
        side_effect=lambda **kw: iter(
            [
                {
                    "id": "rebench-ts-101",
                    "prompt": clean_rows[0]["problem_statement"],
                    "repo": clean_rows[0]["repo"],
                    "language": "typescript",
                    "license": "cc-by-4.0",
                    "repo_license": "mit",
                    "docker_image": clean_rows[0]["docker_image"],
                    "test_cmd": clean_rows[0]["test_cmd"],
                    "source": "swe_rebench_v2",
                    "domain": "code",
                    "docker_only": True,
                }
            ]
        ),
    ):
        rc = rlvr_569.main(
            [
                "--sources",
                "swe_rebench_v2",
                "--out",
                str(out_dir),
                "--skip-preflight",
                "--verify",
            ]
        )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["manifest"]["release_id"] == RELEASE_ID
    assert payload["manifest"]["preflight"]["executed"] is False
    assert payload["verification"]["zero_overlap_verified"] is True

    rc2 = rlvr_569.main(["--out", str(out_dir), "--verify-only"])
    assert rc2 == 0
    verify_payload = json.loads(capsys.readouterr().out)
    assert verify_payload["n_records"] == 1
    assert verify_payload["zero_overlap_verified"] is True


def test_repo_url_normalization_and_injected_spdx_and_generator_swe_smith(tmp_path: Path) -> None:
    assert rlvr_569.normalize_repo("https://github.com/Django/Django.git") == "django/django"
    assert rlvr_569.normalize_repo("https://github.com/Django/Django.git/") == "django/django"
    assert rlvr_569.normalize_repo("git@github.com:Django/Django.git") == "django/django"
    assert rlvr_569.normalize_repo("github.com/Django/Django/") == "django/django"

    blocklist = {"swe_bench_verified_lite": {"repos": ["https://github.com/django/django.git"]}}
    swe_smith_gen = (
        r
        for r in [
            {
                "instance_id": "smith-py-ok",
                "problem_statement": "Fix Python AST bug.",
                "repo": "acme/py-ok",
                "language": "python",
                "bug_type": "func_pm_op_swap",
            },
            {
                "instance_id": "smith-ts-ok",
                "problem_statement": "Fix TS AST bug.",
                "repo": "acme/ts-ok",
                "language": "typescript",
                "bug_type": "func_pm_remove_stmt",
            },
            {
                "instance_id": "smith-rs-gpl",
                "problem_statement": "Explicit GPL row must not be overwritten with MIT.",
                "repo": "copyleft/rs-gpl",
                "language": "rust",
                "license": "GPL-3.0-only",
                "bug_type": "func_pm_invert_cond",
            },
            {
                "instance_id": "smith-py-url-overlap",
                "problem_statement": "Held-out repo via SSH URL.",
                "repo": "git@github.com:Django/Django.git",
                "language": "python",
                "bug_type": "func_pm_op_swap",
            },
        ]
    )
    out_dir = tmp_path / "gen_out"
    manifest = materialize_rlvr_569(
        out_dir,
        sources=("swe_smith_env", "swe_gym_env", "commit0"),
        swe_smith_langs=("python", "typescript", "rust"),
        eval_blocklist=blocklist,
        source_rows={
            "swe_smith_env": swe_smith_gen,
            "swe_gym_env": [
                {
                    "instance_id": "gym-gpl-drop",
                    "problem_statement": "Explicit AGPL row in swe_gym_env.",
                    "license": "AGPL-3.0-only",
                }
            ],
            "commit0": [
                {
                    "instance_id": "commit0-gpl-drop",
                    "spec": "Explicit GPL row in commit0.",
                    "repo_license": "GPL-2.0-only",
                }
            ],
        },
        skip_preflight=True,
    )
    assert manifest["n_records"] == 2
    assert manifest["n_license_dropped"] == 3
    assert manifest["decontamination"]["benchmarks"]["swe_bench_verified_lite"]["dropped"] == 1
    assert manifest["sources"] == {"swe_smith_env": 2, "swe_gym_env": 0, "commit0": 0}
    assert manifest["languages"] == {"python": 1, "typescript": 1}
    assert verify_rlvr_569_uri(out_dir, eval_blocklist=blocklist)["n_records"] == 2


def test_empty_after_quarantine_fails_fast_on_memory_uri_without_manifest() -> None:
    uri = f"memory://gorgon-test-empty-rlvr-{uuid.uuid4().hex}/0.1.0-569"
    with pytest.raises(ValueError, match="refusing to publish empty"):
        materialize_rlvr_569(
            uri,
            sources=("swe_gym_env",),
            source_rows={
                "swe_gym_env": [
                    {
                        "instance_id": "only-missing-img",
                        "problem_statement": "Task whose image is missing.",
                        "docker_image": "ghcr.io/missing/img:v1",
                        "test_cmd": "pytest",
                    }
                ]
            },
            preflight_config=PreflightConfig(engine="docker", sample_per_stratum=5, repeat_runs=2),
            image_inspector=lambda _e, _i, _p: ImageInspectResult(available=False, error="not found"),
        )
    with pytest.raises(ValueError, match="no files found"):
        verify_rlvr_569_uri(uri)


def test_verify_rlvr_569_uri_rejects_path_traversal_bad_preflight_json_and_count_tampering(tmp_path: Path) -> None:
    def _build_base(target: Path) -> None:
        materialize_rlvr_569(
            target,
            sources=("swe_rebench_v2",),
            source_rows={"swe_rebench_v2": _clean_six_source_rows()["swe_rebench_v2"][:1]},
            skip_preflight=True,
        )

    # 1. Path traversal in manifest.files
    d1 = tmp_path / "traversal"
    _build_base(d1)
    mf = json.loads((d1 / "manifest.json").read_text(encoding="utf-8"))
    mf["files"]["../escape.txt"] = {"bytes": 0, "sha256": "0" * 64}
    (d1 / "manifest.json").write_text(json.dumps(mf, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="escapes artifact root"):
        verify_rlvr_569_uri(d1)

    # 2. Malformed preflight_report.json (with updated SHA-256)
    d2 = tmp_path / "bad_pf_json"
    _build_base(d2)
    pf_path = d2 / "preflight_report.json"
    pf_path.write_text("{not valid json", encoding="utf-8")
    mf2 = json.loads((d2 / "manifest.json").read_text(encoding="utf-8"))
    mf2["files"]["preflight_report.json"]["bytes"] = pf_path.stat().st_size
    mf2["files"]["preflight_report.json"]["sha256"] = r2_sync.sha256_file(pf_path)
    (d2 / "manifest.json").write_text(json.dumps(mf2, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="preflight_report.json: malformed JSON"):
        verify_rlvr_569_uri(d2)

    # 3. files["sources/...jsonl"]["n_records"] mismatch
    d3 = tmp_path / "bad_file_n_records"
    _build_base(d3)
    mf3 = json.loads((d3 / "manifest.json").read_text(encoding="utf-8"))
    mf3["files"]["sources/swe_rebench_v2.jsonl"]["n_records"] = 99
    (d3 / "manifest.json").write_text(json.dumps(mf3, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="files.n_records mismatch"):
        verify_rlvr_569_uri(d3)

    # 4. zero_overlap_verified: false
    d4 = tmp_path / "bad_zero_overlap"
    _build_base(d4)
    mf4 = json.loads((d4 / "manifest.json").read_text(encoding="utf-8"))
    mf4["decontamination"]["zero_overlap_verified"] = False
    (d4 / "manifest.json").write_text(json.dumps(mf4, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="zero_overlap_verified must be True"):
        verify_rlvr_569_uri(d4)

    # 5. Non-permissive SPDX in manifest.licenses
    d5 = tmp_path / "bad_manifest_lic"
    _build_base(d5)
    mf5 = json.loads((d5 / "manifest.json").read_text(encoding="utf-8"))
    mf5["licenses"]["GPL-3.0-only"] = 0
    (d5 / "manifest.json").write_text(json.dumps(mf5, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-permissive SPDX license"):
        verify_rlvr_569_uri(d5)


def test_quarantine_scoped_by_source_and_normalized_id(tmp_path: Path) -> None:
    """Quarantining `swe_gym_env:task_1` must not drop or fail verification for healthy `commit0:task-1`."""
    def inspector(_engine: str, image: str, _pull: bool) -> ImageInspectResult:
        return ImageInspectResult(available="broken" not in image, error="missing" if "broken" in image else "")

    def handler(_cfg: SandboxConfig, cmd: list[str] | str, _timeout: float | None) -> ExecutionResult:
        cmd_str = " ".join(cmd) if isinstance(cmd, list) else cmd
        if "ro_mount_ok" in cmd_str:
            return ExecutionResult(exit_code=0, stdout="ro_mount_ok\n")
        return ExecutionResult(exit_code=0, stdout="ok")

    out_dir = tmp_path / "scoped_quarantine"
    manifest = materialize_rlvr_569(
        out_dir,
        sources=("swe_gym_env", "commit0"),
        source_rows={
            "swe_gym_env": [
                {
                    "instance_id": "task_1",
                    "problem_statement": "Broken SWE-Gym task with missing image.",
                    "docker_image": "ghcr.io/swegym/broken:v1",
                    "test_cmd": "pytest",
                },
            ],
            "commit0": [
                {
                    "instance_id": "task-1",
                    "spec": "Healthy Commit0 task sharing normalized ID.",
                    "repo": "acme/healthy-lib",
                    "docker_image": "ghcr.io/commit0/healthy:v1",
                    "test_cmd": "pytest",
                },
            ],
        },
        preflight_config=PreflightConfig(engine="docker", sample_per_stratum=5, repeat_runs=2),
        image_inspector=inspector,
        sandbox_factory=lambda cfg: _FakeSandbox(cfg, handler),
    )

    assert manifest["n_records"] == 1
    assert manifest["n_quarantined"] == 1
    assert manifest["preflight"]["quarantined_count"] == 1
    assert manifest["sources"] == {"swe_gym_env": 0, "commit0": 1}

    summary = verify_rlvr_569_uri(out_dir)
    assert summary["n_records"] == 1
    assert summary["n_quarantined"] == 1
    assert summary["sources"] == {"swe_gym_env": 0, "commit0": 1}

    # Also verify two distinct sources quarantining the same normalized ID count as 2 unique tuples.
    out_both = tmp_path / "both_quarantined"
    manifest2 = materialize_rlvr_569(
        out_both,
        sources=("swe_gym_env", "commit0"),
        source_rows={
            "swe_gym_env": [
                {
                    "instance_id": "task_1",
                    "problem_statement": "Broken SWE-Gym task.",
                    "docker_image": "ghcr.io/swegym/broken:v1",
                    "test_cmd": "pytest",
                },
            ],
            "commit0": [
                {
                    "instance_id": "task-1",
                    "spec": "Broken Commit0 task with same normalized ID.",
                    "repo": "acme/broken-lib",
                    "docker_image": "ghcr.io/commit0/broken:v1",
                    "test_cmd": "pytest",
                },
                {
                    "instance_id": "task-2",
                    "spec": "Healthy Commit0 task.",
                    "repo": "acme/ok-lib",
                    "docker_image": "ghcr.io/commit0/healthy:v1",
                    "test_cmd": "pytest",
                },
            ],
        },
        preflight_config=PreflightConfig(engine="docker", sample_per_stratum=5, repeat_runs=2),
        image_inspector=inspector,
        sandbox_factory=lambda cfg: _FakeSandbox(cfg, handler),
    )
    assert manifest2["n_quarantined"] == 2
    assert manifest2["preflight"]["quarantined_count"] == 2
    assert verify_rlvr_569_uri(out_both)["n_quarantined"] == 2


@pytest.mark.parametrize("bad_bytes", [None, True, False, -1, "12"])
def test_verify_rlvr_569_uri_requires_valid_bytes_metadata(tmp_path: Path, bad_bytes: Any) -> None:
    out_dir = tmp_path / "bad_bytes"
    materialize_rlvr_569(
        out_dir,
        sources=("swe_rebench_v2",),
        source_rows={"swe_rebench_v2": _clean_six_source_rows()["swe_rebench_v2"][:1]},
        skip_preflight=True,
    )
    mf_path = out_dir / "manifest.json"
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    if bad_bytes is None:
        mf["files"]["quarantine.jsonl"].pop("bytes", None)
    else:
        mf["files"]["quarantine.jsonl"]["bytes"] = bad_bytes
    mf_path.write_text(json.dumps(mf, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing or invalid bytes metadata"):
        verify_rlvr_569_uri(out_dir)


@pytest.mark.parametrize("bad_n_records", [None, True, False, -1, "1"])
def test_verify_rlvr_569_uri_requires_valid_source_n_records(tmp_path: Path, bad_n_records: Any) -> None:
    out_dir = tmp_path / "bad_n_records"
    materialize_rlvr_569(
        out_dir,
        sources=("swe_rebench_v2",),
        source_rows={"swe_rebench_v2": _clean_six_source_rows()["swe_rebench_v2"][:1]},
        skip_preflight=True,
    )
    mf_path = out_dir / "manifest.json"
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    if bad_n_records is None:
        mf["files"]["sources/swe_rebench_v2.jsonl"].pop("n_records", None)
    else:
        mf["files"]["sources/swe_rebench_v2.jsonl"]["n_records"] = bad_n_records
    mf_path.write_text(json.dumps(mf, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing or invalid files.n_records metadata"):
        verify_rlvr_569_uri(out_dir)


@pytest.mark.parametrize("bad_src", ["../quarantine", "foo/bar", "foo\\bar", "..", "unknown_src"])
def test_verify_rlvr_569_uri_rejects_tampered_source_keys(tmp_path: Path, bad_src: str) -> None:
    out_dir = tmp_path / "bad_src_key"
    materialize_rlvr_569(
        out_dir,
        sources=("swe_rebench_v2",),
        source_rows={"swe_rebench_v2": _clean_six_source_rows()["swe_rebench_v2"][:1]},
        skip_preflight=True,
    )
    mf_path = out_dir / "manifest.json"
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    mf["sources"][bad_src] = 0
    mf_path.write_text(json.dumps(mf, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="(invalid source name|unknown RLVR 0.1.0-569 source)"):
        verify_rlvr_569_uri(out_dir)


def test_rlvr_sources_loaders_enforce_spdx_and_trajectories_on_raw_and_streamed_rows(tmp_path: Path) -> None:
    from src.data import rlvr_sources

    # Direct loader checks: explicit non-permissive SPDX rejected by swe_gym, swe_smith, commit0.
    assert list(
        rlvr_sources.load_swe_gym_tasks(
            rows=[{"instance_id": "g-gpl", "problem_statement": "x", "license": "GPL-3.0-only"}]
        )
    ) == []
    assert list(
        rlvr_sources.load_swe_smith_tasks(
            lang="python",
            rows=[{"instance_id": "s-agpl", "problem_statement": "x", "repo_license": "AGPL-3.0-only"}],
        )
    ) == []
    assert list(
        rlvr_sources.load_commit0_tasks(
            rows=[{"instance_id": "c-gpl", "spec": "x", "license": "GPL-2.0-only"}]
        )
    ) == []

    # Direct loader checks: raw trajectory keys rejected on commit0 & ultraterminal when strict_reject_trajectories=True.
    with pytest.raises(ValueError, match="forbidden trajectory fields"):
        list(
            rlvr_sources.load_commit0_tasks(
                rows=[{"instance_id": "c-traj", "spec": "x", "trajectory": [{"role": "assistant"}]}],
                strict_reject_trajectories=True,
            )
        )
    with pytest.raises(ValueError, match="forbidden trajectory fields"):
        list(
            rlvr_sources.load_ultraterminal_tasks(
                rows=[{"task_id": "u-traj", "instruction": "x", "license": "MIT", "model_patch": "diff"}],
                strict_reject_trajectories=True,
            )
        )

    # Live HF streaming path (source_rows=None): mocked datasets.load_dataset feeds raw rows.
    import sys
    import types

    fake_datasets = types.ModuleType("datasets")
    fake_datasets.load_dataset = lambda dataset, split="train", streaming=True: iter(  # type: ignore[attr-defined]
        [
            {"instance_id": "c0-gpl", "spec": "Drop me", "license": "GPL-3.0-only"},
            {"instance_id": "c0-ok", "spec": "Keep me", "repo": "acme/lib", "license": "MIT"},
        ]
    )
    out_stream = tmp_path / "stream_out"
    with mock.patch.dict(sys.modules, {"datasets": fake_datasets}):
        manifest = materialize_rlvr_569(
            out_stream,
            sources=("commit0",),
            source_rows=None,
            skip_preflight=True,
        )
    assert manifest["n_records"] == 1
    assert manifest["n_license_dropped"] == 1
    assert manifest["sources"] == {"commit0": 1}

    fake_datasets.load_dataset = lambda dataset, split="train", streaming=True: iter(  # type: ignore[attr-defined]
        [{"task_id": "ut-bad", "instruction": "Bad", "license": "MIT", "trajectory": []}]
    )
    with mock.patch.dict(sys.modules, {"datasets": fake_datasets}):
        with pytest.raises(ValueError, match="forbidden trajectory fields"):
            materialize_rlvr_569(
                tmp_path / "stream_traj_out",
                sources=("ultraterminal",),
                source_rows=None,
                skip_preflight=True,
            )


@pytest.mark.parametrize("bad_max", [0, -1, True, False, "5", 1.5])
def test_materialize_rlvr_569_rejects_invalid_max_per_source_upfront(tmp_path: Path, bad_max: Any) -> None:
    out_dir = tmp_path / "bad_max_out"
    with pytest.raises(ValueError, match="max_per_source must be an int >= 1"):
        materialize_rlvr_569(
            out_dir,
            sources=("swe_rebench_v2",),
            max_per_source=bad_max,
            source_rows={"swe_rebench_v2": _clean_six_source_rows()["swe_rebench_v2"][:1]},
            skip_preflight=True,
        )
    assert not out_dir.exists()


def test_builtin_eval_repo_seeds_blocklist_coverage_and_stale_source_pruning(tmp_path: Path) -> None:
    # 1. Built-in canonical SWE-bench repo seeds block `django/django` even without `--eval-blocklist`,
    #    and manifest records explicit `blocklist_coverage` provenance.
    out_local = tmp_path / "republish_local"
    rows_two = {
        "swe_rebench_v2": [
            {
                "instance_id": "held-out-django-1",
                "problem_statement": "Fix Django ORM queryset.",
                "repo": "https://github.com/django/django.git",
                "language": "python",
                "license": "BSD-3-Clause",
                "docker_image": "img:1",
                "test_cmd": "pytest",
            },
            {
                "instance_id": "clean-rebench-1",
                "problem_statement": "Fix TypeScript parser edge case.",
                "repo": "acme/ts-parser",
                "language": "typescript",
                "license": "MIT",
                "docker_image": "img:1",
                "test_cmd": "npm test",
            },
        ],
        "commit0": [
            {
                "instance_id": "clean-commit0-1",
                "spec": "Build tiny router library.",
                "repo": "acme/router",
                "docker_image": "img:2",
                "test_cmd": "pytest",
            }
        ],
    }
    m1 = materialize_rlvr_569(
        out_local,
        sources=("swe_rebench_v2", "commit0"),
        source_rows=rows_two,
        skip_preflight=True,
    )
    assert m1["n_records"] == 2
    assert m1["decontamination"]["benchmarks"]["swe_bench_verified_lite"]["dropped"] == 1
    assert m1["decontamination"]["blocklist_coverage"] == "builtin_seeds_and_canaries"
    assert m1["decontamination"]["external_blocklist_loaded"] is False
    assert (out_local / "sources" / "swe_rebench_v2.jsonl").is_file()
    assert (out_local / "sources" / "commit0.jsonl").is_file()

    # require_external_blocklist=True fails fast when no external blocklist is supplied.
    with pytest.raises(ValueError, match="external Stage 6 eval blocklist is required"):
        verify_rlvr_569_uri(out_local, require_external_blocklist=True)

    # 2. Re-publishing a subset of sources to the same local directory prunes stale `sources/*.jsonl`.
    ext_blocklist = {"multi_swe_bench": {"instance_ids": ["msb-ext-1"]}}
    m2 = materialize_rlvr_569(
        out_local,
        sources=("swe_rebench_v2",),
        source_rows={"swe_rebench_v2": rows_two["swe_rebench_v2"]},
        eval_blocklist=ext_blocklist,
        require_external_blocklist=True,
        skip_preflight=True,
    )
    assert m2["decontamination"]["blocklist_coverage"] == "full_blocklist"
    assert m2["decontamination"]["external_blocklist_loaded"] is True
    assert (out_local / "sources" / "swe_rebench_v2.jsonl").is_file()
    assert not (out_local / "sources" / "commit0.jsonl").exists()
    v2 = verify_rlvr_569_uri(out_local, eval_blocklist=ext_blocklist, require_external_blocklist=True)
    assert v2["blocklist_coverage"] == "full_blocklist"
    assert v2["external_blocklist_loaded"] is True

    # 3. Re-publishing a subset to a `memory://` URI also prunes stale `sources/*.jsonl`.
    mem_uri = f"memory://gorgon-test-prune-{uuid.uuid4().hex}/0.1.0-569"
    materialize_rlvr_569(
        mem_uri,
        sources=("swe_rebench_v2", "commit0"),
        source_rows=rows_two,
        skip_preflight=True,
    )
    materialize_rlvr_569(
        mem_uri,
        sources=("swe_rebench_v2",),
        source_rows={"swe_rebench_v2": rows_two["swe_rebench_v2"]},
        skip_preflight=True,
    )
    fs, root = r2_sync._fs_for(mem_uri)
    remaining_sources = sorted(
        r2_sync._relpath(p, f"{root.rstrip('/')}/sources")
        for p in fs.find(f"{root.rstrip('/')}/sources")
    )
    assert remaining_sources == ["swe_rebench_v2.jsonl"]


def test_remote_stale_prune_uses_glob_without_exists_and_runs_before_manifest_publish() -> None:
    """Virtual S3/R2 prefixes may return False for fs.exists(); stale cleanup must use glob and precede manifest."""
    mem_uri = f"memory://gorgon-test-vprefix-{uuid.uuid4().hex}/0.1.0-569"
    rows = _clean_six_source_rows()
    materialize_rlvr_569(
        mem_uri,
        sources=("swe_rebench_v2", "commit0"),
        source_rows={"swe_rebench_v2": rows["swe_rebench_v2"], "commit0": rows["commit0"]},
        skip_preflight=True,
    )

    real_fs, root = r2_sync._fs_for(mem_uri)
    events: list[str] = []

    class _VirtualPrefixFS:
        def exists(self, path: str) -> bool:
            if path.rstrip("/").endswith("/sources"):
                return False  # Simulate virtual S3/R2 prefix returning False for exists()
            return real_fs.exists(path)

        def glob(self, pattern: str) -> list[str]:
            return list(real_fs.glob(pattern))

        def rm(self, path: str) -> None:
            events.append(f"rm:{path}")
            real_fs.rm(path)

        def __getattr__(self, name: str) -> Any:
            return getattr(real_fs, name)

    real_upload_dir = r2_sync.upload_dir

    def spy_upload_dir(local_dir: Path, dst_uri: str) -> list[str]:
        written = real_upload_dir(local_dir, dst_uri)
        events.extend(f"put:{p}" for p in written)
        return written

    with (
        mock.patch("src.data.r2_sync._fs_for", return_value=(_VirtualPrefixFS(), root)),
        mock.patch("src.data.r2_sync.upload_dir", side_effect=spy_upload_dir),
    ):
        materialize_rlvr_569(
            mem_uri,
            sources=("swe_rebench_v2",),
            source_rows={"swe_rebench_v2": rows["swe_rebench_v2"]},
            skip_preflight=True,
        )

    rm_indices = [i for i, ev in enumerate(events) if ev.startswith("rm:") and ev.endswith("/commit0.jsonl")]
    manifest_indices = [i for i, ev in enumerate(events) if ev.startswith("put:") and ev.endswith("/manifest.json")]
    assert len(rm_indices) == 1, f"expected stale commit0.jsonl removed via glob, got events={events}"
    assert len(manifest_indices) == 1
    assert rm_indices[0] < manifest_indices[0], (
        f"stale source removal must complete before manifest.json publish: {events}"
    )


def test_custom_decontamination_index_validated_in_materialize_and_verify(tmp_path: Path) -> None:
    out_dir = tmp_path / "valid_out"
    rows = {"swe_rebench_v2": _clean_six_source_rows()["swe_rebench_v2"][:1]}
    materialize_rlvr_569(out_dir, sources=("swe_rebench_v2",), source_rows=rows, skip_preflight=True)

    # 1. Empty index rejected by both materialize and verify.
    empty_idx = EvalDecontaminationIndex()
    with pytest.raises(ValueError, match="missing required Stage 6 benchmark"):
        materialize_rlvr_569(
            tmp_path / "empty_idx_out",
            sources=("swe_rebench_v2",),
            source_rows=rows,
            decontamination_index=empty_idx,
            skip_preflight=True,
        )
    with pytest.raises(ValueError, match="missing required Stage 6 benchmark"):
        verify_rlvr_569_uri(out_dir, decontamination_index=empty_idx)

    # 2. Partial index missing built-in repo seed rejected.
    missing_repo_idx = EvalDecontaminationIndex.from_blocklist()
    missing_repo_idx.repos["swe_bench_verified_lite"].discard("django/django")
    with pytest.raises(ValueError, match="missing required built-in repo seed"):
        materialize_rlvr_569(
            tmp_path / "missing_repo_out",
            sources=("swe_rebench_v2",),
            source_rows=rows,
            decontamination_index=missing_repo_idx,
            skip_preflight=True,
        )
    with pytest.raises(ValueError, match="missing required built-in repo seed"):
        verify_rlvr_569_uri(out_dir, decontamination_index=missing_repo_idx)

    # 3. Partial index missing built-in canary marker rejected.
    from src.data.dedup import Decontaminator

    missing_canary_idx = EvalDecontaminationIndex.from_blocklist()
    missing_canary_idx.decontaminators["mcp_atlas"] = Decontaminator(set(), canaries=())
    with pytest.raises(ValueError, match="missing required built-in canary marker"):
        verify_rlvr_569_uri(out_dir, decontamination_index=missing_canary_idx)


def test_ultraterminal_preserves_repo_metadata_for_decontamination(tmp_path: Path) -> None:
    from src.data import rlvr_sources

    loaded = list(
        rlvr_sources.load_ultraterminal_tasks(
            rows=[
                {
                    "task_id": "ut-repo-1",
                    "instruction": "Run CLI task on held-out repo.",
                    "license": "MIT",
                    "repo": "https://github.com/django/django.git",
                },
                {
                    "task_id": "ut-repository-2",
                    "instruction": "Run CLI task on clean repo.",
                    "license": "MIT",
                    "repository": "acme/cli-helper",
                },
            ]
        )
    )
    assert loaded[0]["repo"] == "https://github.com/django/django.git"
    assert loaded[1]["repo"] == "acme/cli-helper"

    out_dir = tmp_path / "ut_decon_out"
    manifest = materialize_rlvr_569(
        out_dir,
        sources=("ultraterminal",),
        source_rows={
            "ultraterminal": [
                {
                    "task_id": "ut-repo-1",
                    "instruction": "Run CLI task on held-out repo.",
                    "license": "MIT",
                    "repo": "https://github.com/django/django.git",
                },
                {
                    "task_id": "ut-repository-2",
                    "instruction": "Run CLI task on clean repo.",
                    "license": "MIT",
                    "repository": "acme/cli-helper",
                },
            ]
        },
        skip_preflight=True,
    )
    assert manifest["n_records"] == 1
    assert manifest["decontamination"]["benchmarks"]["swe_bench_verified_lite"]["dropped"] == 1
    assert manifest["decontamination"]["dropped_by_layer"]["repo"] == 1


def test_verify_rlvr_569_uri_rejects_mismatched_or_missing_row_source(tmp_path: Path) -> None:
    def _rehash(root: Path, rel: str) -> None:
        mf_path = root / "manifest.json"
        mf = json.loads(mf_path.read_text(encoding="utf-8"))
        fpath = root / rel
        mf["files"][rel]["bytes"] = fpath.stat().st_size
        mf["files"][rel]["sha256"] = r2_sync.sha256_file(fpath)
        mf_path.write_text(json.dumps(mf, indent=2) + "\n", encoding="utf-8")

    for bad_source in ("commit0", "", None):
        out_dir = tmp_path / f"bad_row_src_{bad_source!r}"
        materialize_rlvr_569(
            out_dir,
            sources=("swe_rebench_v2",),
            source_rows={"swe_rebench_v2": _clean_six_source_rows()["swe_rebench_v2"][:1]},
            skip_preflight=True,
        )
        src_path = out_dir / "sources" / "swe_rebench_v2.jsonl"
        rec = json.loads(src_path.read_text(encoding="utf-8").strip())
        if bad_source is None:
            rec.pop("source", None)
        else:
            rec["source"] = bad_source
        src_path.write_text(json.dumps(rec) + "\n", encoding="utf-8")
        _rehash(out_dir, "sources/swe_rebench_v2.jsonl")
        with pytest.raises(ValueError, match="does not match expected source"):
            verify_rlvr_569_uri(out_dir)

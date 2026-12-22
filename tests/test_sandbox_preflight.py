"""Hermetic unit and integration tests for `src.runtime.sandbox_preflight` (#572)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.runtime.sandbox import ExecutionResult, SandboxConfig, SandboxProvider
from src.runtime.sandbox_preflight import (
    HEALTHY_STATUS,
    ImageInspectResult,
    PreflightConfig,
    SandboxPreflightRunner,
    inspect_container_image,
    is_valid_container_image,
    normalize_language,
    resolve_container_engine,
    stratified_sample_tasks,
    write_preflight_report,
    write_quarantine_jsonl,
)


class _FakeSandbox(SandboxProvider):
    """Hermetic fake container sandbox recording config and dispatching deterministic results."""

    is_local = False
    is_container = True

    def __init__(
        self,
        config: SandboxConfig,
        handler: Any,
        seen_configs: list[SandboxConfig],
    ) -> None:
        self.config = config
        self._handler = handler
        seen_configs.append(config)

    def run_command(
        self,
        cmd: list[str] | str,
        *,
        cwd: str | Path | None = None,
        timeout: float | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecutionResult:
        return self._handler(self.config, cmd, timeout)


def _make_six_source_tasks() -> list[dict[str, Any]]:
    """Build representative tasks across all 6 RLVR sources and TS/Rust/Python/Bash."""
    return [
        {
            "id": "rebench-ts-1",
            "source": "swe_rebench_v2",
            "language": "TypeScript",
            "docker_image": "ghcr.io/nebius/rebench-ts:v2",
            "test_cmd": "npm test",
        },
        {
            "id": "rebench-ts-2",
            "source": "swe_rebench_v2",
            "language": "ts",
            "docker_image": "ghcr.io/nebius/rebench-ts:v2",
            "test_cmd": "npm test",
        },
        {
            "id": "multiswe-rust-1",
            "source": "multi_swe_rl",
            "language": "Rust",
            "docker_image": "ghcr.io/bytedance/multiswe-rust:v1",
            "test_cmd": "cargo test",
        },
        {
            "id": "multiswe-rust-2",
            "source": "multi_swe_rl",
            "language": "rs",
            "docker_image": "ghcr.io/bytedance/multiswe-rust:v1",
            "test_cmd": "cargo test",
        },
        {
            "id": "swegym-py-1",
            "source": "swe_gym_env",
            "docker_image": "ghcr.io/swegym/py:v1",
            "test_cmd": "pytest -q",
        },
        {
            "id": "swesmith-ts-1",
            "source": "swe_smith_env",
            "language": "typescript",
            "docker_image": "ghcr.io/swesmith/ts:v1",
            "test_cmd": "pnpm test",
        },
        {
            "id": "commit0-py-1",
            "source": "commit0",
            "docker_image": "ghcr.io/commit0/py:v1",
            "test_cmd": "pytest",
        },
        {
            "id": "ultraterm-bash-1",
            "source": "ultraterminal",
            "docker_image": "cr.hf.co/harness-hub/uth-base",
            "test_cmd": "bash /tests/verify.sh",
        },
    ]


def test_stratified_sampling_is_deterministic_and_covers_all_strata() -> None:
    tasks = _make_six_source_tasks()
    s1 = stratified_sample_tasks(tasks, sample_per_stratum=1, seed=42)
    s2 = stratified_sample_tasks(tasks, sample_per_stratum=1, seed=42)
    assert [t["id"] for t in s1] == [t["id"] for t in s2]

    strata = {(t["source"], t["language"]) for t in s1}
    assert strata == {
        ("swe_rebench_v2", "typescript"),
        ("multi_swe_rl", "rust"),
        ("swe_gym_env", "python"),
        ("swe_smith_env", "typescript"),
        ("commit0", "python"),
        ("ultraterminal", "bash"),
    }
    # Priority languages appear before any non-priority language.
    langs = [t["language"] for t in s1]
    assert langs.index("typescript") < langs.index("rust") < langs.index("python") < langs.index("bash")

    with pytest.raises(ValueError, match="sample_per_stratum"):
        stratified_sample_tasks(tasks, sample_per_stratum=0)


def test_config_validation_and_language_normalization() -> None:
    assert normalize_language("TSX", "swe_rebench_v2") == "typescript"
    assert normalize_language("rs", "multi_swe_rl") == "rust"
    assert normalize_language(None, "ultraterminal") == "bash"
    assert normalize_language(None, "commit0") == "python"
    assert resolve_container_engine("docker") == "docker"
    assert resolve_container_engine("podman") == "podman"

    with pytest.raises(ValueError, match="Unsupported container engine"):
        PreflightConfig(engine="lxc")
    with pytest.raises(ValueError, match="repeat_runs"):
        PreflightConfig(repeat_runs=1)
    with pytest.raises(ValueError, match="sample_per_stratum"):
        PreflightConfig(sample_per_stratum=0)
    with pytest.raises(ValueError, match="timeout_s"):
        PreflightConfig(timeout_s=0.0)
    for bad_net in ("bridge", "host", ""):
        with pytest.raises(ValueError, match="network='none'"):
            PreflightConfig(network=bad_net)
    for bad_caps in ((), ("NET_RAW",)):
        with pytest.raises(ValueError, match="'ALL' in cap_drop"):
            PreflightConfig(cap_drop=bad_caps)


def test_preflight_healthy_across_all_six_sources_and_caches_image_and_ro_probes(tmp_path: Path) -> None:
    tasks = _make_six_source_tasks()
    inspect_calls: list[tuple[str, str, bool]] = []
    ro_probe_images: list[str] = []
    seen_configs: list[SandboxConfig] = []

    def inspector(engine: str, image: str, pull_missing: bool) -> ImageInspectResult:
        inspect_calls.append((engine, image, pull_missing))
        return ImageInspectResult(available=True)

    def handler(cfg: SandboxConfig, cmd: list[str] | str, _timeout: float | None) -> ExecutionResult:
        assert cfg.network == "none"
        assert cfg.cap_drop == ["ALL"]
        assert cfg.container_workdir == "/workspace"
        assert cfg.container_test_dir == "/tests"
        cmd_str = " ".join(cmd) if isinstance(cmd, list) else cmd
        if "ro_mount_ok" in cmd_str:
            assert cfg.workspace_dir is not None and cfg.test_harness_dir is not None
            assert Path(cfg.workspace_dir).resolve() != Path(cfg.test_harness_dir).resolve()
            ro_probe_images.append(cfg.image)
            sentinel = Path(cfg.test_harness_dir) / ".gorgon_ro_sentinel"
            assert sentinel.is_file()
            assert sentinel.read_text(encoding="utf-8") == "gorgon-ro-probe-ok"
            return ExecutionResult(exit_code=0, stdout="ro_mount_ok\n", duration_s=0.05)
        # Baseline runs must not shadow image-baked `/workspace` or `/tests` with empty host mounts.
        assert cfg.workspace_dir is None and cfg.test_harness_dir is None
        # Unpatched SWE tasks deterministically fail baseline fail-to-pass tests (exit_code=1).
        exit_code = 1 if "pytest" in cmd_str else 0
        return ExecutionResult(exit_code=exit_code, stdout="ran", duration_s=0.1)

    runner = SandboxPreflightRunner(
        PreflightConfig(engine="docker", sample_per_stratum=5, repeat_runs=2, seed=7),
        image_inspector=inspector,
        sandbox_factory=lambda cfg: _FakeSandbox(cfg, handler, seen_configs),
    )
    report = runner.run(tasks)

    assert report.total_candidates == len(tasks)
    assert report.sampled_count == len(tasks)
    assert report.healthy_count == len(tasks)
    assert report.quarantined_count == 0
    assert report.quarantined_ids == []
    assert all(r.status == HEALTHY_STATUS and r.ro_mount_verified for r in report.results)
    # 6 unique images across 8 tasks -> image inspect and :ro probe each cached once per image.
    assert len(inspect_calls) == 6
    assert len(ro_probe_images) == 6
    assert all(report.image_status.values())
    assert all(report.ro_mount_status.values())

    q_path = write_quarantine_jsonl(report, tmp_path / "quarantine.jsonl")
    r_path = write_preflight_report(report, tmp_path / "preflight_report.json")
    assert q_path.read_text(encoding="utf-8") == ""
    loaded = json.loads(r_path.read_text(encoding="utf-8"))
    assert loaded["healthy_count"] == len(tasks)
    assert loaded["quarantined_count"] == 0


def test_preflight_quarantines_missing_image_ro_violation_timeout_crash_and_flaky(tmp_path: Path) -> None:
    tasks = [
        {
            "id": "missing-spec-1",
            "source": "swe_rebench_v2",
            "language": "typescript",
            "docker_image": "",
            "test_cmd": "npm test",
        },
        {
            "id": "missing-img-1",
            "source": "multi_swe_rl",
            "language": "rust",
            "docker_image": "ghcr.io/missing/rust:v1",
            "test_cmd": "cargo test",
        },
        {
            "id": "ro-bad-1",
            "source": "commit0",
            "language": "python",
            "docker_image": "ghcr.io/commit0/writable-tests:v1",
            "test_cmd": "pytest",
        },
        {
            "id": "swegym-flaky-1",
            "source": "swe_gym_env",
            "language": "python",
            "docker_image": "ghcr.io/swegym/flaky:v1",
            "test_cmd": "pytest -q tests/test_flaky.py",
        },
        {
            "id": "ultraterm-timeout-1",
            "source": "ultraterminal",
            "language": "bash",
            "docker_image": "cr.hf.co/harness-hub/uth-base",
            "test_cmd": "sleep 999",
        },
        {
            "id": "ultraterm-crash-1",
            "source": "ultraterminal",
            "language": "bash",
            "docker_image": "cr.hf.co/harness-hub/uth-base",
            "test_cmd": "crash_harness",
        },
        {
            "id": "healthy-ts-1",
            "source": "swe_smith_env",
            "language": "typescript",
            "docker_image": "ghcr.io/swesmith/ts:v1",
            "test_cmd": "pnpm test",
        },
    ]

    flaky_calls = 0
    seen_configs: list[SandboxConfig] = []

    def inspector(_engine: str, image: str, _pull: bool) -> ImageInspectResult:
        if "missing" in image:
            return ImageInspectResult(available=False, error="manifest unknown")
        return ImageInspectResult(available=True)

    def handler(cfg: SandboxConfig, cmd: list[str] | str, _timeout: float | None) -> ExecutionResult:
        nonlocal flaky_calls
        cmd_str = " ".join(cmd) if isinstance(cmd, list) else cmd
        if "ro_mount_ok" in cmd_str:
            if "writable-tests" in cfg.image:
                return ExecutionResult(exit_code=12, stderr="tests_mount_writable")
            return ExecutionResult(exit_code=0, stdout="ro_mount_ok\n")
        if "test_flaky" in cmd_str:
            flaky_calls += 1
            return ExecutionResult(exit_code=0 if flaky_calls == 1 else 1, stdout="flaky")
        if "sleep 999" in cmd_str:
            return ExecutionResult(exit_code=-1, timed_out=True, error="timed out")
        if "crash_harness" in cmd_str:
            return ExecutionResult(exit_code=-1, stderr="OCI runtime error", error="container crashed")
        return ExecutionResult(exit_code=0, stdout="ok")

    runner = SandboxPreflightRunner(
        PreflightConfig(engine="podman", sample_per_stratum=5, repeat_runs=2, seed=0),
        image_inspector=inspector,
        sandbox_factory=lambda cfg: _FakeSandbox(cfg, handler, seen_configs),
    )
    report = runner.run(tasks)

    by_id = {r.task_id: r for r in report.results}
    assert by_id["missing-spec-1"].reason == "missing_spec"
    assert by_id["missing-img-1"].reason == "image_missing"
    assert by_id["ro-bad-1"].reason == "ro_mount_violation"
    assert by_id["swegym-flaky-1"].reason == "flaky_nondeterministic"
    assert by_id["swegym-flaky-1"].exit_codes == [0, 1]
    assert by_id["ultraterm-timeout-1"].reason == "harness_timeout"
    assert by_id["ultraterm-crash-1"].reason == "harness_crash"
    assert by_id["healthy-ts-1"].status == HEALTHY_STATUS
    assert not by_id["healthy-ts-1"].quarantined

    assert report.healthy_count == 1
    assert report.quarantined_count == 6
    assert report.quarantine_by_reason == {
        "missing_spec": 1,
        "image_missing": 1,
        "ro_mount_violation": 1,
        "flaky_nondeterministic": 1,
        "harness_timeout": 1,
        "harness_crash": 1,
    }

    q_path = write_quarantine_jsonl(report, tmp_path / "quarantine.jsonl")
    q_rows = [json.loads(line) for line in q_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(q_rows) == 6
    assert {r["id"] for r in q_rows} == set(report.quarantined_ids)
    for row in q_rows:
        assert {"id", "source", "language", "docker_image", "reason", "diagnostic"} <= set(row.keys())


def test_stratified_sampling_shuffle_invariance_empty_and_unknown_language() -> None:
    assert stratified_sample_tasks([], sample_per_stratum=3, seed=0) == []

    tasks = [
        *_make_six_source_tasks(),
        {
            "id": "custom-zig-1",
            "source": "swe_rebench_v2",
            "language": "Zig",
            "docker_image": "ghcr.io/nebius/zig:v1",
            "test_cmd": "zig test",
        },
        {
            "id": "custom-unk-1",
            "source": "swe_rebench_v2",
            "language": None,
            "docker_image": "ghcr.io/nebius/unk:v1",
            "test_cmd": "true",
        },
    ]
    s_forward = stratified_sample_tasks(tasks, sample_per_stratum=1, seed=99)
    s_reversed = stratified_sample_tasks(list(reversed(tasks)), sample_per_stratum=1, seed=99)
    assert [t["id"] for t in s_forward] == [t["id"] for t in s_reversed]
    langs = [t["language"] for t in s_forward]
    assert langs[-2:] == ["unknown", "zig"]


def test_unsafe_image_names_rejected_and_nan_timeout_and_reverse_flaky() -> None:
    from unittest import mock

    assert is_valid_container_image("ghcr.io/nebius/rebench-ts:v2")
    assert is_valid_container_image("cr.hf.co/harness-hub/uth-base@sha256:abcdef0123")
    for bad_img in ("--help", "-f", "img; rm -rf /", "img $(id)", "img\nnewline", ""):
        assert not is_valid_container_image(bad_img)

    with mock.patch("src.runtime.sandbox_preflight.subprocess.run") as mock_run:
        res = inspect_container_image("docker", "--help", pull_missing=True)
        assert not res.available
        assert "invalid container image" in res.error
        mock_run.assert_not_called()

    with pytest.raises(ValueError, match="Unsupported container engine"):
        inspect_container_image("sh", "python:3.12-slim")
    with pytest.raises(ValueError, match="timeout_s"):
        PreflightConfig(timeout_s=float("nan"))
    with pytest.raises(ValueError, match="timeout_s"):
        PreflightConfig(timeout_s=float("inf"))
    with pytest.raises(ValueError, match="repeat_runs"):
        PreflightConfig(repeat_runs=True)  # type: ignore[arg-type]

    # Runner rejects unsafe image refs before invoking image_inspector or sandbox, and flags [1, 0] flaky runs.
    inspected: list[str] = []
    flaky_idx = 0

    def inspector(_eng: str, img: str, _pull: bool) -> ImageInspectResult:
        inspected.append(img)
        return ImageInspectResult(available=True)

    def handler(_cfg: SandboxConfig, cmd: list[str] | str, _timeout: float | None) -> ExecutionResult:
        nonlocal flaky_idx
        cmd_str = " ".join(cmd) if isinstance(cmd, list) else cmd
        if "ro_mount_ok" in cmd_str:
            return ExecutionResult(exit_code=0, stdout="ro_mount_ok\n")
        flaky_idx += 1
        return ExecutionResult(exit_code=1 if flaky_idx == 1 else 0, stdout="rev-flaky")

    runner = SandboxPreflightRunner(
        PreflightConfig(engine="docker", sample_per_stratum=5, repeat_runs=2),
        image_inspector=inspector,
        sandbox_factory=lambda cfg: _FakeSandbox(cfg, handler, []),
    )
    report = runner.run(
        [
            {
                "id": "bad-img-flag",
                "source": "swe_gym_env",
                "docker_image": "--help",
                "test_cmd": "pytest",
            },
            {
                "id": "rev-flaky-1",
                "source": "swe_gym_env",
                "docker_image": "ghcr.io/swegym/py:v1",
                "test_cmd": "pytest",
            },
        ]
    )
    by_id = {r.task_id: r for r in report.results}
    assert "--help" not in inspected
    assert by_id["bad-img-flag"].reason == "image_missing"
    assert "invalid container image" in by_id["bad-img-flag"].diagnostic
    assert by_id["rev-flaky-1"].reason == "flaky_nondeterministic"
    assert by_id["rev-flaky-1"].exit_codes == [1, 0]


def test_preflight_quarantines_positive_exit_container_engine_failures_without_error_field() -> None:
    """Docker/Podman startup errors (exit 125/126/127 or daemon/OCI stderr) with error=None must be harness_crash."""
    tasks = [
        {
            "id": "engine-125",
            "source": "swe_gym_env",
            "language": "python",
            "docker_image": "ghcr.io/swegym/py:v1",
            "test_cmd": "case_125",
        },
        {
            "id": "engine-126",
            "source": "swe_gym_env",
            "language": "python",
            "docker_image": "ghcr.io/swegym/py:v1",
            "test_cmd": "case_126",
        },
        {
            "id": "engine-127",
            "source": "swe_gym_env",
            "language": "python",
            "docker_image": "ghcr.io/swegym/py:v1",
            "test_cmd": "case_127",
        },
        {
            "id": "engine-stderr",
            "source": "swe_gym_env",
            "language": "python",
            "docker_image": "ghcr.io/swegym/py:v1",
            "test_cmd": "case_daemon_stderr",
        },
        {
            "id": "normal-fail-to-pass",
            "source": "swe_gym_env",
            "language": "python",
            "docker_image": "ghcr.io/swegym/py:v1",
            "test_cmd": "pytest -q",
        },
    ]

    def inspector(_eng: str, _img: str, _pull: bool) -> ImageInspectResult:
        return ImageInspectResult(available=True)

    def handler(_cfg: SandboxConfig, cmd: list[str] | str, _timeout: float | None) -> ExecutionResult:
        cmd_str = " ".join(cmd) if isinstance(cmd, list) else cmd
        if "ro_mount_ok" in cmd_str:
            return ExecutionResult(exit_code=0, stdout="ro_mount_ok\n")
        if "case_125" in cmd_str:
            return ExecutionResult(exit_code=125, stderr="docker: Error response from daemon: invalid workdir", error=None)
        if "case_126" in cmd_str:
            return ExecutionResult(exit_code=126, stderr="permission denied", error=None)
        if "case_127" in cmd_str:
            return ExecutionResult(exit_code=127, stderr="/bin/sh: pytest: not found", error=None)
        if "case_daemon_stderr" in cmd_str:
            return ExecutionResult(exit_code=1, stderr="Error: OCI runtime create failed: stat /workspace: no such file", error=None)
        # Standard unpatched fail-to-pass test failure must still be classified as healthy.
        return ExecutionResult(exit_code=1, stdout="1 failed in 0.12s", stderr="", error=None)

    runner = SandboxPreflightRunner(
        PreflightConfig(engine="docker", sample_per_stratum=10, repeat_runs=2, require_zero_exit=False),
        image_inspector=inspector,
        sandbox_factory=lambda cfg: _FakeSandbox(cfg, handler, []),
    )
    report = runner.run(tasks)
    by_id = {r.task_id: r for r in report.results}
    for crash_id in ("engine-125", "engine-126", "engine-127", "engine-stderr"):
        assert by_id[crash_id].quarantined is True
        assert by_id[crash_id].reason == "harness_crash"
    assert by_id["normal-fail-to-pass"].status == HEALTHY_STATUS
    assert by_id["normal-fail-to-pass"].quarantined is False

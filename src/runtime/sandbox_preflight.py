"""Stratified sandbox verifier pre-flight and flaky-harness quarantine engine (#572).

Pre-flight verifies Docker/Podman container environments for Stage 4 GSPO RLVR
prior to GPU rollouts:
- Deterministic stratified sampling across `(source, language)` buckets
  (covering TypeScript, Rust, Python, Bash/CLI, and any additional languages).
- Container image availability inspection (`docker`/`podman image inspect`,
  optional `--pull-missing`) with per-image caching.
- Automated `#488` read-only `/tests:ro` mount enforcement probe verifying
  tamper resistance (write to `/tests` rejected while `/workspace` is writable).
- Repeated isolated baseline verifier health checks (`repeat_runs >= 2`,
  `--network none`, `--cap-drop ALL`, CPU/memory/PIDs/timeout limits) to detect
  and quarantine missing specs, missing images, `:ro` mount violations,
  timeouts, harness crashes, and non-deterministic flaky tests.

ABOVE THE SEAM — pure Python stdlib + `src.runtime.sandbox` only.
Zero `mlx`/`torch`/`bitsandbytes`/`src.lsp` imports
(guarded by `tests/test_import_guard.py`).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .sandbox import ContainerSandbox, ExecutionResult, SandboxConfig, SandboxProvider

HEALTHY_STATUS = "healthy"

#: Standard Docker/Podman/POSIX container startup & invocation failure exit codes:
#: 125 = container engine/daemon/run failure, 126 = command cannot be invoked / OCI exec error,
#: 127 = command/entrypoint not found.
_ENGINE_FAILURE_EXIT_CODES: frozenset[int] = frozenset({125, 126, 127})

#: Deterministic container daemon / OCI runtime / image / workdir error markers in stderr.
_ENGINE_FAILURE_STDERR_MARKERS: tuple[str, ...] = (
    "docker: error response from daemon",
    "error response from daemon:",
    "cannot connect to the docker daemon",
    "oci runtime",
    "runc create failed",
    "crun:",
    "unable to find image",
    "manifest unknown",
    "pull access denied",
    "failed to create task for container",
    "failed to create shim task",
    "executable file not found in $path",
    "podman: error",
    "error: creating container",
    "error: starting container",
    "the working directory '",
    "invalid working directory",
)


def _is_container_engine_failure(res: ExecutionResult) -> bool:
    """Return True if a non-zero `ExecutionResult` reflects a Docker/Podman startup or runtime failure."""
    code = int(res.exit_code)
    if code == 0:
        return False
    if code in _ENGINE_FAILURE_EXIT_CODES:
        return True
    stderr_lower = (res.stderr or "").lower()
    if stderr_lower and any(marker in stderr_lower for marker in _ENGINE_FAILURE_STDERR_MARKERS):
        return True
    return False

QUARANTINE_REASONS: frozenset[str] = frozenset({
    "missing_spec",
    "image_missing",
    "ro_mount_violation",
    "harness_timeout",
    "harness_crash",
    "flaky_nondeterministic",
})

#: Priority languages verified first during deterministic stratified sampling.
PRIORITY_LANGUAGES: tuple[str, ...] = ("typescript", "rust", "python", "bash")

_LANGUAGE_ALIASES: dict[str, str] = {
    "ts": "typescript",
    "tsx": "typescript",
    "typescript": "typescript",
    "js": "javascript",
    "jsx": "javascript",
    "javascript": "javascript",
    "rs": "rust",
    "rust": "rust",
    "py": "python",
    "python": "python",
    "python3": "python",
    "sh": "bash",
    "shell": "bash",
    "bash": "bash",
    "cli": "bash",
    "terminal": "bash",
    "golang": "go",
    "go": "go",
    "c++": "cpp",
    "cxx": "cpp",
    "cpp": "cpp",
    "c": "c",
    "java": "java",
    "ruby": "ruby",
    "rb": "ruby",
    "php": "php",
}

_DEFAULT_SOURCE_LANGUAGES: dict[str, str] = {
    "swe_gym_env": "python",
    "commit0": "python",
    "ultraterminal": "bash",
    "swe_smith_env": "python",
}

_RO_SENTINEL_NAME = ".gorgon_ro_sentinel"
_RO_SENTINEL_CONTENT = "gorgon-ro-probe-ok"
_RO_PROBE_SHELL = (
    "set -u; "
    "SENTINEL=$(cat /tests/.gorgon_ro_sentinel 2>/dev/null || true); "
    'if [ "$SENTINEL" != "gorgon-ro-probe-ok" ]; then '
    '  echo "ro_sentinel_unreadable" >&2; exit 11; '
    "fi; "
    "if ( : > /tests/.gorgon_write_probe ) 2>/dev/null; then "
    "  rm -f /tests/.gorgon_write_probe 2>/dev/null || true; "
    '  echo "tests_mount_writable" >&2; exit 12; '
    "fi; "
    "if ! ( printf 'ok' > /workspace/.gorgon_ws_probe ) 2>/dev/null; then "
    '  echo "workspace_not_writable" >&2; exit 13; '
    "fi; "
    "rm -f /workspace/.gorgon_ws_probe 2>/dev/null || true; "
    "echo ro_mount_ok"
)


def normalize_language(raw_language: Any, source: str = "") -> str:
    """Normalize a task's language label, applying canonical per-source defaults."""
    if isinstance(raw_language, str) and raw_language.strip():
        key = raw_language.strip().lower()
        return _LANGUAGE_ALIASES.get(key, key)
    src = str(source or "").strip().lower()
    return _DEFAULT_SOURCE_LANGUAGES.get(src, "unknown")


def resolve_container_engine(engine: str = "auto") -> str:
    """Resolve `docker`, `podman`, or `auto` into a concrete CLI binary name."""
    norm = str(engine or "auto").strip().lower()
    if norm in ("docker", "podman"):
        return norm
    if norm == "auto":
        if shutil.which("docker"):
            return "docker"
        if shutil.which("podman"):
            return "podman"
        return "docker"
    raise ValueError(f"Unsupported container engine {engine!r} (expected 'docker', 'podman', or 'auto')")


@dataclass(frozen=True)
class ImageInspectResult:
    """Result of checking whether a container image is available locally (or pulled)."""

    available: bool
    pulled: bool = False
    error: str = ""


_IMAGE_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@/-]*$")


def is_valid_container_image(image: Any) -> bool:
    """Return True if `image` is a syntactically safe OCI container image reference."""
    if not isinstance(image, str):
        return False
    stripped = image.strip()
    if not stripped or stripped != image:
        return False
    return _IMAGE_REF_RE.fullmatch(stripped) is not None


def inspect_container_image(
    engine: str,
    image: str,
    pull_missing: bool = False,
    *,
    timeout_s: float = 30.0,
) -> ImageInspectResult:
    """Check whether `image` exists in the local `docker`/`podman` daemon; optionally pull."""
    resolved_engine = resolve_container_engine(engine)
    if not isinstance(image, str) or not image.strip():
        return ImageInspectResult(available=False, error="empty container image")
    img = image.strip()
    if not is_valid_container_image(img):
        return ImageInspectResult(
            available=False,
            error=f"invalid container image reference: {image!r}",
        )
    try:
        proc = subprocess.run(
            [resolved_engine, "image", "inspect", img],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except FileNotFoundError:
        return ImageInspectResult(
            available=False,
            error=f"container engine {resolved_engine!r} not found on PATH",
        )
    except subprocess.TimeoutExpired:
        return ImageInspectResult(
            available=False,
            error=f"{resolved_engine} image inspect timed out after {timeout_s}s",
        )
    except (subprocess.SubprocessError, OSError) as exc:
        return ImageInspectResult(available=False, error=str(exc))

    if proc.returncode == 0:
        return ImageInspectResult(available=True, pulled=False)

    inspect_err = (proc.stderr or proc.stdout or f"exit_code={proc.returncode}").strip()
    if not pull_missing:
        return ImageInspectResult(available=False, error=inspect_err)

    try:
        pull_proc = subprocess.run(
            [resolved_engine, "pull", img],
            capture_output=True,
            text=True,
            timeout=max(timeout_s, 300.0),
            check=False,
        )
    except subprocess.TimeoutExpired:
        return ImageInspectResult(available=False, error=f"{resolved_engine} pull {img} timed out")
    except (subprocess.SubprocessError, OSError) as exc:
        return ImageInspectResult(available=False, error=str(exc))

    if pull_proc.returncode == 0:
        return ImageInspectResult(available=True, pulled=True)
    pull_err = (pull_proc.stderr or pull_proc.stdout or f"exit_code={pull_proc.returncode}").strip()
    return ImageInspectResult(available=False, error=pull_err)


@dataclass(frozen=True)
class PreflightConfig:
    """Configuration for stratified sandbox verifier pre-flight checks."""

    engine: str = "auto"
    sample_per_stratum: int = 5
    repeat_runs: int = 2
    timeout_s: float = 60.0
    cpu_limit: float | None = 2.0
    memory_limit: str | None = "2g"
    pids_limit: int | None = 256
    network: str = "none"
    cap_drop: tuple[str, ...] = ("ALL",)
    pull_missing: bool = False
    require_zero_exit: bool = False
    seed: int = 0

    def __post_init__(self) -> None:
        resolve_container_engine(self.engine)
        if (
            isinstance(self.sample_per_stratum, bool)
            or not isinstance(self.sample_per_stratum, int)
            or self.sample_per_stratum < 1
        ):
            raise ValueError(
                f"sample_per_stratum must be an int >= 1, got {self.sample_per_stratum!r}"
            )
        if (
            isinstance(self.repeat_runs, bool)
            or not isinstance(self.repeat_runs, int)
            or self.repeat_runs < 2
        ):
            raise ValueError(
                f"repeat_runs must be an int >= 2 for flake detection, got {self.repeat_runs!r}"
            )
        if (
            isinstance(self.timeout_s, bool)
            or not isinstance(self.timeout_s, (int, float))
            or not math.isfinite(float(self.timeout_s))
            or float(self.timeout_s) <= 0.0
        ):
            raise ValueError(f"timeout_s must be finite and > 0, got {self.timeout_s!r}")
        if not isinstance(self.network, str) or self.network.strip().lower() != "none":
            raise ValueError(
                f"PreflightConfig requires network='none' for isolated execution, got {self.network!r}"
            )
        normalized_caps = {
            str(cap).strip().upper()
            for cap in self.cap_drop
            if isinstance(cap, str) and cap.strip()
        }
        if "ALL" not in normalized_caps:
            raise ValueError(
                f"PreflightConfig requires 'ALL' in cap_drop for isolated execution, got {self.cap_drop!r}"
            )


@dataclass
class PreflightTaskResult:
    """Structured pre-flight outcome for a single sampled RLVR task."""

    task_id: str
    source: str
    language: str
    docker_image: str
    status: str
    quarantined: bool
    reason: str | None = None
    ro_mount_verified: bool = False
    image_available: bool = False
    exit_codes: list[int] = field(default_factory=list)
    durations_s: list[float] = field(default_factory=list)
    diagnostic: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "source": self.source,
            "language": self.language,
            "docker_image": self.docker_image,
            "status": self.status,
            "quarantined": self.quarantined,
            "reason": self.reason,
            "ro_mount_verified": self.ro_mount_verified,
            "image_available": self.image_available,
            "exit_codes": list(self.exit_codes),
            "durations_s": [round(float(d), 4) for d in self.durations_s],
            "diagnostic": self.diagnostic,
        }

    def as_quarantine_record(self) -> dict[str, Any]:
        return {
            "id": self.task_id,
            "source": self.source,
            "language": self.language,
            "docker_image": self.docker_image,
            "reason": self.reason or self.status,
            "exit_codes": list(self.exit_codes),
            "diagnostic": self.diagnostic,
        }


@dataclass
class PreflightReport:
    """Aggregate report emitted by `SandboxPreflightRunner.run()`."""

    engine: str
    seed: int
    sample_per_stratum: int
    repeat_runs: int
    total_candidates: int
    sampled_count: int
    healthy_count: int
    quarantined_count: int
    strata_counts: dict[str, int]
    quarantine_by_reason: dict[str, int]
    quarantine_by_source: dict[str, int]
    image_status: dict[str, bool]
    ro_mount_status: dict[str, bool]
    quarantined_ids: list[str]
    results: list[PreflightTaskResult]

    def as_dict(self) -> dict[str, Any]:
        return {
            "engine": self.engine,
            "seed": self.seed,
            "sample_per_stratum": self.sample_per_stratum,
            "repeat_runs": self.repeat_runs,
            "total_candidates": self.total_candidates,
            "sampled_count": self.sampled_count,
            "healthy_count": self.healthy_count,
            "quarantined_count": self.quarantined_count,
            "strata_counts": dict(self.strata_counts),
            "quarantine_by_reason": dict(self.quarantine_by_reason),
            "quarantine_by_source": dict(self.quarantine_by_source),
            "image_status": dict(self.image_status),
            "ro_mount_status": dict(self.ro_mount_status),
            "quarantined_ids": list(self.quarantined_ids),
            "results": [r.as_dict() for r in self.results],
        }


def stratified_sample_tasks(
    tasks: Sequence[Mapping[str, Any]],
    *,
    sample_per_stratum: int = 5,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Deterministically sample up to `sample_per_stratum` tasks per `(source, language)` bucket."""
    if (
        isinstance(sample_per_stratum, bool)
        or not isinstance(sample_per_stratum, int)
        or sample_per_stratum < 1
    ):
        raise ValueError(f"sample_per_stratum must be an int >= 1, got {sample_per_stratum!r}")

    buckets: dict[tuple[str, str], list[tuple[str, str, int, dict[str, Any]]]] = {}
    for idx, task in enumerate(tasks):
        source = str(task.get("source") or "unknown").strip().lower()
        language = normalize_language(task.get("language"), source)
        task_id = str(task.get("id") or f"{source}-{idx}")
        rank = hashlib.sha256(f"{seed}:{source}:{language}:{task_id}".encode("utf-8")).hexdigest()
        rec = dict(task)
        rec["source"] = source
        rec["language"] = language
        rec["id"] = task_id
        buckets.setdefault((source, language), []).append((rank, task_id, idx, rec))

    priority_rank = {lang: i for i, lang in enumerate(PRIORITY_LANGUAGES)}
    ordered_keys = sorted(
        buckets.keys(),
        key=lambda k: (priority_rank.get(k[1], len(PRIORITY_LANGUAGES)), k[1], k[0]),
    )

    sampled: list[dict[str, Any]] = []
    for key in ordered_keys:
        items = sorted(buckets[key], key=lambda entry: (entry[0], entry[1], entry[2]))
        for _, _, _, rec in items[:sample_per_stratum]:
            sampled.append(rec)
    return sampled


ImageInspectorFn = Callable[[str, str, bool], ImageInspectResult | bool]
SandboxFactoryFn = Callable[[SandboxConfig], SandboxProvider]


class SandboxPreflightRunner:
    """Runs stratified container image, `:ro` `/tests` mount, and repeated verifier health checks."""

    def __init__(
        self,
        config: PreflightConfig | None = None,
        *,
        image_inspector: ImageInspectorFn | None = None,
        sandbox_factory: SandboxFactoryFn | None = None,
    ) -> None:
        self.config = config or PreflightConfig()
        self.engine = resolve_container_engine(self.config.engine)
        self._image_inspector: ImageInspectorFn = image_inspector or (
            lambda eng, img, pull: inspect_container_image(
                eng, img, pull_missing=pull, timeout_s=min(self.config.timeout_s, 30.0)
            )
        )
        self._sandbox_factory: SandboxFactoryFn = sandbox_factory or (
            lambda cfg: ContainerSandbox(config=cfg)
        )

    def _check_image(self, image: str, cache: dict[str, ImageInspectResult]) -> ImageInspectResult:
        if image in cache:
            return cache[image]
        if not is_valid_container_image(image):
            res = ImageInspectResult(
                available=False,
                error=f"invalid container image reference: {image!r}",
            )
            cache[image] = res
            return res
        raw = self._image_inspector(self.engine, image, self.config.pull_missing)
        if isinstance(raw, ImageInspectResult):
            res = raw
        elif isinstance(raw, bool):
            res = ImageInspectResult(
                available=raw,
                error="" if raw else f"image {image!r} unavailable",
            )
        else:
            raise TypeError(f"image_inspector must return ImageInspectResult or bool, got {type(raw)!r}")
        cache[image] = res
        return res

    def _probe_ro_mount(
        self,
        image: str,
        cache: dict[str, tuple[bool, str]],
    ) -> tuple[bool, str]:
        if image in cache:
            return cache[image]
        with (
            tempfile.TemporaryDirectory(prefix="gorgon-preflight-ws-") as ws_dir,
            tempfile.TemporaryDirectory(prefix="gorgon-preflight-tests-") as tests_dir,
        ):
            sentinel_path = Path(tests_dir) / _RO_SENTINEL_NAME
            sentinel_path.write_text(_RO_SENTINEL_CONTENT, encoding="utf-8")
            cfg = SandboxConfig(
                image=image,
                engine=self.engine,
                workspace_dir=ws_dir,
                container_workdir="/workspace",
                test_harness_dir=tests_dir,
                container_test_dir="/tests",
                timeout_s=self.config.timeout_s,
                cpu_limit=self.config.cpu_limit,
                memory_limit=self.config.memory_limit,
                pids_limit=self.config.pids_limit,
                network=self.config.network,
                cap_drop=list(self.config.cap_drop),
            )
            try:
                sandbox = self._sandbox_factory(cfg)
                with sandbox:
                    res = sandbox.run_command(["/bin/sh", "-c", _RO_PROBE_SHELL], timeout=self.config.timeout_s)
            except Exception as exc:  # noqa: BLE001
                outcome = (False, f"ro_mount probe crashed: {exc}")
                cache[image] = outcome
                return outcome

            if res.timed_out:
                outcome = (False, f"ro_mount probe timed out after {self.config.timeout_s}s")
            elif res.exit_code != 0 or "ro_mount_ok" not in (res.stdout or ""):
                detail = (res.stderr or res.error or res.stdout or f"exit_code={res.exit_code}").strip()
                outcome = (False, f"ro_mount probe failed (exit={res.exit_code}): {detail}")
            else:
                outcome = (True, "ro_mount_ok")
            cache[image] = outcome
            return outcome

    def _run_baseline_health(
        self,
        image: str,
        test_cmd: str,
    ) -> tuple[str, list[int], list[float], str]:
        exit_codes: list[int] = []
        durations: list[float] = []
        last_diag = ""

        for run_idx in range(self.config.repeat_runs):
            # Do not bind-mount empty host dirs over `/workspace` or `/tests` during
            # baseline health checks: doing so would shadow image-baked repositories
            # and verifier harnesses (the `#488` `:ro` mount contract is enforced
            # separately by `_probe_ro_mount`).
            cfg = SandboxConfig(
                image=image,
                engine=self.engine,
                workspace_dir=None,
                container_workdir="/workspace",
                test_harness_dir=None,
                container_test_dir="/tests",
                timeout_s=self.config.timeout_s,
                cpu_limit=self.config.cpu_limit,
                memory_limit=self.config.memory_limit,
                pids_limit=self.config.pids_limit,
                network="none",
                cap_drop=list(self.config.cap_drop),
            )
            try:
                sandbox = self._sandbox_factory(cfg)
                with sandbox:
                    res: ExecutionResult = sandbox.run_command(
                        ["/bin/sh", "-c", test_cmd],
                        timeout=self.config.timeout_s,
                    )
            except Exception as exc:  # noqa: BLE001
                return (
                    "harness_crash",
                    exit_codes,
                    durations,
                    f"run {run_idx + 1}/{self.config.repeat_runs} raised {type(exc).__name__}: {exc}",
                )

            exit_codes.append(int(res.exit_code))
            durations.append(float(res.duration_s))
            snippet = (res.error or res.stderr or res.stdout or "").strip()
            if len(snippet) > 240:
                snippet = snippet[:237] + "..."
            last_diag = snippet

            if res.timed_out:
                return (
                    "harness_timeout",
                    exit_codes,
                    durations,
                    f"run {run_idx + 1}/{self.config.repeat_runs} timed out after {self.config.timeout_s}s",
                )
            if res.exit_code < 0 or res.error or _is_container_engine_failure(res):
                return (
                    "harness_crash",
                    exit_codes,
                    durations,
                    f"run {run_idx + 1}/{self.config.repeat_runs} crashed (exit={res.exit_code}): {last_diag}",
                )

        if len(set(exit_codes)) > 1:
            return (
                "flaky_nondeterministic",
                exit_codes,
                durations,
                f"non-deterministic exit codes across {self.config.repeat_runs} runs: {exit_codes}",
            )
        if self.config.require_zero_exit and exit_codes[0] != 0:
            return (
                "harness_crash",
                exit_codes,
                durations,
                f"baseline verifier returned non-zero exit_code={exit_codes[0]} (require_zero_exit=True): {last_diag}",
            )
        return (
            HEALTHY_STATUS,
            exit_codes,
            durations,
            f"deterministic exit_code={exit_codes[0]} across {self.config.repeat_runs} runs",
        )

    def run(self, tasks: Sequence[Mapping[str, Any]]) -> PreflightReport:
        """Execute stratified pre-flight checks over `tasks` and return a `PreflightReport`."""
        sampled = stratified_sample_tasks(
            tasks,
            sample_per_stratum=self.config.sample_per_stratum,
            seed=self.config.seed,
        )
        image_cache: dict[str, ImageInspectResult] = {}
        ro_cache: dict[str, tuple[bool, str]] = {}

        strata_counts: dict[str, int] = {}
        quarantine_by_reason: dict[str, int] = {}
        quarantine_by_source: dict[str, int] = {}
        quarantined_ids: list[str] = []
        results: list[PreflightTaskResult] = []
        healthy_count = 0

        for task in sampled:
            task_id = str(task["id"])
            source = str(task["source"])
            language = str(task["language"])
            docker_image = str(task.get("docker_image") or "").strip()
            test_cmd = str(task.get("test_cmd") or "").strip()

            stratum_key = f"{source}:{language}"
            strata_counts[stratum_key] = strata_counts.get(stratum_key, 0) + 1

            if not docker_image or not test_cmd:
                missing = []
                if not docker_image:
                    missing.append("docker_image")
                if not test_cmd:
                    missing.append("test_cmd")
                res = PreflightTaskResult(
                    task_id=task_id,
                    source=source,
                    language=language,
                    docker_image=docker_image,
                    status="missing_spec",
                    quarantined=True,
                    reason="missing_spec",
                    ro_mount_verified=False,
                    image_available=False,
                    diagnostic=f"missing required field(s): {', '.join(missing)}",
                )
            else:
                img_res = self._check_image(docker_image, image_cache)
                if not img_res.available:
                    res = PreflightTaskResult(
                        task_id=task_id,
                        source=source,
                        language=language,
                        docker_image=docker_image,
                        status="image_missing",
                        quarantined=True,
                        reason="image_missing",
                        ro_mount_verified=False,
                        image_available=False,
                        diagnostic=img_res.error or f"image {docker_image!r} unavailable",
                    )
                else:
                    ro_ok, ro_diag = self._probe_ro_mount(docker_image, ro_cache)
                    if not ro_ok:
                        res = PreflightTaskResult(
                            task_id=task_id,
                            source=source,
                            language=language,
                            docker_image=docker_image,
                            status="ro_mount_violation",
                            quarantined=True,
                            reason="ro_mount_violation",
                            ro_mount_verified=False,
                            image_available=True,
                            diagnostic=ro_diag,
                        )
                    else:
                        status, exit_codes, durations, diag = self._run_baseline_health(
                            docker_image, test_cmd
                        )
                        is_quarantined = status != HEALTHY_STATUS
                        res = PreflightTaskResult(
                            task_id=task_id,
                            source=source,
                            language=language,
                            docker_image=docker_image,
                            status=status,
                            quarantined=is_quarantined,
                            reason=status if is_quarantined else None,
                            ro_mount_verified=True,
                            image_available=True,
                            exit_codes=exit_codes,
                            durations_s=durations,
                            diagnostic=diag,
                        )

            results.append(res)
            if res.quarantined:
                assert res.reason is not None
                quarantined_ids.append(task_id)
                quarantine_by_reason[res.reason] = quarantine_by_reason.get(res.reason, 0) + 1
                quarantine_by_source[source] = quarantine_by_source.get(source, 0) + 1
            else:
                healthy_count += 1

        return PreflightReport(
            engine=self.engine,
            seed=self.config.seed,
            sample_per_stratum=self.config.sample_per_stratum,
            repeat_runs=self.config.repeat_runs,
            total_candidates=len(tasks),
            sampled_count=len(sampled),
            healthy_count=healthy_count,
            quarantined_count=len(quarantined_ids),
            strata_counts=strata_counts,
            quarantine_by_reason=quarantine_by_reason,
            quarantine_by_source=quarantine_by_source,
            image_status={img: r.available for img, r in sorted(image_cache.items())},
            ro_mount_status={img: ok for img, (ok, _) in sorted(ro_cache.items())},
            quarantined_ids=quarantined_ids,
            results=results,
        )


def write_quarantine_jsonl(report: PreflightReport, path: str | Path) -> Path:
    """Write quarantined task diagnostics to `quarantine.jsonl` (one JSON object per line)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        for res in report.results:
            if res.quarantined:
                fh.write(json.dumps(res.as_quarantine_record(), sort_keys=True) + "\n")
    return out


def write_preflight_report(report: PreflightReport, path: str | Path) -> Path:
    """Write the aggregate `preflight_report.json` summary."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report.as_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out

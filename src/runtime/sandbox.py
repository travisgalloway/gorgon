"""Containerized execution sandbox for agent tools and RLVR verifiers (#353).

Provides environmental isolation for untrusted model output execution and coding agent
tool commands (arXiv:2609.20804, Harbor container orchestration).

Features:
- Ephemeral container lifecycle management (Docker and Podman CLI backends).
- Persistent container session mode via context manager.
- Workspace filesystem volume mounting with host-path translation.
- Configurable CPU, memory, PIDs, and network isolation limits.
- Process timeout guards with automatic container cleanup.
- Abstract SandboxProvider interface with LocalSandboxProvider and ContainerSandbox implementations.
- Seamless toggling between local subprocess execution and isolated container execution.
"""

from __future__ import annotations

import logging
import os
import posixpath
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Optional, Self

logger = logging.getLogger(__name__)


@dataclass
class ExecutionResult:
    """Result of command execution within a sandbox."""

    exit_code: int
    stdout: str = ""
    stderr: str = ""
    duration_s: float = 0.0
    timed_out: bool = False
    error: str | None = None

    @property
    def is_error(self) -> bool:
        """True if the command returned a non-zero exit code or timed out."""
        return self.exit_code != 0 or self.timed_out


@dataclass
class SandboxConfig:
    """Configuration for containerized sandboxing."""

    image: str = "python:3.12-slim"
    engine: str = "docker"  # "docker", "podman", etc.
    workspace_dir: str | Path | None = None
    container_workdir: str = "/workspace"
    test_harness_dir: str | Path | None = None
    container_test_dir: str = "/tests"
    timeout_s: float = 30.0
    cpu_limit: float | None = 2.0  # CPU count / quota
    memory_limit: str | None = "2g"  # Memory constraint (e.g. "512m", "2g")
    pids_limit: int | None = 256  # Guard against fork-bombs
    network: str = "none"  # "none" for isolated RLVR/evals, "bridge", "host"
    read_only: bool = False  # Mount workspace read-only
    cap_drop: list[str] = field(default_factory=lambda: ["ALL"])
    env: dict[str, str] = field(default_factory=dict)
    persistent: bool = False  # Maintain long-running container session


class SandboxProvider(ABC):
    """Abstract base class for execution providers."""

    is_local: bool = False
    is_container: bool = False

    @abstractmethod
    def run_command(
        self,
        cmd: list[str] | str,
        *,
        cwd: str | Path | None = None,
        timeout: float | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecutionResult:
        """Execute a command inside the sandbox."""
        ...

    def run_python(
        self,
        code: str,
        *,
        timeout: float | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecutionResult:
        """Execute a Python code string inside the sandbox."""
        return self.run_command(["python3", "-c", code], timeout=timeout, env=env)

    def run_bash(
        self,
        command: str,
        *,
        cwd: str | Path | None = None,
        timeout: float | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecutionResult:
        """Execute a bash command string inside the sandbox."""
        return self.run_command(["/bin/bash", "-c", command], cwd=cwd, timeout=timeout, env=env)

    def close(self) -> None:
        """Clean up any persistent resources."""

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: types.TracebackType | None,
    ) -> None:
        self.close()


class LocalSandboxProvider(SandboxProvider):
    """Local host subprocess execution provider (for trusted fast smoke runs)."""

    is_local: bool = True
    is_container: bool = False

    def __init__(
        self,
        workspace_dir: str | Path | None = None,
        timeout_s: float = 30.0,
        env: dict[str, str] | None = None,
    ) -> None:
        self.workspace_dir = Path(workspace_dir).resolve() if workspace_dir else Path.cwd()
        self.timeout_s = float(timeout_s)
        self.base_env = dict(env or {})

    def run_command(
        self,
        cmd: list[str] | str,
        *,
        cwd: str | Path | None = None,
        timeout: float | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecutionResult:
        effective_timeout = timeout if timeout is not None else self.timeout_s
        effective_cwd = cwd if cwd is not None else self.workspace_dir
        merged_env = os.environ.copy()
        merged_env.update(self.base_env)
        if env:
            merged_env.update(env)

        t0 = time.monotonic()
        try:
            shell = isinstance(cmd, str)
            proc = subprocess.run(
                cmd,
                shell=shell,
                cwd=effective_cwd,
                capture_output=True,
                text=True,
                timeout=effective_timeout,
                env=merged_env,
                check=False,
            )
            duration = time.monotonic() - t0
            return ExecutionResult(
                exit_code=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                duration_s=duration,
                timed_out=False,
            )
        except subprocess.TimeoutExpired:
            duration = time.monotonic() - t0
            return ExecutionResult(
                exit_code=-1,
                stdout="",
                stderr="",
                duration_s=duration,
                timed_out=True,
                error=f"Command timed out after {effective_timeout} seconds",
            )
        except (subprocess.SubprocessError, OSError) as e:
            duration = time.monotonic() - t0
            return ExecutionResult(
                exit_code=-1,
                stdout="",
                stderr=str(e),
                duration_s=duration,
                timed_out=False,
                error=str(e),
            )


class ContainerSandbox(SandboxProvider):
    """Containerized sandbox provider utilizing Docker or Podman CLI (#353)."""

    is_local: bool = False
    is_container: bool = True

    def __init__(
        self,
        config: SandboxConfig | None = None,
        *,
        image: str = "python:3.12-slim",
        engine: str = "docker",
        workspace_dir: str | Path | None = None,
        container_workdir: str = "/workspace",
        test_harness_dir: str | Path | None = None,
        container_test_dir: str = "/tests",
        timeout_s: float = 30.0,
        cpu_limit: float | None = 2.0,
        memory_limit: str | None = "2g",
        pids_limit: int | None = 256,
        network: str = "none",
        read_only: bool = False,
        cap_drop: list[str] | None = None,
        env: dict[str, str] | None = None,
        persistent: bool = False,
    ) -> None:
        if config is not None:
            self.config = config
        else:
            self.config = SandboxConfig(
                image=image,
                engine=engine,
                workspace_dir=workspace_dir,
                container_workdir=container_workdir,
                test_harness_dir=test_harness_dir,
                container_test_dir=container_test_dir,
                timeout_s=timeout_s,
                cpu_limit=cpu_limit,
                memory_limit=memory_limit,
                pids_limit=pids_limit,
                network=network,
                read_only=read_only,
                cap_drop=cap_drop if cap_drop is not None else ["ALL"],
                env=dict(env or {}),
                persistent=persistent,
            )
        self.engine = self.config.engine
        self.workspace_dir = (
            Path(self.config.workspace_dir).resolve() if self.config.workspace_dir else None
        )
        self.test_harness_dir = (
            Path(self.config.test_harness_dir).resolve()
            if self.config.test_harness_dir
            else None
        )
        self._validate_test_harness_mount()
        self.container_id: str | None = None
        self._is_running: bool = False

    def _validate_test_harness_mount(self) -> None:
        """Enforce disjoint absolute container and host paths for read-only test harnesses (#488)."""
        test_raw = self.config.container_test_dir
        work_raw = self.config.container_workdir
        if not test_raw or not PurePosixPath(test_raw).is_absolute():
            raise ValueError(
                f"container_test_dir must be an absolute POSIX path; got {test_raw!r}"
            )
        if not work_raw or not PurePosixPath(work_raw).is_absolute():
            raise ValueError(
                f"container_workdir must be an absolute POSIX path; got {work_raw!r}"
            )
        norm_work = PurePosixPath(posixpath.normpath(work_raw))
        norm_test = PurePosixPath(posixpath.normpath(test_raw))
        if (
            norm_test == norm_work
            or norm_test.is_relative_to(norm_work)
            or norm_work.is_relative_to(norm_test)
        ):
            raise ValueError(
                f"container_test_dir ({norm_test}) must be disjoint from "
                f"container_workdir ({norm_work})"
            )
        if self.workspace_dir is not None and self.test_harness_dir is not None:
            if (
                self.test_harness_dir == self.workspace_dir
                or self.test_harness_dir.is_relative_to(self.workspace_dir)
                or self.workspace_dir.is_relative_to(self.test_harness_dir)
            ):
                raise ValueError(
                    f"test_harness_dir ({self.test_harness_dir}) must be disjoint from "
                    f"workspace_dir ({self.workspace_dir})"
                )

    def _resolve_workdir(self, cwd: str | Path | None) -> str:
        """Resolve host working directory to container working directory path."""
        if cwd is None:
            return self.config.container_workdir
        if self.workspace_dir is not None:
            try:
                target_path = Path(cwd)
                if not target_path.is_absolute():
                    target_path = (self.workspace_dir / target_path).resolve()
                else:
                    target_path = target_path.resolve()
                rel = target_path.relative_to(self.workspace_dir)
                if str(rel) == ".":
                    return self.config.container_workdir
                return f"{self.config.container_workdir}/{rel}".replace("\\", "/")
            except ValueError:
                return str(cwd)
        return str(cwd)

    def build_run_args(
        self,
        cmd: list[str],
        *,
        container_name: str | None = None,
        cwd: str | Path | None = None,
        env: dict[str, str] | None = None,
    ) -> list[str]:
        """Construct the CLI argument list for an ephemeral container run."""
        args = [self.engine, "run", "--rm"]
        if container_name:
            args.extend(["--name", container_name])
        if self.config.cpu_limit is not None:
            args.extend(["--cpus", str(self.config.cpu_limit)])
        if self.config.memory_limit is not None:
            args.extend(["--memory", str(self.config.memory_limit)])
        if self.config.pids_limit is not None:
            args.extend(["--pids-limit", str(self.config.pids_limit)])
        if self.config.network:
            args.extend(["--network", str(self.config.network)])
        if self.config.read_only:
            args.append("--read-only")
        for cap in self.config.cap_drop:
            args.extend(["--cap-drop", cap])

        if self.workspace_dir is not None:
            mount_mode = "ro" if self.config.read_only else "rw"
            args.extend(["-v", f"{self.workspace_dir}:{self.config.container_workdir}:{mount_mode}"])
        if self.test_harness_dir is not None:
            test_mount = posixpath.normpath(self.config.container_test_dir)
            args.extend(["-v", f"{self.test_harness_dir}:{test_mount}:ro"])

        workdir = self._resolve_workdir(cwd)
        args.extend(["-w", workdir])

        merged_env = {**self.config.env, **(env or {})}
        for k, v in merged_env.items():
            args.extend(["-e", f"{k}={v}"])

        args.append(self.config.image)
        args.extend(cmd)
        return args

    def build_exec_args(
        self,
        cmd: list[str],
        *,
        cwd: str | Path | None = None,
        env: dict[str, str] | None = None,
    ) -> list[str]:
        """Construct the CLI argument list for exec inside a running container."""
        if not self.container_id:
            raise RuntimeError("No running persistent container")
        args = [self.engine, "exec"]
        workdir = self._resolve_workdir(cwd)
        args.extend(["-w", workdir])
        merged_env = {**self.config.env, **(env or {})}
        for k, v in merged_env.items():
            args.extend(["-e", f"{k}={v}"])
        args.append(self.container_id)
        args.extend(cmd)
        return args

    def start(self) -> str:
        """Start a persistent background container session."""
        if self._is_running and self.container_id:
            return self.container_id

        container_name = f"gorgon_sb_{uuid.uuid4().hex[:12]}"
        args = [self.engine, "run", "-d", "--name", container_name]
        if self.config.cpu_limit is not None:
            args.extend(["--cpus", str(self.config.cpu_limit)])
        if self.config.memory_limit is not None:
            args.extend(["--memory", str(self.config.memory_limit)])
        if self.config.pids_limit is not None:
            args.extend(["--pids-limit", str(self.config.pids_limit)])
        if self.config.network:
            args.extend(["--network", str(self.config.network)])
        if self.config.read_only:
            args.append("--read-only")
        for cap in self.config.cap_drop:
            args.extend(["--cap-drop", cap])

        if self.workspace_dir is not None:
            mount_mode = "ro" if self.config.read_only else "rw"
            args.extend(["-v", f"{self.workspace_dir}:{self.config.container_workdir}:{mount_mode}"])
        if self.test_harness_dir is not None:
            test_mount = posixpath.normpath(self.config.container_test_dir)
            args.extend(["-v", f"{self.test_harness_dir}:{test_mount}:ro"])

        workdir = self._resolve_workdir(None)
        args.extend(["-w", workdir])

        for k, v in self.config.env.items():
            args.extend(["-e", f"{k}={v}"])

        args.extend([self.config.image, "sleep", "infinity"])

        proc = subprocess.run(args, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to start container sandbox: {proc.stderr.strip()}")

        self.container_id = container_name
        self._is_running = True
        return self.container_id

    def stop(self) -> None:
        """Stop and remove persistent container session."""
        if self.container_id:
            try:
                subprocess.run(
                    [self.engine, "rm", "-f", self.container_id],
                    capture_output=True,
                    check=False,
                    timeout=10.0,
                )
            except (subprocess.SubprocessError, OSError) as e:
                logger.debug("Failed to remove container %s: %s", self.container_id, e)
        self.container_id = None
        self._is_running = False

    def close(self) -> None:
        self.stop()

    def __enter__(self) -> Self:
        if self.config.persistent:
            self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: types.TracebackType | None,
    ) -> None:
        self.stop()

    def __del__(self) -> None:
        if getattr(self, "_is_running", False):
            self.stop()

    def run_command(
        self,
        cmd: list[str] | str,
        *,
        cwd: str | Path | None = None,
        timeout: float | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecutionResult:
        effective_timeout = timeout if timeout is not None else self.config.timeout_s
        cmd_list = [cmd] if isinstance(cmd, str) else list(cmd)
        if isinstance(cmd, str):
            cmd_list = ["/bin/sh", "-c", cmd]

        t0 = time.monotonic()
        if self.config.persistent and self._is_running:
            exec_args = self.build_exec_args(cmd_list, cwd=cwd, env=env)
            try:
                proc = subprocess.run(
                    exec_args,
                    capture_output=True,
                    text=True,
                    timeout=effective_timeout,
                    check=False,
                )
                duration = time.monotonic() - t0
                return ExecutionResult(
                    exit_code=proc.returncode,
                    stdout=proc.stdout,
                    stderr=proc.stderr,
                    duration_s=duration,
                    timed_out=False,
                )
            except subprocess.TimeoutExpired:
                duration = time.monotonic() - t0
                return ExecutionResult(
                    exit_code=-1,
                    stdout="",
                    stderr="",
                    duration_s=duration,
                    timed_out=True,
                    error=f"Command timed out after {effective_timeout} seconds",
                )
            except (subprocess.SubprocessError, OSError) as e:
                duration = time.monotonic() - t0
                return ExecutionResult(
                    exit_code=-1,
                    stdout="",
                    stderr=str(e),
                    duration_s=duration,
                    timed_out=False,
                    error=str(e),
                )
        else:
            container_name = f"gorgon_sb_{uuid.uuid4().hex[:12]}"
            run_args = self.build_run_args(
                cmd_list,
                container_name=container_name,
                cwd=cwd,
                env=env,
            )
            try:
                proc = subprocess.run(
                    run_args,
                    capture_output=True,
                    text=True,
                    timeout=effective_timeout,
                    check=False,
                )
                duration = time.monotonic() - t0
                return ExecutionResult(
                    exit_code=proc.returncode,
                    stdout=proc.stdout,
                    stderr=proc.stderr,
                    duration_s=duration,
                    timed_out=False,
                )
            except subprocess.TimeoutExpired:
                duration = time.monotonic() - t0
                try:
                    subprocess.run(
                        [self.engine, "rm", "-f", container_name],
                        capture_output=True,
                        check=False,
                        timeout=5.0,
                    )
                except (subprocess.SubprocessError, OSError) as e:
                    logger.debug("Failed to clean up timed out container %s: %s", container_name, e)
                return ExecutionResult(
                    exit_code=-1,
                    stdout="",
                    stderr="",
                    duration_s=duration,
                    timed_out=True,
                    error=f"Command timed out after {effective_timeout} seconds",
                )
            except (subprocess.SubprocessError, OSError) as e:
                duration = time.monotonic() - t0
                try:
                    subprocess.run(
                        [self.engine, "rm", "-f", container_name],
                        capture_output=True,
                        check=False,
                        timeout=5.0,
                    )
                except (subprocess.SubprocessError, OSError) as cleanup_err:
                    logger.debug("Failed to clean up failed container %s: %s", container_name, cleanup_err)
                return ExecutionResult(
                    exit_code=-1,
                    stdout="",
                    stderr=str(e),
                    duration_s=duration,
                    timed_out=False,
                    error=str(e),
                )


def create_sandbox(
    backend: str = "auto",
    *,
    workspace_dir: str | Path | None = None,
    timeout_s: float = 30.0,
    engine: str | None = None,
    **kwargs: Any,
) -> SandboxProvider:
    """Factory creating an execution sandbox based on backend identifier.

    Backend options:
      - "local" or "subprocess": Local host execution via subprocess.
      - "docker": Container execution using Docker CLI.
      - "podman": Container execution using Podman CLI.
      - "container": Container execution, auto-detecting docker/podman.
      - "auto": Checks GORGON_SANDBOX_BACKEND env var; if unset, auto-detects
        container engine, falling back to local.
    """
    mode = backend.lower().strip()
    if mode == "auto":
        env_backend = os.environ.get("GORGON_SANDBOX_BACKEND", "").lower().strip()
        if env_backend:
            mode = env_backend
        elif shutil.which("docker") or shutil.which("podman"):
            mode = "container"
        else:
            mode = "local"

    if mode in ("local", "subprocess"):
        return LocalSandboxProvider(
            workspace_dir=workspace_dir,
            timeout_s=timeout_s,
            **kwargs,
        )

    if mode in ("container", "docker", "podman"):
        resolved_engine = engine or ("podman" if mode == "podman" else "docker")
        if mode == "container" and not engine:
            if shutil.which("docker"):
                resolved_engine = "docker"
            elif shutil.which("podman"):
                resolved_engine = "podman"

        return ContainerSandbox(
            engine=resolved_engine,
            workspace_dir=workspace_dir,
            timeout_s=timeout_s,
            **kwargs,
        )

    raise ValueError(f"Unknown sandbox backend: {backend}")


# ─────────────────────────────────────────────────────────────────────────────
# Wave 0 Decoupled CPU Verifier Optimizations (#576):
#   - Local AST / tsc fast syntax pre-filter (short-circuits broken rollouts)
#   - OverlayFS warm container pool (< 10 ms workspace reset, :ro /tests preserved)
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class SyntaxPrefilterResult:
    """Outcome of local fast syntax pre-filtering before container dispatch (#576)."""

    ok: bool
    language: str
    error: Optional[str] = None
    elapsed_ms: float = 0.0


def _ts_balanced_delimiters(code: str) -> Optional[str]:
    """Fast fallback lexical balance check for TypeScript when `tsc` is absent."""
    pairs = {")": "(", "]": "[", "}": "{"}
    stack: list[str] = []
    in_str: Optional[str] = None
    in_line_comment = False
    in_block_comment = False
    escaped = False
    n = len(code)
    i = 0
    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue
        if in_str is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_str:
                in_str = None
            i += 1
            continue
        if ch == "/" and nxt == "/":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        if ch in ("'", '"', "`"):
            in_str = ch
        elif ch in "([{":
            stack.append(ch)
        elif ch in ")]}":
            if not stack or stack[-1] != pairs[ch]:
                return f"unmatched closing delimiter {ch!r}"
            stack.pop()
        i += 1
    if in_block_comment:
        return "unterminated block comment"
    if in_str is not None:
        return f"unterminated string literal ({in_str})"
    if stack:
        return f"unclosed delimiter {stack[-1]!r}"
    return None


def fast_syntax_prefilter(
    code: str,
    language: str = "python",
    *,
    tsc_bin: Optional[str] = None,
    timeout_s: float = 5.0,
) -> SyntaxPrefilterResult:
    """Validate Python AST or TypeScript `tsc --noEmit` syntax locally before container dispatch (#576)."""
    import ast

    t0 = time.perf_counter()
    lang = (language or "python").strip().lower()
    if not isinstance(code, str) or not code.strip():
        return SyntaxPrefilterResult(
            ok=False,
            language=lang,
            error="empty code rollout",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    if lang in ("python", "py"):
        try:
            ast.parse(code)
            return SyntaxPrefilterResult(
                ok=True,
                language="python",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except SyntaxError as exc:
            return SyntaxPrefilterResult(
                ok=False,
                language="python",
                error=f"SyntaxError: {exc.msg} (line {exc.lineno})",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

    if lang in ("typescript", "ts", "tsx"):
        resolved_tsc = tsc_bin or shutil.which("tsc")
        if resolved_tsc:
            suffix = ".tsx" if lang == "tsx" else ".ts"
            with tempfile.TemporaryDirectory(prefix="gorgon-tsc-prefilter-") as tmpdir:
                src_path = Path(tmpdir) / f"rollout{suffix}"
                src_path.write_text(code, encoding="utf-8")
                try:
                    proc = subprocess.run(
                        [
                            resolved_tsc,
                            "--noEmit",
                            "--skipLibCheck",
                            "--isolatedModules",
                            "--target",
                            "ES2022",
                            str(src_path),
                        ],
                        capture_output=True,
                        text=True,
                        timeout=timeout_s,
                    )
                    if proc.returncode != 0:
                        combined_out = "\n".join(
                            part for part in (proc.stdout, proc.stderr) if part
                        )
                        syntax_lines = [
                            line.strip()
                            for line in combined_out.splitlines()
                            if re.search(r"error TS1\d{3}:", line)
                        ]
                        if syntax_lines:
                            return SyntaxPrefilterResult(
                                ok=False,
                                language="typescript",
                                error=syntax_lines[0],
                                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                            )
                        return SyntaxPrefilterResult(
                            ok=True,
                            language="typescript",
                            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        )
                    return SyntaxPrefilterResult(
                        ok=True,
                        language="typescript",
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                except subprocess.TimeoutExpired:
                    return SyntaxPrefilterResult(
                        ok=False,
                        language="typescript",
                        error="tsc prefilter timed out",
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    )
        err = _ts_balanced_delimiters(code)
        return SyntaxPrefilterResult(
            ok=(err is None),
            language="typescript",
            error=err,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    return SyntaxPrefilterResult(
        ok=True,
        language=lang,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


class FastPrefilterGate:
    """Opt-in local syntax pre-filter gate with rejection telemetry (#576)."""

    def __init__(self, *, tsc_bin: Optional[str] = None, timeout_s: float = 5.0) -> None:
        self.tsc_bin = tsc_bin
        self.timeout_s = float(timeout_s)
        self.n_checked: int = 0
        self.n_rejected: int = 0

    def check(self, code: str, language: str = "python") -> SyntaxPrefilterResult:
        self.n_checked += 1
        res = fast_syntax_prefilter(
            code,
            language=language,
            tsc_bin=self.tsc_bin,
            timeout_s=self.timeout_s,
        )
        if not res.ok:
            self.n_rejected += 1
        return res

    def telemetry(self) -> dict[str, int]:
        return {
            "prefilter_checked": self.n_checked,
            "prefilter_rejected": self.n_rejected,
        }


@dataclass
class PooledWorkspace:
    """One warm slot in an `OverlayFSContainerPool` (#576)."""

    slot_id: int
    root_dir: Path
    upper_dir: Path
    work_dir: Path
    workspace_dir: Path
    tests_dir: Optional[Path]
    overlay_mounted: bool = False


class OverlayFSContainerPool:
    """Warm container workspace pool backed by ephemeral OverlayFS upper/work layers (#576).

    Maintains `pool_size` pre-allocated slots over a read-only `base_workspace` and
    read-only `tests_dir` (`:ro` `/tests` isolation). On release, discards and recreates
    the ephemeral upper/work layer so the next rollout sees a clean workspace in `< 10 ms`.
    Gracefully falls back to instant ephemeral directory swap on non-Linux / unprivileged hosts.
    """

    def __init__(
        self,
        base_workspace: Path | str,
        *,
        tests_dir: Optional[Path | str] = None,
        pool_size: int = 4,
        pool_root: Optional[Path | str] = None,
        use_kernel_overlay: bool = False,
    ) -> None:
        if pool_size < 1:
            raise ValueError(f"pool_size must be >= 1, got {pool_size}")
        self.base_workspace = Path(base_workspace).resolve()
        if not self.base_workspace.is_dir():
            raise FileNotFoundError(f"base_workspace does not exist: {self.base_workspace}")
        self.tests_dir = Path(tests_dir).resolve() if tests_dir is not None else None
        self.pool_size = int(pool_size)
        self._owns_root = pool_root is None
        self._root = (
            Path(tempfile.mkdtemp(prefix="gorgon-overlay-pool-"))
            if pool_root is None
            else Path(pool_root)
        )
        self._root.mkdir(parents=True, exist_ok=True)
        self._use_kernel_overlay = bool(use_kernel_overlay and sys.platform.startswith("linux"))
        self._lock = threading.Lock()
        self._available: list[PooledWorkspace] = []
        self._in_use: set[int] = set()
        self._all_slots: list[PooledWorkspace] = []
        self._reset_times_ms: list[float] = []
        self._closed = False

        for i in range(self.pool_size):
            slot = self._init_slot(i)
            self._all_slots.append(slot)
            self._available.append(slot)

    def _init_slot(self, slot_id: int) -> PooledWorkspace:
        slot_root = self._root / f"slot-{slot_id}"
        upper = slot_root / "upper"
        work = slot_root / "work"
        merged = slot_root / "workspace"
        upper.mkdir(parents=True, exist_ok=True)
        work.mkdir(parents=True, exist_ok=True)
        merged.mkdir(parents=True, exist_ok=True)
        slot = PooledWorkspace(
            slot_id=slot_id,
            root_dir=slot_root,
            upper_dir=upper,
            work_dir=work,
            workspace_dir=merged,
            tests_dir=self.tests_dir,
            overlay_mounted=False,
        )
        self._populate_clean_workspace(slot)
        return slot

    def _populate_clean_workspace(self, slot: PooledWorkspace) -> None:
        if self._use_kernel_overlay:
            opts = f"lowerdir={self.base_workspace},upperdir={slot.upper_dir},workdir={slot.work_dir}"
            proc = subprocess.run(
                ["mount", "-t", "overlay", "overlay", "-o", opts, str(slot.workspace_dir)],
                capture_output=True,
                text=True,
            )
            if proc.returncode == 0:
                slot.overlay_mounted = True
                return
        # Ephemeral isolated copy fallback: never symlink into base_workspace so edits
        # inside a slot cannot mutate base_workspace and container mounts have no dangling symlinks.
        shutil.copytree(self.base_workspace, slot.workspace_dir, dirs_exist_ok=True, symlinks=True)

    def _unmount_slot(self, slot: PooledWorkspace) -> None:
        if not slot.overlay_mounted:
            return
        proc = subprocess.run(
            ["umount", str(slot.workspace_dir)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            logger.warning(
                "umount failed for overlay slot %d (%s): %s; retrying with umount -l",
                slot.slot_id,
                slot.workspace_dir,
                proc.stderr.strip(),
            )
            lazy = subprocess.run(
                ["umount", "-l", str(slot.workspace_dir)],
                capture_output=True,
                text=True,
            )
            if lazy.returncode != 0:
                err_detail = lazy.stderr.strip() or proc.stderr.strip() or f"rc={lazy.returncode}"
                raise RuntimeError(
                    f"Failed to unmount overlay slot {slot.slot_id} ({slot.workspace_dir}): {err_detail}"
                )
        slot.overlay_mounted = False

    def _teardown_slot_layers(self, slot: PooledWorkspace) -> None:
        self._unmount_slot(slot)
        for d in (slot.upper_dir, slot.work_dir, slot.workspace_dir):
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True, exist_ok=True)

    def acquire(self) -> PooledWorkspace:
        with self._lock:
            if self._closed:
                raise RuntimeError("OverlayFSContainerPool is closed")
            if not self._available:
                raise RuntimeError("No warm container slots currently available in pool")
            slot = self._available.pop()
            self._in_use.add(slot.slot_id)
            return slot

    def release(self, slot: PooledWorkspace) -> float:
        """Reset ephemeral upper/work layers and return slot to the warm pool; returns reset ms."""
        with self._lock:
            if slot.slot_id not in self._in_use:
                raise ValueError(f"Slot {slot.slot_id} is not currently acquired (double release)")
            self._in_use.discard(slot.slot_id)
            t0 = time.perf_counter()
            self._teardown_slot_layers(slot)
            self._populate_clean_workspace(slot)
            reset_ms = (time.perf_counter() - t0) * 1000.0
            self._reset_times_ms.append(reset_ms)
            if not self._closed:
                self._available.append(slot)
            return reset_ms

    def docker_mount_args(self, slot: PooledWorkspace) -> list[str]:
        """Return Docker/Podman volume flags preserving `:ro` `/tests` isolation."""
        args = ["-v", f"{slot.workspace_dir}:/workspace:rw"]
        if slot.tests_dir is not None:
            args.extend(["-v", f"{slot.tests_dir}:/tests:ro"])
        return args

    def telemetry(self) -> dict[str, Any]:
        with self._lock:
            n = len(self._reset_times_ms)
            return {
                "pool_size": self.pool_size,
                "available": len(self._available),
                "resets": n,
                "mean_reset_ms": round(sum(self._reset_times_ms) / n, 3) if n else 0.0,
                "max_reset_ms": round(max(self._reset_times_ms), 3) if n else 0.0,
                "backend": "overlayfs" if self._use_kernel_overlay else "ephemeral_swap",
            }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            unmount_errors: list[str] = []
            for slot in self._all_slots:
                try:
                    self._unmount_slot(slot)
                except RuntimeError as exc:
                    unmount_errors.append(str(exc))
            if unmount_errors:
                raise RuntimeError("; ".join(unmount_errors))
            if self._owns_root and self._root.exists():
                shutil.rmtree(self._root, ignore_errors=True)

    def __enter__(self) -> "OverlayFSContainerPool":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

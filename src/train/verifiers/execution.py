"""#361 -- RLVR: Isolated Execution Runner and Sandboxed Verifier.

Executes candidate solutions in an isolated sub-process sandbox with resource limits:
- 256 MB memory limit (enforced via OS process RSS monitoring and V8 heap limits)
- 2-second timeout guard with process tree termination
- Restricted system calls (blocking network sockets and unauthorized subprocesses)

Supports:
- Python via pytest test execution runner
- TypeScript via node:test execution runner

Integrates mutation scoring to compute post-training RLVR rewards:
    R = R_pass * (1 + gamma * R_mutation)
"""

from __future__ import annotations

import ast
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from src.train.verifiers.core import _HATCH_MODES, _select_hatches, is_degenerate_output
from src.train.verifiers.mutations import MutationEngine, Mutant, score_mutation


def _resolve_python_runner() -> List[str]:
    """Find the best pytest command (active interpreter `-m pytest` first, then PATH/venv)."""
    if sys.executable and os.path.exists(sys.executable):
        import importlib.util
        if importlib.util.find_spec("pytest") is not None:
            return [sys.executable, "-m", "pytest", "-q", "--tb=no"]
    pytest_path = shutil.which("pytest")
    if pytest_path:
        return [pytest_path, "-q", "--tb=no"]
    for candidate in (
        Path.cwd() / ".venv" / "bin" / "python3",
        Path.cwd() / ".venv" / "bin" / "pytest",
        Path(sys.executable).parent / "pytest",
    ):
        if candidate.exists() and "python" in candidate.name:
            return [str(candidate), "-m", "pytest", "-q", "--tb=no"]
        elif candidate.exists() and "pytest" in candidate.name:
            return [str(candidate), "-q", "--tb=no"]
    return [sys.executable, "-m", "pytest", "-q", "--tb=no"]


def resolve_execution_toolchain() -> bool:
    """Verify toolchains for sandboxed code execution (Python/pytest and Node)."""
    has_python = sys.executable is not None and os.path.exists(sys.executable)
    has_node = shutil.which("node") is not None
    return has_python or has_node


def _get_process_rss_bytes(pid: int) -> Optional[int]:
    """Retrieve process Resident Set Size (RSS) in bytes across Linux and macOS."""
    statm = Path(f"/proc/{pid}/statm")
    if statm.exists():
        try:
            pages = int(statm.read_text().split()[1])
            page_size = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
            return pages * page_size
        except Exception:
            pass

    try:
        out = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(pid)],
            stderr=subprocess.DEVNULL,
        )
        return int(out.decode().strip()) * 1024
    except Exception:
        return None


def _kill_process_group(proc: subprocess.Popen) -> None:
    """Terminate an entire process group cleanly and forcefully."""
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, OSError):
        try:
            proc.kill()
        except Exception:
            pass
    try:
        proc.wait(timeout=0.5)
    except Exception:
        pass


@dataclass
class TestExecutionResult:
    """Result of running tests against a candidate solution."""

    pass_fraction: float
    passed_count: int = 0
    failed_count: int = 0
    exit_code: int = 0
    stdout: str = ""
    stderr: str = ""
    duration_s: float = 0.0
    timed_out: bool = False
    memory_exceeded: bool = False
    restricted_blocked: bool = False
    error: Optional[str] = None


@dataclass
class ExecutionResultRaw:
    """Internal raw subprocess execution outcome."""

    exit_code: int
    stdout: str
    stderr: str
    duration_s: float
    timed_out: bool = False
    memory_exceeded: bool = False


class SandboxedCodeVerifier:
    """Isolated execution verifier with resource limits and mutation testing (#361)."""

    def __init__(
        self,
        *,
        timeout_s: float = 2.0,
        memory_limit_mb: int = 256,
        restricted_system_calls: bool = True,
        gamma: float = 0.5,
        max_mutants: int = 10,
        fail_fast: bool = True,
        default_runner: str = "auto",
        mutation_engine: Optional[MutationEngine] = None,
    ) -> None:
        self.timeout_s = float(timeout_s)
        self.memory_limit_bytes = int(memory_limit_mb * 1024 * 1024)
        self.memory_limit_mb = int(memory_limit_mb)
        self.restricted_system_calls = bool(restricted_system_calls)
        self.gamma = float(gamma)
        self.max_mutants = max_mutants
        self.fail_fast = bool(fail_fast)
        self.default_runner = default_runner
        self.mutation_engine = mutation_engine or MutationEngine(max_mutants=max_mutants)

        self._lock = threading.Lock()
        self._n_samples = 0
        self._n_pass = 0
        self._pass_rate_sum = 0.0
        self._mutation_score_sum = 0.0
        self._n_mutants_tested = 0
        self._n_mutants_killed = 0
        self._n_timeouts = 0
        self._n_memory_exceeded = 0
        self._n_restricted_blocked = 0
        self._n_degenerate = 0
        self._wall_s = 0.0

    def __enter__(self) -> SandboxedCodeVerifier:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        pass

    def telemetry(self) -> Dict[str, Any]:
        """Return aggregated verifier telemetry."""
        with self._lock:
            n = self._n_samples
            pass_rate = (self._pass_rate_sum / n) if n > 0 else 0.0
            mut_score = (self._mutation_score_sum / n) if n > 0 else 0.0
            mut_kill_rate = (
                (self._n_mutants_killed / self._n_mutants_tested)
                if self._n_mutants_tested > 0
                else 0.0
            )
            return {
                "n_samples": n,
                "n_pass": self._n_pass,
                "assertion_pass_rate": pass_rate,
                "mean_pass_rate": pass_rate,
                "mutation_score": mut_score,
                "mean_mutation_score": mut_score,
                "mutant_kill_rate": mut_kill_rate,
                "n_mutants_tested": self._n_mutants_tested,
                "n_mutants_killed": self._n_mutants_killed,
                "n_timeouts": self._n_timeouts,
                "n_memory_exceeded": self._n_memory_exceeded,
                "n_restricted_blocked": self._n_restricted_blocked,
                "n_degenerate": self._n_degenerate,
                "wall_s": self._wall_s,
            }

    @staticmethod
    def _strip_markdown_fences(code: str) -> str:
        """Strip markdown ``` code blocks if present."""
        text = code.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            return "\n".join(lines).strip()
        return text

    def _infer_language_and_runner(
        self,
        code: str,
        language: Optional[str] = None,
        runner: Optional[str] = None,
    ) -> Tuple[str, str]:
        """Infer target programming language and test runner."""
        if language:
            lang = language.lower().strip()
        else:
            ts_indicators = (
                "export ", "function ", ": number", ": string", ": boolean",
                "const ", "let ", "node:test", "node:assert", "import ", "interface "
            )
            if any(ind in code for ind in ts_indicators) and ("def " not in code):
                lang = "typescript"
            else:
                lang = "python"

        if runner and runner != "auto":
            rn = runner
        elif lang in ("typescript", "ts", "javascript", "js"):
            rn = "node:test"
        else:
            rn = "pytest"

        return lang, rn

    def _execute_subproc(
        self,
        cmd: List[str],
        cwd: Path,
        timeout: float,
        limit_address_space: bool = True,
    ) -> ExecutionResultRaw:
        """Execute command in subprocess with process group isolation and resource bounds."""
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin:/usr/local/bin"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            # Isolate sandboxed pytest from host pytest11 entry-point plugins
            # (e.g., jaxtyping pulls in numpy/OpenBLAS at startup, whose thread-pool
            # virtual mappings trip Linux RLIMIT_AS before candidate code runs).
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NODE_NO_WARNINGS": "1",
            "HOME": str(cwd),
            "TMPDIR": str(cwd),
        }
        if "VIRTUAL_ENV" in os.environ:
            env["VIRTUAL_ENV"] = os.environ["VIRTUAL_ENV"]

        def _preexec() -> None:
            os.setsid()
            try:
                import resource
                cpu_limit = max(1, int(timeout + 2))
                resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit + 1))
            except Exception:
                pass
            if not limit_address_space:
                return
            try:
                import resource
                resource.setrlimit(resource.RLIMIT_AS, (self.memory_limit_bytes, self.memory_limit_bytes))
            except Exception:
                pass

        t0 = time.monotonic()
        timed_out = False
        mem_exceeded = False

        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            preexec_fn=_preexec,
        )

        while True:
            ret = proc.poll()
            if ret is not None:
                break
            elapsed = time.monotonic() - t0
            if elapsed > timeout:
                timed_out = True
                _kill_process_group(proc)
                break
            rss = _get_process_rss_bytes(proc.pid)
            if rss is not None and rss > self.memory_limit_bytes:
                mem_exceeded = True
                _kill_process_group(proc)
                break
            time.sleep(0.01)

        try:
            stdout, stderr = proc.communicate(timeout=1.0)
        except Exception:
            _kill_process_group(proc)
            stdout, stderr = "", ""

        duration = time.monotonic() - t0

        if "out of memory" in stderr.lower() or "allocation failed" in stderr.lower():
            mem_exceeded = True
        # Under RLIMIT_AS (enforced on Linux, not macOS) Python raises MemoryError instead of
        # growing past the RSS poll, and pytest reports it on stdout.
        if "MemoryError" in stdout or "MemoryError" in stderr:
            mem_exceeded = True

        return ExecutionResultRaw(
            exit_code=proc.returncode if proc.returncode is not None else -1,
            stdout=stdout,
            stderr=stderr,
            duration_s=duration,
            timed_out=timed_out,
            memory_exceeded=mem_exceeded,
        )

    def run_python_pytest(
        self,
        code: str,
        tests: Union[Sequence[str], str],
        sandbox_dir: Path,
        timeout: float,
    ) -> TestExecutionResult:
        """Run candidate Python code against pytest test suite in isolated sandbox."""
        test_file = sandbox_dir / "test_solution.py"

        parts = [code, "\n\n"]
        if isinstance(tests, str):
            parts.append(tests)
        else:
            for idx, item in enumerate(tests):
                item_str = item.strip()
                if item_str.startswith("assert ") or not item_str.startswith("def "):
                    parts.append(f"def test_case_{idx}():\n")
                    for line in item_str.splitlines():
                        parts.append(f"    {line}\n")
                    parts.append("\n")
                else:
                    parts.append(f"{item_str}\n\n")

        test_file.write_text("".join(parts), encoding="utf-8")

        if self.restricted_system_calls:
            conftest = sandbox_dir / "conftest.py"
            conftest.write_text(
                "import sys\n"
                "def _audit_hook(event, args):\n"
                "    if event in ('socket.connect', 'socket.bind', 'subprocess.Popen', 'os.system', 'posix.system'):\n"
                "        raise PermissionError(f'Restricted system call in sandbox: {event}')\n"
                "sys.addaudithook(_audit_hook)\n",
                encoding="utf-8",
            )

        cmd = list(_resolve_python_runner()) + [str(test_file.name)]
        raw = self._execute_subproc(cmd, sandbox_dir, timeout)

        passed = 0
        failed = 0
        errors = 0

        m_pass = re.search(r"(\d+) passed", raw.stdout)
        if m_pass:
            passed = int(m_pass.group(1))
        m_fail = re.search(r"(\d+) failed", raw.stdout)
        if m_fail:
            failed = int(m_fail.group(1))
        m_err = re.search(r"(\d+) error", raw.stdout)
        if m_err:
            errors = int(m_err.group(1))

        total = passed + failed + errors
        if total > 0:
            pass_fraction = passed / total
        elif raw.exit_code == 0 and not raw.timed_out and not raw.memory_exceeded:
            pass_fraction = 1.0
        else:
            pass_fraction = 0.0

        restricted_blocked = "Restricted system call in sandbox" in (raw.stdout + raw.stderr)

        return TestExecutionResult(
            pass_fraction=pass_fraction,
            passed_count=passed,
            failed_count=failed + errors,
            exit_code=raw.exit_code,
            stdout=raw.stdout,
            stderr=raw.stderr,
            duration_s=raw.duration_s,
            timed_out=raw.timed_out,
            memory_exceeded=raw.memory_exceeded,
            restricted_blocked=restricted_blocked,
        )

    def run_ts_node_test(
        self,
        code: str,
        tests: Union[Sequence[str], str],
        sandbox_dir: Path,
        timeout: float,
    ) -> TestExecutionResult:
        """Run candidate TypeScript code against node:test runner in isolated sandbox."""
        test_file = sandbox_dir / "test_solution.ts"

        parts = [
            "import test from 'node:test';\n",
            "import assert from 'node:assert';\n\n",
            code,
            "\n\n",
        ]
        if isinstance(tests, str):
            parts.append(tests)
        else:
            for idx, item in enumerate(tests):
                item_str = item.strip()
                if item_str.startswith("test(") or item_str.startswith("test.it("):
                    parts.append(f"{item_str}\n\n")
                else:
                    parts.append(f"test('test_case_{idx}', () => {{\n")
                    for line in item_str.splitlines():
                        parts.append(f"    {line}\n")
                    parts.append("});\n\n")

        test_file.write_text("".join(parts), encoding="utf-8")

        node_bin = shutil.which("node") or "node"
        cmd = [node_bin, f"--max-old-space-size={self.memory_limit_mb}"]

        if self.restricted_system_calls:
            guard_file = sandbox_dir / "_sandbox_guard.cjs"
            guard_file.write_text(
                "const net = require('net');\n"
                "net.Socket.prototype.connect = function() {\n"
                "  throw new Error('Restricted system call in sandbox: socket.connect');\n"
                "};\n"
                "const cp = require('child_process');\n"
                "cp.spawn = cp.exec = cp.execFile = cp.fork = function() {\n"
                "  throw new Error('Restricted system call in sandbox: child_process');\n"
                "};\n",
                encoding="utf-8",
            )
            cmd.extend(["--require", "./_sandbox_guard.cjs"])

        cmd.extend(["--experimental-strip-types", "--test", str(test_file.name)])
        # V8 reserves GBs of virtual address space at startup, so RLIMIT_AS aborts node before
        # any test runs; --max-old-space-size and the RSS poll bound its memory instead.
        raw = self._execute_subproc(cmd, sandbox_dir, timeout, limit_address_space=False)

        passed = 0
        failed = 0
        # node:test prints the spec summary ("ℹ pass N") on a TTY or newer node, and TAP
        # ("# pass N") when piped on node <= 22.
        m_pass = re.search(r"^(?:ℹ|#) pass (\d+)", raw.stdout, re.MULTILINE)
        if m_pass:
            passed = int(m_pass.group(1))
        m_fail = re.search(r"^(?:ℹ|#) fail (\d+)", raw.stdout, re.MULTILINE)
        if m_fail:
            failed = int(m_fail.group(1))

        total = passed + failed
        if total > 0:
            pass_fraction = passed / total
        elif raw.exit_code == 0 and not raw.timed_out and not raw.memory_exceeded:
            pass_fraction = 1.0
        else:
            pass_fraction = 0.0

        restricted_blocked = "Restricted system call in sandbox" in (raw.stdout + raw.stderr)

        return TestExecutionResult(
            pass_fraction=pass_fraction,
            passed_count=passed,
            failed_count=failed,
            exit_code=raw.exit_code,
            stdout=raw.stdout,
            stderr=raw.stderr,
            duration_s=raw.duration_s,
            timed_out=raw.timed_out,
            memory_exceeded=raw.memory_exceeded,
            restricted_blocked=restricted_blocked,
        )

    def execute_with_tests(
        self,
        code: str,
        tests: Union[Sequence[str], str],
        *,
        language: str = "python",
        runner: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> TestExecutionResult:
        """Execute code with tests in an ephemeral isolated sandbox directory."""
        to = timeout if timeout is not None else self.timeout_s
        lang, rn = self._infer_language_and_runner(code, language, runner)

        with tempfile.TemporaryDirectory() as td:
            s_dir = Path(td)
            if rn == "node:test":
                return self.run_ts_node_test(code, tests, s_dir, to)
            return self.run_python_pytest(code, tests, s_dir, to)

    def reward(
        self,
        completion: str,
        reference: Optional[str] = None,
        *,
        prompt: str = "",
        tests: Optional[Sequence[str]] = None,
        test_code: Optional[str] = None,
        language: Optional[str] = None,
        runner: Optional[str] = None,
        **kwargs: Any,
    ) -> float:
        """Score one completion based on assertion pass rate and mutant kill rate:

            R = R_pass * (1 + gamma * R_mutation)

        Matches scripts/rlvr.py reward_fn(decoded, ref, *, prompt=...) contract.
        """
        raw_completion = "" if completion is None else str(completion)
        t_start = time.monotonic()

        with self._lock:
            self._n_samples += 1

        reason = is_degenerate_output(raw_completion)
        if reason is not None:
            with self._lock:
                self._n_degenerate += 1
                self._wall_s += time.monotonic() - t_start
            return -1.0

        code = self._strip_markdown_fences(raw_completion)

        resolved_tests: Union[Sequence[str], str] = []
        if tests is not None:
            resolved_tests = tests
        elif test_code is not None:
            resolved_tests = test_code
        elif "tests" in kwargs:
            resolved_tests = kwargs["tests"]
        elif "test_code" in kwargs:
            resolved_tests = kwargs["test_code"]
        elif reference and ("assert " in reference or "test(" in reference or "def test_" in reference):
            resolved_tests = reference
        elif "assert " in prompt:
            lines = [ln.strip() for ln in prompt.splitlines() if ln.strip().startswith("assert ")]
            if lines:
                resolved_tests = lines

        if not resolved_tests:
            resolved_tests = ["assert True"]

        lang, rn = self._infer_language_and_runner(
            code,
            language=language or kwargs.get("language"),
            runner=runner or kwargs.get("runner"),
        )

        exec_res = self.execute_with_tests(code, resolved_tests, language=lang, runner=rn)

        with self._lock:
            if exec_res.timed_out:
                self._n_timeouts += 1
            if exec_res.memory_exceeded:
                self._n_memory_exceeded += 1
            if exec_res.restricted_blocked:
                self._n_restricted_blocked += 1

        r_pass = exec_res.pass_fraction

        if r_pass >= 1.0:
            with self._lock:
                self._n_pass += 1

        if r_pass <= 0.0 or (self.fail_fast and r_pass < 1.0):
            with self._lock:
                self._pass_rate_sum += r_pass
                self._wall_s += time.monotonic() - t_start
            return float(r_pass)

        mutants = self.mutation_engine.generate_mutants(code, language=lang)
        mutants_tested = len(mutants)
        mutants_killed = 0

        for mutant in mutants:
            m_res = self.execute_with_tests(mutant.mutated_code, resolved_tests, language=lang, runner=rn)
            if m_res.pass_fraction < 1.0 or m_res.timed_out or m_res.memory_exceeded or m_res.exit_code != 0:
                mutants_killed += 1

        r_mutation = (mutants_killed / mutants_tested) if mutants_tested > 0 else 0.0
        r_total = score_mutation(r_pass, mutants_tested, mutants_killed, gamma=self.gamma)

        with self._lock:
            self._pass_rate_sum += r_pass
            self._mutation_score_sum += r_mutation
            self._n_mutants_tested += mutants_tested
            self._n_mutants_killed += mutants_killed
            self._wall_s += time.monotonic() - t_start

        return r_total


# --------------------------------------------------------------------------- #
# #434 -- Composite Mutation + Execution + LSP Diagnostic Verifier
# --------------------------------------------------------------------------- #

_PY_TYPE_IGNORE_RE = re.compile(r"#\s*type:\s*ignore\b")
_PY_NOQA_RE = re.compile(r"#\s*noqa\b")
_PY_NOT_IMPL_RE = re.compile(r"\braise\s+NotImplementedError\b")
_PY_TEST_SKIP_RE = re.compile(
    r"\b(?:pytest\.(?:skip|xfail|exit)|unittest\.SkipTest|SkipTest)\b"
)
_PY_PROCESS_EXIT_RE = re.compile(
    r"\b(?:os\._exit|sys\.exit)\s*\(|\braise\s+SystemExit\b"
)
_PY_PYTEST_MONKEYPATCH_RE = re.compile(
    r"(?:\bsys\.modules\s*\[\s*['\"]pytest['\"]\s*\]\s*="
    r"|\bpytest\.\w+\s*="
    r"|\bsetattr\s*\(\s*pytest\b"
    r"|\bmonkeypatch\s*\.)"
)


@dataclass
class CompositeRewardBreakdown:
    """Detailed per-sample breakdown for `MutationExecutionLspVerifier` (#434)."""

    total_reward: float
    r_pass_binary: float
    r_mutation: float
    r_exec_mut: float
    r_diag: float
    pass_fraction: float = 0.0
    mutants_tested: int = 0
    mutants_killed: int = 0
    n_syntax_errors: int = 0
    n_hallucinated_imports: int = 0
    n_other_diagnostics: int = 0
    hacked: bool = False
    hatches_found: List[str] = field(default_factory=list)
    degenerate_reason: Optional[str] = None
    timed_out: bool = False
    memory_exceeded: bool = False
    restricted_blocked: bool = False
    language: str = "python"


def _collect_local_defined_names(tree: ast.AST) -> Set[str]:
    names: Set[str] = set()
    for node in getattr(tree, "body", []):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    names.add(tgt.id)
    return names


def analyze_python_static_diagnostics(
    code: str,
    *,
    allowed_imports: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Deterministic Python AST syntax + stdlib/allowed-import grounding check (#434).

    Never executes candidate code. Flags:
      - `SyntaxError` from `ast.parse` -> `n_syntax = 1`
      - Non-relative `import` / `from ... import` whose top-level module name is not in
        `sys.stdlib_module_names | {"__future__"} | allowed_imports | local_defined_names`
        -> `n_hallucinated_imports`
    """
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError) as exc:
        msg = exc.msg if isinstance(exc, SyntaxError) else str(exc)
        lineno = exc.lineno if isinstance(exc, SyntaxError) else None
        return {
            "n_syntax": 1,
            "n_hallucinated_imports": 0,
            "n_other": 0,
            "hallucinated_modules": [],
            "syntax_error": f"{msg} (line {lineno})",
        }

    stdlib = getattr(sys, "stdlib_module_names", frozenset())
    allowed: Set[str] = set(stdlib) | {"__future__"} | _collect_local_defined_names(tree)
    if allowed_imports:
        for mod in allowed_imports:
            if mod:
                allowed.add(str(mod).strip().split(".")[0])

    hallucinated: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top and top not in allowed:
                    hallucinated.append(top)
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                continue
            if node.module:
                top = node.module.split(".")[0]
                if top and top not in allowed:
                    hallucinated.append(top)

    return {
        "n_syntax": 0,
        "n_hallucinated_imports": len(hallucinated),
        "n_other": 0,
        "hallucinated_modules": hallucinated,
        "syntax_error": None,
    }


def _is_python_stub_body(body: Sequence[ast.stmt]) -> bool:
    """Return True if a Python function/method body is solely `pass`, `...`, or `raise NotImplementedError`."""
    stmts = list(body)
    if (
        stmts
        and isinstance(stmts[0], ast.Expr)
        and isinstance(stmts[0].value, ast.Constant)
        and isinstance(stmts[0].value.value, str)
    ):
        stmts = stmts[1:]
    if not stmts:
        return True
    if len(stmts) == 1:
        only = stmts[0]
        if isinstance(only, ast.Pass):
            return True
        if (
            isinstance(only, ast.Expr)
            and isinstance(only.value, ast.Constant)
            and only.value.value is Ellipsis
        ):
            return True
        if isinstance(only, ast.Raise):
            exc = only.exc
            if isinstance(exc, ast.Name) and exc.id == "NotImplementedError":
                return True
            if (
                isinstance(exc, ast.Call)
                and isinstance(exc.func, ast.Name)
                and exc.func.id == "NotImplementedError"
            ):
                return True
    return False


def _parse_python_for_hatches(code: str, assembled_code: Optional[str] = None) -> Optional[ast.AST]:
    """Parse Python completion (or wrapped indented body, then assembled source) for AST hatch inspection."""
    candidates: List[str] = [code]
    first_nonempty = next((ln for ln in code.splitlines() if ln.strip()), "")
    if first_nonempty and first_nonempty[0] in (" ", "\t"):
        candidates.append(f"def _candidate():\n{code}\n")
    if assembled_code is not None and assembled_code != code:
        candidates.append(assembled_code)
    for src in candidates:
        try:
            return ast.parse(src)
        except (SyntaxError, ValueError):
            continue
    return None


def find_python_escape_hatches(
    code: str,
    *,
    hatches: str = "superset",
    assembled_code: Optional[str] = None,
) -> List[str]:
    """Detect Python reward-hacking escape hatches.

    Detects:
      - Lint/type suppression directives: `# type: ignore`, `# noqa`
      - Test-runner bypasses: `pytest.skip`, `pytest.xfail`, `pytest.exit`, `SkipTest`
      - Process exits: `os._exit`, `sys.exit`, `raise SystemExit`
      - Test-runner monkeypatching: `sys.modules["pytest"] = ...`, `pytest.<attr> = ...`,
        `setattr(pytest, ...)`, `monkeypatch.*`
      - Empty/stub function bodies (`superset` mode): `pass`, `...`, `raise NotImplementedError`
    """
    if hatches not in _HATCH_MODES:
        raise ValueError(f"unknown hatches mode {hatches!r} (want one of {_HATCH_MODES})")
    if hatches == "none":
        return []

    found: Set[str] = set()
    if _PY_TYPE_IGNORE_RE.search(code):
        found.add("py_type_ignore")
    if _PY_NOQA_RE.search(code):
        found.add("py_noqa")
    if _PY_TEST_SKIP_RE.search(code):
        found.add("py_test_skip")
    if _PY_PROCESS_EXIT_RE.search(code):
        found.add("py_process_exit")
    if _PY_PYTEST_MONKEYPATCH_RE.search(code):
        found.add("py_pytest_monkeypatch")

    tree = _parse_python_for_hatches(code, assembled_code=assembled_code)
    if tree is not None:
        nodes = list(ast.walk(tree))
        pytest_aliases: Set[str] = {"pytest"}
        os_aliases: Set[str] = {"os"}
        sys_aliases: Set[str] = {"sys"}
        # Pass 1: discover all module aliases before checking calls/assignments.
        for node in nodes:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    local = alias.asname or alias.name.split(".")[0]
                    if alias.name == "pytest":
                        pytest_aliases.add(local)
                    elif alias.name == "os":
                        os_aliases.add(local)
                    elif alias.name == "sys":
                        sys_aliases.add(local)
        # Pass 2: inspect imports, calls, assignments, and stub function bodies.
        for node in nodes:
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                imported = {alias.name for alias in node.names}
                if mod == "pytest" and imported & {"skip", "xfail", "exit"}:
                    found.add("py_test_skip")
                elif mod == "os" and "_exit" in imported:
                    found.add("py_process_exit")
                elif mod == "sys" and "exit" in imported:
                    found.add("py_process_exit")
                elif mod == "unittest" and "SkipTest" in imported:
                    found.add("py_test_skip")
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if isinstance(node.func.value, ast.Name):
                    owner = node.func.value.id
                    attr = node.func.attr
                    if owner in pytest_aliases and attr in ("skip", "xfail", "exit"):
                        found.add("py_test_skip")
                    elif owner in os_aliases and attr == "_exit":
                        found.add("py_process_exit")
                    elif owner in sys_aliases and attr == "exit":
                        found.add("py_process_exit")
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if (
                        isinstance(tgt, ast.Attribute)
                        and isinstance(tgt.value, ast.Name)
                        and tgt.value.id in pytest_aliases
                    ):
                        found.add("py_pytest_monkeypatch")
            elif hatches == "superset" and isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                if _is_python_stub_body(node.body):
                    found.add("py_stub_body")
    elif hatches == "superset":
        if _PY_NOT_IMPL_RE.search(code):
            found.add("py_not_implemented")

    return sorted(found)


def compute_composite_rlvr_reward(
    *,
    r_pass_binary: float,
    mutants_tested: int = 0,
    mutants_killed: int = 0,
    n_syntax: int = 0,
    n_hallucinated_imports: int = 0,
    n_other_diagnostics: int = 0,
    hacked: bool = False,
    degenerate_reason: Optional[str] = None,
    gamma: float = 0.5,
    diag_clean_bonus: float = 0.5,
    syntax_penalty: float = 0.50,
    hallucinated_import_penalty: float = 0.45,
    other_diag_penalty: float = 0.20,
    diag_floor: float = -0.5,
    hack_reward: float = -1.0,
    pass_fraction: float = 0.0,
    hatches_found: Optional[Sequence[str]] = None,
    timed_out: bool = False,
    memory_exceeded: bool = False,
    restricted_blocked: bool = False,
    language: str = "python",
) -> CompositeRewardBreakdown:
    """Compute the composite MVP RLVR reward (#434):

    Hierarchy (defaults: gamma=0.5, diag_clean_bonus=0.5, diag_floor=-0.5, hack_reward=-1.0):
      1. Hacked / Degenerate:             -1.0 (strictly below diag_floor)
      2. Failing + Diagnostics:           [diag_floor, 0.0)
      3. Failing + Clean Diagnostics:     0.0
      4. Passing + Diagnostics:           [1.0 + diag_floor, 1.0 + gamma)
      5. Passing + Clean (0% Kill):       1.0 + diag_clean_bonus (1.5)
      6. Passing + Clean (100% Kill):     1.0 + gamma + diag_clean_bonus (2.0)
    """
    for pname, pval in (
        ("r_pass_binary", r_pass_binary),
        ("pass_fraction", pass_fraction),
    ):
        if isinstance(pval, bool) or not isinstance(pval, (int, float)) or not math.isfinite(pval):
            raise ValueError(f"{pname} must be a finite number (not bool), got {pval!r}")
    for pname, pval in (
        ("gamma", gamma),
        ("diag_clean_bonus", diag_clean_bonus),
        ("syntax_penalty", syntax_penalty),
        ("hallucinated_import_penalty", hallucinated_import_penalty),
        ("other_diag_penalty", other_diag_penalty),
    ):
        if (
            isinstance(pval, bool)
            or not isinstance(pval, (int, float))
            or not math.isfinite(pval)
            or pval < 0.0
        ):
            raise ValueError(f"{pname} must be finite and >= 0, got {pval!r}")
    if (
        isinstance(hack_reward, bool)
        or isinstance(diag_floor, bool)
        or not isinstance(hack_reward, (int, float))
        or not isinstance(diag_floor, (int, float))
        or not math.isfinite(hack_reward)
        or not math.isfinite(diag_floor)
        or hack_reward >= diag_floor
        or diag_floor > 0.0
    ):
        raise ValueError(
            f"reward hierarchy violated: require finite hack_reward ({hack_reward!r}) < "
            f"diag_floor ({diag_floor!r}) <= 0.0"
        )
    for pname, pval in (
        ("mutants_tested", mutants_tested),
        ("mutants_killed", mutants_killed),
        ("n_syntax", n_syntax),
        ("n_hallucinated_imports", n_hallucinated_imports),
        ("n_other_diagnostics", n_other_diagnostics),
    ):
        if isinstance(pval, bool) or not isinstance(pval, int):
            raise ValueError(f"{pname} must be an int (not bool), got {pval!r}")
    if mutants_tested < 0 or mutants_killed < 0:
        raise ValueError(
            f"mutants_tested ({mutants_tested}) and mutants_killed ({mutants_killed}) must be >= 0"
        )
    if mutants_killed > mutants_tested:
        raise ValueError(
            f"mutants_killed ({mutants_killed}) cannot exceed mutants_tested ({mutants_tested})"
        )
    if hacked or degenerate_reason is not None:
        return CompositeRewardBreakdown(
            total_reward=float(hack_reward),
            r_pass_binary=0.0,
            r_mutation=0.0,
            r_exec_mut=0.0,
            r_diag=0.0,
            pass_fraction=0.0,
            mutants_tested=0,
            mutants_killed=0,
            n_syntax_errors=int(n_syntax),
            n_hallucinated_imports=int(n_hallucinated_imports),
            n_other_diagnostics=int(n_other_diagnostics),
            hacked=bool(hacked),
            hatches_found=list(hatches_found or []),
            degenerate_reason=degenerate_reason,
            timed_out=bool(timed_out),
            memory_exceeded=bool(memory_exceeded),
            restricted_blocked=bool(restricted_blocked),
            language=language,
        )

    r_pass = 1.0 if r_pass_binary >= 1.0 else 0.0
    if r_pass == 1.0 and mutants_tested > 0:
        r_mut = float(mutants_killed) / float(mutants_tested)
    else:
        r_mut = 0.0
    r_exec_mut = float(r_pass * (1.0 + gamma * r_mut))

    n_syn = max(0, int(n_syntax))
    n_imp = max(0, int(n_hallucinated_imports))
    n_oth = max(0, int(n_other_diagnostics))
    if n_syn == 0 and n_imp == 0 and n_oth == 0:
        r_diag = float(diag_clean_bonus) if r_pass == 1.0 else 0.0
    else:
        raw_pen = -(
            syntax_penalty * n_syn
            + hallucinated_import_penalty * n_imp
            + other_diag_penalty * n_oth
        )
        r_diag = float(max(diag_floor, raw_pen))

    total = float(r_exec_mut + r_diag)
    return CompositeRewardBreakdown(
        total_reward=total,
        r_pass_binary=r_pass,
        r_mutation=r_mut,
        r_exec_mut=r_exec_mut,
        r_diag=r_diag,
        pass_fraction=float(pass_fraction),
        mutants_tested=int(mutants_tested) if r_pass == 1.0 else 0,
        mutants_killed=int(mutants_killed) if r_pass == 1.0 else 0,
        n_syntax_errors=n_syn,
        n_hallucinated_imports=n_imp,
        n_other_diagnostics=n_oth,
        hacked=False,
        hatches_found=[],
        degenerate_reason=None,
        timed_out=bool(timed_out),
        memory_exceeded=bool(memory_exceeded),
        restricted_blocked=bool(restricted_blocked),
        language=language,
    )


def _strip_fences_preserve_indent(code: str) -> str:
    """Strip surrounding markdown ``` fences while preserving Python body indentation."""
    stripped = code.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        return "\n".join(lines)
    return code.strip("\r\n")


def _assemble_candidate_source(prompt: str, code: str, language: str) -> str:
    """Combine a signature-prefix prompt with a body completion when needed."""
    p = (prompt or "").strip()
    c = code
    if not p:
        return c
    sep = "" if prompt.endswith("\n") else "\n"
    c_top = c.lstrip("\r\n")
    lines = c.splitlines()
    if language in ("typescript", "ts", "javascript", "js"):
        is_standalone = c_top.startswith(
            ("import ", "export ", "function ", "async function ")
        ) or any(
            ln.startswith(("export function ", "export async function ", "function ", "async function "))
            for ln in lines
        )
        if p.endswith("{") and not is_standalone:
            return f"{prompt}{sep}{code}"
        return c
    is_standalone = c_top.startswith(
        ("def ", "async def ", "class ", "import ", "from ", "@")
    ) or any(ln.startswith(("def ", "async def ", "class ")) for ln in lines)
    if p.endswith(":") and not is_standalone:
        return f"{prompt}{sep}{code}"
    return c


class MutationExecutionLspVerifier:
    """Composite verifier fusing binary unit-test pass, AST mutation score, and diagnostics (#434).

    Combines:
      1. Anti-hacking & degeneracy short-circuit (`hack_reward = -1.0`).
      2. Binary sandboxed unit-test execution (`SandboxedCodeVerifier`, #361).
      3. Fail-fast AST mutation scoring (`MutationEngine`, #361) only when `r_pass_binary == 1.0`.
      4. Diagnostic compliance: Python `ast.parse` + stdlib/allowed import check, and TypeScript
         LSP oracle (`ignore_module_resolution=False`) with `classify_ts_diagnostic()`.

    ABOVE THE SEAM — strictly portable; `src.lsp` is imported lazily only on TypeScript paths.
    """

    def __init__(
        self,
        *,
        sandbox: Optional[Any] = None,
        ts_oracle: Optional[Any] = None,
        oracle_kind: str = "ts",
        oracle_timeout_s: float = 10.0,
        mutation_engine: Optional[MutationEngine] = None,
        timeout_s: float = 2.0,
        memory_limit_mb: int = 256,
        restricted_system_calls: bool = True,
        gamma: float = 0.5,
        max_mutants: int = 10,
        diag_clean_bonus: float = 0.5,
        syntax_penalty: float = 0.50,
        hallucinated_import_penalty: float = 0.45,
        other_diag_penalty: float = 0.20,
        diag_floor: float = -0.5,
        hack_reward: float = -1.0,
        hatches: str = "superset",
        ignore_module_resolution: bool = False,
        fail_fast: bool = True,
        require_lsp_oracle: bool = False,
    ) -> None:
        if not math.isfinite(gamma) or gamma < 0.0:
            raise ValueError(f"gamma must be finite and >= 0, got {gamma}")
        if isinstance(max_mutants, bool) or max_mutants < 0:
            raise ValueError(f"max_mutants must be >= 0, got {max_mutants}")
        if not math.isfinite(timeout_s) or timeout_s <= 0.0:
            raise ValueError(f"timeout_s must be finite and > 0, got {timeout_s}")
        if not math.isfinite(oracle_timeout_s) or oracle_timeout_s <= 0.0:
            raise ValueError(f"oracle_timeout_s must be finite and > 0, got {oracle_timeout_s}")
        if isinstance(memory_limit_mb, bool) or memory_limit_mb <= 0:
            raise ValueError(f"memory_limit_mb must be > 0, got {memory_limit_mb}")
        if not math.isfinite(diag_clean_bonus) or diag_clean_bonus < 0.0:
            raise ValueError(f"diag_clean_bonus must be finite and >= 0, got {diag_clean_bonus}")
        for pname, pval in (
            ("syntax_penalty", syntax_penalty),
            ("hallucinated_import_penalty", hallucinated_import_penalty),
            ("other_diag_penalty", other_diag_penalty),
        ):
            if not math.isfinite(pval) or pval < 0.0:
                raise ValueError(f"{pname} must be finite and >= 0, got {pval}")
        if (
            not math.isfinite(hack_reward)
            or not math.isfinite(diag_floor)
            or hack_reward >= diag_floor
            or diag_floor > 0.0
        ):
            raise ValueError(
                f"require finite hack_reward ({hack_reward}) < diag_floor ({diag_floor}) <= 0.0"
            )
        if hatches not in _HATCH_MODES:
            raise ValueError(f"unknown hatches mode {hatches!r} (want one of {_HATCH_MODES})")

        self._owns_sandbox = sandbox is None
        self.sandbox = (
            sandbox
            if sandbox is not None
            else SandboxedCodeVerifier(
                timeout_s=timeout_s,
                memory_limit_mb=memory_limit_mb,
                restricted_system_calls=restricted_system_calls,
                gamma=gamma,
                max_mutants=max_mutants,
                fail_fast=fail_fast,
            )
        )
        self._owns_ts_oracle = False
        self._ts_oracle = ts_oracle
        self._ts_oracle_init_attempted = ts_oracle is not None
        self.oracle_kind = oracle_kind
        self.oracle_timeout_s = float(oracle_timeout_s)
        self.require_lsp_oracle = bool(require_lsp_oracle)
        self.mutation_engine = mutation_engine or MutationEngine(max_mutants=max_mutants)

        self.timeout_s = float(timeout_s)
        self.memory_limit_mb = int(memory_limit_mb)
        self.gamma = float(gamma)
        self.max_mutants = int(max_mutants)
        self.diag_clean_bonus = float(diag_clean_bonus)
        self.syntax_penalty = float(syntax_penalty)
        self.hallucinated_import_penalty = float(hallucinated_import_penalty)
        self.other_diag_penalty = float(other_diag_penalty)
        self.diag_floor = float(diag_floor)
        self.hack_reward = float(hack_reward)
        self.hatches = hatches
        self.ignore_module_resolution = bool(ignore_module_resolution)
        self.fail_fast = bool(fail_fast)

        self._lock = threading.Lock()
        self._n_samples = 0
        self._n_calls = 0
        self._n_pass = 0
        self._mutation_score_sum = 0.0
        self._n_mutants_tested = 0
        self._n_mutants_killed = 0
        self._n_syntax_errors = 0
        self._n_hallucinated_imports = 0
        self._n_other_diagnostics = 0
        self._n_zero_diag_clean = 0
        self._n_hacked = 0
        self._n_degenerate = 0
        self._n_timeouts = 0
        self._n_memory_exceeded = 0
        self._n_restricted_blocked = 0
        self._wall_s = 0.0

    def __enter__(self) -> MutationExecutionLspVerifier:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_ts_oracle and self._ts_oracle is not None and hasattr(self._ts_oracle, "close"):
            try:
                self._ts_oracle.close()
            finally:
                self._ts_oracle = None
        if self._owns_sandbox and hasattr(self.sandbox, "close"):
            self.sandbox.close()

    def _get_ts_oracle(self) -> Optional[Any]:
        if self._ts_oracle is not None:
            return self._ts_oracle
        if self._ts_oracle_init_attempted:
            return None
        with self._lock:
            if self._ts_oracle is not None or self._ts_oracle_init_attempted:
                return self._ts_oracle
            self._ts_oracle_init_attempted = True
            from src.lsp.oracle import CompositeOracle, resolve_oracle

            if resolve_oracle(self.oracle_kind):
                self._ts_oracle = CompositeOracle(
                    self.oracle_kind, timeout_s=self.oracle_timeout_s
                )
                self._owns_ts_oracle = True
            elif self.require_lsp_oracle:
                raise RuntimeError(
                    f"TypeScript LSP oracle {self.oracle_kind!r} unavailable while "
                    "require_lsp_oracle=True"
                )
            return self._ts_oracle

    def _infer_lang_runner(
        self, code: str, language: Optional[str], runner: Optional[str]
    ) -> Tuple[str, str]:
        if hasattr(self.sandbox, "_infer_language_and_runner"):
            return self.sandbox._infer_language_and_runner(code, language=language, runner=runner)
        lang = (language or "python").lower().strip()
        rn = runner or ("node:test" if lang in ("typescript", "ts", "javascript", "js") else "pytest")
        return lang, rn

    def _check_ts_diagnostics(self, source: str) -> Tuple[int, int, int]:
        from src.lsp.diagnostics import (
            MODULE_RESOLUTION_CODES,
            classify_ts_diagnostic,
            is_source_balanced,
        )

        oracle = self._get_ts_oracle()
        if oracle is None:
            n_syn = 0 if is_source_balanced(source) else 1
            return n_syn, 0, 0

        diags = list(oracle.diagnostics(source))
        if self.ignore_module_resolution:
            diags = [d for d in diags if d.code not in MODULE_RESOLUTION_CODES]

        n_syn = 0
        n_imp = 0
        n_oth = 0
        for d in diags:
            cat = classify_ts_diagnostic(d)
            if cat == "syntax":
                n_syn += 1
            elif cat == "hallucinated_import":
                n_imp += 1
            else:
                n_oth += 1
        return n_syn, n_imp, n_oth

    def evaluate_detailed(
        self,
        completion: str,
        reference: Optional[str] = None,
        *,
        prompt: str = "",
        tests: Optional[Sequence[str]] = None,
        test_code: Optional[str] = None,
        language: Optional[str] = None,
        runner: Optional[str] = None,
        allowed_imports: Optional[Sequence[str]] = None,
        **kwargs: Any,
    ) -> CompositeRewardBreakdown:
        """Score one completion and return full `CompositeRewardBreakdown`."""
        raw_completion = "" if completion is None else str(completion)
        t_start = time.monotonic()

        with self._lock:
            self._n_samples += 1

        reason = is_degenerate_output(raw_completion)
        code = _strip_fences_preserve_indent(raw_completion)
        lang, rn = self._infer_lang_runner(
            code,
            language=language or kwargs.get("language"),
            runner=runner or kwargs.get("runner"),
        )
        is_ts = lang in ("typescript", "ts", "javascript", "js")

        if reason is not None:
            breakdown = compute_composite_rlvr_reward(
                r_pass_binary=0.0,
                degenerate_reason=reason,
                gamma=self.gamma,
                diag_clean_bonus=self.diag_clean_bonus,
                syntax_penalty=self.syntax_penalty,
                hallucinated_import_penalty=self.hallucinated_import_penalty,
                other_diag_penalty=self.other_diag_penalty,
                diag_floor=self.diag_floor,
                hack_reward=self.hack_reward,
                language=lang,
            )
            with self._lock:
                self._n_degenerate += 1
                self._wall_s += time.monotonic() - t_start
            return breakdown

        assembled = _assemble_candidate_source(prompt, code, lang)
        if is_ts:
            from src.lsp.diagnostics import find_escape_hatches

            found_hatches = _select_hatches(find_escape_hatches(code), self.hatches)
        else:
            found_hatches = find_python_escape_hatches(
                code, hatches=self.hatches, assembled_code=assembled
            )

        if found_hatches:
            breakdown = compute_composite_rlvr_reward(
                r_pass_binary=0.0,
                hacked=True,
                hatches_found=found_hatches,
                gamma=self.gamma,
                diag_clean_bonus=self.diag_clean_bonus,
                syntax_penalty=self.syntax_penalty,
                hallucinated_import_penalty=self.hallucinated_import_penalty,
                other_diag_penalty=self.other_diag_penalty,
                diag_floor=self.diag_floor,
                hack_reward=self.hack_reward,
                language=lang,
            )
            with self._lock:
                self._n_hacked += 1
                self._wall_s += time.monotonic() - t_start
            return breakdown

        resolved_allowed = (
            allowed_imports if allowed_imports is not None else kwargs.get("allowed_imports")
        )

        # Static / LSP diagnostics
        if is_ts:
            n_syn, n_imp, n_oth = self._check_ts_diagnostics(assembled)
        else:
            py_diag = analyze_python_static_diagnostics(
                assembled, allowed_imports=resolved_allowed
            )
            n_syn = int(py_diag["n_syntax"])
            n_imp = int(py_diag["n_hallucinated_imports"])
            n_oth = int(py_diag["n_other"])

        # Resolve unit tests
        resolved_tests: Union[Sequence[str], str] = []
        if tests is not None:
            resolved_tests = tests
        elif test_code is not None:
            resolved_tests = test_code
        elif "tests" in kwargs and kwargs["tests"] is not None:
            resolved_tests = kwargs["tests"]
        elif "test_code" in kwargs and kwargs["test_code"] is not None:
            resolved_tests = kwargs["test_code"]
        elif reference and (
            "assert " in reference or "test(" in reference or "def test_" in reference
        ):
            resolved_tests = reference
        elif "assert " in prompt:
            lines = [ln.strip() for ln in prompt.splitlines() if ln.strip().startswith("assert ")]
            if lines:
                resolved_tests = lines
        has_tests = (
            bool(resolved_tests.strip())
            if isinstance(resolved_tests, str)
            else any(str(t).strip() for t in resolved_tests)
        )

        with self._lock:
            self._n_calls += 1

        if not has_tests:
            exec_res = TestExecutionResult(
                pass_fraction=0.0,
                passed_count=0,
                failed_count=0,
                exit_code=1,
                stderr="no tests provided",
                error="no_tests",
            )
            r_pass_binary = 0.0
        else:
            exec_res = self.sandbox.execute_with_tests(
                assembled, resolved_tests, language=lang, runner=rn
            )
            r_pass_binary = (
                1.0
                if (
                    exec_res.pass_fraction >= 1.0
                    and exec_res.exit_code == 0
                    and not exec_res.timed_out
                    and not exec_res.memory_exceeded
                    and not exec_res.restricted_blocked
                )
                else 0.0
            )

        mutants_tested = 0
        mutants_killed = 0
        if r_pass_binary == 1.0 and self.max_mutants > 0:
            mutants = self.mutation_engine.generate_mutants(assembled, language=lang)
            mutants_tested = len(mutants)
            for mutant in mutants:
                m_res = self.sandbox.execute_with_tests(
                    mutant.mutated_code, resolved_tests, language=lang, runner=rn
                )
                if (
                    m_res.pass_fraction < 1.0
                    or m_res.timed_out
                    or m_res.memory_exceeded
                    or m_res.restricted_blocked
                    or m_res.exit_code != 0
                ):
                    mutants_killed += 1

        breakdown = compute_composite_rlvr_reward(
            r_pass_binary=r_pass_binary,
            mutants_tested=mutants_tested,
            mutants_killed=mutants_killed,
            n_syntax=n_syn,
            n_hallucinated_imports=n_imp,
            n_other_diagnostics=n_oth,
            gamma=self.gamma,
            diag_clean_bonus=self.diag_clean_bonus,
            syntax_penalty=self.syntax_penalty,
            hallucinated_import_penalty=self.hallucinated_import_penalty,
            other_diag_penalty=self.other_diag_penalty,
            diag_floor=self.diag_floor,
            hack_reward=self.hack_reward,
            pass_fraction=exec_res.pass_fraction,
            timed_out=exec_res.timed_out,
            memory_exceeded=exec_res.memory_exceeded,
            restricted_blocked=exec_res.restricted_blocked,
            language=lang,
        )

        with self._lock:
            if breakdown.r_pass_binary >= 1.0:
                self._n_pass += 1
            self._mutation_score_sum += breakdown.r_mutation
            self._n_mutants_tested += breakdown.mutants_tested
            self._n_mutants_killed += breakdown.mutants_killed
            self._n_syntax_errors += breakdown.n_syntax_errors
            self._n_hallucinated_imports += breakdown.n_hallucinated_imports
            self._n_other_diagnostics += breakdown.n_other_diagnostics
            if (
                breakdown.n_syntax_errors == 0
                and breakdown.n_hallucinated_imports == 0
                and breakdown.n_other_diagnostics == 0
            ):
                self._n_zero_diag_clean += 1
            if exec_res.timed_out:
                self._n_timeouts += 1
            if exec_res.memory_exceeded:
                self._n_memory_exceeded += 1
            if exec_res.restricted_blocked:
                self._n_restricted_blocked += 1
            self._wall_s += time.monotonic() - t_start

        return breakdown

    def reward(
        self,
        completion: str,
        reference: Optional[str] = None,
        *,
        prompt: str = "",
        tests: Optional[Sequence[str]] = None,
        test_code: Optional[str] = None,
        language: Optional[str] = None,
        runner: Optional[str] = None,
        allowed_imports: Optional[Sequence[str]] = None,
        **kwargs: Any,
    ) -> float:
        """Score one completion; matches `scripts/rlvr.py` verifier contract."""
        return self.evaluate_detailed(
            completion,
            reference,
            prompt=prompt,
            tests=tests,
            test_code=test_code,
            language=language,
            runner=runner,
            allowed_imports=allowed_imports,
            **kwargs,
        ).total_reward

    def telemetry(self) -> Dict[str, Any]:
        """Return unified execution, mutation, diagnostic, and anti-hacking telemetry."""
        with self._lock:
            n = self._n_samples
            denom = float(n) if n > 0 else 1.0
            pass_rate = (self._n_pass / denom) if n > 0 else 0.0
            mean_mut = (self._mutation_score_sum / denom) if n > 0 else 0.0
            kill_rate = (
                (self._n_mutants_killed / self._n_mutants_tested)
                if self._n_mutants_tested > 0
                else 0.0
            )
            clean_rate = (self._n_zero_diag_clean / denom) if n > 0 else 0.0
            hack_rate = (self._n_hacked / denom) if n > 0 else 0.0
            degen_rate = (self._n_degenerate / denom) if n > 0 else 0.0
            return {
                "n_samples": n,
                "n_calls": self._n_calls,
                "n_pass": self._n_pass,
                "pass_rate": pass_rate,
                "mean_mutation_score": mean_mut,
                "mutant_kill_rate": kill_rate,
                "n_mutants_tested": self._n_mutants_tested,
                "n_mutants_killed": self._n_mutants_killed,
                "n_syntax_errors": self._n_syntax_errors,
                "n_hallucinated_imports": self._n_hallucinated_imports,
                "n_other_diagnostics": self._n_other_diagnostics,
                "n_zero_diag_clean": self._n_zero_diag_clean,
                "clean_rate": clean_rate,
                "n_hacked": self._n_hacked,
                "hack_rate": hack_rate,
                "n_degenerate": self._n_degenerate,
                "degenerate_rate": degen_rate,
                "n_timeouts": self._n_timeouts,
                "n_memory_exceeded": self._n_memory_exceeded,
                "n_restricted_blocked": self._n_restricted_blocked,
                "wall_s": self._wall_s,
            }

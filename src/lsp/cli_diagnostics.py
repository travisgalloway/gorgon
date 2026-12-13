"""CLI compiler/linter/test-runner diagnostic parsers for `execute_bash` RLVR rollouts (#497).

Normalizes standard CLI outputs (`tsc --noEmit`, `cargo check`, `ruff check`, `pytest`)
into the same `src.lsp.diagnostics.Diagnostic` contract used by `DiagnosticSnapshot` and
`compute_diagnostic_delta_reward`, while keeping model-facing observations strictly in the
standard `execute_bash` schema (`exit_code`, `stdout`, `stderr`, `is_error`).

ABOVE THE SEAM — stdlib + `src.lsp.diagnostics` only. Zero `mlx`/`torch`/`bitsandbytes`
imports and zero `src.train.*` imports (guarded by `tests/test_import_guard.py`).
Strictly isolated to Python/Linux RLVR verification and offline evaluation.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from .diagnostics import Diagnostic, line_col_to_offset

# --------------------------------------------------------------------------- #
# Canonical CLI Commands
# --------------------------------------------------------------------------- #

#: Standard non-interactive CLI commands aligned with `execute_bash` rollouts.
CLI_DIAGNOSTIC_COMMANDS: Dict[str, str] = {
    "tsc": "tsc --noEmit --pretty false",
    "cargo": "cargo check --message-format=short",
    "ruff": "ruff check --output-format=concise",
    "pytest": "pytest -q --tb=short",
}

# --------------------------------------------------------------------------- #
# Regex Patterns
# --------------------------------------------------------------------------- #

# `path(line,col): error|warning TSxxxx: message`
_TSC_PAREN_RE = re.compile(
    r"^(?P<path>.+)\((?P<line>\d+),(?P<col>\d+)\):\s+"
    r"(?P<level>error|warning)\s+(?P<code>TS\d+):\s*(?P<message>.*)$"
)

# `path:line:col - error|warning TSxxxx: message`
_TSC_PRETTY_RE = re.compile(
    r"^(?P<path>.+):(?P<line>\d+):(?P<col>\d+)\s+-\s+"
    r"(?P<level>error|warning)\s+(?P<code>TS\d+):\s*(?P<message>.*)$"
)

# `src/lib.rs:12:5: error[E0308]: mismatched types` or `warning: unused variable`
_CARGO_SHORT_RE = re.compile(
    r"^(?P<path>[^:\s][^:]*):(?P<line>\d+):(?P<col>\d+):\s+"
    r"(?P<level>error|warning)(?:\[(?P<code>[^\]]+)\])?:\s*(?P<message>.*)$"
)

# Human multi-line rustc header: `error[E0308]: mismatched types`
_CARGO_HUMAN_HEADER_RE = re.compile(
    r"^(?P<level>error|warning)(?:\[(?P<code>[^\]]+)\])?:\s*(?P<message>.+)$"
)

# Human multi-line rustc location: `  --> src/lib.rs:12:5`
_CARGO_HUMAN_LOC_RE = re.compile(
    r"^\s*-->\s*(?P<path>.+):(?P<line>\d+):(?P<col>\d+)\s*$"
)

# Ignore cargo summary lines like `error: could not compile ...`, `error: build failed`,
# `error: process didn't exit successfully`, or `warning: `pkg` (lib) generated 2 warnings`
_CARGO_SUMMARY_RE = re.compile(
    r"^(?:could not compile\b|aborting due to\b|build failed\b|"
    r"process didn't exit successfully\b|.*generated \d+ warnings?\b)"
)

# `src/app.py:14:5: F401 [*] `os` imported but unused`
# `src/app.py:3:10: SyntaxError: Expected an expression`
_RUFF_CONCISE_RE = re.compile(
    r"^(?P<path>[^:\s][^:]*):(?P<line>\d+):(?P<col>\d+):\s+"
    r"(?:(?P<code>[A-Z]+\d+)\s+|(?P<syntax>SyntaxError):\s*)(?:\[\*\]\s+)?(?P<message>.*)$"
)

# ANSI escape sequence stripper for colored CLI outputs.
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

# `FAILED tests/test_foo.py::test_bar - AssertionError: ...`
_PYTEST_FAIL_RE = re.compile(
    r"^FAILED\s+(?P<nodeid>\S+)(?:\s+-\s+(?P<reason>.*))?$"
)

# `ERROR collecting tests/test_foo.py` or `ERROR tests/test_foo.py::test_bar - ...`
_PYTEST_ERROR_RE = re.compile(
    r"^ERROR\s+(?P<rest>.+)$"
)

# Ruff rule prefixes treated as severity 1 (Error); all others map to severity 2 (Warning).
_RUFF_ERROR_PREFIXES = ("E", "F", "PLE", "S", "B")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _strip_ansi(text: str) -> str:
    return _ANSI_ESCAPE_RE.sub("", text or "")


def _safe_offset(source: Optional[str], line: int, col: int) -> int:
    """Resolve 1-indexed `(line, col)` against `source` if provided and in bounds,
    otherwise return `0` (safe for multi-file CLI outputs)."""
    if not source or line < 1 or col < 1:
        return 0
    try:
        return line_col_to_offset(source, line, col)
    except IndexError:
        return 0


def _level_to_severity(level: str) -> int:
    return 1 if level.lower() == "error" else 2


def _ruff_code_severity(code: str) -> int:
    for prefix in _RUFF_ERROR_PREFIXES:
        if code.startswith(prefix):
            return 1
    return 2


# --------------------------------------------------------------------------- #
# Pure CLI Parsers
# --------------------------------------------------------------------------- #

def parse_tsc_cli_output(output: str, source: Optional[str] = None) -> List[Diagnostic]:
    """Parse `tsc --noEmit` output (parenthesized or pretty) into `Diagnostic`s."""
    diags: List[Diagnostic] = []
    for raw_line in _strip_ansi(output).splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = _TSC_PAREN_RE.match(line) or _TSC_PRETTY_RE.match(line)
        if not m:
            continue
        ln = int(m.group("line"))
        col = int(m.group("col"))
        diags.append(
            Diagnostic(
                code=m.group("code"),
                line=ln,
                col=col,
                message=m.group("message").strip(),
                offset=_safe_offset(source, ln, col),
                source="tsc",
                severity=_level_to_severity(m.group("level")),
            )
        )
    return diags


def parse_cargo_check_output(output: str, source: Optional[str] = None) -> List[Diagnostic]:
    """Parse `cargo check` output (both `--message-format=short` and standard
    multi-line rustc human diagnostics, including spanless crate-level errors)
    into `Diagnostic`s."""
    diags: List[Diagnostic] = []
    lines = _strip_ansi(output).splitlines()
    pending_header: Optional[tuple[str, str, str]] = None  # (level, code, message)

    def _flush_pending() -> None:
        nonlocal pending_header
        if pending_header is not None:
            level, code, message = pending_header
            diags.append(
                Diagnostic(
                    code=code,
                    line=1,
                    col=1,
                    message=message,
                    offset=0,
                    source="cargo",
                    severity=_level_to_severity(level),
                )
            )
            pending_header = None

    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped:
            _flush_pending()
            continue

        # 1. Short single-line format: `path:line:col: error[E0308]: message`
        m_short = _CARGO_SHORT_RE.match(stripped)
        if m_short:
            _flush_pending()
            level = m_short.group("level")
            code = m_short.group("code") or ("RUSTC_ERROR" if level == "error" else "RUSTC_WARN")
            ln = int(m_short.group("line"))
            col = int(m_short.group("col"))
            diags.append(
                Diagnostic(
                    code=code,
                    line=ln,
                    col=col,
                    message=m_short.group("message").strip(),
                    offset=_safe_offset(source, ln, col),
                    source="cargo",
                    severity=_level_to_severity(level),
                )
            )
            continue

        # 2. Multi-line rustc location line following a header: `--> src/lib.rs:12:5`
        if pending_header is not None:
            m_loc = _CARGO_HUMAN_LOC_RE.match(raw_line)
            if m_loc:
                level, code, message = pending_header
                ln = int(m_loc.group("line"))
                col = int(m_loc.group("col"))
                diags.append(
                    Diagnostic(
                        code=code,
                        line=ln,
                        col=col,
                        message=message,
                        offset=_safe_offset(source, ln, col),
                        source="cargo",
                        severity=_level_to_severity(level),
                    )
                )
                pending_header = None
                continue

        # 3. Multi-line rustc header: `error[E0308]: mismatched types`
        m_hdr = _CARGO_HUMAN_HEADER_RE.match(stripped)
        if m_hdr:
            _flush_pending()
            msg = m_hdr.group("message").strip()
            if _CARGO_SUMMARY_RE.match(msg):
                continue
            level = m_hdr.group("level")
            code = m_hdr.group("code") or ("RUSTC_ERROR" if level == "error" else "RUSTC_WARN")
            pending_header = (level, code, msg)

    _flush_pending()
    return diags


def parse_ruff_output(output: str, source: Optional[str] = None) -> List[Diagnostic]:
    """Parse `ruff check --output-format=concise` output into `Diagnostic`s."""
    diags: List[Diagnostic] = []
    for raw_line in _strip_ansi(output).splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = _RUFF_CONCISE_RE.match(line)
        if not m:
            continue
        syntax = m.group("syntax")
        code = syntax if syntax else m.group("code")
        ln = int(m.group("line"))
        col = int(m.group("col"))
        diags.append(
            Diagnostic(
                code=code,
                line=ln,
                col=col,
                message=m.group("message").strip(),
                offset=_safe_offset(source, ln, col),
                source="ruff",
                severity=1 if syntax else _ruff_code_severity(code),
            )
        )
    return diags


def parse_pytest_output(output: str, source: Optional[str] = None) -> List[Diagnostic]:
    """Parse `pytest -q --tb=short` failure/error summary lines into `Diagnostic`s."""
    del source  # pytest summary lines do not carry source offsets
    diags: List[Diagnostic] = []
    for raw_line in _strip_ansi(output).splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_fail = _PYTEST_FAIL_RE.match(line)
        if m_fail:
            nodeid = m_fail.group("nodeid")
            reason = (m_fail.group("reason") or "").strip()
            msg = f"{nodeid} - {reason}" if reason else nodeid
            diags.append(
                Diagnostic(
                    code="PYTEST_FAIL",
                    line=1,
                    col=1,
                    message=msg,
                    offset=0,
                    source="pytest",
                    severity=1,
                )
            )
            continue
        m_err = _PYTEST_ERROR_RE.match(line)
        if m_err:
            diags.append(
                Diagnostic(
                    code="PYTEST_ERROR",
                    line=1,
                    col=1,
                    message=m_err.group("rest").strip(),
                    offset=0,
                    source="pytest",
                    severity=1,
                )
            )
    return diags


def parse_cli_diagnostics(
    tool: str,
    output: str,
    *,
    source: Optional[str] = None,
) -> List[Diagnostic]:
    """Unified dispatcher parsing CLI compiler/linter/test output into `Diagnostic`s.

    Supported `tool` values: `"tsc"`, `"cargo"` (alias `"cargo_check"`), `"ruff"`, `"pytest"`.
    """
    key = (tool or "").strip().lower()
    if key == "tsc":
        return parse_tsc_cli_output(output, source=source)
    if key in ("cargo", "cargo_check"):
        return parse_cargo_check_output(output, source=source)
    if key == "ruff":
        return parse_ruff_output(output, source=source)
    if key == "pytest":
        return parse_pytest_output(output, source=source)
    raise ValueError(
        f"unsupported CLI diagnostic tool {tool!r} "
        f"(want one of 'tsc', 'cargo', 'ruff', 'pytest')"
    )


# --------------------------------------------------------------------------- #
# `execute_bash` Observation Alignment
# --------------------------------------------------------------------------- #

def format_execute_bash_observation(
    command: str,
    exit_code: int,
    stdout: str = "",
    stderr: str = "",
    *,
    error: Optional[str] = None,
) -> Dict[str, Any]:
    """Format a CLI compiler/linter execution result using the exact `execute_bash`
    observation schema from `src/agent/runtime.py` (`exit_code`, `stdout`, `stderr`,
    `is_error`, plus optional `error`).

    Ensures RLVR rollouts expose raw CLI tool outputs to the policy with zero LSP
    wire-format leakage, matching the zero-LSP Rust `gorgon-agent` harness.
    """
    del command  # command is logged by caller/trajectory, not injected into observation schema
    out: Dict[str, Any] = {
        "exit_code": int(exit_code),
        "stdout": str(stdout),
        "stderr": str(stderr),
        "is_error": bool(int(exit_code) != 0 or bool(error)),
    }
    if error:
        out["error"] = str(error)
    return out

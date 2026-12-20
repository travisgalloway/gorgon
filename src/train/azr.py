"""Clean-license AZR proposer-solver self-play engine (arXiv:2505.03335, #551).

Portable stdlib + numpy module (ABOVE THE SEAM — zero `mlx`, `torch`, or `bitsandbytes`
imports; registered in `tests/test_import_guard.py::PORTABLE_MODULES`).

Implements:
1. Clean-license provenance enforcement (`validate_clean_provenance`) rejecting any
   external proprietary teacher or Claude-generated attribution.
2. Self-contained deduction, abduction, and induction coding tasks (`AZRTask`) in Python
   and TypeScript seeded strictly from minimal CC0 primitives (`CC0_SEED_TASKS`) and
   verified self-play rollouts inside a bounded `AZRTaskBuffer`.
3. Proposer learnability reward shaping (`compute_proposer_reward`): peaks at intermediate
   solver pass rates (0 < p < 1), returns 0.0 for trivial (p = 1) or impossible (p = 0)
   tasks, and penalizes invalid or non-deterministic proposed tasks.
4. Isolated sandbox verification (`AZRVerifier`) with disjoint read-only test harness
   mounts (`src/runtime/sandbox.py`), determinism double-check, and optional lazy
   Python/Linux RLVR-only `src/lsp/` static verification strictly gated behind functional
   pass/fail via `execution_gated_reward`.
5. `AZRSelfPlayOrchestrator` enforcing post-SFT provenance (`verify_post_sft_checkpoint`),
   dispatching solver groups through `AsyncVerifierQueue` with staleness drops, and
   preparing GSPO + R3 + DAPO policy updates (`src/train/grpo.py`).
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ..runtime.sandbox import ContainerSandbox, ExecutionResult, SandboxProvider
from .async_rlvr import AsyncRolloutTask, AsyncVerifierQueue, AsyncVerifierQueueConfig
from .grpo import (
    DEFAULT_GSPO_EPS_HIGH,
    DEFAULT_GSPO_EPS_LOW,
    DEFAULT_TIS_CAP,
    execution_gated_reward,
    filter_zero_variance_groups,
    group_advantages,
    is_zero_variance_group,
)
from .post_sft_guard import verify_post_sft_checkpoint

AZR_TASK_TYPES = frozenset({"deduction", "abduction", "induction"})
AZR_LANGUAGES = frozenset({"python", "typescript"})
ALLOWED_PROVENANCES = frozenset({"azr_self_play", "cc0_seed"})
PROPOSER_REWARD_MODES = frozenset({"balanced", "azr_learnability"})

# Disallowed proprietary / external-teacher markers under Gorgon's clean-license boundary.
DISALLOWED_PROVENANCE_MARKERS = (
    "claude",
    "anthropic",
    "openai",
    "gpt-",
    "gpt-4",
    "gpt-3.5",
    "chatgpt",
    "proprietary_teacher",
    "external_teacher",
    "deepseek-r1-distill",
)

_DISALLOWED_PY_MODULES = frozenset({
    "random",
    "time",
    "datetime",
    "uuid",
    "secrets",
    "subprocess",
    "shutil",
    "socket",
    "urllib",
    "http",
    "ctypes",
    "os",
    "sys",
    "pathlib",
    "io",
    "importlib",
    "builtins",
    "pty",
    "multiprocessing",
    "threading",
    "asyncio",
    "signal",
})

_DISALLOWED_PY_CALLS = frozenset({
    "eval",
    "exec",
    "compile",
    "__import__",
    "open",
    "input",
    "breakpoint",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
})

_DISALLOWED_TS_PATTERNS = (
    re.compile(r"\bMath\.random\b"),
    re.compile(r"\bDate\.now\b"),
    re.compile(r"\bnew\s+Date\b"),
    re.compile(r"\bperformance\.now\b"),
    re.compile(r"\bcrypto\.random"),
    re.compile(r"\bchild_process\b"),
    re.compile(r"\bnode:child_process\b"),
    re.compile(r"\bnode:fs\b"),
    re.compile(r"\bfs\.(?:write|append|rm|unlink|mkdir|rename|chmod)"),
    re.compile(r"\bprocess\.(?:env|exit|kill|chdir)\b"),
    re.compile(r"\b(?:eval|Function)\s*\("),
    re.compile(r"\brequire\s*\("),
    re.compile(r"\bimport\s*\("),
)

_FORBIDDEN_PATH_TOKENS = ("../", "..\\", "/tests")

_FENCE_RE = re.compile(r"```(?:json|python|py|typescript|ts)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


class CleanLicenseProvenanceError(ValueError):
    """Raised when an AZR task or seed violates Gorgon's clean-license boundary."""


def validate_clean_provenance(provenance: str, text: str = "") -> None:
    """Reject non-clean-license provenance or proprietary/Claude attribution markers."""
    prov = str(provenance).strip().lower()
    if prov not in ALLOWED_PROVENANCES:
        raise CleanLicenseProvenanceError(
            f"Disallowed AZR task provenance {provenance!r}; expected one of "
            f"{sorted(ALLOWED_PROVENANCES)} (zero external proprietary datasets allowed)."
        )
    lowered_text = f"{prov}\n{text}".lower()
    for marker in DISALLOWED_PROVENANCE_MARKERS:
        if marker in lowered_text:
            raise CleanLicenseProvenanceError(
                f"Disallowed clean-license marker {marker!r} detected in AZR task payload; "
                "proprietary teacher or Claude-generated data is strictly prohibited."
            )


@dataclass(frozen=True)
class AZRTask:
    """One self-contained AZR deduction, abduction, or induction coding task (#551)."""

    task_id: str
    task_type: str
    language: str
    program: str
    inputs: Tuple[str, ...]
    expected_outputs: Tuple[str, ...]
    test_harness: str
    prompt: str
    provenance: str = "azr_self_play"
    verified: bool = False

    def __post_init__(self) -> None:
        if not self.task_id or not str(self.task_id).strip():
            raise ValueError("task_id must be a non-empty string")
        tid = str(self.task_id)
        if any(bad in tid for bad in ("..", "/", "\\", "\x00", "\n", "\r")):
            raise ValueError(f"task_id contains disallowed path/control characters: {tid!r}")
        if self.task_type not in AZR_TASK_TYPES:
            raise ValueError(
                f"unsupported task_type {self.task_type!r}; expected one of {sorted(AZR_TASK_TYPES)}"
            )
        if self.language not in AZR_LANGUAGES:
            raise ValueError(
                f"unsupported language {self.language!r}; expected one of {sorted(AZR_LANGUAGES)}"
            )
        if not self.program or not self.program.strip():
            raise ValueError("program must be non-empty")
        if not self.inputs:
            raise ValueError("inputs must be non-empty")
        if len(self.inputs) != len(self.expected_outputs):
            raise ValueError(
                f"inputs ({len(self.inputs)}) and expected_outputs ({len(self.expected_outputs)}) "
                "must have the same length"
            )
        combined = "\n".join(
            [self.task_id, self.program, self.test_harness, self.prompt, *self.inputs, *self.expected_outputs]
        )
        validate_clean_provenance(self.provenance, combined)

    def content_digest(self) -> str:
        payload = json.dumps(
            {
                "task_type": self.task_type,
                "language": self.language,
                "program": self.program.strip(),
                "inputs": list(self.inputs),
                "expected_outputs": list(self.expected_outputs),
            },
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]

    def with_verified(self, verified: bool = True) -> AZRTask:
        return AZRTask(
            task_id=self.task_id,
            task_type=self.task_type,
            language=self.language,
            program=self.program,
            inputs=self.inputs,
            expected_outputs=self.expected_outputs,
            test_harness=self.test_harness,
            prompt=self.prompt,
            provenance=self.provenance,
            verified=bool(verified),
        )


def _validate_literal_expr(expr: str, language: str) -> None:
    """Ensure a task input/output expression is a pure literal (prevents harness injection)."""
    s = str(expr).strip()
    if not s:
        raise ValueError("AZR task input/output expression must be non-empty")
    if any(bad in s for bad in ("\n", "\r", ";", "`", "\x00", "../", "..\\", "/tests")):
        raise ValueError(f"AZR task expression contains disallowed characters: {s!r}")
    if language == "python":
        if "#" in s:
            raise ValueError(f"AZR Python literal expression cannot contain comments: {s!r}")
        try:
            ast.literal_eval(f"({s},)")
        except (SyntaxError, ValueError) as exc:
            raise ValueError(f"AZR Python input/output must be a pure literal: {s!r}") from exc
    elif language == "typescript":
        if "//" in s or "/*" in s:
            raise ValueError(f"AZR TypeScript literal expression cannot contain comments: {s!r}")
        try:
            json.loads(f"[{s}]")
        except json.JSONDecodeError as exc:
            raise ValueError(f"AZR TypeScript input/output must be pure JSON literals: {s!r}") from exc
    else:
        raise ValueError(f"unsupported language {language!r}")


def _validate_safe_program(program: str, language: str) -> None:
    """Statically screen proposed AZR programs for nondeterminism, injection, and path traversal."""
    for tok in _FORBIDDEN_PATH_TOKENS:
        if tok in program:
            raise ValueError(
                f"Proposed {language} program contains disallowed path reference {tok!r}"
            )
    if language == "python":
        try:
            tree = ast.parse(program)
        except SyntaxError as exc:
            raise ValueError(f"Proposed Python program has syntax error: {exc}") from exc
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    if root_mod in _DISALLOWED_PY_MODULES:
                        raise ValueError(
                            f"Proposed Python program imports disallowed module {alias.name!r}"
                        )
            elif isinstance(node, ast.ImportFrom):
                root_mod = (node.module or "").split(".")[0]
                if root_mod in _DISALLOWED_PY_MODULES:
                    raise ValueError(
                        f"Proposed Python program imports from disallowed module {node.module!r}"
                    )
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in _DISALLOWED_PY_CALLS:
                    raise ValueError(
                        f"Proposed Python program calls disallowed builtin {node.func.id!r}"
                    )
                if isinstance(node.func, ast.Attribute) and node.func.attr in {
                    "system", "popen", "Popen", "execv", "spawn", "urandom", "random", "randint",
                }:
                    raise ValueError(
                        f"Proposed Python program calls disallowed method {node.func.attr!r}"
                    )
    elif language == "typescript":
        for pat in _DISALLOWED_TS_PATTERNS:
            if pat.search(program):
                raise ValueError(
                    f"Proposed TypeScript program matches disallowed pattern {pat.pattern!r}"
                )
    else:
        raise ValueError(f"unsupported language {language!r}")


def _format_ts_expected_literal(expr: str) -> str:
    """Format a validated TypeScript literal as a single JSON value for `assert.deepStrictEqual`.

    Single JSON values are returned unchanged; multi-value comma-separated literals (such as
    multi-argument abduction inputs `"10, 3"`) are wrapped in `[...]` so `assert.deepStrictEqual`
    never treats a second value as the error message argument.
    """
    s = str(expr).strip()
    try:
        json.loads(s)
        return s
    except json.JSONDecodeError:
        parsed = json.loads(f"[{s}]")
        if not isinstance(parsed, list) or len(parsed) < 2:
            raise ValueError(
                f"AZR TypeScript expected value must be a valid JSON literal: {s!r}"
            )
        return f"[{s}]"


def build_default_test_harness(
    language: str,
    task_type: str,
    inputs: Sequence[str],
    expected_outputs: Sequence[str],
) -> str:
    """Build a standalone read-only test harness script for Python or TypeScript."""
    for inp, exp in zip(inputs, expected_outputs):
        _validate_literal_expr(inp, language)
        _validate_literal_expr(exp, language)
    if language == "python":
        lines = [
            "import sys",
            "sys.path.insert(0, '/workspace')",
            "from solution import solve",
        ]
        for inp, exp in zip(inputs, expected_outputs):
            if task_type == "abduction":
                lines.append(f"assert solve({exp}) == ({inp})")
            else:
                lines.append(f"assert solve({inp}) == ({exp})")
        lines.append("print('AZR_OK')")
        return "\n".join(lines) + "\n"
    if language == "typescript":
        lines = [
            "import assert from 'node:assert/strict';",
            "import { solve } from '/workspace/solution.mts';",
        ]
        for inp, exp in zip(inputs, expected_outputs):
            if task_type == "abduction":
                expected_ts = _format_ts_expected_literal(inp)
                lines.append(f"assert.deepStrictEqual(solve({exp}), {expected_ts});")
            else:
                expected_ts = _format_ts_expected_literal(exp)
                lines.append(f"assert.deepStrictEqual(solve({inp}), {expected_ts});")
        lines.append("console.log('AZR_OK');")
        return "\n".join(lines) + "\n"
    raise ValueError(f"unsupported language {language!r}")


def build_solver_prompt(
    task_type: str,
    language: str,
    program: str,
    inputs: Sequence[str],
    expected_outputs: Sequence[str],
) -> str:
    """Format a deterministic solver prompt for deduction, abduction, or induction."""
    if task_type == "deduction":
        return (
            f"Task: deduction ({language})\n"
            f"Given the program and inputs, implement `solve` returning the exact outputs.\n"
            f"Program:\n{program.strip()}\n"
            f"Inputs: {list(inputs)}\n"
        )
    if task_type == "abduction":
        return (
            f"Task: abduction ({language})\n"
            f"Given the program and target outputs, implement `solve(target_output)` "
            f"returning a valid input that produces `target_output`.\n"
            f"Program:\n{program.strip()}\n"
            f"Target outputs: {list(expected_outputs)}\n"
        )
    if task_type == "induction":
        pairs = [f"  ({inp}) -> {out}" for inp, out in zip(inputs, expected_outputs)]
        return (
            f"Task: induction ({language})\n"
            f"Synthesize `solve` satisfying all input/output examples:\n"
            + "\n".join(pairs)
            + "\n"
        )
    raise ValueError(f"unsupported task_type {task_type!r}")


def parse_proposed_task(
    raw_text: str,
    *,
    default_task_type: Optional[str] = None,
    default_language: Optional[str] = None,
    task_id: Optional[str] = None,
    provenance: str = "azr_self_play",
) -> AZRTask:
    """Parse a proposer JSON output into a validated (unverified) `AZRTask`."""
    validate_clean_provenance(provenance, raw_text)
    candidate = raw_text.strip()
    fence_match = _FENCE_RE.search(candidate)
    if fence_match:
        candidate = fence_match.group(1).strip()
    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Proposer output is not valid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError(f"Proposer JSON must be an object, got {type(obj).__name__}")

    task_type = str(obj.get("task_type") or default_task_type or "").strip().lower()
    language = str(obj.get("language") or default_language or "").strip().lower()
    program = str(obj.get("program") or "").strip()
    raw_inputs = obj.get("inputs")
    raw_outputs = obj.get("expected_outputs")
    if not isinstance(raw_inputs, list) or not isinstance(raw_outputs, list):
        raise ValueError("Proposer JSON must contain list fields 'inputs' and 'expected_outputs'")
    inputs = tuple(str(x) for x in raw_inputs)
    expected_outputs = tuple(str(x) for x in raw_outputs)

    explicit_prov = str(obj.get("provenance") or provenance).strip().lower()
    validate_clean_provenance(explicit_prov, raw_text)

    _validate_safe_program(program, language)
    for inp, exp in zip(inputs, expected_outputs):
        _validate_literal_expr(inp, language)
        _validate_literal_expr(exp, language)

    # Always derive test_harness deterministically from validated literals so an
    # adversarial proposer cannot inject a forged or malicious harness.
    harness = build_default_test_harness(language, task_type, inputs, expected_outputs)
    prompt = str(obj.get("prompt") or "").strip()
    if not prompt:
        prompt = build_solver_prompt(task_type, language, program, inputs, expected_outputs)

    digest = hashlib.sha256(f"{task_type}:{language}:{program}:{inputs}".encode("utf-8")).hexdigest()[:12]
    resolved_id = str(obj.get("task_id") or task_id or f"azr_{language}_{task_type}_{digest}")
    return AZRTask(
        task_id=resolved_id,
        task_type=task_type,
        language=language,
        program=program,
        inputs=inputs,
        expected_outputs=expected_outputs,
        test_harness=harness,
        prompt=prompt,
        provenance=explicit_prov,
        verified=False,
    )


def _make_cc0_seed(
    task_id: str,
    task_type: str,
    language: str,
    program: str,
    inputs: Sequence[str],
    expected_outputs: Sequence[str],
) -> AZRTask:
    inp_t = tuple(inputs)
    out_t = tuple(expected_outputs)
    return AZRTask(
        task_id=task_id,
        task_type=task_type,
        language=language,
        program=program,
        inputs=inp_t,
        expected_outputs=out_t,
        test_harness=build_default_test_harness(language, task_type, inp_t, out_t),
        prompt=build_solver_prompt(task_type, language, program, inp_t, out_t),
        provenance="cc0_seed",
        verified=True,
    )


# Minimal hand-authored CC0 seed primitives covering all 3 AZR modes in Python & TypeScript.
CC0_SEED_TASKS: Tuple[AZRTask, ...] = (
    _make_cc0_seed(
        "cc0_py_deduction_square_sum",
        "deduction",
        "python",
        "def solve(nums):\n    return sum(x * x for x in nums if x > 0)\n",
        ("[1, -2, 3]", "[0, -5]", "[2, 4]"),
        ("10", "0", "20"),
    ),
    _make_cc0_seed(
        "cc0_py_abduction_double_plus_one",
        "abduction",
        "python",
        "def solve(y):\n    return (y - 1) // 2\n",
        ("3", "0", "10"),
        ("7", "1", "21"),
    ),
    _make_cc0_seed(
        "cc0_py_induction_clamp",
        "induction",
        "python",
        "def solve(x, lo, hi):\n    return lo if x < lo else (hi if x > hi else x)\n",
        ("5, 0, 10", "-3, 0, 10", "15, 0, 10"),
        ("5", "0", "10"),
    ),
    _make_cc0_seed(
        "cc0_ts_deduction_sum_pos",
        "deduction",
        "typescript",
        "export function solve(nums: number[]): number {\n  return nums.filter((x) => x > 0).reduce((a, b) => a + b, 0);\n}\n",
        ("[1, -2, 3]", "[-1, 0]", "[5, 5]"),
        ("4", "0", "10"),
    ),
    _make_cc0_seed(
        "cc0_ts_abduction_shift",
        "abduction",
        "typescript",
        "export function solve(y: number): number {\n  return y - 3;\n}\n",
        ("4", "0", "-2"),
        ("7", "3", "1"),
    ),
    _make_cc0_seed(
        "cc0_ts_induction_abs_diff",
        "induction",
        "typescript",
        "export function solve(a: number, b: number): number {\n  return Math.abs(a - b);\n}\n",
        ("10, 3", "2, 9", "5, 5"),
        ("7", "7", "0"),
    ),
)


def compute_proposer_reward(
    pass_rate: float,
    *,
    valid: bool = True,
    deterministic: bool = True,
    mode: str = "balanced",
    invalid_task_penalty: float = -1.0,
) -> float:
    """Shape AZR proposer reward from empirical solver pass rate p in [0, 1].

    - Invalid or non-deterministic task -> `invalid_task_penalty` (< 0).
    - Trivial (p >= 1.0) or impossible (p <= 0.0) task -> 0.0.
    - Intermediate (0 < p < 1):
      - `mode="balanced"` (default): `4 * p * (1 - p)` (smooth, concave, peak 1.0 at p=0.5).
      - `mode="azr_learnability"`: `1 - p` (arXiv:2505.03335 learnability reward).
    """
    if mode not in PROPOSER_REWARD_MODES:
        raise ValueError(
            f"unsupported proposer reward mode {mode!r}; expected one of {sorted(PROPOSER_REWARD_MODES)}"
        )
    if (
        isinstance(invalid_task_penalty, bool)
        or not isinstance(invalid_task_penalty, (int, float))
        or not math.isfinite(invalid_task_penalty)
        or invalid_task_penalty >= 0.0
    ):
        raise ValueError(
            f"invalid_task_penalty must be finite and < 0.0, got {invalid_task_penalty!r}"
        )
    if not valid or not deterministic:
        return float(invalid_task_penalty)
    if (
        isinstance(pass_rate, bool)
        or not isinstance(pass_rate, (int, float))
        or not math.isfinite(pass_rate)
    ):
        return float(invalid_task_penalty)
    p = float(pass_rate)
    if p <= 0.0 or p >= 1.0:
        return 0.0
    if mode == "balanced":
        return float(4.0 * p * (1.0 - p))
    return float(1.0 - p)


class AZRTaskBuffer:
    """Bounded self-play task buffer seeded strictly from CC0 primitives and verified tasks."""

    def __init__(
        self,
        *,
        max_size: int = 256,
        seeds: Sequence[AZRTask] = CC0_SEED_TASKS,
    ) -> None:
        if isinstance(max_size, bool) or not isinstance(max_size, int) or max_size < 1:
            raise ValueError(f"max_size must be an integer >= 1, got {max_size!r}")
        self.max_size = max_size
        self._tasks: Deque[AZRTask] = deque()
        self._digests: set[str] = set()
        for seed_task in seeds:
            self.add(seed_task, require_verified=True)

    def __len__(self) -> int:
        return len(self._tasks)

    def tasks(self) -> List[AZRTask]:
        return list(self._tasks)

    def add(self, task: AZRTask, *, require_verified: bool = True) -> bool:
        """Admit a clean-license, verified task into the bounded buffer.

        Returns True if added, False if rejected as duplicate. Raises
        `CleanLicenseProvenanceError` or `ValueError` on provenance / verification failure.
        """
        validate_clean_provenance(task.provenance, f"{task.program}\n{task.prompt}\n{task.test_harness}")
        if require_verified and not task.verified:
            raise ValueError(f"Refusing to admit unverified AZR task {task.task_id!r} into buffer")
        digest = task.content_digest()
        if digest in self._digests:
            return False
        if len(self._tasks) >= self.max_size:
            evicted = self._tasks.popleft()
            self._digests.discard(evicted.content_digest())
        self._tasks.append(task)
        self._digests.add(digest)
        return True

    def sample(
        self,
        rng: np.random.Generator,
        k: int = 1,
        *,
        task_type: Optional[str] = None,
        language: Optional[str] = None,
    ) -> List[AZRTask]:
        pool = [
            t
            for t in self._tasks
            if (task_type is None or t.task_type == task_type)
            and (language is None or t.language == language)
        ]
        if not pool:
            return []
        count = min(max(0, int(k)), len(pool))
        if count == 0:
            return []
        idx = rng.choice(len(pool), size=count, replace=False)
        return [pool[int(i)] for i in idx]

    def build_proposer_prompt(
        self,
        task_type: str,
        language: str,
        rng: np.random.Generator,
        *,
        n_examples: int = 2,
    ) -> str:
        examples = self.sample(rng, k=n_examples, task_type=task_type, language=language)
        if not examples:
            examples = self.sample(rng, k=n_examples, language=language)
        lines = [
            f"Propose a novel, deterministic {language} {task_type} coding task as JSON.",
            "Required keys: task_type, language, program, inputs, expected_outputs.",
        ]
        for ex in examples:
            lines.append(
                json.dumps(
                    {
                        "task_type": ex.task_type,
                        "language": ex.language,
                        "program": ex.program,
                        "inputs": list(ex.inputs),
                        "expected_outputs": list(ex.expected_outputs),
                    }
                )
            )
        return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class AZRConfig:
    """Validated configuration for Stage 4 AZR proposer-solver self-play (#551)."""

    max_buffer_size: int = 256
    solver_group_size: int = 4
    proposer_reward_mode: str = "balanced"
    invalid_task_penalty: float = -1.0
    use_lsp_oracle: bool = False
    lsp_static_weight: float = 0.2
    sandbox_backend: str = "container"
    sandbox_timeout_s: float = 5.0
    sandbox_memory_limit: str = "512m"
    sandbox_pids_limit: int = 64
    async_queue_size: int = 8
    async_num_workers: int = 2
    max_staleness: int = 1
    use_gspo: bool = True
    gspo_eps_low: float = DEFAULT_GSPO_EPS_LOW
    gspo_eps_high: float = DEFAULT_GSPO_EPS_HIGH
    use_r3: bool = True
    dapo_filter: bool = True
    normalize_std: bool = True
    use_tis: bool = False
    tis_cap: float = DEFAULT_TIS_CAP
    require_multi_turn_sft: bool = False
    seed: int = 0

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if isinstance(self.max_buffer_size, bool) or self.max_buffer_size < 1:
            raise ValueError(f"max_buffer_size must be >= 1, got {self.max_buffer_size!r}")
        if isinstance(self.solver_group_size, bool) or self.solver_group_size < 2:
            raise ValueError(f"solver_group_size must be >= 2, got {self.solver_group_size!r}")
        if self.proposer_reward_mode not in PROPOSER_REWARD_MODES:
            raise ValueError(
                f"proposer_reward_mode must be in {sorted(PROPOSER_REWARD_MODES)}, "
                f"got {self.proposer_reward_mode!r}"
            )
        if not math.isfinite(self.invalid_task_penalty) or self.invalid_task_penalty >= 0.0:
            raise ValueError(
                f"invalid_task_penalty must be finite and < 0.0, got {self.invalid_task_penalty!r}"
            )
        if not math.isfinite(self.lsp_static_weight) or self.lsp_static_weight < 0.0:
            raise ValueError(
                f"lsp_static_weight must be finite and >= 0.0, got {self.lsp_static_weight!r}"
            )
        if not math.isfinite(self.sandbox_timeout_s) or self.sandbox_timeout_s <= 0.0:
            raise ValueError(
                f"sandbox_timeout_s must be finite and > 0.0, got {self.sandbox_timeout_s!r}"
            )
        if self.async_queue_size < 1:
            raise ValueError(f"async_queue_size must be >= 1, got {self.async_queue_size!r}")
        if self.async_num_workers < 1:
            raise ValueError(f"async_num_workers must be >= 1, got {self.async_num_workers!r}")
        if self.max_staleness < 0:
            raise ValueError(f"max_staleness must be >= 0, got {self.max_staleness!r}")


@dataclass(frozen=True)
class TaskVerificationResult:
    """Result of validating a proposer-emitted AZR task inside an isolated sandbox."""

    valid: bool
    deterministic: bool
    reason: str = ""
    stdout: str = ""


class AZRVerifier:
    """Isolated sandbox verifier for AZR proposed tasks and solver completions (#551).

    Always stages candidate code in a writable workspace directory and the test harness in
    a strictly disjoint host directory mounted read-only (`/tests:ro`) inside the container.
    Optional TypeScript LSP scoring is lazily imported from `src.lsp` only when
    `use_lsp_oracle=True` and strictly gated via `execution_gated_reward`.
    """

    def __init__(
        self,
        *,
        sandbox_factory: Optional[Callable[[Path, Path], SandboxProvider]] = None,
        timeout_s: float = 5.0,
        memory_limit: str = "512m",
        pids_limit: int = 64,
        use_lsp_oracle: bool = False,
        lsp_static_weight: float = 0.2,
        lsp_scorer: Optional[Callable[[str], float]] = None,
    ) -> None:
        self._sandbox_factory = sandbox_factory
        self.timeout_s = float(timeout_s)
        self.memory_limit = str(memory_limit)
        self.pids_limit = int(pids_limit)
        self.use_lsp_oracle = bool(use_lsp_oracle)
        self.lsp_static_weight = float(lsp_static_weight)
        self._lsp_scorer = lsp_scorer
        self._lsp_verifier: Any = None
        self._lsp_lock = threading.Lock()

    def __enter__(self) -> AZRVerifier:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        with self._lsp_lock:
            if self._lsp_verifier is not None:
                try:
                    self._lsp_verifier.close()
                finally:
                    self._lsp_verifier = None

    def _make_sandbox(self, workspace_dir: Path, test_harness_dir: Path, language: str) -> SandboxProvider:
        if self._sandbox_factory is not None:
            return self._sandbox_factory(workspace_dir, test_harness_dir)
        image = "node:22-slim" if language == "typescript" else "python:3.12-slim"
        return ContainerSandbox(
            image=image,
            workspace_dir=workspace_dir,
            container_workdir="/workspace",
            test_harness_dir=test_harness_dir,
            container_test_dir="/tests",
            timeout_s=self.timeout_s,
            memory_limit=self.memory_limit,
            pids_limit=self.pids_limit,
            network="none",
            cap_drop=["ALL"],
        )

    def _run_candidate(self, task: AZRTask, candidate_code: str) -> ExecutionResult:
        with tempfile.TemporaryDirectory(prefix="gorgon_azr_") as tmp_root:
            root = Path(tmp_root)
            workspace_dir = root / "workspace"
            test_dir = root / "tests"
            workspace_dir.mkdir(parents=True, exist_ok=True)
            test_dir.mkdir(parents=True, exist_ok=True)

            if task.language == "python":
                (workspace_dir / "solution.py").write_text(candidate_code, encoding="utf-8")
                (test_dir / "test_solution.py").write_text(task.test_harness, encoding="utf-8")
                cmd = ["python3", "/tests/test_solution.py"]
            else:
                (workspace_dir / "solution.mts").write_text(candidate_code, encoding="utf-8")
                (test_dir / "test_solution.mts").write_text(task.test_harness, encoding="utf-8")
                cmd = ["node", "--experimental-strip-types", "/tests/test_solution.mts"]

            sandbox = self._make_sandbox(workspace_dir, test_dir, task.language)
            with sandbox:
                return sandbox.run_command(cmd, timeout=self.timeout_s)

    def _score_lsp(self, completion: str) -> float:
        """Lazy RLVR-only static/LSP signal for TypeScript solutions."""
        if self._lsp_scorer is not None:
            return float(self._lsp_scorer(completion))
        with self._lsp_lock:
            if self._lsp_verifier is None:
                # Lazy import strictly inside Python/Linux RLVR path — never top-level.
                from ..train.verifiers.core import LspVerifier
                self._lsp_verifier = LspVerifier(kind="ts", timeout_s=self.timeout_s)
            return float(self._lsp_verifier.reward(completion))

    def verify_proposed_task(self, task: AZRTask) -> TaskVerificationResult:
        """Validate a proposed task by executing its reference program twice (determinism check)."""
        try:
            validate_clean_provenance(
                task.provenance, f"{task.program}\n{task.prompt}\n{task.test_harness}"
            )
        except CleanLicenseProvenanceError as exc:
            return TaskVerificationResult(valid=False, deterministic=False, reason=str(exc))

        try:
            _validate_safe_program(task.program, task.language)
        except ValueError as exc:
            return TaskVerificationResult(
                valid=False, deterministic=False, reason=f"unsafe_or_nondeterministic: {exc}"
            )

        r1 = self._run_candidate(task, task.program)
        if r1.is_error:
            reason = "timeout" if r1.timed_out else f"exec_failed(exit={r1.exit_code})"
            return TaskVerificationResult(valid=False, deterministic=False, reason=reason, stdout=r1.stdout)

        r2 = self._run_candidate(task, task.program)
        if r2.is_error:
            return TaskVerificationResult(
                valid=False, deterministic=False, reason="non_deterministic_second_run", stdout=r2.stdout
            )
        if r1.stdout != r2.stdout:
            return TaskVerificationResult(
                valid=False,
                deterministic=False,
                reason="non_deterministic_stdout",
                stdout=r2.stdout,
            )
        return TaskVerificationResult(valid=True, deterministic=True, reason="ok", stdout=r1.stdout)

    def score_solver_completion(self, task: AZRTask, completion: str) -> float:
        """Score a solver completion with isolated execution and execution-gated optional LSP."""
        code = completion.strip()
        fence = _FENCE_RE.search(code)
        if fence:
            code = fence.group(1).strip()
        res = self._run_candidate(task, code)
        exec_reward = 1.0 if (not res.is_error) else 0.0

        if self.use_lsp_oracle and task.language == "typescript":
            static_reward = self._score_lsp(code) if exec_reward >= 1.0 else 0.0
            gated = execution_gated_reward(
                exec_reward,
                static_reward,
                pass_threshold=1.0,
                static_weight=self.lsp_static_weight,
                fail_reward=0.0,
            )
            return float(gated)
        return float(exec_reward)


@dataclass
class AZRStepResult:
    """Telemetry and policy-update summary for one AZR proposer-solver step."""

    step_idx: int
    policy_version: int
    task_id: str
    task_valid: bool
    task_deterministic: bool
    proposer_reward: float
    solver_rewards: List[float]
    solver_pass_rate: float
    solver_advantages: List[float]
    dapo_skipped: bool
    admitted_to_buffer: bool
    buffer_size: int
    stale_dropped: int
    train_metrics: Dict[str, Any] = field(default_factory=dict)
    queue_telemetry: Dict[str, Any] = field(default_factory=dict)


class AZRSelfPlayOrchestrator:
    """Post-SFT AZR proposer-solver self-play orchestrator (#551).

    Unconditionally enforces `verify_post_sft_checkpoint` on initialization, manages
    `AZRTaskBuffer`, dispatches solver verification through `AsyncVerifierQueue`, applies
    DAPO zero-variance group filtering, and feeds GSPO/R3/TIS updates.
    """

    def __init__(
        self,
        checkpoint_path: Union[str, Path],
        *,
        config: Optional[AZRConfig] = None,
        verifier: Optional[AZRVerifier] = None,
        buffer: Optional[AZRTaskBuffer] = None,
        explicit_provenance: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.config = config if config is not None else AZRConfig()
        # Mandatory post-SFT ordering guard (zero-SFT cannot be bypassed).
        self.provenance = verify_post_sft_checkpoint(
            checkpoint_path,
            require_multi_turn=self.config.require_multi_turn_sft,
            explicit_provenance=explicit_provenance,
        )
        self.checkpoint_path = str(checkpoint_path)
        self.verifier = verifier if verifier is not None else AZRVerifier(
            timeout_s=self.config.sandbox_timeout_s,
            memory_limit=self.config.sandbox_memory_limit,
            pids_limit=self.config.sandbox_pids_limit,
            use_lsp_oracle=self.config.use_lsp_oracle,
            lsp_static_weight=self.config.lsp_static_weight,
        )
        self.buffer = buffer if buffer is not None else AZRTaskBuffer(
            max_size=self.config.max_buffer_size,
        )
        self.rng = np.random.default_rng(self.config.seed)
        self.policy_version = 0
        self._queue = AsyncVerifierQueue(
            config=AsyncVerifierQueueConfig(
                max_queue_size=self.config.async_queue_size,
                num_workers=self.config.async_num_workers,
                max_staleness=self.config.max_staleness,
                base_seed=self.config.seed,
            )
        )

    def __enter__(self) -> AZRSelfPlayOrchestrator:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        try:
            self._queue.close()
        finally:
            self.verifier.close()

    def run_step(
        self,
        step_idx: int,
        *,
        proposed_task: Optional[AZRTask] = None,
        raw_proposal: Optional[str] = None,
        solver_completions: Optional[Sequence[str]] = None,
        solver_fn: Optional[Callable[[AZRTask, int], Sequence[str]]] = None,
        on_verified_batch: Optional[Callable[[AZRTask, List[str], np.ndarray, np.ndarray], Dict[str, Any]]] = None,
        task_policy_version: Optional[int] = None,
    ) -> AZRStepResult:
        """Execute one AZR proposer-solver self-play step via `AsyncVerifierQueue`."""
        task: Optional[AZRTask] = proposed_task
        if task is None and raw_proposal is not None:
            try:
                task = parse_proposed_task(raw_proposal)
            except (ValueError, CleanLicenseProvenanceError):
                r_prop = compute_proposer_reward(
                    0.0,
                    valid=False,
                    deterministic=False,
                    mode=self.config.proposer_reward_mode,
                    invalid_task_penalty=self.config.invalid_task_penalty,
                )
                return AZRStepResult(
                    step_idx=step_idx,
                    policy_version=self.policy_version,
                    task_id="<invalid_proposal>",
                    task_valid=False,
                    task_deterministic=False,
                    proposer_reward=r_prop,
                    solver_rewards=[],
                    solver_pass_rate=0.0,
                    solver_advantages=[],
                    dapo_skipped=True,
                    admitted_to_buffer=False,
                    buffer_size=len(self.buffer),
                    stale_dropped=self._queue.telemetry()["n_dropped_stale"],
                    queue_telemetry=self._queue.telemetry(),
                )
        if task is None:
            sampled = self.buffer.sample(self.rng, k=1)
            if not sampled:
                raise RuntimeError("AZRTaskBuffer is empty and no proposed_task was supplied")
            task = sampled[0]

        ver = self.verifier.verify_proposed_task(task)
        if not ver.valid or not ver.deterministic:
            r_prop = compute_proposer_reward(
                0.0,
                valid=ver.valid,
                deterministic=ver.deterministic,
                mode=self.config.proposer_reward_mode,
                invalid_task_penalty=self.config.invalid_task_penalty,
            )
            return AZRStepResult(
                step_idx=step_idx,
                policy_version=self.policy_version,
                task_id=task.task_id,
                task_valid=ver.valid,
                task_deterministic=ver.deterministic,
                proposer_reward=r_prop,
                solver_rewards=[],
                solver_pass_rate=0.0,
                solver_advantages=[],
                dapo_skipped=True,
                admitted_to_buffer=False,
                buffer_size=len(self.buffer),
                stale_dropped=self._queue.telemetry()["n_dropped_stale"],
                queue_telemetry=self._queue.telemetry(),
            )

        verified_task = task.with_verified(True)
        if solver_completions is not None:
            completions = list(solver_completions)
        elif solver_fn is not None:
            completions = list(solver_fn(verified_task, self.config.solver_group_size))
        else:
            raise ValueError("Either solver_completions or solver_fn must be provided")

        submit_version = (
            self.policy_version if task_policy_version is None else int(task_policy_version)
        )
        stale_before = self._queue.telemetry()["n_dropped_stale"]

        def _score_one(completion: str, _ref: Optional[str]) -> float:
            return self.verifier.score_solver_completion(verified_task, completion)

        async_task = AsyncRolloutTask(
            step_idx=step_idx,
            policy_version=submit_version,
            completions=completions,
            reference=verified_task.task_id,
            reward_fn=_score_one,
            payload={"task": verified_task, "completions": completions},
            task_id=verified_task.task_id,
        )
        self._queue.submit(async_task, block=True)
        deadline = time.monotonic() + max(
            2.0, self.config.sandbox_timeout_s * max(1, len(completions))
        )
        batch = None
        while time.monotonic() < deadline:
            batch = self._queue.get_ready(
                self.policy_version,
                block=True,
                timeout=min(0.05, max(0.0, deadline - time.monotonic())),
            )
            if batch is not None or self._queue.in_flight == 0:
                break
        q_tel = self._queue.telemetry()
        stale_dropped = q_tel["n_dropped_stale"] - stale_before

        if batch is None:
            # Dropped due to staleness exceeding max_staleness.
            return AZRStepResult(
                step_idx=step_idx,
                policy_version=self.policy_version,
                task_id=verified_task.task_id,
                task_valid=True,
                task_deterministic=True,
                proposer_reward=0.0,
                solver_rewards=[],
                solver_pass_rate=0.0,
                solver_advantages=[],
                dapo_skipped=True,
                admitted_to_buffer=False,
                buffer_size=len(self.buffer),
                stale_dropped=stale_dropped,
                queue_telemetry=q_tel,
            )

        if batch.error is not None:
            raise batch.error

        rewards_arr = np.asarray(batch.rewards, dtype=np.float64)
        pass_rate = float(np.mean(rewards_arr >= 1.0)) if rewards_arr.size > 0 else 0.0
        proposer_reward = compute_proposer_reward(
            pass_rate,
            valid=True,
            deterministic=True,
            mode=self.config.proposer_reward_mode,
            invalid_task_penalty=self.config.invalid_task_penalty,
        )
        admitted = self.buffer.add(verified_task, require_verified=True)

        # DAPO dynamic sampling: skip zero-variance solver groups before gradient updates.
        train_metrics: Dict[str, Any] = {}
        if rewards_arr.size == 0:
            dapo_skipped = True
            adv_arr = np.zeros_like(rewards_arr)
        elif self.config.dapo_filter:
            filtered_r, _stats = filter_zero_variance_groups(rewards_arr)
            if is_zero_variance_group(rewards_arr) or filtered_r.shape[0] == 0:
                dapo_skipped = True
                adv_arr = np.zeros_like(rewards_arr)
            else:
                dapo_skipped = False
                adv_arr = group_advantages(
                    rewards_arr, normalize_std=self.config.normalize_std
                )
                if on_verified_batch is not None:
                    train_metrics = dict(
                        on_verified_batch(verified_task, completions, rewards_arr, adv_arr) or {}
                    )
                self.policy_version += 1
        else:
            dapo_skipped = False
            adv_arr = group_advantages(
                rewards_arr, normalize_std=self.config.normalize_std
            )
            if on_verified_batch is not None:
                train_metrics = dict(
                    on_verified_batch(verified_task, completions, rewards_arr, adv_arr) or {}
                )
            self.policy_version += 1

        return AZRStepResult(
            step_idx=step_idx,
            policy_version=self.policy_version,
            task_id=verified_task.task_id,
            task_valid=True,
            task_deterministic=True,
            proposer_reward=proposer_reward,
            solver_rewards=[float(r) for r in rewards_arr],
            solver_pass_rate=pass_rate,
            solver_advantages=[float(a) for a in adv_arr],
            dapo_skipped=dapo_skipped,
            admitted_to_buffer=admitted,
            buffer_size=len(self.buffer),
            stale_dropped=stale_dropped,
            train_metrics=train_metrics,
            queue_telemetry=self._queue.telemetry(),
        )

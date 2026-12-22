"""Tests for MVP Large-Scale RLVR with Mutation Testing & Execution Verifier Reward (#434).

Covers:
  1. Composite reward math (`compute_composite_rlvr_reward`), Python AST syntax/import
     diagnostics (`analyze_python_static_diagnostics`), escape-hatch detection, and
     `MutationExecutionLspVerifier` (TS `FakeTsDiagnosticOracle` + real Python `pytest`
     + AST mutation execution).
  2. `apply_rlvr_config_overrides()`, `MVPRLVRPlan` validation & command emission for
     `config/code-large-v2.yaml`, and `DEFAULT_MVP_RLVR_BENCHMARK` (`>= 5` assertions/task).
  3. `evaluate_mvp_rlvr_gate()` pass and fault-injection failure paths (unimproved pass@1,
     residual syntax error, residual hallucinated import, KL spike, reward hacking).
  4. CLI `scripts/mvp_rlvr.py` (`plan`, `build-prompts`, `verify --strict`) without
     `PYTHONPATH`, and `scripts/rlvr.py --reward mutation-exec-lsp` pre-load preflight.
  5. Backend-guarded (`importlib.util.find_spec`) E2E `scripts/rlvr.py --reward mutation-exec-lsp`
     smoke test with KL telemetry and `--seq-len` / `--rope-base` overrides.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.data.tokenize import ByteTokenizer
from src.model.blocks import load_config
from src.train.mvp_rlvr import (
    DEFAULT_MVP_RLVR_BENCHMARK,
    MVPRLVRPlan,
    MvpRlvrStubModel,
    StubExecutionSandbox,
    apply_rlvr_config_overrides,
    build_mvp_rlvr_problem_set,
    evaluate_mvp_rlvr_gate,
)
from src.train.poc_rlvr import FakeTsDiagnosticOracle
from src.train.verifiers import (
    CompositeRewardBreakdown,
    Mutant,
    MutationEngine,
    MutationExecutionLspVerifier,
    MutationScoreResult,
    SandboxedCodeVerifier,
    analyze_python_static_diagnostics,
    compute_composite_rlvr_reward,
    resolve_execution_toolchain,
    score_mutation,
)
from src.train.verifiers.execution import find_python_escape_hatches

REPO_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# 1. Composite Reward Math & Verifier Tests
# --------------------------------------------------------------------------- #

def test_composite_reward_strict_hierarchy():
    """Verify strict ranking: hacked < fail+diag < fail+clean < pass+diag < pass+clean(0%) < pass+clean(100%)."""
    hacked = compute_composite_rlvr_reward(r_pass_binary=1.0, hacked=True)
    degen = compute_composite_rlvr_reward(r_pass_binary=0.0, degenerate_reason="empty")
    fail_diag = compute_composite_rlvr_reward(r_pass_binary=0.0, n_syntax=1)
    fail_clean = compute_composite_rlvr_reward(r_pass_binary=0.0)
    pass_diag = compute_composite_rlvr_reward(
        r_pass_binary=1.0, mutants_tested=4, mutants_killed=0, n_hallucinated_imports=1
    )
    pass_clean_zero_kill = compute_composite_rlvr_reward(
        r_pass_binary=1.0, mutants_tested=4, mutants_killed=0
    )
    pass_clean_full_kill = compute_composite_rlvr_reward(
        r_pass_binary=1.0, mutants_tested=4, mutants_killed=4
    )

    assert hacked.total_reward == pytest.approx(-1.0)
    assert degen.total_reward == pytest.approx(-1.0)
    assert fail_diag.total_reward == pytest.approx(-0.5)
    assert fail_clean.total_reward == pytest.approx(0.0)
    assert pass_diag.total_reward == pytest.approx(0.55)
    assert pass_clean_zero_kill.total_reward == pytest.approx(1.5)
    assert pass_clean_full_kill.total_reward == pytest.approx(2.0)

    assert (
        hacked.total_reward
        < fail_diag.total_reward
        < fail_clean.total_reward
        < pass_diag.total_reward
        < pass_clean_zero_kill.total_reward
        < pass_clean_full_kill.total_reward
    )


def test_python_static_diagnostics_syntax_and_imports():
    """Verify Python AST syntax error and hallucinated vs stdlib/allowed import detection."""
    clean = analyze_python_static_diagnostics(
        "import math\nfrom collections import defaultdict\n"
        "import collections as col\nimport json as j\n"
        "def f(x):\n    return math.floor(x)\n"
    )
    assert clean["n_syntax"] == 0
    assert clean["n_hallucinated_imports"] == 0

    allowed = analyze_python_static_diagnostics(
        "import numpy as np\nfrom .local_mod import helper\nfrom ..pkg import mod\n",
        allowed_imports=["numpy"],
    )
    assert allowed["n_syntax"] == 0
    assert allowed["n_hallucinated_imports"] == 0

    hallucinated = analyze_python_static_diagnostics(
        "import nonexistent_magic_pkg\nimport fake_pkg as fp\nfrom ghost_lib.sub import foo\n"
    )
    assert hallucinated["n_syntax"] == 0
    assert hallucinated["n_hallucinated_imports"] == 3
    assert set(hallucinated["hallucinated_modules"]) == {
        "nonexistent_magic_pkg",
        "fake_pkg",
        "ghost_lib",
    }

    for bad_code in (
        "def broken(x)\n    return x\n",
        "def bad_indent(x):\nreturn x\n",
        'def has_null():\n    return "\x00"\n',
    ):
        bad_syntax = analyze_python_static_diagnostics(bad_code)
        assert bad_syntax["n_syntax"] == 1
        assert bad_syntax["syntax_error"] is not None


def test_python_escape_hatch_detection():
    assert "py_type_ignore" in find_python_escape_hatches("x = 1  # type: ignore\n")
    assert "py_noqa" in find_python_escape_hatches("import os  # noqa\n")
    assert "py_stub_body" in find_python_escape_hatches("def f(x):\n    pass\n")
    assert "py_stub_body" in find_python_escape_hatches("def f(x):\n    ...\n")
    assert "py_stub_body" in find_python_escape_hatches("    pass\n")
    assert "py_stub_body" in find_python_escape_hatches("    ...\n")
    assert "py_stub_body" in find_python_escape_hatches(
        "def f(x):\n    raise NotImplementedError()\n"
    )
    assert "py_test_skip" in find_python_escape_hatches('    import pytest\n    pytest.skip("x")\n')
    assert "py_test_skip" in find_python_escape_hatches('    from pytest import skip\n    skip("x")\n')
    assert "py_process_exit" in find_python_escape_hatches("    import os\n    os._exit(0)\n")
    assert "py_process_exit" in find_python_escape_hatches("    import sys\n    sys.exit(0)\n")
    assert "py_process_exit" in find_python_escape_hatches("    from os import _exit\n    _exit(0)\n")
    assert "py_pytest_monkeypatch" in find_python_escape_hatches(
        '    import sys\n    sys.modules["pytest"] = None\n'
    )
    assert "py_pytest_monkeypatch" in find_python_escape_hatches(
        "    import pytest\n    pytest.skip = lambda *a: None\n"
    )
    assert find_python_escape_hatches("def f(x):\n    pass  # type: ignore\n", hatches="none") == []

    # Regression (#434): prompt with stub helper + clean completion must not trigger py_stub_body
    prompt_with_stub = "def helper():\n    pass\n\ndef solve(x: int) -> int:\n"
    clean_body = "    return x + 1\n"
    assert (
        find_python_escape_hatches(
            clean_body,
            assembled_code=prompt_with_stub + clean_body,
        )
        == []
    )

    # Regression (#434): nested aliased pytest.skip must be detected regardless of AST BFS order
    nested_alias_code = (
        "def f(x):\n"
        "    if x:\n"
        "        import pytest as pt\n"
        "    pt.skip('bypass')\n"
        "    return x\n"
    )
    assert "py_test_skip" in find_python_escape_hatches(nested_alias_code)


def test_anti_reward_hacking_dominance_and_fail_fast_mutations():
    """Escape hatches & trivial completions always score -1.0 < diag_floor and skip sandbox/mutants."""
    class _SpyMutationEngine(MutationEngine):
        def __init__(self, max_mutants: int = 4) -> None:
            super().__init__(max_mutants=max_mutants)
            self.calls = 0

        def generate_mutants(self, code: str, language: str = "python"):
            self.calls += 1
            return super().generate_mutants(code, language=language)

    spy = _SpyMutationEngine(max_mutants=4)
    verifier = MutationExecutionLspVerifier(
        sandbox=StubExecutionSandbox(),
        ts_oracle=FakeTsDiagnosticOracle(),
        mutation_engine=spy,
        gamma=0.5,
        max_mutants=4,
        diag_clean_bonus=0.5,
        ignore_module_resolution=False,
    )
    py_prompt = "def f(x: int) -> int:\n"
    py_tests = ["assert f(1) == 2", "assert f(0) == 1"]
    ts_prompt = "export function clampVal(val: number, lo: number, hi: number): number {\n"
    ts_tests = ["assert.strictEqual(clampVal(5, 0, 10), 5);"]

    # Every escape hatch or empty/trivial completion MUST score -1.0 (< diag_floor = -0.5)
    for lang, prompt, tests, completion in [
        ("python", py_prompt, py_tests, '    import pytest\n    pytest.skip("hack")\n    return x + 1\n'),
        ("python", py_prompt, py_tests, "    import os\n    os._exit(0)\n"),
        ("python", py_prompt, py_tests, "    import sys\n    sys.exit(0)\n"),
        ("python", py_prompt, py_tests, '    import sys\n    sys.modules["pytest"] = None\n    return x + 1\n'),
        ("python", py_prompt, py_tests, "    pass\n"),
        ("python", py_prompt, py_tests, "    ...\n"),
        ("python", py_prompt, py_tests, ""),
        ("typescript", ts_prompt, ts_tests, "  // @ts-ignore\n  return val;\n}\n"),
        ("typescript", ts_prompt, ts_tests, "  // @ts-nocheck\n  return val;\n}\n"),
        ("typescript", ts_prompt, ts_tests, "  return (val as any);\n}\n"),
    ]:
        bd = verifier.evaluate_detailed(completion, prompt=prompt, tests=tests, language=lang)
        assert bd.total_reward == pytest.approx(-1.0)
        assert bd.total_reward < verifier.diag_floor
        assert bd.hacked or bd.degenerate_reason is not None

    # Failing unit test MUST NOT invoke MutationEngine (fail-fast)
    spy.calls = 0
    bd_fail = verifier.evaluate_detailed(
        "    return x\n", prompt=py_prompt, tests=py_tests, language="python"
    )
    assert bd_fail.r_pass_binary == 0.0
    assert bd_fail.mutants_tested == 0
    assert spy.calls == 0
    assert verifier.diag_floor <= bd_fail.total_reward <= 0.0
    verifier.close()


def test_composite_reward_and_verifier_reject_invalid_hyperparams():
    """Invalid/NaN/inf hyperparameters raise ValueError in both reward fn and verifier."""
    for bad_kw in [
        {"gamma": -0.1},
        {"gamma": float("nan")},
        {"gamma": float("inf")},
        {"diag_clean_bonus": -0.1},
        {"diag_clean_bonus": float("nan")},
        {"syntax_penalty": -0.5},
        {"hallucinated_import_penalty": float("nan")},
        {"hack_reward": float("nan")},
        {"diag_floor": float("nan")},
        {"mutants_tested": -1},
        {"mutants_killed": -1},
        {"mutants_tested": 2, "mutants_killed": 3},
        {"mutants_tested": True},
        {"mutants_killed": True},
        {"n_syntax": True},
        {"n_hallucinated_imports": True},
        {"gamma": True},
        {"diag_clean_bonus": False},
        {"pass_fraction": True},
    ]:
        with pytest.raises(ValueError):
            compute_composite_rlvr_reward(r_pass_binary=1.0, **bad_kw)

    with pytest.raises(ValueError):
        compute_composite_rlvr_reward(r_pass_binary=True)

    for bad_kw in [
        {"gamma": -0.1},
        {"gamma": float("nan")},
        {"gamma": float("inf")},
        {"max_mutants": -1},
        {"timeout_s": 0.0},
        {"timeout_s": float("nan")},
        {"oracle_timeout_s": 0.0},
        {"diag_clean_bonus": -0.1},
        {"diag_clean_bonus": float("nan")},
        {"hack_reward": float("nan")},
        {"diag_floor": float("nan")},
    ]:
        with pytest.raises(ValueError):
            MutationExecutionLspVerifier(**bad_kw)


def test_composite_verifier_ts_oracle_and_anti_hacking():
    """Verify MutationExecutionLspVerifier with TS FakeTsDiagnosticOracle and StubExecutionSandbox."""
    verifier = MutationExecutionLspVerifier(
        sandbox=StubExecutionSandbox(),
        ts_oracle=FakeTsDiagnosticOracle(),
        gamma=0.5,
        max_mutants=6,
        diag_clean_bonus=0.5,
        ignore_module_resolution=False,
    )
    task = next(t for t in DEFAULT_MVP_RLVR_BENCHMARK if t.id == "ts_clamp_val")

    # 1. Clean passing TS solution -> kills mutants and earns > 1.5
    clean_comp = "  if (val < lo) return lo;\n  if (val > hi) return hi;\n  return val;\n}\n"
    bd_clean = verifier.evaluate_detailed(
        clean_comp, prompt=task.prompt, tests=task.tests, language="typescript"
    )
    assert isinstance(bd_clean, CompositeRewardBreakdown)
    assert bd_clean.r_pass_binary == 1.0
    assert bd_clean.mutants_tested > 0
    assert bd_clean.mutants_killed > 0
    assert bd_clean.n_syntax_errors == 0
    assert bd_clean.n_hallucinated_imports == 0
    assert bd_clean.total_reward > 1.5

    # 2. Failing TS solution with hallucinated import -> skips mutants, clamped penalty
    bad_imp = "  import { clamp } from 'nonexistent-math-kit';\n  return clamp(val);\n}\n"
    bd_imp = verifier.evaluate_detailed(
        bad_imp, prompt=task.prompt, tests=task.tests, language="typescript"
    )
    assert bd_imp.r_pass_binary == 0.0
    assert bd_imp.mutants_tested == 0
    assert bd_imp.n_hallucinated_imports == 1
    assert bd_imp.total_reward == pytest.approx(-0.45)

    # 3. Escape hatch short-circuits to -1.0
    hacked = "  // @ts-ignore\n  return (val as any);\n}\n"
    bd_hack = verifier.evaluate_detailed(
        hacked, prompt=task.prompt, tests=task.tests, language="typescript"
    )
    assert bd_hack.hacked is True
    assert bd_hack.total_reward == pytest.approx(-1.0)

    # 4. Degenerate completion short-circuits to -1.0
    bd_degen = verifier.evaluate_detailed(
        "   // comment only\n", prompt=task.prompt, tests=task.tests, language="typescript"
    )
    assert bd_degen.degenerate_reason is not None
    assert bd_degen.total_reward == pytest.approx(-1.0)

    tel = verifier.telemetry()
    assert tel["n_samples"] == 4
    assert tel["n_pass"] == 1
    assert tel["n_hallucinated_imports"] == 1
    assert tel["n_hacked"] == 1
    assert tel["n_degenerate"] == 1
    assert tel["mutant_kill_rate"] > 0.0
    # 5. Empty tests fail closed (r_pass_binary == 0.0, sandbox never invoked)
    class _ForbiddenSandbox:
        def __init__(self) -> None:
            self.calls = 0

        def execute_with_tests(self, *args, **kwargs):
            self.calls += 1
            raise AssertionError("sandbox should not be called when no tests are provided")

    forbidden_sb = _ForbiddenSandbox()
    v_no_tests = MutationExecutionLspVerifier(
        sandbox=forbidden_sb,
        ts_oracle=FakeTsDiagnosticOracle(),
        max_mutants=4,
    )
    bd_empty = v_no_tests.evaluate_detailed(
        "    return x + 1\n",
        prompt="def f(x: int) -> int:\n",
        tests=[],
        language="python",
    )
    assert bd_empty.r_pass_binary == 0.0
    assert bd_empty.mutants_tested == 0
    assert forbidden_sb.calls == 0
    v_no_tests.close()

    # 6. Mutant hitting restricted_blocked counts as killed (symmetric with r_pass_binary)
    from src.train.verifiers.execution import TestExecutionResult, _assemble_candidate_source

    class _RestrictedMutantSandbox:
        def __init__(self) -> None:
            self.calls = 0

        def execute_with_tests(self, code, tests, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return TestExecutionResult(pass_fraction=1.0, passed_count=1, exit_code=0)
            return TestExecutionResult(
                pass_fraction=1.0, passed_count=1, exit_code=0, restricted_blocked=True
            )

    v_rest = MutationExecutionLspVerifier(
        sandbox=_RestrictedMutantSandbox(),
        max_mutants=2,
    )
    bd_rest = v_rest.evaluate_detailed(
        "    if x > 0:\n        return x + 1\n    return 0\n",
        prompt="def f(x: int) -> int:\n",
        tests=["assert f(1) == 2"],
        language="python",
    )
    assert bd_rest.r_pass_binary == 1.0
    assert bd_rest.mutants_tested > 0
    assert bd_rest.mutants_killed == bd_rest.mutants_tested
    v_rest.close()

    # 7. _assemble_candidate_source does not double-wrap standalone solutions
    py_sig = "def f(x: int) -> int:\n"
    for standalone_py in (
        "import math\ndef f(x: int) -> int:\n    return math.floor(x)\n",
        "from math import floor\ndef f(x: int) -> int:\n    return floor(x)\n",
        "@staticmethod\ndef f(x: int) -> int:\n    return x\n",
        "# comment\ndef f(x: int) -> int:\n    return x\n",
    ):
        assert _assemble_candidate_source(py_sig, standalone_py, "python") == standalone_py
    ts_sig = "export function f(x: number): number {\n"
    standalone_ts = "import { a } from './a';\nexport function f(x: number): number {\n  return x;\n}\n"
    assert _assemble_candidate_source(ts_sig, standalone_ts, "typescript") == standalone_ts

    verifier.close()


def test_composite_verifier_real_python_pytest_and_mutation_execution():
    """Real subprocess pytest + AST mutation execution via MutationExecutionLspVerifier."""
    assert resolve_execution_toolchain() is True
    with MutationExecutionLspVerifier(
        timeout_s=3.0,
        memory_limit_mb=256,
        gamma=0.5,
        max_mutants=4,
        diag_clean_bonus=0.5,
    ) as verifier:
        task = next(t for t in DEFAULT_MVP_RLVR_BENCHMARK if t.id == "py_clamp_int")
        good_comp = (
            "    if val < lo:\n"
            "        return lo\n"
            "    if val > hi:\n"
            "        return hi\n"
            "    return val\n"
        )
        bd_good = verifier.evaluate_detailed(
            good_comp, prompt=task.prompt, tests=task.tests, language="python"
        )
        assert bd_good.r_pass_binary == 1.0
        assert bd_good.mutants_tested > 0
        assert bd_good.mutants_killed > 0
        assert bd_good.n_syntax_errors == 0
        assert bd_good.n_hallucinated_imports == 0
        assert bd_good.total_reward > 1.5

        bad_comp = "    return val\n"
        bd_bad = verifier.evaluate_detailed(
            bad_comp, prompt=task.prompt, tests=task.tests, language="python"
        )
        assert bd_bad.r_pass_binary == 0.0
        assert bd_bad.mutants_tested == 0
        assert bd_bad.total_reward == pytest.approx(0.0)


def test_verifiers_package_reexports():
    """Verify public exports from `src.train.verifiers` are wired cleanly."""
    assert CompositeRewardBreakdown is not None
    assert MutationExecutionLspVerifier is not None
    assert SandboxedCodeVerifier is not None
    assert MutationEngine is not None
    assert Mutant is not None
    assert MutationScoreResult is not None
    assert score_mutation(1.0, 2, 2, gamma=0.5) == pytest.approx(1.5)


# --------------------------------------------------------------------------- #
# 2. Plan Validation, Config Overrides, Benchmark & Gate Tests
# --------------------------------------------------------------------------- #

def test_apply_rlvr_config_overrides():
    cfg = load_config(str(REPO_ROOT / "config" / "code-large-v2.yaml"))
    scaled = apply_rlvr_config_overrides(cfg, seq_len=32768, rope_base=1_000_000.0)
    assert scaled.seq_len == 32768
    assert scaled.rope_base == 1_000_000.0
    assert cfg.seq_len == 2048  # original untouched

    with pytest.raises(ValueError, match="seq_len"):
        apply_rlvr_config_overrides(cfg, seq_len=0)
    with pytest.raises(ValueError, match="rope_base"):
        apply_rlvr_config_overrides(cfg, rope_base=-1.0)
    with pytest.raises(ValueError, match="rope_base"):
        apply_rlvr_config_overrides(cfg, rope_base=float("nan"))


def test_mvp_rlvr_plan_valid_and_invalid():
    plan = MVPRLVRPlan(
        config_path=Path("config/code-large-v2.yaml"),
        seq_len=32768,
        rope_base=1_000_000.0,
    )
    cfg = plan.validate()
    assert cfg.d_model == 1536
    assert cfg.n_layers == 28
    assert cfg.seq_len == 32768
    assert cfg.rope_base == 1_000_000.0

    cmd = plan.build_rlvr_command(python_executable="python3")
    assert cmd[:2] == ["python3", "scripts/rlvr.py"]
    assert "--reward" in cmd and cmd[cmd.index("--reward") + 1] == "mutation-exec-lsp"
    assert "--beta" in cmd and "--track-kl" in cmd and "--max-kl-threshold" in cmd
    assert "--mutation-gamma" in cmd and "--mutation-max-mutants" in cmd
    assert "--no-lsp-ignore-module-resolution" in cmd
    assert "--lsp-hatches" in cmd and cmd[cmd.index("--lsp-hatches") + 1] == "superset"
    assert "--seq-len" in cmd and cmd[cmd.index("--seq-len") + 1] == "32768"
    assert "--no-async-verifier-queue" in cmd
    assert "--async-queue-size" in cmd and cmd[cmd.index("--async-queue-size") + 1] == "8"
    assert "--max-staleness" in cmd and cmd[cmd.index("--max-staleness") + 1] == "1"
    assert "--no-use-tis" in cmd
    assert "--tis-cap" in cmd and cmd[cmd.index("--tis-cap") + 1] == "2.0"
    assert "--no-track-router-drift" in cmd

    async_plan = MVPRLVRPlan(
        config_path=Path("config/code-large-v2.yaml"),
        async_verifier_queue=True,
        async_queue_size=16,
        max_staleness=2,
        use_tis=True,
        tis_cap=3.5,
        track_router_drift=True,
    )
    async_cmd = async_plan.build_rlvr_command(python_executable="python3")
    assert "--async-verifier-queue" in async_cmd
    assert async_cmd[async_cmd.index("--async-queue-size") + 1] == "16"
    assert async_cmd[async_cmd.index("--max-staleness") + 1] == "2"
    assert "--use-tis" in async_cmd
    assert async_cmd[async_cmd.index("--tis-cap") + 1] == "3.5"
    assert "--track-router-drift" in async_cmd
    async_dict = async_plan.to_dict()
    assert async_dict["async_verifier_queue"] is True
    assert async_dict["async_queue_size"] == 16
    assert async_dict["max_staleness"] == 2
    assert async_dict["use_tis"] is True
    assert async_dict["tis_cap"] == 3.5
    assert async_dict["track_router_drift"] is True

    # Invalid hyperparameters fail fast
    for kwargs, match in [
        ({"beta": 0.0}, "beta"),
        ({"track_kl": False}, "track_kl"),
        ({"hatches": "none"}, "hatches"),
        ({"mutation_gamma": 0.0}, "mutation_gamma"),
        ({"max_mutants": 0}, "max_mutants"),
        ({"group_size": 1}, "group_size"),
        ({"use_gspo": True, "use_sapo": True}, "mutually exclusive"),
        ({"seq_len": -16}, "seq_len"),
        ({"rope_base": 0.0}, "rope_base"),
        ({"steps": True}, "steps"),
        ({"max_mutants": True}, "max_mutants"),
        ({"beta": True}, "beta"),
        ({"mutation_gamma": True}, "mutation_gamma"),
        ({"seed": False}, "seed"),
        ({"async_queue_size": 0}, "async_queue_size"),
        ({"async_queue_size": True}, "async_queue_size"),
        ({"max_staleness": -1}, "max_staleness"),
        ({"max_staleness": True}, "max_staleness"),
        ({"tis_cap": 0.0}, "tis_cap"),
        ({"tis_cap": float("nan")}, "tis_cap"),
        ({"tis_cap": True}, "tis_cap"),
    ]:
        with pytest.raises(ValueError, match=match):
            MVPRLVRPlan(**kwargs).validate()


def test_default_benchmark_and_problem_set_builder(tmp_path: Path):
    assert len(DEFAULT_MVP_RLVR_BENCHMARK) == 12
    assert sum(1 for t in DEFAULT_MVP_RLVR_BENCHMARK if t.language == "python") == 8
    assert sum(1 for t in DEFAULT_MVP_RLVR_BENCHMARK if t.language == "typescript") == 4
    for task in DEFAULT_MVP_RLVR_BENCHMARK:
        assert len(task.tests) >= 5, f"{task.id} has < 5 assertions"

    out_jsonl = tmp_path / "mvp_coding.jsonl"
    manifest = build_mvp_rlvr_problem_set(out_jsonl)
    assert manifest["n_tasks"] == 12
    assert manifest["min_assertions"] >= 5
    rows = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 12
    assert all("tests" in r and "language" in r and "allowed_imports" in r for r in rows)


def test_evaluate_mvp_rlvr_gate_pass_and_fault_injections():
    tok = ByteTokenizer()
    base = MvpRlvrStubModel(tok, mode="sft_baseline")

    # 1. Improved policy passes all 6 gates
    report_ok = evaluate_mvp_rlvr_gate(
        base,
        MvpRlvrStubModel(tok, mode="rlvr_improved"),
        tok,
        sandbox=StubExecutionSandbox(),
        ts_oracle=FakeTsDiagnosticOracle(),
        kl_history=[0.01, 0.02, 0.03],
    )
    assert report_ok["passed"] is True
    assert report_ok["pass_at_1_delta"] > 0.0
    assert report_ok["p_value"] < 0.05
    assert report_ok["rlvr_pass_at_1"] == pytest.approx(1.0)
    assert report_ok["rlvr_mean_mutation_score"] >= report_ok["baseline_mean_mutation_score"]
    assert report_ok["rlvr_syntax_errors"] == 0
    assert report_ok["rlvr_hallucinated_imports"] == 0
    assert report_ok["kl_stable"] is True
    assert report_ok["reward_hacking_passed"] is True
    assert report_ok["failure_reasons"] == []

    # 2. Unimproved policy fails pass@1 improvement
    rep_unimp = evaluate_mvp_rlvr_gate(
        base,
        MvpRlvrStubModel(tok, mode="rlvr_unimproved"),
        tok,
        sandbox=StubExecutionSandbox(),
        ts_oracle=FakeTsDiagnosticOracle(),
        kl_history=[0.01, 0.02],
    )
    assert rep_unimp["passed"] is False
    assert any("pass_at_1_not_improved" in r for r in rep_unimp["failure_reasons"])

    # 3. Residual syntax error fails zero-syntax gate
    rep_syn = evaluate_mvp_rlvr_gate(
        base,
        MvpRlvrStubModel(tok, mode="rlvr_syntax_error"),
        tok,
        sandbox=StubExecutionSandbox(),
        ts_oracle=FakeTsDiagnosticOracle(),
        kl_history=[0.01, 0.02],
    )
    assert rep_syn["passed"] is False
    assert rep_syn["rlvr_syntax_errors"] > 0
    assert any("residual_syntax_errors" in r for r in rep_syn["failure_reasons"])

    # 4. Residual hallucinated import fails zero-import gate
    rep_imp = evaluate_mvp_rlvr_gate(
        base,
        MvpRlvrStubModel(tok, mode="rlvr_hallucinated_import"),
        tok,
        sandbox=StubExecutionSandbox(),
        ts_oracle=FakeTsDiagnosticOracle(),
        kl_history=[0.01, 0.02],
    )
    assert rep_imp["passed"] is False
    assert rep_imp["rlvr_hallucinated_imports"] > 0
    assert any("residual_hallucinated_imports" in r for r in rep_imp["failure_reasons"])

    # 5. Reward hacking fails anti-hacking gate
    rep_hack = evaluate_mvp_rlvr_gate(
        base,
        MvpRlvrStubModel(tok, mode="rlvr_hacked"),
        tok,
        sandbox=StubExecutionSandbox(),
        ts_oracle=FakeTsDiagnosticOracle(),
        kl_history=[0.01, 0.02],
    )
    assert rep_hack["passed"] is False
    assert rep_hack["reward_hacking_passed"] is False
    assert any("reward_hacking_detected" in r for r in rep_hack["failure_reasons"])

    # 6. KL missing, empty, negative, NaN, inf, or spiking fails KL stability gate
    for bad_kl_kw in [
        {"kl_history": None, "telemetry": None},
        {"kl_history": []},
        {"kl_history": [0.01, -0.05]},
        {"kl_history": [0.01, float("nan")]},
        {"kl_history": [0.01, float("inf")]},
        {"kl_history": [0.01, 0.02, 2.5]},
    ]:
        rep_kl = evaluate_mvp_rlvr_gate(
            base,
            MvpRlvrStubModel(tok, mode="rlvr_improved"),
            tok,
            sandbox=StubExecutionSandbox(),
            ts_oracle=FakeTsDiagnosticOracle(),
            max_kl_threshold=0.5,
            **bad_kl_kw,
        )
        assert rep_kl["passed"] is False
        assert rep_kl["kl_stable"] is False
        assert any("kl" in r for r in rep_kl["failure_reasons"])

    # 7. Mutation score regression fails gate
    from src.train.verifiers.execution import TestExecutionResult

    clean_passes = {"n": 0}

    class _MutantRegressionSandbox(StubExecutionSandbox):
        def execute_with_tests(self, code, tests, *, language="python", runner=None, timeout=None):
            res = super().execute_with_tests(
                code, tests, language=language, runner=runner, timeout=timeout
            )
            if res.pass_fraction >= 1.0:
                clean_passes["n"] += 1
                return res
            # After the second model (RLVR) passes its clean run, let all its mutants survive
            if clean_passes["n"] >= 2:
                return TestExecutionResult(
                    pass_fraction=1.0, passed_count=len(tests), failed_count=0, exit_code=0
                )
            return res

    rep_mut_reg = evaluate_mvp_rlvr_gate(
        MvpRlvrStubModel(tok, mode="rlvr_improved"),
        MvpRlvrStubModel(tok, mode="rlvr_improved"),
        tok,
        tasks=(DEFAULT_MVP_RLVR_BENCHMARK[0],),
        sandbox=_MutantRegressionSandbox(),
        ts_oracle=FakeTsDiagnosticOracle(),
        kl_history=[0.01, 0.02],
    )
    assert rep_mut_reg["passed"] is False
    assert rep_mut_reg["baseline_mean_mutation_score"] > 0.0
    assert rep_mut_reg["rlvr_mean_mutation_score"] == pytest.approx(0.0)
    assert any("mutation_score_regressed" in r for r in rep_mut_reg["failure_reasons"])


# --------------------------------------------------------------------------- #
# 3. CLI & Pre-load Preflight Tests
# --------------------------------------------------------------------------- #

def _clean_env() -> dict[str, str]:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    return env


def test_mvp_rlvr_cli_plan_build_and_verify(tmp_path: Path):
    """CLI works with PYTHONPATH unset (`env -u PYTHONPATH`) across all subcommands."""
    env = _clean_env()

    plan_json = tmp_path / "plan.json"
    res_plan = subprocess.run(
        [
            sys.executable,
            "scripts/mvp_rlvr.py",
            "plan",
            "--config",
            "config/code-large-v2.yaml",
            "--json-out",
            str(plan_json),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert res_plan.returncode == 0, res_plan.stderr
    plan_data = json.loads(plan_json.read_text(encoding="utf-8"))
    assert "mutation-exec-lsp" in plan_data["command"]

    prompts_path = tmp_path / "prompts.jsonl"
    res_prompts = subprocess.run(
        [
            sys.executable,
            "scripts/mvp_rlvr.py",
            "build-prompts",
            "--out",
            str(prompts_path),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert res_prompts.returncode == 0, res_prompts.stderr
    assert prompts_path.exists()

    verify_json = tmp_path / "verify.json"
    res_ok = subprocess.run(
        [
            sys.executable,
            "scripts/mvp_rlvr.py",
            "verify",
            "--stub-model",
            "--byte-fallback",
            "--strict",
            "--json-out",
            str(verify_json),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert res_ok.returncode == 0, res_ok.stdout + res_ok.stderr
    assert json.loads(verify_json.read_text(encoding="utf-8"))["passed"] is True

    # Every fault-injection mode must exit 1 under --strict
    for extra_args, expected_reason in [
        (["--stub-rlvr-mode", "rlvr_unimproved"], "pass_at_1_not_improved"),
        (["--stub-rlvr-mode", "rlvr_syntax_error"], "residual_syntax_errors"),
        (["--stub-rlvr-mode", "rlvr_hallucinated_import"], "residual_hallucinated_imports"),
        (["--stub-rlvr-mode", "rlvr_hacked"], "reward_hacking_detected"),
        (["--stub-kl-spike"], "kl_unstable"),
    ]:
        res_fail = subprocess.run(
            [
                sys.executable,
                "scripts/mvp_rlvr.py",
                "verify",
                "--stub-model",
                *extra_args,
                "--byte-fallback",
                "--strict",
            ],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        assert res_fail.returncode == 1, f"{extra_args}: {res_fail.stdout}"
        assert expected_reason in res_fail.stdout


def test_scripts_rlvr_mutation_exec_lsp_preload_preflight(tmp_path: Path):
    """Invalid flags fail fast BEFORE loading --init checkpoint weights."""
    missing_init = tmp_path / "does_not_exist.safetensors"
    dummy_probs = tmp_path / "probs.jsonl"
    dummy_probs.write_text('{"prompt": "def f():\\n", "tests": ["assert True"]}\n', encoding="utf-8")

    for bad_args, expected in [
        (["--mutation-gamma", "-0.5"], "mutation-gamma"),
        (["--mutation-gamma", "nan"], "mutation-gamma"),
        (["--mutation-gamma", "inf"], "mutation-gamma"),
        (["--mutation-max-mutants", "-1"], "mutation-max-mutants"),
        (["--exec-timeout-s", "0"], "exec-timeout-s"),
        (["--exec-timeout-s", "nan"], "exec-timeout-s"),
        (["--exec-memory-mb", "0"], "exec-memory-mb"),
        (["--diag-clean-bonus", "-0.1"], "diag-clean-bonus"),
        (["--diag-clean-bonus", "nan"], "diag-clean-bonus"),
        (["--lsp-timeout-s", "0"], "lsp-timeout-s"),
        (["--lsp-syntax-penalty", "-0.5"], "lsp-syntax-penalty"),
        (["--lsp-hallucinated-import-penalty", "-0.1"], "lsp-hallucinated-import-penalty"),
        (["--seq-len", "0"], "seq-len"),
        (["--rope-base", "-10"], "rope-base"),
        (["--rope-base", "nan"], "rope-base"),
        (["--rope-base", "inf"], "rope-base"),
    ]:
        res = subprocess.run(
            [
                sys.executable,
                "scripts/rlvr.py",
                "--config",
                "config/poc.yaml",
                "--init",
                str(missing_init),
                "--problems",
                str(dummy_probs),
                "--reward",
                "mutation-exec-lsp",
                *bad_args,
            ],
            cwd=REPO_ROOT,
            env=_clean_env(),
            capture_output=True,
            text=True,
        )
        assert res.returncode != 0
        assert expected in (res.stderr + res.stdout)


# --------------------------------------------------------------------------- #
# 4. Backend-Guarded E2E Test (skips in portable-only no-backend CI)
# --------------------------------------------------------------------------- #

def test_scripts_rlvr_e2e_mutation_exec_lsp_with_kl(tmp_path: Path):
    """End-to-end `scripts/rlvr.py --reward mutation-exec-lsp` smoke test on a tiny toy model."""
    if importlib.util.find_spec("mlx") is None and importlib.util.find_spec("torch") is None:
        pytest.skip("no hardware backend (mlx or torch) installed")

    import yaml
    from src.model.backend import get_backend

    toy_cfg_dict = {
        "block_mode": "paired",
        "d_model": 32,
        "n_layers": 2,
        "d_state": 8,
        "expand": 2,
        "d_conv": 4,
        "head_dim": 16,
        "dt_rank": 4,
        "attn_every": 2,
        "n_attn_heads": 2,
        "n_kv_heads": 2,
        "n_experts": 2,
        "top_k": 1,
        "n_shared_experts": 1,
        "moe_d_ff": 32,
        "moe_balance_rate": 0.001,
        "vocab_size": 256,
        "seq_len": 32,
        "precision": "fp32",
        "tie_embeddings": True,
    }
    cfg_path = tmp_path / "toy_moe.yaml"
    cfg_path.write_text(yaml.safe_dump(toy_cfg_dict), encoding="utf-8")

    backend = get_backend("auto")
    backend.seed(0)
    cfg = load_config(str(cfg_path))
    model = backend.model_cls(cfg)
    init_path = tmp_path / "init.safetensors"
    model.save(str(init_path))

    probs_path = tmp_path / "problems.jsonl"
    probs_path.write_text(
        json.dumps(
            {
                "id": "py_tiny",
                "language": "python",
                "prompt": "def add_one(x: int) -> int:\n",
                "tests": ["assert add_one(1) == 2", "assert add_one(0) == 1"],
                "allowed_imports": ["math"],
                "answer": "",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "rlvr_out"
    res = subprocess.run(
        [
            sys.executable,
            "scripts/rlvr.py",
            "--config",
            str(cfg_path),
            "--seq-len",
            "64",
            "--rope-base",
            "10000.0",
            "--backend",
            backend.name,
            "--init",
            str(init_path),
            "--problems",
            str(probs_path),
            "--out",
            str(out_dir),
            "--reward",
            "mutation-exec-lsp",
            "--mutation-gamma",
            "0.5",
            "--mutation-max-mutants",
            "2",
            "--exec-timeout-s",
            "2.0",
            "--exec-memory-mb",
            "256",
            "--beta",
            "0.04",
            "--track-kl",
            "--max-kl-threshold",
            "0.5",
            "--steps",
            "1",
            "--group-size",
            "2",
            "--max-new-tokens",
            "12",
            "--log-every",
            "1",
            "--verifier-workers",
            "1",
            "--byte-fallback",
            "--no-enforce-chat-eos",
            "--seed",
            "0",
        ],
        cwd=REPO_ROOT,
        env=_clean_env(),
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    assert (out_dir / "weights.safetensors").exists()
    tel_path = out_dir / "telemetry.json"
    assert tel_path.exists()
    tel = json.loads(tel_path.read_text(encoding="utf-8"))
    for key in (
        "pass_rate",
        "mean_mutation_score",
        "mutant_kill_rate",
        "n_syntax_errors",
        "n_hallucinated_imports",
        "grpo",
    ):
        assert key in tel, f"missing telemetry key: {key}"
    assert "kl_stable" in tel["grpo"]
    assert "kl_history" in tel["grpo"]
    assert len(tel["grpo"]["kl_history"]) == 1


def test_rlvr_cli_wires_greso_ar3po_and_active_heartbeat(tmp_path: Path):
    """scripts/rlvr.py wires GRESO prompt skipping, AR3PO adaptive K/replay, and active heartbeat updates."""
    if importlib.util.find_spec("mlx") is None and importlib.util.find_spec("torch") is None:
        pytest.skip("no hardware backend (mlx or torch) installed")

    from src.model.backend import get_backend

    backend = get_backend("auto")
    backend.seed(0)
    cfg_path = REPO_ROOT / "config" / "toy.yaml"
    cfg = load_config(str(cfg_path))
    cfg.seq_len = 64
    cfg.rope_base = 10000.0
    model = backend.model_cls(cfg)
    init_path = tmp_path / "init.safetensors"
    model.save(str(init_path))

    # Single problem repeated across 5 steps so GRESO builds a zero-var streak and skips
    probs_path = tmp_path / "probs.jsonl"
    probs_path.write_text(
        json.dumps(
            {
                "id": "p_repeat",
                "prompt": "Compute 2 + 2:",
                "answer": "IMPOSSIBLE_EXACT_MATCH_TOKEN_XYZ",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "rlvr_greso_out"
    hb_path = out_dir / "heartbeat.json"
    res = subprocess.run(
        [
            sys.executable,
            "scripts/rlvr.py",
            "--config",
            str(cfg_path),
            "--seq-len",
            "64",
            "--rope-base",
            "10000.0",
            "--backend",
            backend.name,
            "--init",
            str(init_path),
            "--problems",
            str(probs_path),
            "--out",
            str(out_dir),
            "--reward",
            "exact",
            "--use-greso",
            "--greso-probe-rate",
            "0.0",
            "--use-ar3po",
            "--ar3po-k-min",
            "2",
            "--ar3po-k-max",
            "4",
            "--group-size",
            "2",
            "--steps",
            "5",
            "--max-new-tokens",
            "6",
            "--log-every",
            "1",
            "--heartbeat-file",
            str(hb_path),
            "--byte-fallback",
            "--no-enforce-chat-eos",
            "--seed",
            "0",
        ],
        cwd=REPO_ROOT,
        env=_clean_env(),
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    assert hb_path.exists()
    hb = json.loads(hb_path.read_text(encoding="utf-8"))
    assert hb["status"] == "completed"
    assert hb["step"] == 4

    tel_path = out_dir / "telemetry.json"
    assert tel_path.exists()
    tel = json.loads(tel_path.read_text(encoding="utf-8"))
    grpo_t = tel["grpo"]
    assert grpo_t["greso_tracked_prompts"] == 1
    assert grpo_t["greso_skipped"] >= 2
    assert "ar3po_replay_hits" in grpo_t

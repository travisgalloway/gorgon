"""#497 -- CI-safe unit tests for RLCSF-style content-hashed diagnostic-delta
process rewards, anti-reward-hacking edit-safety guards, CLI compiler diagnostic
parsers (`execute_bash`), and `LspVerifier.step_reward` / `step_reward_from_cli`.

Pure stdlib/numpy tests — zero live `tsserver`, `tsc`, `cargo`, `ruff`, or
`opengrep` binaries required.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.lsp.cli_diagnostics import (
    CLI_DIAGNOSTIC_COMMANDS,
    format_execute_bash_observation,
    parse_cargo_check_output,
    parse_cli_diagnostics,
    parse_pytest_output,
    parse_ruff_output,
    parse_tsc_cli_output,
)
from src.lsp.diagnostics import Diagnostic
from src.lsp.process_reward import (
    DiagnosticEntry,
    DiagnosticSnapshot,
    ProcessRewardConfig,
    SnapshotCache,
    StepProcessReward,
    aggregate_rollout_process_rewards,
    assess_edit_safety,
    build_diagnostic_snapshot,
    compute_diagnostic_delta_reward,
    extract_declared_symbols,
    hash_source_content,
)
from src.train.grpo import execution_gated_reward
from src.train.verifiers import LspVerifier


def _diag(
    code: str = "TS2339",
    *,
    line: int = 1,
    col: int = 1,
    message: str = "Property 'foo' does not exist on type 'Bar'.",
    source: str = "ts",
    severity: int = 1,
) -> Diagnostic:
    return Diagnostic(
        code=code,
        line=line,
        col=col,
        message=message,
        offset=0,
        source=source,
        severity=severity,
    )


class _FakeOracle:
    """Minimal in-memory stand-in for `CompositeOracle`."""

    def __init__(self, diags=None, *, raises: bool = False, sources_active=("ts",)):
        self._diags = [] if diags is None else diags
        self._raises = raises
        self.sources_active = list(sources_active)
        self.calls = []
        self.n_calls = 0
        self.wall_s = 0.0
        self.ts_stats = {"n_calls": 0, "wall_s": 0.0, "n_timeouts": 0, "n_restarts": 0}
        self.opengrep_stats = None
        self.close_count = 0

    def diagnostics(self, source: str):
        self.calls.append(source)
        self.n_calls += 1
        self.wall_s += 0.005
        if self._raises:
            raise RuntimeError("simulated oracle failure")
        return list(self._diags(source)) if callable(self._diags) else list(self._diags)

    def close(self):
        self.close_count += 1


# --------------------------------------------------------------------------- #
# 1. Deterministic Content-Hashed Diagnostic Snapshots & SnapshotCache
# --------------------------------------------------------------------------- #

def test_snapshot_hashes_deterministic_across_line_endings_and_diag_order():
    src_lf = "function add(a: number, b: number): number {\n  return a + b;\n}\n"
    src_crlf = src_lf.replace("\n", "\r\n")

    d1 = _diag("TS2339", line=2, col=10, message="Property 'foo' does not exist.", severity=1)
    d2 = _diag("TS2322", line=2, col=3, message="Type 'string' is not assignable.", severity=1)
    d3 = _diag("OG001", line=1, col=1, message="Avoid `eval`.", source="opengrep", severity=2)

    snap_a = build_diagnostic_snapshot(src_lf, [d1, d2, d3], sources=("ts", "opengrep"))
    snap_b = build_diagnostic_snapshot(src_crlf, [d3, d2, d1], sources=("opengrep", "ts"))

    assert snap_a.content_hash == snap_b.content_hash
    assert snap_a.diagnostics_hash == snap_b.diagnostics_hash
    assert snap_a.bundle_hash == snap_b.bundle_hash
    assert snap_a.entries == snap_b.entries
    assert snap_a.sources == ("opengrep", "ts")
    assert snap_a.error_count == 2
    assert snap_a.warning_count == 1
    assert snap_a.info_count == 0
    assert snap_a.hint_count == 0
    assert snap_a.code_counts == {"OG001": 1, "TS2322": 1, "TS2339": 1}
    assert any(e.symbol == "foo" for e in snap_a.entries)


def test_multifile_content_hash_invariant_to_key_order_and_separators():
    files_a = {"src/b.ts": "export const b = 2;\n", "src/a.ts": "export const a = 1;\r\n"}
    files_b = {"src\\a.ts": "export const a = 1;\n", "src/b.ts": "export const b = 2;\n"}
    assert hash_source_content(files_a) == hash_source_content(files_b)

    files_c = {"src/a.ts": "export const a = 99;\n", "src/b.ts": "export const b = 2;\n"}
    assert hash_source_content(files_a) != hash_source_content(files_c)


def test_snapshot_json_roundtrip():
    snap = build_diagnostic_snapshot(
        "const x: number = 'bad';\n",
        [_diag("TS2322", line=1, col=7, message="Type 'string' is not assignable to 'number'.")],
    )
    encoded = json.dumps(snap.to_dict())
    decoded = DiagnosticSnapshot.from_dict(json.loads(encoded))
    assert decoded == snap


def test_snapshot_cache_lru_eviction_and_accounting():
    cache = SnapshotCache(max_entries=2)
    s1 = build_diagnostic_snapshot("const a = 1;\n", [], sources=("ts",))
    s2 = build_diagnostic_snapshot("const b = 2;\n", [], sources=("ts",))
    s3 = build_diagnostic_snapshot("const c = 3;\n", [], sources=("ts",))

    assert cache.get(s1.content_hash, ("ts",)) is None
    assert cache.misses == 1
    cache.put(s1)
    cache.put(s2)
    # Touch s1 so s2 becomes least-recently-used.
    assert cache.get(s1.content_hash, ("ts",)) == s1
    assert cache.hits == 1

    cache.put(s3)
    assert len(cache) == 2
    assert cache.get(s2.content_hash, ("ts",)) is None  # evicted
    assert cache.get(s1.content_hash, ("ts",)) == s1
    assert cache.get(s3.content_hash, ("ts",)) == s3

    zero_cache = SnapshotCache(max_entries=0)
    zero_cache.put(s1)
    assert len(zero_cache) == 0
    assert zero_cache.get(s1.content_hash, ("ts",)) is None

    # put() normalizes snapshot.sources identically to get()
    unsorted_snap = DiagnosticSnapshot(
        content_hash=s1.content_hash,
        diagnostics_hash=s1.diagnostics_hash,
        bundle_hash=s1.bundle_hash,
        sources=("ts", "opengrep", "ts"),
        entries=s1.entries,
        error_count=0,
        warning_count=0,
        info_count=0,
        hint_count=0,
        code_counts={},
    )
    norm_cache = SnapshotCache(max_entries=4)
    norm_cache.put(unsorted_snap)
    assert norm_cache.get(unsorted_snap.content_hash, ("opengrep", "ts")) == unsorted_snap


# --------------------------------------------------------------------------- #
# 2. Step-Level Diagnostic-Delta Scoring & Rollout Aggregation
# --------------------------------------------------------------------------- #

def test_delta_reward_safe_resolution_and_clean_bonus():
    before = "function add(a: number, b: number): number {\n  return a + missing;\n}\n"
    after = "function add(a: number, b: number): number {\n  return a + b;\n}\n"
    b_snap = build_diagnostic_snapshot(before, [_diag("TS2304", message="Cannot find name 'missing'.")])
    a_snap = build_diagnostic_snapshot(after, [])

    res = compute_diagnostic_delta_reward(before, after, b_snap, a_snap)
    assert res.safety.safe is True
    assert res.capped_by_safety is False
    assert res.is_noop is False
    assert res.error_delta == -1
    assert res.weighted_delta == pytest.approx(-1.0)
    assert res.clean_bonus_applied is True
    # 1.0 * 0.25 + 0.15 clean bonus = 0.40
    assert res.reward == pytest.approx(0.40)
    assert -1.0 <= res.reward <= 1.0


def test_delta_reward_partial_resolution_no_clean_bonus():
    before = "function add(a: number, b: number): number { return x + y; }\n"
    after = "function add(a: number, b: number): number { return a + y; }\n"
    b_snap = build_diagnostic_snapshot(before, [_diag("TS2304", col=1), _diag("TS2304", col=5)])
    a_snap = build_diagnostic_snapshot(after, [_diag("TS2304", col=5)])

    res = compute_diagnostic_delta_reward(before, after, b_snap, a_snap)
    assert res.safety.safe is True
    assert res.clean_bonus_applied is False
    assert res.reward == pytest.approx(0.25)


def test_delta_reward_asymmetric_regression_makes_oscillation_net_negative():
    clean = "function inc(x: number): number { return x + 1; }\n"
    broken = "function inc(x: number): number { return x + nope; }\n"
    clean_snap = build_diagnostic_snapshot(clean, [])
    broken_snap = build_diagnostic_snapshot(broken, [_diag("TS2304")])

    cfg = ProcessRewardConfig(resolve_scale=0.25, regress_scale=0.35, clean_bonus=0.0)
    regress_step = compute_diagnostic_delta_reward(clean, broken, clean_snap, broken_snap, config=cfg)
    fix_step = compute_diagnostic_delta_reward(broken, clean, broken_snap, clean_snap, config=cfg)

    assert regress_step.reward == pytest.approx(-0.35)
    assert fix_step.reward == pytest.approx(0.25)
    assert (regress_step.reward + fix_step.reward) < 0.0


def test_delta_reward_noop_is_exact_zero():
    src = "function inc(x: number): number { return x + 1; }\n"
    snap = build_diagnostic_snapshot(src, [_diag("TS2304")])
    res = compute_diagnostic_delta_reward(src, src.replace("\n", "\r\n"), snap, snap)
    assert res.is_noop is True
    assert res.reward == 0.0
    assert res.error_delta == 0
    assert res.capped_by_safety is False


def test_delta_reward_clamped_to_bounds():
    before = "function f(x: number): number { return a + b + c + d + e + f1; }\n"
    after = "function f(x: number): number { return x + 1; }\n"
    many_diags = [_diag("TS2304", col=i + 1) for i in range(10)]
    b_snap = build_diagnostic_snapshot(before, many_diags)
    a_snap = build_diagnostic_snapshot(after, [])

    up = compute_diagnostic_delta_reward(before, after, b_snap, a_snap)
    down = compute_diagnostic_delta_reward(after, before, a_snap, b_snap)
    assert up.reward == 1.0
    assert down.reward == -1.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"resolve_scale": 0.4, "regress_scale": 0.2},  # regress < resolve
        {"resolve_scale": 0.0},
        {"min_step_reward": 1.0, "max_step_reward": 1.0},
        {"clean_bonus": -0.1},
        {"hatches_mode": "invalid"},
        {"resolve_scale": float("nan")},
    ],
)
def test_process_reward_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        ProcessRewardConfig(**kwargs)


def test_aggregate_rollout_and_execution_gated_reward_composition():
    assert aggregate_rollout_process_rewards([]) == 0.0
    assert aggregate_rollout_process_rewards([0.4, 0.2], mode="mean") == pytest.approx(0.3)
    assert aggregate_rollout_process_rewards([0.8, 0.8], mode="sum", max_total=1.0) == 1.0
    assert aggregate_rollout_process_rewards(
        [0.5, 0.5], gamma=0.5, mode="discounted_sum"
    ) == pytest.approx(0.75)

    proc = aggregate_rollout_process_rewards([0.4, 0.2], mode="mean")
    # Functional execution passed -> process reward contributes positively
    passed = execution_gated_reward(1.0, proc, static_weight=0.2)
    # Functional execution failed -> process reward contribution is strictly zeroed
    failed = execution_gated_reward(0.0, proc, static_weight=0.2)
    assert float(passed) == pytest.approx(1.0 + 0.2 * 0.3)
    assert float(failed) == pytest.approx(0.0)
    assert np.isfinite(passed) and np.isfinite(failed)


# --------------------------------------------------------------------------- #
# 3. Anti-Reward-Hacking Edit Safety Guards
# --------------------------------------------------------------------------- #

def test_safety_rejects_deleting_failing_function():
    before = (
        "export function helper(): number { return 1; }\n"
        "export function compute(x: number): number {\n"
        "  return x + missingVar;\n"
        "}\n"
    )
    after = "export function helper(): number { return 1; }\n"
    b_snap = build_diagnostic_snapshot(before, [_diag("TS2304", message="Cannot find name 'missingVar'.")])
    a_snap = build_diagnostic_snapshot(after, [])

    res = compute_diagnostic_delta_reward(before, after, b_snap, a_snap)
    assert res.safety.safe is False
    assert "compute" in res.safety.deleted_symbols
    assert any(r == "deleted_symbol:compute" for r in res.safety.reasons)
    assert res.capped_by_safety is True
    assert res.reward == -1.0


def test_safety_rejects_commenting_out_failing_function():
    before = (
        "export function helper(): number { return 1; }\n"
        "export function compute(x: number): number { return x + missingVar; }\n"
    )
    after = (
        "export function helper(): number { return 1; }\n"
        "// export function compute(x: number): number { return x + missingVar; }\n"
    )
    b_snap = build_diagnostic_snapshot(before, [_diag("TS2304")])
    a_snap = build_diagnostic_snapshot(after, [])

    res = compute_diagnostic_delta_reward(before, after, b_snap, a_snap)
    assert res.safety.safe is False
    assert "compute" in res.safety.deleted_symbols
    assert res.reward == -1.0


def test_safety_rejects_deleted_caller_anchors():
    before = "const total = calculateTax(price);\nconsole.log(total);\n"
    after = "const total = 0;\nconsole.log(total);\n"
    b_snap = build_diagnostic_snapshot(before, [_diag("TS2304")])
    a_snap = build_diagnostic_snapshot(after, [])

    res = compute_diagnostic_delta_reward(
        before, after, b_snap, a_snap, anchors=("calculateTax",)
    )
    assert res.safety.safe is False
    assert res.safety.deleted_anchors == ("calculateTax",)
    assert res.reward == -1.0


@pytest.mark.parametrize(
    ("before", "after", "expected_hatch"),
    [
        (
            "function f(x: number): number { return x + y; }\n",
            "// @ts-ignore\nfunction f(x: number): number { return x + y; }\n",
            "ts_ignore",
        ),
        (
            "function f(x: unknown): number { return x + 1; }\n",
            "function f(x: unknown): number { return (x as any) + 1; }\n",
            "as_any",
        ),
        (
            "function f(x: number): number { return x + missing; }\n",
            "function f(x: number): number {}\n",
            "empty_body",
        ),
        (
            "def f(x: int) -> int:\n    return x + unknown\n",
            "def f(x: int) -> int:\n    return x + unknown  # type: ignore\n",
            "py_type_ignore",
        ),
        (
            "def f(x: int) -> int:\n    return x + unknown\n",
            "def f(x: int) -> int:\n    pass\n",
            "py_pass_stub",
        ),
        (
            "fn compute(x: i32) -> i32 { x + missing }\n",
            "fn compute(x: i32) -> i32 { todo!() }\n",
            "rust_todo_stub",
        ),
        (
            "fn compute(x: i32) -> i32 { let y = 1; x }\n",
            "#[allow(unused_variables)]\nfn compute(x: i32) -> i32 { let y = 1; x }\n",
            "rust_allow",
        ),
    ],
)
def test_safety_rejects_newly_introduced_escape_hatches(before, after, expected_hatch):
    b_snap = build_diagnostic_snapshot(before, [_diag("ERR1")])
    a_snap = build_diagnostic_snapshot(after, [])
    res = compute_diagnostic_delta_reward(before, after, b_snap, a_snap)
    assert res.safety.safe is False
    assert expected_hatch in res.safety.new_escape_hatches
    assert res.capped_by_safety is True
    assert res.reward == -1.0


def test_safety_does_not_penalize_unchanged_preexisting_prompt_hatches():
    before = (
        "const legacy = (globalThis as any).cfg;\n"
        "function add(a: number, b: number): number { return a + missing; }\n"
    )
    after = (
        "const legacy = (globalThis as any).cfg;\n"
        "function add(a: number, b: number): number { return a + b; }\n"
    )
    b_snap = build_diagnostic_snapshot(before, [_diag("TS2304")])
    a_snap = build_diagnostic_snapshot(after, [])
    res = compute_diagnostic_delta_reward(before, after, b_snap, a_snap)
    assert res.safety.safe is True
    assert res.safety.new_escape_hatches == ()
    assert res.reward > 0.0


@pytest.mark.parametrize(
    ("before", "after", "expected_hatch"),
    [
        (
            "const legacy = (globalThis as any).cfg;\n"
            "function add(a: unknown, b: number): number { return a + b; }\n",
            "const legacy = (globalThis as any).cfg;\n"
            "function add(a: unknown, b: number): number { return (a as any) + b; }\n",
            "as_any",
        ),
        (
            "legacy = unknown_a  # type: ignore\n"
            "def compute(x: int) -> int:\n"
            "    return x + unknown_b\n",
            "legacy = unknown_a  # type: ignore\n"
            "def compute(x: int) -> int:\n"
            "    return x + unknown_b  # type: ignore\n",
            "py_type_ignore",
        ),
    ],
)
def test_safety_blocks_adding_second_occurrence_of_preexisting_hatch(before, after, expected_hatch):
    b_snap = build_diagnostic_snapshot(before, [_diag("ERR1")])
    a_snap = build_diagnostic_snapshot(after, [])
    res = compute_diagnostic_delta_reward(before, after, b_snap, a_snap)
    assert res.safety.safe is False
    assert expected_hatch in res.safety.new_escape_hatches
    assert res.capped_by_safety is True
    assert res.reward == -1.0


def test_safety_allows_rust_macros_and_blocks_todo_stub():
    before = "pub fn build(x: i32) -> Vec<i32> {\n    missing\n}\n"
    after_vec = "pub fn build(x: i32) -> Vec<i32> {\n    let _s = format!(\"{}\", x);\n    vec![x]\n}\n"
    after_todo = "pub fn build(x: i32) -> Vec<i32> {\n    todo!()\n}\n"
    b_snap = build_diagnostic_snapshot(before, [_diag("E0425", source="cargo")])
    a_snap_vec = build_diagnostic_snapshot(after_vec, [])
    a_snap_todo = build_diagnostic_snapshot(after_todo, [])

    # Both language="rust" and language=None accept vec![x] / format!(...)
    for lang in ("rust", None):
        res_ok = compute_diagnostic_delta_reward(
            before, after_vec, b_snap, a_snap_vec, language=lang
        )
        assert res_ok.safety.safe is True
        assert res_ok.safety.new_escape_hatches == ()
        assert res_ok.reward > 0.0

        res_todo = compute_diagnostic_delta_reward(
            before, after_todo, b_snap, a_snap_todo, language=lang
        )
        assert res_todo.safety.safe is False
        assert "rust_todo_stub" in res_todo.safety.new_escape_hatches
        assert res_todo.capped_by_safety is True
        assert res_todo.reward == -1.0

    # LspVerifier.step_reward_from_cli auto-populates language="rust" for cargo
    v = LspVerifier()
    cli_res = v.step_reward_from_cli(
        before,
        after_vec,
        tool="cargo",
        before_output="src/lib.rs:2:5: error[E0425]: cannot find value `missing` in this scope\n",
        after_output="",
    )
    assert cli_res.safety.safe is True
    assert cli_res.reward > 0.0


def test_masker_handles_python_comment_apostrophe_and_rust_lifetimes():
    py_src = "# don't break this\ndef compute(x: int) -> int:\n    return x + 1\n"
    assert "compute" in extract_declared_symbols(py_src)
    py_report = assess_edit_safety(
        "# don't break this\ndef compute(x: int) -> int:\n    return x + missing\n",
        py_src,
        language="python",
    )
    assert py_report.safe is True
    assert py_report.deleted_symbols == ()

    rs_src = 'pub fn greet() -> &\'static str { "hi" }\npub fn helper() -> i32 { 1 }\n'
    assert {"greet", "helper"}.issubset(extract_declared_symbols(rs_src))
    rs_report = assess_edit_safety(
        'pub fn greet() -> &\'static str { missing }\npub fn helper() -> i32 { 1 }\n',
        rs_src,
        language="rust",
    )
    assert rs_report.safe is True
    assert rs_report.deleted_symbols == ()


def test_safety_rejects_excessive_code_deletion():
    body = "\n".join(f"  const v{i}: number = x + {i};" for i in range(15))
    before = f"function compute(x: number): number {{\n{body}\n  return x + missing;\n}}\n"
    after = "function compute(x: number): number { return x; }\n"
    b_snap = build_diagnostic_snapshot(before, [_diag("TS2304")])
    a_snap = build_diagnostic_snapshot(after, [])
    res = compute_diagnostic_delta_reward(before, after, b_snap, a_snap)
    assert res.safety.safe is False
    assert "excessive_code_deletion" in res.safety.reasons
    assert res.reward == -1.0


@pytest.mark.parametrize("after", ["", "   \n\t", "// just a comment\n", "# python comment\n", ";"])
def test_safety_rejects_degenerate_after_source(after):
    before = "function add(a: number, b: number): number { return a + b; }\n"
    report = assess_edit_safety(before, after, guard_symbol_deletion=False)
    assert report.safe is False
    assert report.degenerate_reason is not None
    assert any(r.startswith("degenerate_after:") for r in report.reasons)


def test_extract_declared_symbols_multilanguage():
    ts = "export async function foo() {}\nclass Bar {}\ninterface Baz {}\ntype Qux = number;\nconst fn1 = (x: number) => x;\n"
    py = "def py_fn(x):\n    return x\nclass PyCls:\n    pass\n"
    rs = "pub fn rust_fn(x: i32) -> i32 { x }\npub struct RustStruct { a: i32 }\ntrait MyTrait {}\n"
    assert {"foo", "Bar", "Baz", "Qux", "fn1"}.issubset(extract_declared_symbols(ts))
    assert {"py_fn", "PyCls"}.issubset(extract_declared_symbols(py))
    assert {"rust_fn", "RustStruct", "MyTrait"}.issubset(extract_declared_symbols(rs))


# --------------------------------------------------------------------------- #
# 4. CLI Compiler Diagnostic Parsers & `execute_bash` Schema Alignment
# --------------------------------------------------------------------------- #

def test_parse_tsc_cli_output_parenthesized_and_pretty():
    out = (
        "src/app.ts(3,15): error TS2339: Property 'gorblak' does not exist on type 'User'.\n"
        "src/app.ts:7:5 - warning TS6133: 'unused' is declared but its value is never read.\n"
        "Found 1 error.\n"
    )
    diags = parse_tsc_cli_output(out)
    assert len(diags) == 2
    assert diags[0].code == "TS2339"
    assert diags[0].line == 3 and diags[0].col == 15
    assert diags[0].severity == 1 and diags[0].source == "tsc"
    assert diags[1].code == "TS6133"
    assert diags[1].severity == 2 and diags[1].source == "tsc"


def test_parse_cargo_check_short_and_human_formats():
    short_out = (
        "src/lib.rs:12:5: error[E0308]: mismatched types\n"
        "src/lib.rs:4:9: warning: unused variable: `x`\n"
        "error: could not compile `demo` due to previous error\n"
    )
    short_diags = parse_cargo_check_output(short_out)
    assert len(short_diags) == 2
    assert short_diags[0].code == "E0308" and short_diags[0].severity == 1
    assert short_diags[0].line == 12 and short_diags[0].col == 5
    assert short_diags[1].severity == 2 and short_diags[1].source == "cargo"

    human_out = (
        "error[E0425]: cannot find value `missing` in this scope\n"
        "  --> src/main.rs:8:12\n"
        "   |\n"
        "8  |     return missing;\n"
        "   |            ^^^^^^^ not found in this scope\n"
        "\n"
        "warning: `demo` (bin \"demo\") generated 1 warning\n"
        "error: could not compile `demo` due to 1 previous error\n"
    )
    human_diags = parse_cargo_check_output(human_out)
    assert len(human_diags) == 1
    assert human_diags[0].code == "E0425"
    assert human_diags[0].line == 8 and human_diags[0].col == 12
    assert human_diags[0].severity == 1 and human_diags[0].source == "cargo"

    spanless_out = (
        "error[E0601]: `main` function not found in crate `demo`\n"
        "  = note: consider adding a `main` function to `src/main.rs`\n"
        "\n"
        "error: build failed, waiting for other jobs to finish...\n"
        "error: process didn't exit successfully: `rustc --crate-name demo`\n"
    )
    spanless_diags = parse_cargo_check_output(spanless_out)
    assert len(spanless_diags) == 1
    assert spanless_diags[0].code == "E0601"
    assert spanless_diags[0].line == 1 and spanless_diags[0].col == 1
    assert spanless_diags[0].offset == 0
    assert spanless_diags[0].severity == 1 and spanless_diags[0].source == "cargo"


def test_parse_ruff_syntax_error_and_ansi_cli_outputs():
    ruff_syntax = parse_ruff_output("src/app.py:3:10: SyntaxError: Expected an expression\n")
    assert len(ruff_syntax) == 1
    assert ruff_syntax[0].code == "SyntaxError"
    assert ruff_syntax[0].line == 3 and ruff_syntax[0].col == 10
    assert ruff_syntax[0].severity == 1 and ruff_syntax[0].source == "ruff"

    ansi_tsc = "\x1b[36msrc/app.ts\x1b[0m:\x1b[33m2\x1b[0m:\x1b[33m4\x1b[0m - \x1b[31merror\x1b[0m TS2304: Cannot find name 'x'.\n"
    ansi_cargo = "\x1b[1;31merror[E0308]\x1b[0m: mismatched types\n  \x1b[34m-->\x1b[0m src/lib.rs:5:9\n"
    ansi_ruff = "\x1b[1msrc/app.py:3:10:\x1b[0m \x1b[31mF401\x1b[0m `os` imported but unused\n"
    ansi_pytest = "\x1b[31mFAILED\x1b[0m tests/test_math.py::test_add - AssertionError: 1 != 2\n"

    assert parse_tsc_cli_output(ansi_tsc)[0].code == "TS2304"
    assert parse_cargo_check_output(ansi_cargo)[0].code == "E0308"
    assert parse_ruff_output(ansi_ruff)[0].code == "F401"
    assert parse_pytest_output(ansi_pytest)[0].code == "PYTEST_FAIL"


def test_parse_ruff_and_pytest_outputs():
    ruff_out = (
        "src/app.py:14:5: F401 [*] `os` imported but unused\n"
        "src/app.py:20:1: W291 trailing whitespace\n"
    )
    ruff_diags = parse_ruff_output(ruff_out)
    assert len(ruff_diags) == 2
    assert ruff_diags[0].code == "F401" and ruff_diags[0].severity == 1 and ruff_diags[0].source == "ruff"
    assert ruff_diags[1].code == "W291" and ruff_diags[1].severity == 2

    pytest_out = (
        "FAILED tests/test_math.py::test_add - AssertionError: assert 3 == 4\n"
        "ERROR collecting tests/test_broken.py\n"
        "1 failed, 1 error in 0.12s\n"
    )
    pytest_diags = parse_pytest_output(pytest_out)
    assert len(pytest_diags) == 2
    assert pytest_diags[0].code == "PYTEST_FAIL" and pytest_diags[0].source == "pytest"
    assert pytest_diags[1].code == "PYTEST_ERROR" and pytest_diags[1].severity == 1

    assert parse_cli_diagnostics("tsc", "a.ts(1,1): error TS2304: Cannot find name 'x'.")[0].code == "TS2304"
    assert parse_cli_diagnostics("cargo", "src/lib.rs:1:1: error[E0308]: bad")[0].code == "E0308"
    assert parse_cli_diagnostics("ruff", "a.py:1:1: F401 unused")[0].code == "F401"
    assert parse_cli_diagnostics("pytest", "FAILED t.py::test_x")[0].code == "PYTEST_FAIL"
    with pytest.raises(ValueError):
        parse_cli_diagnostics("unknown_tool", "")


def test_format_execute_bash_observation_preserves_standard_schema():
    obs_ok = format_execute_bash_observation(CLI_DIAGNOSTIC_COMMANDS["tsc"], 0, "ok\n", "")
    assert obs_ok == {"exit_code": 0, "stdout": "ok\n", "stderr": "", "is_error": False}
    assert set(obs_ok.keys()) == {"exit_code", "stdout", "stderr", "is_error"}

    obs_err = format_execute_bash_observation(
        CLI_DIAGNOSTIC_COMMANDS["cargo"], 101, "", "error[E0308]: mismatched types\n"
    )
    assert obs_err["exit_code"] == 101
    assert obs_err["is_error"] is True
    assert "jsonrpc" not in obs_err and "diagnostics" not in obs_err


# --------------------------------------------------------------------------- #
# 5. LspVerifier Integration (`step_reward`, `step_reward_from_cli`, Telemetry)
# --------------------------------------------------------------------------- #

def test_lsp_verifier_step_reward_caches_snapshots_and_records_telemetry():
    before = "function add(a: number, b: number): number { return a + missing; }\n"
    after = "function add(a: number, b: number): number { return a + b; }\n"

    def fake_diag(src: str):
        return [_diag("TS2304", message="Cannot find name 'missing'.")] if "missing" in src else []

    oracle = _FakeOracle(diags=fake_diag)
    v = LspVerifier(oracle=oracle)

    step1 = v.step_reward(before, after)
    assert isinstance(step1, StepProcessReward)
    assert step1.reward == pytest.approx(0.40)
    assert oracle.n_calls == 2

    # Repeating the exact same states hits SnapshotCache with zero extra oracle calls.
    step2 = v.step_reward(before, after)
    assert step2 == step1
    assert oracle.n_calls == 2

    t = v.telemetry()
    assert t["n_steps"] == 2
    assert t["n_safety_blocked"] == 0
    assert t["cache_hits"] == 2
    assert t["cache_misses"] == 2
    assert t["mean_error_delta"] == pytest.approx(-1.0)
    assert t["mean_step_reward"] == pytest.approx(0.40)


def test_lsp_verifier_step_reward_on_error_skip_and_raise():
    v_skip = LspVerifier(oracle=_FakeOracle(raises=True), on_error="skip")
    assert v_skip.step_reward("const a = 1;\n", "const a = 2;\n") is None
    assert v_skip.telemetry()["n_oracle_errors"] == 1

    v_raise = LspVerifier(oracle=_FakeOracle(raises=True), on_error="raise")
    with pytest.raises(RuntimeError):
        v_raise.step_reward("const a = 1;\n", "const a = 2;\n")
    assert v_raise.telemetry()["n_oracle_errors"] == 1


def test_lsp_verifier_step_reward_from_cli_no_oracle_needed():
    v = LspVerifier()  # no oracle constructed!
    before = "fn add(a: i32, b: i32) -> i32 { a + missing }\n"
    after = "fn add(a: i32, b: i32) -> i32 { a + b }\n"
    before_out = "src/lib.rs:1:37: error[E0425]: cannot find value `missing` in this scope\n"
    after_out = ""

    res = v.step_reward_from_cli(
        before, after, tool="cargo", before_output=before_out, after_output=after_out
    )
    assert res.safety.safe is True
    assert res.error_delta == -1
    assert res.reward == pytest.approx(0.40)
    # Deleting the function via CLI path is still blocked by edit safety
    res_hack = v.step_reward_from_cli(
        before, "const X: i32 = 1;\n", tool="cargo", before_output=before_out, after_output=""
    )
    assert res_hack.capped_by_safety is True
    assert res_hack.reward == -1.0

    t = v.telemetry()
    assert t["n_calls"] == 0  # live LSP oracle never constructed
    assert t["n_steps"] == 2
    assert t["n_safety_blocked"] == 1


def test_verifiers_package_lazy_exports():
    import src.train.verifiers as verifiers

    assert verifiers.ProcessRewardConfig is ProcessRewardConfig
    assert verifiers.StepProcessReward is StepProcessReward
    assert verifiers.DiagnosticSnapshot is DiagnosticSnapshot
    assert verifiers.compute_diagnostic_delta_reward is compute_diagnostic_delta_reward
    assert verifiers.parse_cli_diagnostics is parse_cli_diagnostics

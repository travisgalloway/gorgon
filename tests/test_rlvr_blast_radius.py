"""Unit, edge-case, and backend-guarded E2E tests for `--reward blast-radius` (#439)."""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
from functools import partial
from pathlib import Path

import pytest

import scripts.rlvr as rlvr_cli
import src.train.verifiers.repository_context as repo_ctx
from src.train.grpo import group_advantages
from src.train.verifiers import (
    BlastRadiusVerifier,
    CallSiteLocation,
    inprocess_blast_radius_diagnostics,
    resolve_blast_radius_toolchain,
    run_compiler_diagnostics,
    score_rollouts,
)


def _fixture_ts_repo() -> tuple[dict[str, str], str, str]:
    """Multi-file TypeScript fixture repo with a breaking signature mutation."""
    repo = {
        "src/service.ts": (
            "export function processOrder(id: string): boolean {\n"
            "  return id.length > 0;\n"
            "}\n"
        ),
        "src/handler.ts": (
            "import { processOrder } from './service';\n"
            "export function handle(id: string) {\n"
            "  return processOrder(id);\n"
            "}\n"
        ),
        "src/worker.ts": (
            "import { processOrder } from './service';\n"
            "export function runBatch() {\n"
            "  const id = 'ord-1';\n"
            "  return processOrder(id);\n"
            "}\n"
        ),
    }
    mutated_file = "src/service.ts"
    mutated_content = (
        "export function processOrder(id: string, tenantId: string): boolean {\n"
        "  return id.length > 0 && tenantId.length > 0;\n"
        "}\n"
    )
    return repo, mutated_file, mutated_content


def test_resolve_blast_radius_toolchain_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    """resolve_blast_radius_toolchain respects auto/tsc/pyright and rejects unknown values."""
    monkeypatch.setattr(repo_ctx, "resolve_tsc", lambda: None)
    monkeypatch.setattr(repo_ctx.shutil, "which", lambda _name: None)

    assert resolve_blast_radius_toolchain("auto") is None
    assert resolve_blast_radius_toolchain("tsc") is None
    assert resolve_blast_radius_toolchain("pyright") is None

    monkeypatch.setattr(
        repo_ctx.shutil,
        "which",
        lambda name: "/usr/local/bin/pyright" if name == "pyright" else None,
    )
    assert resolve_blast_radius_toolchain("tsc") is None
    assert resolve_blast_radius_toolchain("pyright") == ["/usr/local/bin/pyright"]
    assert resolve_blast_radius_toolchain("auto") == ["/usr/local/bin/pyright"]

    monkeypatch.setattr(
        repo_ctx.shutil,
        "which",
        lambda name: f"/usr/local/bin/{name}" if name in ("tsc", "pyright") else None,
    )
    assert resolve_blast_radius_toolchain("tsc") == ["/usr/local/bin/tsc"]
    assert resolve_blast_radius_toolchain("auto") == ["/usr/local/bin/tsc"]

    with pytest.raises(ValueError, match="unknown blast-radius toolchain"):
        resolve_blast_radius_toolchain("mypy")


@pytest.mark.parametrize(
    ("toolchain", "expected_tokens"),
    [
        ("auto", ("tsc", "pyright")),
        ("tsc", ("tsc",)),
        ("pyright", ("pyright",)),
    ],
)
def test_rlvr_blast_radius_preflight_fails_before_checkpoint_load(
    monkeypatch: pytest.MonkeyPatch,
    toolchain: str,
    expected_tokens: tuple[str, ...],
) -> None:
    """Missing compiler toolchain must fail fast before loading backend or --init."""
    monkeypatch.setattr(repo_ctx, "resolve_tsc", lambda: None)
    monkeypatch.setattr(repo_ctx.shutil, "which", lambda _name: None)

    argv = [
        "--reward",
        "blast-radius",
        "--blast-radius-toolchain",
        toolchain,
        "--init",
        "/nonexistent/path/weights.safetensors",
        "--problems",
        "/nonexistent/path/problems.jsonl",
    ]
    with pytest.raises(SystemExit) as exc_info:
        rlvr_cli.main(argv)

    msg = str(exc_info.value)
    assert exc_info.value.code not in (0, None)
    assert "blast-radius" in msg
    for token in expected_tokens:
        assert token in msg


@pytest.mark.parametrize("bad_timeout", ["0", "-1.5", "nan", "inf", "-inf"])
def test_rlvr_blast_radius_invalid_timeout_fails_fast(
    monkeypatch: pytest.MonkeyPatch,
    bad_timeout: str,
) -> None:
    """Non-positive or non-finite --blast-radius-timeout-s must fail before checkpoint load."""
    monkeypatch.setattr(repo_ctx, "resolve_blast_radius_toolchain", lambda _tc="auto": ["tsc"])

    with pytest.raises(SystemExit) as exc_info:
        rlvr_cli.main([
            "--reward",
            "blast-radius",
            f"--blast-radius-timeout-s={bad_timeout}",
            "--init",
            "/nonexistent/path/weights.safetensors",
            "--problems",
            "/nonexistent/path/problems.jsonl",
        ])

    assert exc_info.value.code not in (0, None)
    assert "blast-radius-timeout-s" in str(exc_info.value)

    with pytest.raises(ValueError, match="timeout_s"):
        BlastRadiusVerifier(timeout_s=float(bad_timeout))


def test_blast_radius_reference_vs_blank_fallthrough(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-empty JSONL reference overrides repo diagnostics; blank/whitespace falls through."""
    monkeypatch.setattr(repo_ctx, "_resolve_tsc_command", lambda: None)
    repo, mutated_file, mutated_content = _fixture_ts_repo()
    verifier = BlastRadiusVerifier(toolchain="auto")

    # Non-empty reference string (JSONL "answer" field) takes precedence over repo diagnostics.
    res_text_ref = verifier.evaluate(
        "src/custom.ts:9",
        "src/custom.ts:9",
        repo=repo,
        mutated_file=mutated_file,
        mutated_content=mutated_content,
    )
    assert res_text_ref["reward"] == 1.0
    assert res_text_ref["precision"] == 1.0
    assert res_text_ref["recall"] == 1.0

    res_json_ref = verifier.evaluate(
        json.dumps([{"file": "src/custom.ts", "line": 9}]),
        json.dumps([{"file": "src/custom.ts", "line": 9}]),
        repo=repo,
        mutated_file=mutated_file,
        mutated_content=mutated_content,
    )
    assert res_json_ref["reward"] == 1.0

    # Whitespace-only reference behaves like blank "" and falls through to mutated-repo diagnostics.
    res_ws_ref = verifier.evaluate(
        json.dumps([
            {"file": "src/handler.ts", "line": 3},
            {"file": "src/worker.ts", "line": 4},
        ]),
        "   \n\t ",
        repo=repo,
        mutated_file=mutated_file,
        mutated_content=mutated_content,
    )
    assert res_ws_ref["reward"] == 1.0


def test_blast_radius_reward_and_group_advantages_on_fixture_repo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exact, partial, and incorrect predictions produce F1 rewards and signed GRPO advantages."""
    monkeypatch.setattr(repo_ctx, "_resolve_tsc_command", lambda: None)
    repo, mutated_file, mutated_content = _fixture_ts_repo()

    verifier = BlastRadiusVerifier(toolchain="auto")
    exact_completion = json.dumps([
        {"file": "src/handler.ts", "line": 3},
        {"file": "src/worker.ts", "line": 4},
    ])
    partial_completion = json.dumps([
        {"file": "src/handler.ts", "line": 3},
        {"file": "src/unused.ts", "line": 99},
    ])
    wrong_completion = json.dumps([
        {"file": "src/other.ts", "line": 10},
    ])

    # Pass empty reference="" to exercise the omitted-JSONL-answer fallthrough path.
    step_reward_fn = partial(
        verifier.reward,
        prompt="Predict broken call-sites after adding tenantId to processOrder.",
        repo=repo,
        mutated_file=mutated_file,
        mutated_content=mutated_content,
    )
    rewards = score_rollouts(
        step_reward_fn,
        [exact_completion, partial_completion, wrong_completion],
        "",
    )

    assert rewards[0] == 1.0
    assert 0.0 < rewards[1] < 1.0
    assert math.isclose(rewards[1], 0.5, rel_tol=1e-6)
    assert rewards[2] == 0.0

    advantages = group_advantages([rewards])[0]
    assert advantages[0] > 0.0
    assert advantages[2] < 0.0
    assert advantages[0] > advantages[1] > advantages[2]


@pytest.mark.parametrize("empty_completion", ["[]", '{"call_sites": []}'])
def test_blast_radius_edge_case_empty_prediction_list(
    monkeypatch: pytest.MonkeyPatch,
    empty_completion: str,
) -> None:
    """Empty prediction lists yield reward 0.0 without raising an exception."""
    monkeypatch.setattr(repo_ctx, "_resolve_tsc_command", lambda: None)
    repo, mutated_file, mutated_content = _fixture_ts_repo()

    verifier = BlastRadiusVerifier(toolchain="auto")
    score = verifier.reward(
        empty_completion,
        "",
        repo=repo,
        mutated_file=mutated_file,
        mutated_content=mutated_content,
    )
    assert score == 0.0


def test_blast_radius_edge_case_outside_repo_prediction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Predictions naming files outside the repo do not escape or crash and lower precision."""
    monkeypatch.setattr(repo_ctx, "_resolve_tsc_command", lambda: None)
    repo, mutated_file, mutated_content = _fixture_ts_repo()
    verifier = BlastRadiusVerifier(toolchain="auto")

    for outside in (
        "../outside.ts:5",
        "../src/handler.ts:3",
        "/../src/handler.ts:3",
        "a/../../src/handler.ts:3",
        "/etc/passwd:1",
        "nonexistent/ghost.ts:12",
        json.dumps([
            {"file": "/etc/passwd", "line": 1},
            {"file": "../outside.ts", "line": 5},
            {"file": "../src/handler.ts", "line": 3},
            {"file": "/../src/handler.ts", "line": 3},
        ]),
    ):
        res = verifier.evaluate(
            outside,
            "",
            repo=repo,
            mutated_file=mutated_file,
            mutated_content=mutated_content,
        )
        assert res["reward"] == 0.0
        assert res["precision"] == 0.0

    assert repo_ctx.normalize_file_path("/../src/handler.ts") == "/src/handler.ts"
    assert repo_ctx.normalize_file_path("/etc/passwd") == "/etc/passwd"

    mixed = "src/handler.ts:3\n../src/handler.ts:3\n"
    mixed_res = verifier.evaluate(
        mixed,
        "",
        repo=repo,
        mutated_file=mutated_file,
        mutated_content=mutated_content,
    )
    assert math.isclose(mixed_res["precision"], 0.5, rel_tol=1e-6)
    assert math.isclose(mixed_res["recall"], 0.5, rel_tol=1e-6)
    assert math.isclose(mixed_res["f1"], 0.5, rel_tol=1e-6)
    assert math.isclose(mixed_res["reward"], 0.5, rel_tol=1e-6)


def test_run_compiler_diagnostics_skips_root_keys_and_resolves_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_compiler_diagnostics skips ''/'.' keys and resolves tsc paths against tmp_root."""
    repo, mutated_file, mutated_content = _fixture_ts_repo()
    repo_with_root_keys = {**repo, "": "ignored", ".": "ignored", "../escape.ts": "ignored"}
    captured: dict[str, object] = {}

    monkeypatch.setattr(repo_ctx, "_resolve_tsc_command", lambda: ["tsc"])

    def _fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        project_root = Path(cmd[cmd.index("-p") + 1])
        assert project_root == project_root.resolve()
        assert Path(kwargs["cwd"]) == project_root
        diag_path = project_root / "src" / "handler.ts"
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=2,
            stdout=(
                f"{diag_path}(3,10): error TS2554: Expected 2 arguments, but got 1.\n"
                "src/worker.ts(4,10): error TS2554: Expected 2 arguments, but got 1.\n"
            ),
            stderr="",
        )

    monkeypatch.setattr(repo_ctx.subprocess, "run", _fake_run)

    diags = run_compiler_diagnostics(
        repo_with_root_keys,
        mutated_file,
        mutated_content,
        toolchain="tsc",
    )
    assert [(d.file, d.line, d.code) for d in diags] == [
        ("src/handler.ts", 3, "TS2554"),
        ("src/worker.ts", 4, "TS2554"),
    ]


def test_blast_radius_edge_case_toolchain_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compiler timeouts fall back deterministically; oracle timeouts return 0.0 + telemetry."""
    repo, mutated_file, mutated_content = _fixture_ts_repo()
    expected = inprocess_blast_radius_diagnostics(repo, mutated_file, mutated_content)
    assert len(expected) == 2

    # (a) Subprocess TimeoutExpired inside run_compiler_diagnostics falls back to AST analyzer.
    monkeypatch.setattr(repo_ctx, "_resolve_tsc_command", lambda: ["tsc"])

    def _raise_timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=["tsc"], timeout=0.1)

    monkeypatch.setattr(repo_ctx.subprocess, "run", _raise_timeout)
    fallback_diags = run_compiler_diagnostics(
        repo,
        mutated_file,
        mutated_content,
        toolchain="tsc",
        timeout_s=0.1,
    )
    assert [(d.file, d.line) for d in fallback_diags] == [(d.file, d.line) for d in expected]

    # (b) Custom oracle raising TimeoutExpired / TimeoutError returns reward=0.0, timed_out=True.
    def _timeout_oracle(_repo, _mf, _mc) -> list[CallSiteLocation]:
        raise subprocess.TimeoutExpired(cmd=["tsc"], timeout=0.1)

    v = BlastRadiusVerifier(oracle=_timeout_oracle)
    res = v.evaluate(
        "src/handler.ts:3",
        "",
        repo=repo,
        mutated_file=mutated_file,
        mutated_content=mutated_content,
    )
    assert res["reward"] == 0.0
    assert res["timed_out"] is True
    assert v.telemetry()["n_timeouts"] == 1

    def _builtin_timeout_oracle(_repo, _mf, _mc) -> list[CallSiteLocation]:
        raise TimeoutError("compiler timed out")

    v2 = BlastRadiusVerifier(oracle=_builtin_timeout_oracle)
    res2 = v2.evaluate(
        "src/handler.ts:3",
        "",
        repo=repo,
        mutated_file=mutated_file,
        mutated_content=mutated_content,
    )
    assert res2["reward"] == 0.0
    assert res2["timed_out"] is True
    assert v2.telemetry()["n_timeouts"] == 1


def test_rlvr_blast_radius_cli_e2e(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Backend-guarded E2E run of scripts/rlvr.py --reward blast-radius."""
    if importlib.util.find_spec("mlx") is None and importlib.util.find_spec("torch") is None:
        pytest.skip("test requires either mlx or torch backend")

    from src.model.backend import get_backend
    from src.model.blocks import load_config

    repo_root = Path(__file__).resolve().parents[1]
    cfg_path = repo_root / "config" / "toy-mhm.yaml"
    cfg = load_config(str(cfg_path))
    backend = get_backend()
    model = backend.model_cls(cfg)

    init_path = tmp_path / "init.safetensors"
    model.save(str(init_path))

    repo, mutated_file, mutated_content = _fixture_ts_repo()
    problems_path = tmp_path / "blast_problems.jsonl"
    problem_record = {
        "prompt": "List all broken call-sites after adding tenantId to processOrder:",
        "repo": repo,
        "mutated_file": mutated_file,
        "mutated_content": mutated_content,
    }
    problems_path.write_text(json.dumps(problem_record) + "\n", encoding="utf-8")

    # Allow preflight to pass even on hosts without tsc/pyright and force fast in-process AST.
    monkeypatch.setattr(repo_ctx, "resolve_blast_radius_toolchain", lambda _tc="auto": ["tsc"])
    monkeypatch.setattr(repo_ctx, "_resolve_tsc_command", lambda: None)

    out_dir = tmp_path / "rlvr_blast_out"
    rlvr_cli.main([
        "--config",
        str(cfg_path),
        "--init",
        str(init_path),
        "--problems",
        str(problems_path),
        "--reward",
        "blast-radius",
        "--steps",
        "1",
        "--group-size",
        "2",
        "--max-new-tokens",
        "8",
        "--byte-fallback",
        "--verifier-workers",
        "2",
        "--out",
        str(out_dir),
    ])

    assert (out_dir / "weights.safetensors").exists()
    telemetry_path = out_dir / "telemetry.json"
    assert telemetry_path.exists()

    telemetry = json.loads(telemetry_path.read_text(encoding="utf-8"))
    assert telemetry["verifier"] == "blast_radius"
    assert telemetry["n_samples"] >= 1
    assert "grpo" in telemetry
    assert "loss" in telemetry["grpo"]

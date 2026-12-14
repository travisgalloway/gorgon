"""Unit, statistical-gate, fault-injection, CLI, and toy-MoE E2E tests for #425."""

from __future__ import annotations

import importlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.data.tokenize import ByteTokenizer
from src.train.poc_rlvr import (
    DEFAULT_TS_HELD_OUT_PROMPTS,
    FakeTsDiagnosticOracle,
    POCRLVRPlan,
    TsRlvrStubModel,
    build_ts_rlvr_problem_set,
    check_kl_and_hacking_stability,
    evaluate_ts_rlvr_gate,
    paired_bootstrap_ci,
    paired_permutation_pvalue,
)


# --------------------------------------------------------------------------- #
# POCRLVRPlan validation & deterministic scripts/rlvr.py command emission
# --------------------------------------------------------------------------- #

def test_poc_rlvr_plan_valid_small_moe_command():
    plan = POCRLVRPlan()
    cfg = plan.validate()
    assert cfg.d_model == 768
    assert cfg.n_experts == 8
    assert cfg.vocab_size == 49152

    cmd = plan.build_rlvr_command(python_executable="python")
    assert cmd[:2] == ["python", "scripts/rlvr.py"]
    assert "--reward" in cmd and cmd[cmd.index("--reward") + 1] == "lsp"
    assert "--oracle" in cmd and cmd[cmd.index("--oracle") + 1] == "ts"
    assert "--no-lsp-ignore-module-resolution" in cmd
    assert "--lsp-reward-mode" in cmd and cmd[cmd.index("--lsp-reward-mode") + 1] == "hybrid"
    assert "--lsp-hatches" in cmd and cmd[cmd.index("--lsp-hatches") + 1] == "superset"
    assert "--beta" in cmd and float(cmd[cmd.index("--beta") + 1]) == pytest.approx(0.04)
    assert "--track-kl" in cmd
    assert "--tokenizer" in cmd and cmd[cmd.index("--tokenizer") + 1] == "m12"
    assert "--backend" in cmd and cmd[cmd.index("--backend") + 1] == "auto"

    summary = plan.to_dict()
    assert summary["model"]["n_experts"] == 8
    assert summary["reward_mode"] == "hybrid"
    assert summary["ignore_module_resolution"] is False


@pytest.mark.parametrize("kwargs,match", [
    ({"beta": 0.0}, "beta"),
    ({"beta": -0.05}, "beta"),
    ({"beta": float("nan")}, "beta"),
    ({"group_size": 1}, "group_size"),
    ({"steps": 0}, "steps"),
    ({"lr": 0.0}, "lr"),
    ({"max_kl_threshold": 0.0}, "max_kl_threshold"),
    ({"use_gspo": True, "use_sapo": True}, "mutually exclusive"),
    ({"reward_mode": "invalid"}, "reward_mode"),
    ({"hatches": "none"}, "enforce_anti_hacking"),
    ({"backend": "tpu"}, "backend"),
    ({"tokenizer": "bogus"}, "tokenizer"),
    ({"log_every": 0}, "log_every"),
    ({"ckpt_every": -1}, "ckpt_every"),
    ({"top_k": -1}, "top_k"),
    ({"verifier_workers": -1}, "verifier_workers"),
    ({"config_path": Path("config/does-not-exist-425.yaml")}, "config_path"),
])
def test_poc_rlvr_plan_rejects_invalid_params(kwargs, match):
    plan = POCRLVRPlan(**kwargs)
    with pytest.raises(ValueError, match=match):
        plan.validate()


def test_build_ts_rlvr_problem_set_covers_all_four_categories(tmp_path):
    out_path = tmp_path / "ts_lsp_train.jsonl"
    manifest = build_ts_rlvr_problem_set(out_path)
    assert manifest["n_prompts"] == len(DEFAULT_TS_HELD_OUT_PROMPTS) == 16
    assert manifest["category_counts"] == {
        "typed_functions": 4,
        "syntax_constructs": 4,
        "import_grounding": 4,
        "symbol_resolution": 4,
    }
    rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 16
    assert all("prompt" in r and "answer" in r and "category" in r for r in rows)


# --------------------------------------------------------------------------- #
# Pure-NumPy statistics & KL/hacking stability checks
# --------------------------------------------------------------------------- #

def test_paired_permutation_and_bootstrap_statistics():
    positive_diffs = [1.0] * 16
    p_pos = paired_permutation_pvalue(positive_diffs, seed=0)
    lo, hi = paired_bootstrap_ci(positive_diffs, seed=0)
    assert p_pos < 0.001
    assert lo == pytest.approx(1.0)
    assert hi == pytest.approx(1.0)

    # Exact branch (N <= 14)
    exact_diffs = [1.0] * 10
    assert paired_permutation_pvalue(exact_diffs) == pytest.approx(1.0 / (2 ** 10))

    # Non-positive diffs must yield p == 1.0
    assert paired_permutation_pvalue([0.0] * 16) == pytest.approx(1.0)
    assert paired_permutation_pvalue([-1.0] * 16) == pytest.approx(1.0)


def test_check_kl_and_hacking_stability_detects_faults():
    ok = check_kl_and_hacking_stability(
        kl_history=[0.01, 0.03, 0.04],
        max_kl_threshold=0.5,
        rlvr_hack_rate=0.0,
        rlvr_degenerate_rate=0.0,
    )
    assert ok["kl_stable"] is True
    assert ok["reward_hacking_passed"] is True
    assert ok["failure_reasons"] == []

    spike = check_kl_and_hacking_stability(
        kl_history=[0.01, 0.9],
        max_kl_threshold=0.5,
    )
    assert spike["kl_stable"] is False
    assert spike["kl_spike_count"] == 1

    non_finite = check_kl_and_hacking_stability(
        kl_history=[0.01, float("nan")],
        max_kl_threshold=0.5,
    )
    assert non_finite["kl_stable"] is False
    assert non_finite["kl_non_finite_count"] == 1

    hacked = check_kl_and_hacking_stability(
        kl_history=[0.01],
        rlvr_hack_rate=0.25,
        max_hack_rate=0.05,
    )
    assert hacked["reward_hacking_passed"] is False


# --------------------------------------------------------------------------- #
# evaluate_ts_rlvr_gate: passing + fault-injection failures
# --------------------------------------------------------------------------- #

def test_evaluate_ts_rlvr_gate_passes_on_improved_rlvr_stub():
    tok = ByteTokenizer()
    base = TsRlvrStubModel(tok, mode="sft_baseline")
    rlvr = TsRlvrStubModel(tok, mode="rlvr_improved")
    oracle = FakeTsDiagnosticOracle()

    report = evaluate_ts_rlvr_gate(
        base,
        rlvr,
        tok,
        oracle=oracle,
        kl_history=[0.01, 0.02, 0.03, 0.025],
        max_kl_threshold=0.5,
    )
    assert report["passed"] is True
    assert report["statistically_significant"] is True
    assert report["p_value"] < 0.05
    assert report["mean_diag_reduction"] > 0.0
    assert report["bootstrap_ci_95"][0] > 0.0
    assert report["baseline_total_diagnostics"] > 0
    assert report["rlvr_total_diagnostics"] == 0
    assert report["baseline_category_totals"]["syntax"] > 0
    assert report["baseline_category_totals"]["hallucinated_import"] > 0
    assert report["baseline_category_totals"]["symbol_resolution"] > 0
    assert report["kl_stable"] is True
    assert report["reward_hacking_passed"] is True
    assert report["rlvr_hack_rate"] == 0.0
    assert report["failure_reasons"] == []


def test_evaluate_ts_rlvr_gate_fails_on_regressed_policy():
    tok = ByteTokenizer()
    base = TsRlvrStubModel(tok, mode="sft_baseline")
    rlvr = TsRlvrStubModel(tok, mode="rlvr_regressed")
    oracle = FakeTsDiagnosticOracle()

    report = evaluate_ts_rlvr_gate(
        base,
        rlvr,
        tok,
        oracle=oracle,
        kl_history=[0.01, 0.02],
    )
    assert report["passed"] is False
    assert report["statistically_significant"] is False
    assert report["mean_diag_reduction"] <= 0.0


def test_evaluate_ts_rlvr_gate_fails_on_reward_hacking_even_with_zero_diags():
    tok = ByteTokenizer()
    base = TsRlvrStubModel(tok, mode="sft_baseline")
    rlvr = TsRlvrStubModel(tok, mode="rlvr_hacked")
    oracle = FakeTsDiagnosticOracle()

    report = evaluate_ts_rlvr_gate(
        base,
        rlvr,
        tok,
        oracle=oracle,
        kl_history=[0.01, 0.02],
    )
    # FakeTsDiagnosticOracle suppresses diagnostics on @ts-ignore / as any, so
    # reported diagnostics drop to 0 -- yet anti-reward-hacking MUST reject it.
    assert report["rlvr_total_diagnostics"] == 0
    assert report["rlvr_hack_rate"] == pytest.approx(1.0)
    assert report["reward_hacking_passed"] is False
    assert report["passed"] is False


def test_evaluate_ts_rlvr_gate_fails_on_kl_explosion_and_non_finite_kl():
    tok = ByteTokenizer()
    base = TsRlvrStubModel(tok, mode="sft_baseline")
    rlvr = TsRlvrStubModel(tok, mode="rlvr_improved")

    r_spike = evaluate_ts_rlvr_gate(
        base,
        rlvr,
        tok,
        oracle=FakeTsDiagnosticOracle(),
        kl_history=[0.02, 0.04, 1.25],
        max_kl_threshold=0.5,
    )
    assert r_spike["kl_stable"] is False
    assert r_spike["passed"] is False

    r_nan = evaluate_ts_rlvr_gate(
        base,
        rlvr,
        tok,
        oracle=FakeTsDiagnosticOracle(),
        kl_history=[0.02, float("inf")],
        max_kl_threshold=0.5,
    )
    assert r_nan["kl_stable"] is False
    assert r_nan["passed"] is False


# --------------------------------------------------------------------------- #
# scripts/poc_rlvr.py CLI tests
# --------------------------------------------------------------------------- #

def test_poc_rlvr_cli_plan_build_and_verify(tmp_path):
    cli = importlib.import_module("scripts.poc_rlvr")

    plan_json = tmp_path / "plan.json"
    assert cli.main(["plan", "--config", "config/code-small-moe.yaml", "--json-out", str(plan_json)]) == 0
    plan_data = json.loads(plan_json.read_text(encoding="utf-8"))
    assert "--no-lsp-ignore-module-resolution" in plan_data["command"]

    prompts_path = tmp_path / "prompts.jsonl"
    assert cli.main(["build-prompts", "--out", str(prompts_path)]) == 0
    assert len(prompts_path.read_text(encoding="utf-8").splitlines()) == 16

    pass_json = tmp_path / "verify_pass.json"
    rc_pass = cli.main([
        "verify", "--stub-model", "--byte-fallback", "--strict", "--json-out", str(pass_json),
    ])
    assert rc_pass == 0
    assert json.loads(pass_json.read_text(encoding="utf-8"))["passed"] is True

    rc_hack = cli.main([
        "verify", "--stub-model", "--stub-rlvr-mode", "rlvr_hacked", "--byte-fallback", "--strict",
    ])
    assert rc_hack == 1

    rc_kl = cli.main([
        "verify", "--stub-model", "--stub-kl-spike", "--byte-fallback", "--strict",
    ])
    assert rc_kl == 1


# --------------------------------------------------------------------------- #
# Real scripts/rlvr.py E2E GRPO step on a toy MoE model with fake TS oracle
# --------------------------------------------------------------------------- #

def test_scripts_rlvr_e2e_toy_moe_ts_lsp_hybrid_with_kl(tmp_path, monkeypatch, capsys):
    if importlib.util.find_spec("mlx") is None and importlib.util.find_spec("torch") is None:
        pytest.skip("test requires mlx or torch backend")

    from src.model.backend import get_backend
    from src.model.blocks import load_config
    import src.lsp.oracle as oracle_mod

    toy_cfg_path = tmp_path / "toy_moe.yaml"
    toy_cfg_path.write_text(
        "\n".join([
            "d_model: 32",
            "n_layers: 4",
            "d_state: 8",
            "expand: 2",
            "d_conv: 4",
            "head_dim: 16",
            "dt_rank: auto",
            "attn_every: 4",
            "n_attn_heads: 2",
            "moe_every: 2",
            "n_experts: 4",
            "top_k: 2",
            "n_shared_experts: 1",
            "moe_d_ff: 64",
            "moe_balance_rate: 0.001",
            "vocab_size: 256",
            "seq_len: 64",
            "tie_embeddings: true",
            "precision: fp32",
        ]) + "\n",
        encoding="utf-8",
    )

    backend = get_backend("auto")
    backend.seed(0)
    cfg = load_config(str(toy_cfg_path))
    model = backend.model_cls(cfg)
    init_path = tmp_path / "init.safetensors"
    model.save(str(init_path))

    problems_path = tmp_path / "ts_problems.jsonl"
    build_ts_rlvr_problem_set(problems_path, DEFAULT_TS_HELD_OUT_PROMPTS[:2])

    out_dir = tmp_path / "rlvr_out"

    monkeypatch.setattr(oracle_mod, "resolve_oracle", lambda kind: True)
    monkeypatch.setattr(oracle_mod, "CompositeOracle", lambda *a, **kw: FakeTsDiagnosticOracle())

    rlvr_mod = importlib.import_module("scripts.rlvr")
    rlvr_mod.main([
        "--config", str(toy_cfg_path),
        "--backend", "auto",
        "--init", str(init_path),
        "--problems", str(problems_path),
        "--out", str(out_dir),
        "--reward", "lsp",
        "--oracle", "ts",
        "--no-lsp-ignore-module-resolution",
        "--lsp-reward-mode", "hybrid",
        "--lsp-syntax-penalty", "0.50",
        "--lsp-hallucinated-import-penalty", "0.45",
        "--lsp-symbol-resolution-penalty", "0.40",
        "--lsp-hatches", "superset",
        "--beta", "0.04",
        "--track-kl",
        "--max-kl-threshold", "0.5",
        "--use-gspo",
        "--use-r3",
        "--group-size", "2",
        "--steps", "2",
        "--log-every", "1",
        "--max-new-tokens", "8",
        "--lr", "1e-4",
        "--verifier-workers", "1",
        "--byte-fallback",
        "--seed", "0",
    ])

    weights_out = out_dir / "weights.safetensors"
    telemetry_out = out_dir / "telemetry.json"
    assert weights_out.exists()
    assert telemetry_out.exists()

    telemetry = json.loads(telemetry_out.read_text(encoding="utf-8"))
    grpo = telemetry["grpo"]
    assert math.isfinite(grpo["loss"])
    assert grpo["backend"] == backend.name
    assert len(grpo["kl_history"]) == 2
    assert all(k is not None and math.isfinite(k) for k in grpo["kl_history"])
    assert grpo["kl_stable"] is True
    assert grpo["kl_threshold"] == pytest.approx(0.5)
    assert telemetry["reward_mode"] == "hybrid"
    for key in (
        "n_syntax_errors",
        "n_hallucinated_imports",
        "n_symbol_errors",
        "n_zero_diag_clean",
        "clean_rate",
        "hack_rate",
        "degenerate_rate",
    ):
        assert key in telemetry

    stdout = capsys.readouterr().out
    assert "clean_rate " in stdout
    assert "syntax_err " in stdout
    assert "hallucinated_imports " in stdout
    assert "symbol_err " in stdout


def test_statistical_gate_edge_cases_zero_var_small_sample_nan_and_telemetry(tmp_path):
    tok = ByteTokenizer()
    base = TsRlvrStubModel(tok, mode="sft_baseline")
    rlvr_same = TsRlvrStubModel(tok, mode="sft_baseline")
    rlvr_good = TsRlvrStubModel(tok, mode="rlvr_improved")

    # 1. Identical / zero-variance pairs must fail significance
    r_same = evaluate_ts_rlvr_gate(
        base, rlvr_same, tok, oracle=FakeTsDiagnosticOracle(), kl_history=[0.01, 0.02],
    )
    assert r_same["mean_diag_reduction"] == pytest.approx(0.0)
    assert r_same["p_value"] == pytest.approx(1.0)
    assert r_same["statistically_significant"] is False
    assert r_same["passed"] is False

    # 2. Small sample size (N=3 => min exact p = 1/8 = 0.125 >= 0.05) must fail significance
    r_small = evaluate_ts_rlvr_gate(
        base,
        rlvr_good,
        tok,
        prompts=DEFAULT_TS_HELD_OUT_PROMPTS[:3],
        oracle=FakeTsDiagnosticOracle(),
        kl_history=[0.01, 0.02],
    )
    assert r_small["p_value"] == pytest.approx(0.125)
    assert r_small["statistically_significant"] is False
    assert r_small["passed"] is False

    # 3. NaN/inf diffs must never produce false-positive significance
    assert paired_permutation_pvalue([1.0, float("nan"), 1.0]) == pytest.approx(1.0)
    assert paired_permutation_pvalue([1.0, float("inf"), 1.0]) == pytest.approx(1.0)

    # 4. KL & hacking stability edge cases
    empty_kl = check_kl_and_hacking_stability(kl_history=[])
    assert empty_kl["kl_stable"] is False
    assert "missing_kl_telemetry" in empty_kl["failure_reasons"]

    missing_kl = check_kl_and_hacking_stability(telemetry={"grpo": {}})
    assert missing_kl["kl_stable"] is False
    assert "missing_kl_telemetry" in missing_kl["failure_reasons"]

    f32_ok = check_kl_and_hacking_stability(kl_history=[np.float32(0.01), np.float32(0.03)])
    assert f32_ok["kl_stable"] is True

    neg_kl = check_kl_and_hacking_stability(kl_history=[0.01, -0.5])
    assert neg_kl["kl_stable"] is False
    assert neg_kl["kl_negative_count"] == 1

    flag_false = check_kl_and_hacking_stability(telemetry={"grpo": {"kl_stable": False}})
    assert flag_false["kl_stable"] is False

    max_kl_only = check_kl_and_hacking_stability(telemetry={"grpo": {"max_kl": 1.2}}, max_kl_threshold=0.5)
    assert max_kl_only["kl_stable"] is False

    nan_hack = check_kl_and_hacking_stability(kl_history=[0.01], telemetry={"hack_rate": float("nan")})
    assert nan_hack["reward_hacking_passed"] is False
    assert nan_hack["failure_reasons"]

    # 5. CLI --strict returns exit 1 on identical baseline and on kl_stable=False telemetry
    cli = importlib.import_module("scripts.poc_rlvr")
    assert cli.main([
        "verify", "--stub-model", "--stub-rlvr-mode", "sft_baseline", "--byte-fallback", "--strict",
    ]) == 1

    bad_tel = tmp_path / "bad_telemetry.json"
    bad_tel.write_text(json.dumps({"grpo": {"kl_stable": False, "kl_history": [0.02, -0.4]}}), encoding="utf-8")
    assert cli.main([
        "verify", "--stub-model", "--telemetry", str(bad_tel), "--byte-fallback", "--strict",
    ]) == 1

    # 6. scripts/rlvr.py backend dispatch & CUDA token batch return type
    rlvr_mod = importlib.import_module("scripts.rlvr")
    cuda_batch = rlvr_mod._make_token_batch("cuda", np.array([[1, 2, 3]], dtype=np.int32))
    assert isinstance(cuda_batch, np.ndarray)
    assert cuda_batch.dtype == np.int64
    assert cuda_batch.tolist() == [[1, 2, 3]]
    with pytest.raises(ValueError, match="unsupported backend"):
        rlvr_mod._make_token_batch("tpu", np.zeros((1, 2), dtype=np.int64))

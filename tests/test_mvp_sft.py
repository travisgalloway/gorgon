"""Tests for MVP 32k scaled multi-turn SFT orchestration & verification suite (#433)."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from scripts.sft import apply_sft_config_overrides as sft_apply_sft_config_overrides
from src.data.dual_mode_sft import build_dual_mode_sft, compose_dual_mode_sources
from src.data.storage import tokenized_dir_name
from src.data.tokenize import ByteTokenizer
from src.model.blocks import load_config
from src.train.mvp_sft import (
    MVPSFTPlan,
    MVPSFTStubModel,
    apply_sft_config_overrides,
    build_held_out_dialogue_battery,
    build_multifile_context_probes,
    evaluate_chatml_and_tool_battery,
    evaluate_multifile_context_retention,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
_HAS_BACKEND = (
    importlib.util.find_spec("mlx") is not None
    or importlib.util.find_spec("torch") is not None
)


# --------------------------------------------------------------------------- #
# 1. scripts/sft.py 32k config overrides & MVPSFTPlan validation
# --------------------------------------------------------------------------- #

def test_apply_sft_config_overrides_scales_code_large_v2_to_32k_and_validates():
    assert sft_apply_sft_config_overrides is apply_sft_config_overrides
    base_cfg = load_config(str(REPO_ROOT / "config/code-large-v2.yaml"))
    assert base_cfg.seq_len == 2048
    assert base_cfg.rope_base == 10000.0

    unchanged = apply_sft_config_overrides(base_cfg)
    assert unchanged == base_cfg

    scaled = apply_sft_config_overrides(base_cfg, seq_len=32768, rope_base=1_000_000.0)
    assert scaled.seq_len == 32768
    assert scaled.rope_base == 1_000_000.0
    assert scaled.d_model == base_cfg.d_model
    assert scaled.n_layers == base_cfg.n_layers

    with pytest.raises(ValueError, match="seq-len"):
        apply_sft_config_overrides(base_cfg, seq_len=0)
    with pytest.raises(ValueError, match="seq-len"):
        apply_sft_config_overrides(base_cfg, seq_len=-128)
    with pytest.raises(ValueError, match="rope-base"):
        apply_sft_config_overrides(base_cfg, rope_base=0.0)
    with pytest.raises(ValueError, match="rope-base"):
        apply_sft_config_overrides(base_cfg, rope_base=float("nan"))
    with pytest.raises(ValueError, match="rope-base"):
        apply_sft_config_overrides(base_cfg, rope_base=float("inf"))
    with pytest.raises(ValueError, match="max-len"):
        apply_sft_config_overrides(base_cfg, seq_len=2048, max_len=4096)
    with pytest.raises(ValueError, match="max-len"):
        apply_sft_config_overrides(base_cfg, max_len=-1)
    # max_len=0 ("keep all") and max_len <= seq_len are accepted
    assert apply_sft_config_overrides(base_cfg, seq_len=32768, max_len=0).seq_len == 32768
    assert apply_sft_config_overrides(base_cfg, seq_len=32768, max_len=32768).seq_len == 32768


def test_mvp_sft_plan_validates_code_large_v2_32k_and_emits_sft_command():
    plan = MVPSFTPlan()
    cfg = plan.validate()
    assert cfg.d_model == 1536
    assert cfg.n_layers == 28
    assert cfg.n_experts == 32
    assert cfg.top_k == 4
    assert cfg.use_engram is True
    assert cfg.seq_len == 32768
    assert cfg.rope_base == 1_000_000.0

    cmd = plan.build_sft_command(python_executable="/usr/bin/python3")
    assert cmd[0] == "/usr/bin/python3"
    assert cmd[1] == "scripts/sft.py"
    assert "--config" in cmd and cmd[cmd.index("--config") + 1] == "config/code-large-v2.yaml"
    assert "--seq-len" in cmd and cmd[cmd.index("--seq-len") + 1] == "32768"
    assert "--rope-base" in cmd and cmd[cmd.index("--rope-base") + 1] == "1000000.0"
    assert "--corpus-form" in cmd and cmd[cmd.index("--corpus-form") + 1] == "dual_mode"

    summary = plan.to_dict()
    assert summary["chat_eos"] == "<|im_end|>"
    assert summary["template"] == "qwen-chatml"
    assert summary["seq_len"] == 32768
    assert summary["model"]["use_engram"] is True


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"seq_len": 2048}, "seq_len >= 32768"),
        ({"seq_len": 0, "allow_short_context": True}, "positive integer"),
        ({"rope_base": 0.0}, "rope_base"),
        ({"rope_base": float("nan")}, "rope_base"),
        ({"max_len": 65536}, "exceeds effective seq_len"),
        ({"base_lr": 0.0}, "base_lr"),
        ({"base_lr": -1e-5}, "base_lr"),
        ({"grad_clip": 0.0}, "grad_clip"),
        ({"corpus_forms": ("reasoning-packed",)}, "pretraining-only"),
        ({"corpus_forms": ()}, "non-empty"),
    ],
)
def test_mvp_sft_plan_rejects_invalid_settings(overrides, match):
    plan = MVPSFTPlan(**overrides)
    with pytest.raises(ValueError, match=match):
        plan.validate()


def test_mvp_sft_plan_allows_short_context_when_explicitly_overridden():
    plan = MVPSFTPlan(
        config_path=Path("config/toy-moe.yaml"),
        seq_len=1024,
        rope_base=10000.0,
        allow_short_context=True,
    )
    cfg = plan.validate()
    assert cfg.seq_len == 1024


# --------------------------------------------------------------------------- #
# 2. 1,000-Dialogue Held-Out Battery (Pass + Fault-Injection Failures)
# --------------------------------------------------------------------------- #

def test_evaluate_chatml_and_tool_battery_passes_1000_dialogues():
    tok = ByteTokenizer()
    battery = build_held_out_dialogue_battery(n_dialogues=1000, seed=42)
    assert len(battery) == 1000
    assert len({c.id for c in battery}) == 1000
    assert {c.category for c in battery} == {
        "refactoring",
        "test_synthesis",
        "architecture_qa",
        "tool_calling",
        "direct_and_fim",
    }

    model = MVPSFTStubModel(tok)
    report = evaluate_chatml_and_tool_battery(
        model,
        tok,
        battery=battery,
        max_new_tokens=256,
        max_reasoning_tokens=1024,
    )
    assert report["passed"] is True
    assert report["n_dialogues"] == 1000
    assert report["n_passed"] == 1000
    assert report["chatml_adherence_rate"] == 1.0
    assert report["tool_schema_adherence_rate"] == 1.0
    assert report["reasoning_activation_rate"] == 1.0
    assert report["direct_think_leakage_count"] == 0
    assert report["max_fim_latency_ms"] == 1000.0
    assert report["fim_latency_passed"] is True
    assert report["sample_failures"] == []


def test_evaluate_chatml_and_tool_battery_enforces_max_fim_latency_ms(monkeypatch):
    import src.train.mvp_sft as mvp_sft_mod

    tok = ByteTokenizer()
    model = MVPSFTStubModel(tok)
    ticks = iter([0.0, 0.05] * 200)  # 50ms per dialogue
    monkeypatch.setattr(mvp_sft_mod.time, "perf_counter", lambda: next(ticks))

    report = evaluate_chatml_and_tool_battery(
        model,
        tok,
        n_dialogues=20,
        max_fim_latency_ms=10.0,
        seed=42,
    )
    assert report["n_passed"] == 20
    assert report["max_fim_latency_ms"] == 10.0
    assert report["fim_p95_latency_ms"] >= 49.0
    assert report["fim_latency_passed"] is False
    assert report["passed"] is False

    # Non-FIM battery ignores max_fim_latency_ms
    non_fim_cases = [
        c for c in build_held_out_dialogue_battery(n_dialogues=10, seed=42) if c.mode != "direct_fim"
    ]
    assert non_fim_cases
    ticks_non_fim = iter([0.0, 0.05] * 50)
    monkeypatch.setattr(mvp_sft_mod.time, "perf_counter", lambda: next(ticks_non_fim))
    non_fim_report = evaluate_chatml_and_tool_battery(
        model,
        tok,
        battery=non_fim_cases,
        max_fim_latency_ms=10.0,
        seed=42,
    )
    assert non_fim_report["fim_latency_passed"] is True
    assert non_fim_report["passed"] is True


def test_evaluate_chatml_and_tool_battery_fails_on_single_chatml_corruption():
    tok = ByteTokenizer()
    model = MVPSFTStubModel(tok, corrupt_chatml_every=25)
    report = evaluate_chatml_and_tool_battery(model, tok, n_dialogues=50, seed=42)
    assert report["passed"] is False
    assert report["chatml_adherence_rate"] < 1.0
    assert report["n_failed"] >= 1


def test_evaluate_chatml_and_tool_battery_fails_on_tool_schema_error():
    tok = ByteTokenizer()
    model = MVPSFTStubModel(tok, corrupt_tool_schema=True)
    report = evaluate_chatml_and_tool_battery(model, tok, n_dialogues=25, seed=42)
    assert report["passed"] is False
    assert report["tool_schema_adherence_rate"] < 1.0
    assert any(
        any("missing required" in v for v in f["violations"])
        for f in report["sample_failures"]
    )


def test_evaluate_chatml_and_tool_battery_fails_on_unclosed_think():
    tok = ByteTokenizer()
    model = MVPSFTStubModel(tok, unclosed_think=True)
    report = evaluate_chatml_and_tool_battery(model, tok, n_dialogues=20, seed=42)
    assert report["passed"] is False
    assert report["reasoning_activation_rate"] < 1.0


def test_evaluate_chatml_and_tool_battery_fails_on_direct_think_leak():
    tok = ByteTokenizer()
    model = MVPSFTStubModel(tok, leak_think_on_direct=True)
    report = evaluate_chatml_and_tool_battery(model, tok, n_dialogues=25, seed=42)
    assert report["passed"] is False
    assert report["direct_think_leakage_count"] > 0


# --------------------------------------------------------------------------- #
# 3. Multi-File 32k Repository Context Retention Probes
# --------------------------------------------------------------------------- #

def test_evaluate_multifile_context_retention_passes_up_to_32k():
    tok = ByteTokenizer()
    probes = build_multifile_context_probes(
        tok,
        context_lengths=(4096, 8192, 16384, 32768),
        seed=42,
    )
    assert len(probes) == 4
    assert probes[-1].actual_prompt_tokens >= 32768
    # Verify needles are distributed across beginning (~10%), middle (~50%), and end (~90%)
    for probe in probes:
        assert probe.actual_prompt_tokens >= probe.target_context_tokens
        body = probe.messages[1]["content"]
        a_pos = body.find(probe.expected_facts[0]) / len(body)
        m_pos = body.find(probe.expected_facts[1]) / len(body)
        o_pos = body.find(probe.expected_facts[2]) / len(body)
        assert 0.02 <= a_pos <= 0.25, f"alpha needle not near beginning: {a_pos:.2f}"
        assert 0.35 <= m_pos <= 0.65, f"middle needle not near middle: {m_pos:.2f}"
        assert 0.75 <= o_pos <= 0.98, f"omega needle not near end: {o_pos:.2f}"

    model = MVPSFTStubModel(tok)
    report = evaluate_multifile_context_retention(model, tok, probes=probes)
    assert report["passed"] is True
    assert report["n_probes"] == 4
    assert report["n_passed"] == 4
    assert report["overall_retention_rate"] == 1.0
    assert report["chatml_adherence_rate"] == 1.0
    assert report["max_verified_context_tokens"] >= 32768


def test_evaluate_multifile_context_retention_fails_when_degraded_before_32k():
    tok = ByteTokenizer()
    model = MVPSFTStubModel(tok, context_retention_limit=16384)
    report = evaluate_multifile_context_retention(
        model,
        tok,
        context_lengths=(4096, 8192, 16384, 32768),
        seed=42,
    )
    assert report["passed"] is False
    assert report["overall_retention_rate"] < 1.0
    assert report["max_verified_context_tokens"] < 32768
    failed_32k = [p for p in report["probes"] if p["target_context_tokens"] == 32768]
    assert failed_32k and failed_32k[0]["passed"] is False


def test_evaluate_multifile_context_retention_partial_threshold_and_temperature_validation():
    tok = ByteTokenizer()
    probes = build_multifile_context_probes(tok, context_lengths=(1024,), seed=42)
    alpha_val, mid_val, omega_val = probes[0].expected_facts

    class _TwoOfThreeStubModel(MVPSFTStubModel):
        def _plan_response_ids(self, prompt_ids):
            reply = (
                f"<think>\nCheck files.\n</think>\n"
                f"ALPHA={alpha_val}; OMEGA={omega_val}<|im_end|>"
            )
            return list(self.tokenizer.encode(reply))

    model = _TwoOfThreeStubModel(tok)

    # 2/3 recalled (~0.6667) >= 0.6 -> passes with missing_facts informational only
    pass_report = evaluate_multifile_context_retention(
        model,
        tok,
        probes=probes,
        min_retention_rate=0.6,
    )
    assert pass_report["passed"] is True
    assert pass_report["n_passed"] == 1
    p_pass = pass_report["probes"][0]
    assert p_pass["passed"] is True
    assert p_pass["recalled_facts"] == 2
    assert p_pass["expected_facts"] == 3
    assert p_pass["missing_facts"] == [mid_val]
    assert p_pass["violations"] == []

    # 2/3 recalled < 0.7 -> fails and records missing cross-file facts violation
    fail_report = evaluate_multifile_context_retention(
        model,
        tok,
        probes=probes,
        min_retention_rate=0.7,
    )
    assert fail_report["passed"] is False
    p_fail = fail_report["probes"][0]
    assert p_fail["passed"] is False
    assert p_fail["missing_facts"] == [mid_val]
    assert any("missing cross-file facts" in v for v in p_fail["violations"])

    for bad_temp in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="temperature"):
            evaluate_multifile_context_retention(model, tok, probes=probes, temperature=bad_temp)


# --------------------------------------------------------------------------- #
# 4. CLI Round-Trips (plan, build-data, verify pass & strict fail)
# --------------------------------------------------------------------------- #

def _run_mvp_sft_cli(*args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/mvp_sft.py"), *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_mvp_sft_plan_build_data_and_verify(tmp_path):
    # 1. plan
    plan_json = tmp_path / "plan.json"
    res_plan = _run_mvp_sft_cli("plan", "--json-out", str(plan_json))
    assert res_plan.returncode == 0, res_plan.stderr
    assert "scripts/sft.py" in res_plan.stdout
    assert "--seq-len 32768" in res_plan.stdout
    summary = json.loads(plan_json.read_text())
    assert summary["seq_len"] == 32768
    assert summary["rope_base"] == 1_000_000.0

    # 2. build-data
    shared_root = tmp_path / "shared"
    res_data = _run_mvp_sft_cli(
        "build-data",
        "--sources",
        "mvp_repo",
        "handauthored",
        "--byte-fallback",
        "--seq-len",
        "32768",
        "--max-seq-len",
        "32768",
        "--out-root",
        str(shared_root),
    )
    assert res_data.returncode == 0, res_data.stderr
    assert "mvp dual_mode sft:" in res_data.stdout
    man_path = shared_root / "sft" / "tokenized" / tokenized_dir_name("m12", 32768) / "dual_mode-manifest.json"
    assert man_path.exists()

    # 3. verify --stub-model --byte-fallback --strict (passing exit 0)
    verify_json = tmp_path / "verify_pass.json"
    res_pass = _run_mvp_sft_cli(
        "verify",
        "--stub-model",
        "--byte-fallback",
        "--n-dialogues",
        "50",
        "--context-lengths",
        "4096",
        "32768",
        "--json-out",
        str(verify_json),
        "--strict",
    )
    assert res_pass.returncode == 0, f"STDOUT:\n{res_pass.stdout}\nSTDERR:\n{res_pass.stderr}"
    assert "PASS" in res_pass.stdout
    v_report = json.loads(verify_json.read_text())
    assert v_report["passed"] is True
    assert v_report["multifile_context"]["max_verified_context_tokens"] >= 32768

    # 4. verify with fault injection -> strict exit 1
    res_fail_tool = _run_mvp_sft_cli(
        "verify",
        "--stub-model",
        "--byte-fallback",
        "--n-dialogues",
        "25",
        "--context-lengths",
        "4096",
        "--stub-corrupt-tool-schema",
        "--strict",
    )
    assert res_fail_tool.returncode == 1
    assert "FAIL" in res_fail_tool.stdout

    res_fail_ctx = _run_mvp_sft_cli(
        "verify",
        "--stub-model",
        "--byte-fallback",
        "--n-dialogues",
        "10",
        "--context-lengths",
        "4096",
        "32768",
        "--stub-context-limit",
        "8192",
        "--strict",
    )
    assert res_fail_ctx.returncode == 1
    assert "FAIL context" in res_fail_ctx.stdout

    for fault_flags in (
        ("--stub-corrupt-chatml-every", "5"),
        ("--stub-unclosed-think",),
        ("--stub-leak-direct-think",),
    ):
        res_fault = _run_mvp_sft_cli(
            "verify",
            "--stub-model",
            "--byte-fallback",
            "--n-dialogues",
            "15",
            "--context-lengths",
            "4096",
            *fault_flags,
            "--strict",
        )
        assert res_fault.returncode == 1, f"expected strict exit 1 for {fault_flags}"
        assert "FAIL" in res_fault.stdout


# --------------------------------------------------------------------------- #
# 5. Backend-Gated E2E Test: scripts/sft.py --seq-len --rope-base on toy-moe
# --------------------------------------------------------------------------- #

@pytest.mark.skipif(
    not _HAS_BACKEND,
    reason="no hardware backend (mlx/torch) available for E2E scripts/sft.py test",
)
def test_e2e_scripts_sft_with_seq_len_and_rope_base_overrides(tmp_path):
    """Run real scripts/sft.py with --seq-len and --rope-base overrides on toy-moe + mvp_repo."""
    from src.model.backend import get_backend
    from src.train.checkpoint import load_weights_dict, save_weights

    backend = get_backend("auto")

    base_cfg_dict = yaml.safe_load((REPO_ROOT / "config/toy-moe.yaml").read_text())
    base_cfg_dict["seq_len"] = 512
    base_cfg_dict["rope_base"] = 10000.0
    base_cfg_dict["moe_balance_rate"] = 0.001
    cfg_path = tmp_path / "toy-moe-base.yaml"
    cfg_path.write_text(yaml.safe_dump(base_cfg_dict), encoding="utf-8")

    # Initialize base weights at base seq_len=512
    cfg = load_config(str(cfg_path))
    model = backend.model_cls(cfg)
    init_weights = tmp_path / "init_weights.safetensors"
    save_weights(model._portable_state_dict(), str(init_weights))

    # Build dual_mode corpus at overridden seq_len=2048 using mvp_repo + handauthored
    shared_root = tmp_path / "shared"
    rows = list(compose_dual_mode_sources(["mvp_repo", "handauthored"]))
    build_dual_mode_sft(
        rows,
        shared_root,
        tokenizer="m12",
        seq_len=2048,
        max_seq_len=2048,
        byte_fallback=True,
    )
    tok_dir = shared_root / "sft" / "tokenized" / tokenized_dir_name("m12", 2048)
    out_dir = tmp_path / "mvp_sft_out"

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    res = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/sft.py"),
            "--config",
            str(cfg_path),
            "--seq-len",
            "2048",
            "--rope-base",
            "1000000.0",
            "--data",
            str(tok_dir),
            "--corpus-form",
            "dual_mode",
            "--init",
            str(init_weights),
            "--out",
            str(out_dir),
            "--total-steps",
            "2",
            "--batch-size",
            "2",
            "--grad-accum",
            "1",
            "--base-lr",
            "1e-4",
            "--log-every",
            "1",
            "--eval-every",
            "1",
            "--eval-batches",
            "2",
            "--val-frac",
            "0.2",
            "--seed",
            "42",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"scripts/sft.py failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "forms=dual_mode" in res.stdout

    saved_weights = load_weights_dict(out_dir / "weights.safetensors")
    assert any("moe_route_bias" in k for k in saved_weights)

    metrics = [
        json.loads(line)
        for line in (out_dir / "metrics.jsonl").read_text().splitlines()
        if line.strip()
    ]
    val_losses = [r["val_loss"] for r in metrics if "val_loss" in r]
    assert val_losses and all(math.isfinite(v) and v > 0.0 for v in val_losses)


@pytest.mark.skipif(
    not _HAS_BACKEND,
    reason="no hardware backend (mlx/torch) available for scripts/mvp_sft.py verify CLI test",
)
def test_cli_mvp_sft_verify_real_model_without_pythonpath():
    """Verify scripts/mvp_sft.py verify runs with a real backend when PYTHONPATH is unset."""
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    res = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/mvp_sft.py"),
            "verify",
            "--config",
            "config/toy-moe.yaml",
            "--byte-fallback",
            "--n-dialogues",
            "1",
            "--context-lengths",
            "256",
            "--max-new-tokens",
            "4",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "mvp_sft verify [" in res.stdout

"""Tests for POC Small MoE dual-mode SFT orchestration and verification battery (#424)."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from src.data.dual_mode_sft import build_dual_mode_sft, handauthored_dual_mode_records
from src.data.storage import tokenized_dir_name
from src.data.tokenize import ByteTokenizer
from src.train.poc_sft import (
    DEFAULT_PROMPT_BATTERY,
    DualModeStubModel,
    POCSFTPlan,
    PromptBatteryCase,
    evaluate_dual_mode_battery,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# 1. POCSFTPlan validation & command emission
# --------------------------------------------------------------------------- #

def test_poc_sft_plan_validates_small_moe_and_builds_sft_command():
    plan = POCSFTPlan(
        config_path=Path("config/code-small-moe.yaml"),
        init_checkpoint=Path("runs/small_moe_poc/weights.safetensors"),
        data_dir=Path("data/shared/sft/tokenized/m12-2k"),
        out_dir=Path("runs/poc_sft_dual_mode"),
        corpus_forms=("dual_mode",),
        epochs=2,
        batch_size=4,
        grad_accum=8,
        base_lr=2e-5,
    )
    cfg = plan.validate()
    assert cfg.d_model == 768
    assert cfg.n_layers == 56
    assert cfg.n_experts == 8
    assert cfg.moe_balance_rate == 0.001

    cmd = plan.build_sft_command(python_executable="/usr/bin/python3")
    assert cmd[0] == "/usr/bin/python3"
    assert cmd[1] == "scripts/sft.py"
    assert "--corpus-form" in cmd and cmd[cmd.index("--corpus-form") + 1] == "dual_mode"
    assert "--config" in cmd and cmd[cmd.index("--config") + 1] == "config/code-small-moe.yaml"

    summary = plan.to_dict()
    assert summary["chat_eos"] == "<|im_end|>"
    assert summary["template"] == "qwen-chatml"
    assert summary["model"]["n_experts"] == 8


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"base_lr": 0.0}, "base_lr"),
        ({"base_lr": -1e-5}, "base_lr"),
        ({"batch_size": 0}, "batch_size"),
        ({"grad_accum": 0}, "grad_accum"),
        ({"epochs": 0}, "epochs"),
        ({"val_frac": 1.0}, "val_frac"),
        ({"max_len": 4096}, "exceeds model config seq_len"),
        ({"corpus_forms": ("reasoning-packed",)}, "pretraining-only"),
        ({"corpus_forms": ()}, "non-empty"),
    ],
)
def test_poc_sft_plan_rejects_invalid_hyperparameters(overrides, match):
    plan = POCSFTPlan(**overrides)
    with pytest.raises(ValueError, match=match):
        plan.validate()


# --------------------------------------------------------------------------- #
# 2. Dual-mode prompt battery verification (pass & failure modes)
# --------------------------------------------------------------------------- #

def test_evaluate_dual_mode_battery_passes_compliant_model():
    tok = ByteTokenizer()
    model = DualModeStubModel(tok)
    report = evaluate_dual_mode_battery(
        model,
        tok,
        max_new_tokens=512,
        max_reasoning_tokens=256,
        max_fim_latency_ms=1000.0,
    )
    assert report["passed"] is True
    assert report["n_cases"] == len(DEFAULT_PROMPT_BATTERY)
    assert report["n_passed"] == len(DEFAULT_PROMPT_BATTERY)
    assert report["format_compliance_rate"] == 1.0
    assert report["fim_think_leakage_count"] == 0
    assert report["complex_reasoning_activation_rate"] == 1.0
    assert report["fim_latency_passed"] is True
    assert report["fim_p95_latency_ms"] < 1000.0


def test_evaluate_dual_mode_battery_fails_on_fim_think_leakage():
    tok = ByteTokenizer()
    model = DualModeStubModel(tok, leak_think_on_fim=True)
    report = evaluate_dual_mode_battery(
        model,
        tok,
        max_new_tokens=512,
        max_reasoning_tokens=256,
        max_fim_latency_ms=1000.0,
    )
    assert report["passed"] is False
    assert report["fim_think_leakage_count"] > 0
    assert report["format_compliance_rate"] < 1.0
    fim_failures = [c for c in report["cases"] if c["mode"] == "direct_fim" and not c["passed"]]
    assert fim_failures
    assert any("leaked <think>" in v for v in fim_failures[0]["violations"])


def test_evaluate_dual_mode_battery_fails_on_unclosed_think():
    tok = ByteTokenizer()
    model = DualModeStubModel(tok, unclosed_think=True)
    report = evaluate_dual_mode_battery(
        model,
        tok,
        max_new_tokens=512,
        max_reasoning_tokens=256,
        max_fim_latency_ms=1000.0,
    )
    assert report["passed"] is False
    assert report["complex_reasoning_activation_rate"] < 1.0
    assert report["format_compliance_rate"] < 1.0
    reas_failures = [c for c in report["cases"] if c["mode"] == "reasoning" and not c["passed"]]
    assert reas_failures
    assert any("missing </think>" in v for v in reas_failures[0]["violations"])


def test_evaluate_dual_mode_battery_fails_on_fim_latency_exceeding_budget():
    tok = ByteTokenizer()
    model = DualModeStubModel(tok, fim_delay_ms=15.0)
    report = evaluate_dual_mode_battery(
        model,
        tok,
        max_new_tokens=512,
        max_reasoning_tokens=256,
        max_fim_latency_ms=5.0,
    )
    assert report["format_compliance_rate"] == 1.0
    assert report["fim_latency_passed"] is False
    assert report["fim_p95_latency_ms"] >= 5.0
    assert report["passed"] is False


def test_evaluate_dual_mode_battery_fails_when_chat_truncated_without_im_end():
    tok = ByteTokenizer()
    model = DualModeStubModel(tok)
    report = evaluate_dual_mode_battery(
        model,
        tok,
        max_new_tokens=64,
        max_reasoning_tokens=256,
        max_fim_latency_ms=1000.0,
    )
    assert report["passed"] is False
    assert report["format_compliance_rate"] < 1.0
    assert any(
        "did not terminate cleanly on <|im_end|>" in v
        for c in report["cases"]
        for v in c["violations"]
    )


def test_evaluate_dual_mode_battery_allows_think_tags_in_fim_prompt_only():
    tok = ByteTokenizer()
    model = DualModeStubModel(tok)
    case = PromptBatteryCase(
        id="fim_with_think_in_prefix",
        mode="direct_fim",
        language="python",
        prompt=(
            '<|fim_prefix|>THINK = "<think>"\nCLOSE = "</think>"\n'
            "def clamp(x: float, lo: float, hi: float) -> float:\n    "
            "<|fim_suffix|>\n<|fim_middle|>"
        ),
    )
    report = evaluate_dual_mode_battery(
        model,
        tok,
        battery=[case],
        max_new_tokens=256,
        max_fim_latency_ms=1000.0,
    )
    assert report["passed"] is True
    assert report["fim_think_leakage_count"] == 0


class _SpecialTokenByteTokenizer:
    """Lightweight byte tokenizer mapping dual-mode special tokens to single token IDs."""

    SPECIAL_TOKENS = (
        "<|fim_prefix|>",
        "<|fim_suffix|>",
        "<|fim_middle|>",
        "<think>",
        "</think>",
        "<|im_end|>",
        "<|im_start|>",
    )

    def __init__(self):
        self._tok_to_id = {tok: 256 + i for i, tok in enumerate(self.SPECIAL_TOKENS)}
        self._id_to_tok = {tid: tok for tok, tid in self._tok_to_id.items()}
        self.vocab_size = 256 + len(self.SPECIAL_TOKENS)
        self.unk_token_id = None

    def __len__(self) -> int:
        return self.vocab_size

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._tok_to_id.get(token, -1)

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        i = 0
        n = len(text)
        while i < n:
            matched = False
            for tok, tid in self._tok_to_id.items():
                if text.startswith(tok, i):
                    ids.append(tid)
                    i += len(tok)
                    matched = True
                    break
            if not matched:
                ids.extend(text[i].encode("utf-8"))
                i += 1
        return ids

    def decode(self, ids) -> str:
        parts: list[str] = []
        buf = bytearray()
        for raw_id in ids:
            tid = int(raw_id)
            if tid in self._id_to_tok:
                if buf:
                    parts.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                parts.append(self._id_to_tok[tid])
            elif 0 <= tid < 256:
                buf.append(tid)
        if buf:
            parts.append(buf.decode("utf-8", errors="replace"))
        return "".join(parts)


def test_evaluate_dual_mode_battery_with_single_token_special_ids_and_active_gate():
    from src.serve.generate import resolve_chat_eos_id
    from src.train.poc_sft import _resolve_single_token_id

    tok = _SpecialTokenByteTokenizer()
    assert _resolve_single_token_id(tok, "<|fim_prefix|>") == 256
    assert _resolve_single_token_id(tok, "<think>") == 259
    assert _resolve_single_token_id(tok, "</think>") == 260
    assert resolve_chat_eos_id(tok, "<|im_end|>") == 261

    # 1. Compliant model passes full battery using eos_id=im_end_id and token-level reasoning length
    model = DualModeStubModel(tok)
    report = evaluate_dual_mode_battery(
        model,
        tok,
        max_new_tokens=512,
        max_reasoning_tokens=256,
        max_fim_latency_ms=1000.0,
    )
    assert report["passed"] is True
    assert report["format_compliance_rate"] == 1.0
    assert report["fim_think_leakage_count"] == 0
    assert report["complex_reasoning_activation_rate"] == 1.0
    assert all(c["n_tokens"] < 512 for c in report["cases"])

    # 2. Active AdaptiveReasoningGate logit suppression in FIM mode:
    #    Model puts peak logit on single-token <think> at step 0 of a FIM prompt;
    #    the gate must mask <think> to -inf so the fallback token + valid completion are emitted.
    class _FimThinkAttemptModel(DualModeStubModel):
        def _plan_response_ids(self, prompt_ids):
            return tok.encode("<think>return max(lo, min(x, hi))<|im_end|>")

    fim_case = next(c for c in DEFAULT_PROMPT_BATTERY if c.mode == "direct_fim")
    suppressed_report = evaluate_dual_mode_battery(
        _FimThinkAttemptModel(tok),
        tok,
        battery=[fim_case],
        max_new_tokens=128,
        max_reasoning_tokens=64,
        max_fim_latency_ms=1000.0,
    )
    assert suppressed_report["passed"] is True
    assert suppressed_report["fim_think_leakage_count"] == 0
    assert suppressed_report["format_compliance_rate"] == 1.0


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"max_new_tokens": 0}, "max_new_tokens"),
        ({"max_reasoning_tokens": 0}, "max_reasoning_tokens"),
        ({"max_fim_latency_ms": 0.0}, "max_fim_latency_ms"),
        ({"max_fim_latency_ms": -5.0}, "max_fim_latency_ms"),
        ({"temperature": -0.1}, "temperature"),
    ],
)
def test_evaluate_dual_mode_battery_rejects_invalid_arguments(kwargs, match):
    tok = ByteTokenizer()
    model = DualModeStubModel(tok)
    with pytest.raises(ValueError, match=match):
        evaluate_dual_mode_battery(model, tok, **kwargs)


# --------------------------------------------------------------------------- #
# 3. CLI tests for scripts/poc_sft.py (plan, build-data, verify)
# --------------------------------------------------------------------------- #

def _run_poc_sft_cli(*args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/poc_sft.py"), *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_poc_sft_cli_plan_build_data_and_verify(tmp_path):
    # 1. plan
    plan_json = tmp_path / "plan.json"
    res_plan = _run_poc_sft_cli(
        "plan",
        "--config",
        "config/code-small-moe.yaml",
        "--json-out",
        str(plan_json),
    )
    assert res_plan.returncode == 0, res_plan.stderr
    assert "scripts/sft.py" in res_plan.stdout
    assert "--corpus-form dual_mode" in res_plan.stdout
    plan_data = json.loads(plan_json.read_text())
    assert plan_data["chat_eos"] == "<|im_end|>"

    # 2. build-data
    res_data = _run_poc_sft_cli(
        "build-data",
        "--sources",
        "handauthored",
        "--byte-fallback",
        "--out-root",
        str(tmp_path / "shared"),
        "--seq-len",
        "2048",
        "--max-seq-len",
        "2048",
    )
    assert res_data.returncode == 0, res_data.stderr
    assert (tmp_path / "shared" / "sft" / "tokenized" / "m12-2k" / "dual_mode.jsonl").exists()

    # 3. verify --stub-model --strict (pass -> exit 0)
    ver_json = tmp_path / "verify_pass.json"
    res_pass = _run_poc_sft_cli(
        "verify",
        "--stub-model",
        "--byte-fallback",
        "--max-new-tokens",
        "512",
        "--strict",
        "--json-out",
        str(ver_json),
    )
    assert res_pass.returncode == 0, res_pass.stderr
    assert "PASS" in res_pass.stdout
    assert json.loads(ver_json.read_text())["passed"] is True

    # 4. verify --stub-model --stub-leak-fim-think --strict (fail -> exit 1)
    res_fail = _run_poc_sft_cli(
        "verify",
        "--stub-model",
        "--byte-fallback",
        "--max-new-tokens",
        "512",
        "--stub-leak-fim-think",
        "--strict",
    )
    assert res_fail.returncode == 1
    assert "FAIL" in res_fail.stdout

    # 5. verify --stub-model --stub-fim-delay-ms 20 --max-fim-latency-ms 5 --strict (fail -> exit 1)
    res_slow = _run_poc_sft_cli(
        "verify",
        "--stub-model",
        "--byte-fallback",
        "--stub-fim-delay-ms",
        "20",
        "--max-fim-latency-ms",
        "5",
        "--strict",
    )
    assert res_slow.returncode == 1
    assert "FAIL fim_latency:" in res_slow.stdout
    assert ">=" in res_slow.stdout


# --------------------------------------------------------------------------- #
# 4. End-to-end scripts/sft.py --corpus-form dual_mode on toy-moe + LFB
# --------------------------------------------------------------------------- #

def test_e2e_scripts_sft_dual_mode_on_toy_moe_with_loss_free_balancing(tmp_path):
    """Run real scripts/sft.py --corpus-form dual_mode on toy-moe with Loss-Free Balancing."""
    try:
        from src.model.backend import get_backend
        from src.model.blocks import load_config
        from src.train.checkpoint import load_weights_dict, save_weights

        backend = get_backend("auto")
    except (ImportError, ModuleNotFoundError, SystemExit):
        pytest.skip("no hardware backend (torch/mlx) available for E2E scripts/sft.py test")

    # Derive a byte-fallback toy-moe config with Loss-Free Balancing enabled and seq_len=1024
    base_cfg_dict = yaml.safe_load((REPO_ROOT / "config/toy-moe.yaml").read_text())
    base_cfg_dict["seq_len"] = 1024
    base_cfg_dict["moe_balance_rate"] = 0.001
    cfg_path = tmp_path / "toy-moe-lfb.yaml"
    cfg_path.write_text(yaml.safe_dump(base_cfg_dict), encoding="utf-8")

    # Initialize & save portable base weights for --init
    cfg = load_config(str(cfg_path))
    model = backend.model_cls(cfg)
    init_weights = tmp_path / "init_weights.safetensors"
    save_weights(model._portable_state_dict(), str(init_weights))

    # Build dual-mode corpus with byte-fallback
    shared_root = tmp_path / "shared"
    build_dual_mode_sft(
        handauthored_dual_mode_records(),
        shared_root,
        tokenizer="m12",
        seq_len=1024,
        max_seq_len=1024,
        byte_fallback=True,
    )
    tok_dir = shared_root / "sft" / "tokenized" / tokenized_dir_name("m12", 1024)
    out_dir = tmp_path / "sft_out"

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    res = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/sft.py"),
            "--config",
            str(cfg_path),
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
            "0",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"scripts/sft.py failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "forms=dual_mode" in res.stdout

    saved_weights_path = out_dir / "weights.safetensors"
    assert saved_weights_path.exists()
    saved_weights = load_weights_dict(saved_weights_path)
    # Loss-Free Balancing route bias keys must round-trip cleanly in portable weights
    assert any("moe_route_bias" in k for k in saved_weights)

    metrics_path = out_dir / "metrics.jsonl"
    assert metrics_path.exists()
    rows = [json.loads(line) for line in metrics_path.read_text().splitlines() if line.strip()]
    val_losses = [r["val_loss"] for r in rows if "val_loss" in r]
    assert val_losses and all(math.isfinite(v) and v > 0.0 for v in val_losses)

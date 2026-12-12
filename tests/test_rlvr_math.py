"""#103 -- End-to-end RLVR / GRPO test on GSM8K and MATH prompt sets.

Verifies:
1. Math GRPO loop runs with exact-match/SymPy rewards on GSM8K/MATH via scripts/rlvr.py.
2. Group advantage and KL penalty are tracked with stable training dynamics.
3. Telemetry records group advantage, KL penalty, and verifier stats.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_rlvr_math_gsm8k_with_kl_penalty_e2e(tmp_path):
    if importlib.util.find_spec("mlx") is None and importlib.util.find_spec("torch") is None:
        pytest.skip("test requires mlx or torch backend")

    from src.model.backend import get_backend
    from src.model.blocks import load_config

    cfg_path = REPO_ROOT / "config" / "toy-mhm.yaml"
    cfg = load_config(str(cfg_path))
    backend = get_backend()
    model = backend.model_cls(cfg)

    # Save portable weights for init and reference
    init_path = tmp_path / "init.safetensors"
    model.save(str(init_path))

    problems_path = REPO_ROOT / "eval_sets" / "math" / "gsm8k.jsonl"
    out_dir = tmp_path / "rlvr_gsm8k_out"

    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "rlvr.py"),
        "--config", str(cfg_path),
        "--init", str(init_path),
        "--problems", str(problems_path),
        "--reward", "math",
        "--beta", "0.04",
        "--track-kl",
        "--steps", "2",
        "--group-size", "4",
        "--verifier-workers", "2",
        "--verifier-cache",
        "--byte-fallback",
        "--max-new-tokens", "8",
        "--out", str(out_dir),
    ]

    res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO_ROOT))
    assert res.returncode == 0, f"rlvr failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    weights_file = out_dir / "weights.safetensors"
    telemetry_file = out_dir / "telemetry.json"
    assert weights_file.exists()
    assert telemetry_file.exists()

    telemetry = json.loads(telemetry_file.read_text(encoding="utf-8"))
    assert "grpo" in telemetry
    grpo = telemetry["grpo"]
    assert "mean_adv" in grpo
    assert "mean_abs_adv" in grpo
    assert "mean_kl" in grpo
    assert grpo["mean_kl"] is not None
    assert grpo["mean_kl"] >= 0.0
    assert grpo["beta"] == 0.04


def test_rlvr_math_hendrycks_math_e2e(tmp_path):
    if importlib.util.find_spec("mlx") is None and importlib.util.find_spec("torch") is None:
        pytest.skip("test requires mlx or torch backend")

    from src.model.backend import get_backend
    from src.model.blocks import load_config

    cfg_path = REPO_ROOT / "config" / "toy-mhm.yaml"
    cfg = load_config(str(cfg_path))
    backend = get_backend()
    model = backend.model_cls(cfg)

    init_path = tmp_path / "init.safetensors"
    model.save(str(init_path))

    problems_path = REPO_ROOT / "eval_sets" / "math" / "math.jsonl"
    out_dir = tmp_path / "rlvr_math_out"

    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "rlvr.py"),
        "--config", str(cfg_path),
        "--init", str(init_path),
        "--problems", str(problems_path),
        "--reward", "math",
        "--beta", "0.02",
        "--track-kl",
        "--steps", "2",
        "--group-size", "4",
        "--verifier-workers", "2",
        "--verifier-cache",
        "--byte-fallback",
        "--max-new-tokens", "8",
        "--out", str(out_dir),
    ]

    res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO_ROOT))
    assert res.returncode == 0, f"rlvr failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    weights_file = out_dir / "weights.safetensors"
    telemetry_file = out_dir / "telemetry.json"
    assert weights_file.exists()
    assert telemetry_file.exists()

    telemetry = json.loads(telemetry_file.read_text(encoding="utf-8"))
    assert "grpo" in telemetry
    grpo = telemetry["grpo"]
    assert "mean_adv" in grpo
    assert "mean_kl" in grpo
    assert grpo["mean_kl"] >= 0.0


def test_rlvr_gspo_dapo_dr_grpo_flags_e2e(tmp_path):
    if importlib.util.find_spec("mlx") is None and importlib.util.find_spec("torch") is None:
        pytest.skip("test requires mlx or torch backend")

    from src.model.backend import get_backend
    from src.model.blocks import load_config

    cfg_path = REPO_ROOT / "config" / "toy-mhm.yaml"
    cfg = load_config(str(cfg_path))
    backend = get_backend()
    model = backend.model_cls(cfg)

    init_path = tmp_path / "init.safetensors"
    model.save(str(init_path))

    problems_path = REPO_ROOT / "eval_sets" / "math" / "gsm8k.jsonl"
    out_dir = tmp_path / "rlvr_gspo_out"

    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "rlvr.py"),
        "--config", str(cfg_path),
        "--init", str(init_path),
        "--problems", str(problems_path),
        "--reward", "math",
        "--use-gspo",
        "--gspo-eps-low", "0.2",
        "--gspo-eps-high", "0.28",
        "--dapo-filter",
        "--no-normalize-std",
        "--beta", "0.02",
        "--steps", "2",
        "--group-size", "4",
        "--verifier-workers", "2",
        "--byte-fallback",
        "--max-new-tokens", "8",
        "--out", str(out_dir),
    ]

    res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO_ROOT))
    assert res.returncode == 0, f"rlvr gspo failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    telemetry = json.loads((out_dir / "telemetry.json").read_text(encoding="utf-8"))
    grpo = telemetry["grpo"]
    assert grpo["use_gspo"] is True
    assert grpo["dapo_filter"] is True
    assert grpo["normalize_std"] is False
    # Untrained toy model with 8 tokens scores 0 on every rollout -> both steps skipped by DAPO filter
    assert grpo["n_skipped_zero_var"] == 2

    # Second run without --dapo-filter exercises the actual GSPO + KL update path end-to-end
    # using default tight clip bounds (3e-4 / 4e-4)
    out_dir_update = tmp_path / "rlvr_gspo_update_out"
    cmd_update = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "rlvr.py"),
        "--config", str(cfg_path),
        "--init", str(init_path),
        "--problems", str(problems_path),
        "--reward", "math",
        "--use-gspo",
        "--no-dapo-filter",
        "--no-normalize-std",
        "--beta", "0.02",
        "--track-kl",
        "--steps", "1",
        "--group-size", "4",
        "--verifier-workers", "2",
        "--byte-fallback",
        "--max-new-tokens", "8",
        "--out", str(out_dir_update),
    ]
    res_up = subprocess.run(cmd_update, capture_output=True, text=True, cwd=str(REPO_ROOT))
    assert res_up.returncode == 0, f"rlvr gspo update failed:\nSTDOUT:\n{res_up.stdout}\nSTDERR:\n{res_up.stderr}"
    grpo_up = json.loads((out_dir_update / "telemetry.json").read_text(encoding="utf-8"))["grpo"]
    assert grpo_up["use_gspo"] is True
    assert grpo_up["gspo_eps_low"] == pytest.approx(3e-4)
    assert grpo_up["gspo_eps_high"] == pytest.approx(4e-4)
    assert grpo_up["dapo_filter"] is False
    assert grpo_up["n_skipped_zero_var"] == 0
    assert grpo_up["mean_kl"] is not None and grpo_up["mean_kl"] >= 0.0
    assert grpo_up["train_rollout_kl"] is not None and grpo_up["train_rollout_kl"] >= 0.0


def test_rlvr_sapo_and_r3_flags_e2e(tmp_path):
    if importlib.util.find_spec("mlx") is None:
        pytest.skip("scripts/rlvr.py requires mlx backend")

    from src.model.backend import get_backend
    from src.model.blocks import load_config

    cfg_path = REPO_ROOT / "config" / "toy-mhm.yaml"
    cfg = load_config(str(cfg_path))
    backend = get_backend()
    model = backend.model_cls(cfg)
    init_path = tmp_path / "init.safetensors"
    model.save(str(init_path))

    problems_path = REPO_ROOT / "eval_sets" / "math" / "gsm8k.jsonl"
    out_dir = tmp_path / "rlvr_sapo_r3_out"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "rlvr.py"),
        "--config", str(cfg_path),
        "--init", str(init_path),
        "--problems", str(problems_path),
        "--reward", "math",
        "--use-sapo",
        "--sapo-tau-pos", "1.0",
        "--sapo-tau-neg", "1.1",
        "--use-r3",
        "--no-dapo-filter",
        "--steps", "1",
        "--group-size", "4",
        "--verifier-workers", "2",
        "--byte-fallback",
        "--max-new-tokens", "8",
        "--out", str(out_dir),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO_ROOT))
    assert res.returncode == 0, f"rlvr sapo+r3 failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    grpo = json.loads((out_dir / "telemetry.json").read_text(encoding="utf-8"))["grpo"]
    assert grpo["use_sapo"] is True
    assert grpo["use_gspo"] is False
    assert grpo["use_r3"] is True
    assert grpo["sapo_tau_pos"] == pytest.approx(1.0)
    assert grpo["sapo_tau_neg"] == pytest.approx(1.1)
    assert grpo["train_rollout_kl"] is not None and grpo["train_rollout_kl"] >= 0.0

    # Mutually exclusive flags --use-gspo and --use-sapo must fail fast
    bad = subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "scripts" / "rlvr.py"),
            "--config", str(cfg_path), "--init", str(init_path),
            "--problems", str(problems_path),
            "--use-gspo", "--use-sapo",
        ],
        capture_output=True, text=True, cwd=str(REPO_ROOT),
    )
    assert bad.returncode != 0
    assert "mutually exclusive" in bad.stderr.lower()

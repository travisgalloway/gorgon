"""Unit and CPU-smoke tests for CUDA MoE, SM90 FP8, Fused-CE & Wave 2 gates (#532).

Covers:
  - Portable Wave 2 Go/No-Go gate evaluator (`src/train/cuda_bench_gates.py`)
  - MoE microbenchmark dense-oracle forward/backward parity & optional-kernel probing
  - SM90 FP8 dense/grouped-GEMM probe & graceful unavailable handling
  - Fused linear cross-entropy fallback + Soft-MTP (`mtp_depth=1`) compatibility
  - End-to-end `scripts/bench_cuda_moe_fp8.py --mode all --device cpu --smoke` CLI
  - Spot H100 SXM SkyPilot benchmark recipe and `l40s` cloud template validation
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from src.train.cuda_bench_gates import (
    GPU_PEAK_BF16_TFLOPS,
    Wave2GateConfig,
    compute_achieved_mfu,
    evaluate_wave2_gates,
    format_markdown_ledger,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# 1. Portable Wave 2 Go/No-Go Gate Evaluator
# --------------------------------------------------------------------------- #
def test_wave2_gate_config_defaults_and_validation() -> None:
    cfg = Wave2GateConfig()
    cfg.validate()
    assert cfg.min_bf16_mfu_pct == 38.0
    assert cfg.target_bf16_mfu_pct == 45.0
    assert cfg.min_sm90_fp8_speedup == 1.35
    assert cfg.max_peak_hbm_gb == 72.0
    assert cfg.stability_steps == 50
    assert cfg.max_nan_inf == 0
    assert cfg.max_regional_compile_s == 90.0

    with pytest.raises(ValueError, match="min_bf16_mfu_pct"):
        Wave2GateConfig(min_bf16_mfu_pct=0.0).validate()
    with pytest.raises(ValueError, match="target_bf16_mfu_pct"):
        Wave2GateConfig(min_bf16_mfu_pct=45.0, target_bf16_mfu_pct=40.0).validate()
    with pytest.raises(ValueError, match="min_sm90_fp8_speedup"):
        Wave2GateConfig(min_sm90_fp8_speedup=-1.0).validate()
    with pytest.raises(ValueError, match="max_peak_hbm_gb"):
        Wave2GateConfig(max_peak_hbm_gb=float("nan")).validate()
    with pytest.raises(ValueError, match="stability_steps"):
        Wave2GateConfig(stability_steps=0).validate()
    with pytest.raises(ValueError, match="max_nan_inf"):
        Wave2GateConfig(max_nan_inf=-1).validate()
    with pytest.raises(ValueError, match="max_regional_compile_s"):
        Wave2GateConfig(max_regional_compile_s=0.0).validate()
    with pytest.raises(ValueError, match="stability_steps"):
        Wave2GateConfig(stability_steps=True).validate()  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_nan_inf"):
        Wave2GateConfig(max_nan_inf=False).validate()  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="min_bf16_mfu_pct"):
        Wave2GateConfig(min_bf16_mfu_pct=True).validate()  # type: ignore[arg-type]


def test_compute_achieved_mfu_math_and_guards() -> None:
    # 1.14B active params, 6 FLOPs/param/tok, 4x H100 SXM (989 TFLOP/s each = 3956 TFLOP/s).
    # At 250,000 tok/s: 6 * 1.14e9 * 250_000 = 1.71e15 FLOP/s -> 1710 / 3956 * 100 = 43.2255%
    mfu = compute_achieved_mfu(
        active_params=1_140_000_000,
        tokens_per_sec=250_000.0,
        peak_tflops_per_gpu=GPU_PEAK_BF16_TFLOPS["H100-SXM"],
        num_gpus=4,
    )
    assert math.isclose(mfu, (6.0 * 1.14e9 * 250_000.0) / (989e12 * 4) * 100.0, rel_tol=1e-9)
    assert compute_achieved_mfu(1_000_000, 0.0, 989.0, num_gpus=1) == 0.0

    with pytest.raises(ValueError, match="active_params"):
        compute_achieved_mfu(0, 100.0, 989.0)
    with pytest.raises(ValueError, match="tokens_per_sec"):
        compute_achieved_mfu(1000, -1.0, 989.0)
    with pytest.raises(ValueError, match="tokens_per_sec"):
        compute_achieved_mfu(1000, float("nan"), 989.0)
    with pytest.raises(ValueError, match="peak_tflops_per_gpu"):
        compute_achieved_mfu(1000, 10.0, 0.0)
    with pytest.raises(ValueError, match="num_gpus"):
        compute_achieved_mfu(1000, 10.0, 989.0, num_gpus=0)
    with pytest.raises(ValueError, match="num_gpus"):
        compute_achieved_mfu(1000, 10.0, 989.0, num_gpus=True)  # type: ignore[arg-type]


def test_evaluate_wave2_gates_all_pass_go() -> None:
    measurements = {
        "bf16_mfu_pct": 42.5,
        "sm90_fp8_speedup": 1.42,
        "peak_hbm_8k_gb": 54.2,
        "peak_hbm_64k_gb": 68.9,
        "stability_steps": 50,
        "nan_inf_count": 0,
        "regional_compile_cold_start_s": 64.0,
    }
    res = evaluate_wave2_gates(measurements)
    assert res["verdict"] == "go"
    assert res["passed"] == 6
    assert res["failed"] == 0
    assert res["hardware_pending"] == 0
    assert all(g["status"] == "pass" for g in res["gates"].values())

    # Exact inclusive/exclusive threshold boundaries
    exact = {
        "bf16_mfu_pct": 38.0,
        "sm90_fp8_speedup": 1.35,
        "peak_hbm_8k_gb": 71.999,
        "peak_hbm_64k_gb": 71.999,
        "stability_steps": 50,
        "nan_inf_count": 0,
        "regional_compile_cold_start_s": 89.999,
    }
    assert evaluate_wave2_gates(exact)["verdict"] == "go"
    # NaN/Inf on partial stability run still fails immediately (never hardware_pending)
    partial_nan = {**exact, "stability_steps": 3, "nan_inf_count": 1}
    partial_res = evaluate_wave2_gates(partial_nan)
    assert partial_res["verdict"] == "no_go"
    assert partial_res["gates"]["stability_nan_inf"]["status"] == "fail"


def test_evaluate_wave2_gates_missing_gpu_metrics_is_hardware_pending() -> None:
    cpu_smoke = {
        "bf16_mfu_pct": None,
        "sm90_fp8_speedup": None,
        "peak_hbm_8k_gb": None,
        "peak_hbm_64k_gb": None,
        "stability_steps": 3,
        "nan_inf_count": 0,
        "regional_compile_cold_start_s": None,
    }
    res = evaluate_wave2_gates(cpu_smoke)
    assert res["verdict"] == "hardware_pending"
    assert res["failed"] == 0
    assert res["passed"] == 0
    assert res["hardware_pending"] == 6
    assert all(g["status"] == "hardware_pending" for g in res["gates"].values())


@pytest.mark.parametrize(
    "override,breached_gate",
    [
        ({"bf16_mfu_pct": 37.9}, "bf16_mfu_pct"),
        ({"sm90_fp8_speedup": 1.34}, "sm90_fp8_speedup"),
        ({"peak_hbm_8k_gb": 72.0}, "peak_hbm_8k_gb"),
        ({"peak_hbm_64k_gb": 75.5}, "peak_hbm_64k_gb"),
        ({"nan_inf_count": 1}, "stability_nan_inf"),
        ({"regional_compile_cold_start_s": 90.0}, "regional_compile_cold_start_s"),
    ],
)
def test_evaluate_wave2_gates_individual_breaches_no_go(override: dict, breached_gate: str) -> None:
    base = {
        "bf16_mfu_pct": 42.5,
        "sm90_fp8_speedup": 1.42,
        "peak_hbm_8k_gb": 54.2,
        "peak_hbm_64k_gb": 68.9,
        "stability_steps": 50,
        "nan_inf_count": 0,
        "regional_compile_cold_start_s": 64.0,
    }
    base.update(override)
    res = evaluate_wave2_gates(base)
    assert res["verdict"] == "no_go"
    assert res["failed"] == 1
    assert res["gates"][breached_gate]["status"] == "fail"
    assert res["gates"][breached_gate]["observed"] is not None
    assert res["gates"][breached_gate]["threshold"] is not None


@pytest.mark.parametrize(
    "override,gate_name",
    [
        ({"bf16_mfu_pct": float("nan")}, "bf16_mfu_pct"),
        ({"bf16_mfu_pct": -5.0}, "bf16_mfu_pct"),
        ({"sm90_fp8_speedup": float("inf")}, "sm90_fp8_speedup"),
        ({"peak_hbm_8k_gb": -1.0}, "peak_hbm_8k_gb"),
        ({"regional_compile_cold_start_s": float("nan")}, "regional_compile_cold_start_s"),
        ({"nan_inf_count": -1}, "stability_nan_inf"),
        ({"stability_steps": -5}, "stability_nan_inf"),
    ],
)
def test_evaluate_wave2_gates_non_finite_and_negative_edges_fail(
    override: dict, gate_name: str
) -> None:
    base = {
        "bf16_mfu_pct": None,
        "sm90_fp8_speedup": None,
        "peak_hbm_8k_gb": None,
        "peak_hbm_64k_gb": None,
        "stability_steps": 50,
        "nan_inf_count": 0,
        "regional_compile_cold_start_s": None,
    }
    base.update(override)
    res = evaluate_wave2_gates(base)
    assert res["verdict"] == "no_go"
    assert res["gates"][gate_name]["status"] == "fail"


def test_format_markdown_ledger_preserves_hardware_pending_honesty() -> None:
    measurements = {
        "bf16_mfu_pct": None,
        "sm90_fp8_speedup": None,
        "peak_hbm_8k_gb": None,
        "peak_hbm_64k_gb": None,
        "stability_steps": 3,
        "nan_inf_count": 0,
        "regional_compile_cold_start_s": None,
    }
    md = format_markdown_ledger(
        measurements,
        meta={"device": "cpu", "config": "config/gorgon-0.1.0.yaml"},
    )
    assert "**Wave 2 Verdict:** `HARDWARE_PENDING`" in md
    assert "*Hardware-pending*" in md
    assert "PASS" not in md
    assert "0 NaN/Inf (3 steps)" in md

    # Custom Wave2GateConfig thresholds must reflect in rendered Markdown table
    custom_cfg = Wave2GateConfig(min_bf16_mfu_pct=40.0, max_peak_hbm_gb=64.0, max_regional_compile_s=75.0)
    custom_ev = evaluate_wave2_gates(measurements, custom_cfg)
    custom_md = format_markdown_ledger(measurements, custom_ev)
    assert ">= 40.0%" in custom_md
    assert "< 64.0 GB" in custom_md
    assert "< 75.0s" in custom_md


# --------------------------------------------------------------------------- #
# 2. Benchmark CLI Arms (`moe`, `fp8`, `ce`, `ep`, `compile`, `stability`, `all`)
# --------------------------------------------------------------------------- #
def test_bench_cli_help_runs_without_error() -> None:
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "bench_cuda_moe_fp8.py"), "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "--mode" in res.stdout
    assert "--strict-gates" in res.stdout

    # Verify importing the CLI module and parsing --help never imports torch
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys\n"
                "import scripts.bench_cuda_moe_fp8 as m\n"
                "assert 'torch' not in sys.modules\n"
                "try:\n"
                "    m.parse_args(['--help'])\n"
                "except SystemExit as e:\n"
                "    assert e.code == 0\n"
                "assert 'torch' not in sys.modules\n"
            ),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr

    # Verify strict RFC 8259 JSON sanitization for NaN/Inf values
    from scripts.bench_cuda_moe_fp8 import _sanitize_json

    sanitized = _sanitize_json({"a": float("nan"), "b": [float("inf"), float("-inf"), 1.5]})
    encoded = json.dumps(sanitized, allow_nan=False)
    assert json.loads(encoded) == {"a": "NaN", "b": ["Infinity", "-Infinity", 1.5]}


def test_moe_router_preserves_fp32_under_outer_bf16_autocast() -> None:
    torch = pytest.importorskip("torch")
    from src.model.blocks import MambaConfig
    from src.model.cuda_backend import MoEBlock

    cfg = MambaConfig(
        d_model=64,
        n_layers=1,
        n_experts=4,
        top_k=2,
        moe_d_ff=32,
        precision="bf16",
        moe_impl="gather",
        vocab_size=128,
        seq_len=16,
    )
    moe = MoEBlock(cfg, torch.device("cpu"))
    seen_dtypes: list = []
    handle = moe.router.register_forward_hook(lambda _m, _i, out: seen_dtypes.append(out.dtype))
    try:
        x = torch.randn(2, 8, 64, dtype=torch.bfloat16)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            _ = moe(x)
    finally:
        handle.remove()
    assert seen_dtypes == [torch.float32]


def test_bench_moe_cpu_smoke_and_dense_oracle_parity() -> None:
    pytest.importorskip("torch")
    from scripts.bench_cuda_moe_fp8 import parse_args, run_benchmark

    args = parse_args(["--mode", "moe", "--device", "cpu", "--smoke"])
    report = run_benchmark(args)
    moe = report["results"]["moe"]
    gather = moe["arms"]["grouped_gather"]
    assert gather["status"] == "ok"
    assert gather["grads_finite"] is True
    assert gather["peak_vram_gb"] is None
    assert gather["parity_vs_dense_oracle"]["passed"] is True
    assert gather["parity_vs_dense_oracle"]["fwd_max_abs_diff"] < 1e-4
    assert gather["parity_vs_dense_oracle"]["bwd_x_max_abs_diff"] < 1e-4

    # Optional CUDA-only kernel must report unavailable cleanly on CPU
    sonic = moe["arms"]["sonic_moe"]
    assert sonic["status"] == "unavailable"
    assert sonic["reason"] in ("missing_package", "requires_cuda")
    assert "install_hint" in sonic

    # grouped_mm either succeeds on CPU or reports unavailable cleanly
    gmm = moe["arms"]["torch_grouped_mm"]
    assert gmm["status"] in ("ok", "unavailable")
    if gmm["status"] == "unavailable":
        assert gmm["reason"]


def test_bench_fp8_cpu_smoke_graceful_unavailable() -> None:
    pytest.importorskip("torch")
    from scripts.bench_cuda_moe_fp8 import parse_args, run_benchmark

    args = parse_args(["--mode", "fp8", "--device", "cpu", "--smoke"])
    report = run_benchmark(args)
    fp8 = report["results"]["fp8"]
    assert fp8["arms"]["bf16_baseline"]["status"] == "ok"
    assert fp8["arms"]["bf16_baseline"]["grads_finite"] is True
    assert fp8["arms"]["torchao_rowwise"]["status"] == "unavailable"
    assert fp8["arms"]["torchao_rowwise"]["reason"] in ("missing_package", "requires_sm90")
    assert fp8["arms"]["torchao_tensorwise"]["status"] == "unavailable"
    assert fp8["arms"]["transformer_engine"]["status"] == "unavailable"
    assert fp8["fp8_grouped_gemm_backward_probe"]["status"] == "unavailable"
    assert fp8["fp8_grouped_gemm_backward_probe"]["reason"] == "requires_sm90"
    assert fp8["best_sm90_fp8_speedup"] is None


def test_bench_ce_cpu_smoke_and_soft_mtp_compatibility() -> None:
    pytest.importorskip("torch")
    from scripts.bench_cuda_moe_fp8 import parse_args, run_benchmark

    args = parse_args(["--mode", "ce", "--device", "cpu", "--smoke"])
    report = run_benchmark(args)
    ce = report["results"]["ce"]
    assert ce["arms"]["pytorch_reference"]["status"] == "ok"
    assert ce["arms"]["pytorch_reference"]["parity_passed"] is True
    assert ce["arms"]["liger_kernel"]["status"] in ("ok", "unavailable")
    assert ce["arms"]["cut_cross_entropy"]["status"] in ("ok", "unavailable")

    mtp = ce["soft_mtp_compatibility"]
    assert mtp["status"] == "ok"
    assert mtp["mtp_depth"] == 1
    assert mtp["n_aux_heads"] == 1
    assert mtp["grads_finite"] is True
    assert math.isfinite(mtp["loss_fused_main"])
    assert math.isfinite(mtp["loss_mtp_aux"])


def test_bench_all_cpu_smoke_json_and_strict_gates(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    json_path = tmp_path / "cpu_smoke.json"
    res = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "bench_cuda_moe_fp8.py"),
            "--mode",
            "all",
            "--device",
            "cpu",
            "--smoke",
            "--ep-size",
            "4",
            "--json",
            str(json_path),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert json_path.exists()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["meta"]["device"] == "cpu"
    assert payload["meta"]["smoke"] is True
    assert set(payload["results"].keys()) == {"moe", "fp8", "ce", "ep", "compile", "stability"}
    assert payload["results"]["ep"]["resident_ep_experts_default"] is True
    assert payload["results"]["ep"]["effective_ep_size"] == 4
    assert payload["results"]["compile"]["regional_compile_cold_start_s"] is None
    assert payload["results"]["stability"]["nan_inf_count"] == 0
    assert payload["results"]["stability"]["bf16_mfu_pct"] is None
    assert payload["wave2_gates"]["verdict"] == "hardware_pending"

    # --strict-gates must exit non-zero when GPU gates are unverified (hardware_pending)
    strict = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "bench_cuda_moe_fp8.py"),
            "--mode",
            "ep",
            "--device",
            "cpu",
            "--smoke",
            "--strict-gates",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert strict.returncode != 0


# --------------------------------------------------------------------------- #
# 3. Hardware Profiles, Optional Extra & SkyPilot Benchmark Recipe
# --------------------------------------------------------------------------- #
def test_l40s_cloud_template_and_pyproject_cuda_torchao_extra() -> None:
    import tomllib
    from scripts.cloud_pod import POD_TEMPLATES

    assert "l40s" in POD_TEMPLATES
    l40s = POD_TEMPLATES["l40s"]
    assert l40s["gpu"] == "NVIDIA L40S"
    assert l40s["gpu_count"] == 1
    assert 0.65 <= l40s["approx_hourly_cost"] <= 0.85
    assert "48GB" in l40s["description"]
    assert "SFT" in l40s["description"]

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extras = pyproject["project"]["optional-dependencies"]
    assert "cuda-torchao" in extras
    assert any(dep.startswith("torchao") for dep in extras["cuda-torchao"])
    # Preserve cuda-fp8 (Transformer Engine) untouched
    assert extras["cuda-fp8"] == ["torch>=2.0", "transformer-engine>=1.0"]


def test_skypilot_benchmark_recipe_schema_and_no_hardcoded_secrets() -> None:
    import yaml

    recipe_path = REPO_ROOT / "deploy" / "skypilot" / "gorgon-cuda-moe-fp8-bench.yaml"
    raw = recipe_path.read_text(encoding="utf-8")
    doc = yaml.safe_load(raw)

    assert doc["name"] == "gorgon-cuda-moe-fp8-bench"
    # RunPod retired Spot pods; RunPod-pinned recipe keeps use_spot=False (override with --use-spot --cloud any)
    assert doc["resources"]["use_spot"] is False
    assert "H100" in str(doc["resources"]["accelerators"])
    assert 'torchrun --standalone --nproc_per_node="${GORGON_EP_SIZE}"' in doc["run"]
    assert "scripts/bench_cuda_moe_fp8.py" in doc["run"]
    assert "--strict-gates" in doc["run"]
    assert "--json" in doc["run"]
    # Zero hardcoded credentials
    for forbidden in ("AKIA", "ghp_", "hf_", "sk-", "rpa_"):
        assert forbidden not in raw


# --------------------------------------------------------------------------- #
# 4. Regression Tests for Review Findings (#532)
# --------------------------------------------------------------------------- #
def test_sonic_moe_unsupported_api_and_real_timed_arm(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    torch = pytest.importorskip("torch")
    import torch.nn as nn
    from scripts.bench_cuda_moe_fp8 import _build_bench_config, run_moe_bench

    cfg = _build_bench_config(REPO_ROOT / "config" / "gorgon-0.1.0.yaml", smoke=True)
    base_probes = {
        "grouped_mm": {"available": False, "reason": "missing_api", "detail": "mocked off"},
        "sonic_moe": {"available": True, "reason": "ok", "detail": "mocked sonic_moe"},
    }

    # Case A: sonic_moe present but lacks a matching callable MoE signature -> unavailable
    # Mask published `sonicmoe` name so an installed package cannot bypass the mock.
    monkeypatch.setitem(sys.modules, "sonicmoe", None)
    bad_mod = types.ModuleType("sonic_moe")
    bad_mod.MoE = lambda unknown_required_arg: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sonic_moe", bad_mod)
    res_bad = run_moe_bench(
        torch, cfg, device_type="cpu", probes=base_probes, warmup=1, iters=1, seed=0, smoke=True
    )
    sonic_bad = res_bad["arms"]["sonic_moe"]
    assert sonic_bad["status"] == "unavailable"
    assert sonic_bad["reason"] == "unsupported_api"

    # Case B: sonic_moe exposes a real callable MoE module -> runs timed fwd+bwd & reports metrics
    seen_token_counts: list[int] = []

    class _FakeSonicMoE(nn.Module):
        def __init__(self, num_experts: int, num_experts_per_tok: int, hidden_size: int, intermediate_size: int):
            super().__init__()
            self.w1 = nn.Linear(hidden_size, intermediate_size, bias=False)
            self.w2 = nn.Linear(intermediate_size, hidden_size, bias=False)

        def forward(self, x):
            seen_token_counts.append(int(x.reshape(-1, x.shape[-1]).shape[0]))
            return self.w2(torch.nn.functional.silu(self.w1(x)))

    good_mod = types.ModuleType("sonic_moe")
    good_mod.MoE = _FakeSonicMoE  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sonic_moe", good_mod)
    res_good = run_moe_bench(
        torch, cfg, device_type="cpu", probes=base_probes, warmup=1, iters=2, seed=0, smoke=True
    )
    sonic_good = res_good["arms"]["sonic_moe"]
    assert sonic_good["status"] == "ok"
    assert sonic_good["mean_ms"] > 0.0
    assert sonic_good["tflops"] > 0.0
    assert sonic_good["grads_finite"] is True
    assert sonic_good["speedup_vs_gather"] > 0.0
    assert sonic_good["tile_rounding_multiple"] == 64
    assert sonic_good["tile_rounded_tokens"] % 64 == 0
    assert seen_token_counts and all(t % 64 == 0 for t in seen_token_counts)
    # Incompatible weight layout must report performance_only_unverified honestly
    assert sonic_good["parity_verified"] is False
    assert sonic_good["verification_mode"] == "performance_only_unverified"
    assert sonic_good["parity_vs_dense_oracle"]["passed"] is None

    # Case C: published `sonicmoe` package name with required `activation_function` + `std`
    # AND compatible router/c_fc/c_proj layout -> weight transplant + dense-oracle parity passes
    import enum

    class _FakeActivationType(enum.Enum):
        SWIGLU = "swiglu"

    class _CompatibleSonicMoE(nn.Module):
        def __init__(
            self,
            num_experts: int,
            num_experts_per_tok: int,
            hidden_size: int,
            intermediate_size: int,
            activation_function,
            std: float,
        ):
            super().__init__()
            assert activation_function == _FakeActivationType.SWIGLU
            assert std > 0.0
            self.num_experts = num_experts
            self.top_k = num_experts_per_tok
            self.intermediate_size = intermediate_size
            self.router = nn.Linear(hidden_size, num_experts, bias=False)
            self.c_fc = nn.Module()
            self.c_fc.weight = nn.Parameter(torch.empty(num_experts, 2 * intermediate_size, hidden_size))
            self.c_proj = nn.Module()
            self.c_proj.weight = nn.Parameter(torch.empty(num_experts, hidden_size, intermediate_size))
            nn.init.normal_(self.c_fc.weight, std=std)
            nn.init.normal_(self.c_proj.weight, std=std)

        def forward(self, x):
            import torch.nn.functional as F

            logits = F.linear(x.float(), self.router.weight.float())
            probs = F.softmax(logits, dim=-1)
            order = torch.argsort(-probs, dim=-1, stable=True)
            topk_ids, _ = torch.sort(order[..., : self.top_k], dim=-1)
            gate = torch.gather(probs, -1, topk_ids)
            gate = gate / gate.sum(dim=-1, keepdim=True)
            flat_x = x.reshape(-1, x.shape[-1]).float()
            flat_ids = topk_ids.reshape(-1, self.top_k)
            flat_gate = gate.reshape(-1, self.top_k)
            y = torch.zeros_like(flat_x)
            for e in range(self.num_experts):
                mask = flat_ids == e
                if not bool(mask.any().item()):
                    continue
                tok_idx, slot_idx = torch.nonzero(mask, as_tuple=True)
                xe = flat_x.index_select(0, tok_idx)
                w_gate = self.c_fc.weight[e, : self.intermediate_size]
                w_up = self.c_fc.weight[e, self.intermediate_size :]
                w_down = self.c_proj.weight[e]
                ye = F.linear(F.silu(F.linear(xe, w_gate)) * F.linear(xe, w_up), w_down)
                y.index_add_(0, tok_idx, ye * flat_gate[tok_idx, slot_idx].unsqueeze(-1))
            return y.reshape_as(x).to(x.dtype)

    sonicmoe_pkg = types.ModuleType("sonicmoe")
    sonicmoe_pkg.ActivationType = _FakeActivationType  # type: ignore[attr-defined]
    sonicmoe_pkg.MoE = _CompatibleSonicMoE  # type: ignore[attr-defined]
    monkeypatch.delitem(sys.modules, "sonic_moe", raising=False)
    monkeypatch.setitem(sys.modules, "sonicmoe", sonicmoe_pkg)
    res_compat = run_moe_bench(
        torch, cfg, device_type="cpu", probes=base_probes, warmup=1, iters=1, seed=0, smoke=True
    )
    sonic_compat = res_compat["arms"]["sonic_moe"]
    assert sonic_compat["status"] == "ok"
    assert sonic_compat["module_name"] == "sonicmoe"
    assert sonic_compat["parity_verified"] is True
    assert sonic_compat["verification_mode"] == "dense_oracle_parity"
    assert sonic_compat["parity_vs_dense_oracle"]["passed"] is True
    assert sonic_compat["parity_vs_dense_oracle"]["fwd_max_abs_diff"] < 1e-4
    assert sonic_compat["parity_vs_dense_oracle"]["bwd_x_max_abs_diff"] < 1e-4


def test_grouped_mm_prestacked_weights_and_backward_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    from scripts.bench_cuda_moe_fp8 import _build_bench_config, run_moe_bench

    cfg = _build_bench_config(REPO_ROOT / "config" / "gorgon-0.1.0.yaml", smoke=True)

    # Pure-PyTorch grouped_mm reference supporting fp32 fwd+bwd on CPU
    def _ref_grouped_mm(a, b, *, offs):
        outs = []
        start = 0
        for e, end_t in enumerate(offs.tolist()):
            end = int(end_t)
            if end > start:
                outs.append(a[start:end] @ b[e])
            start = end
        return torch.cat(outs, dim=0) if outs else a.new_zeros((0, b.shape[-1]))

    monkeypatch.setattr(torch.nn.functional, "grouped_mm", _ref_grouped_mm, raising=False)

    # Verify _grouped_mm_swiglu receives prestacked_weights and calls torch.stack 0 times inside
    import scripts.bench_cuda_moe_fp8 as bench_mod

    orig_stack = torch.stack
    orig_gmm_swiglu = bench_mod._grouped_mm_swiglu
    inside_gmm = False
    stack_calls_inside_gmm = 0
    gmm_calls = 0

    def _counting_stack(*args, **kwargs):
        nonlocal stack_calls_inside_gmm
        if inside_gmm:
            stack_calls_inside_gmm += 1
        return orig_stack(*args, **kwargs)

    def _spy_gmm_swiglu(*args, **kwargs):
        nonlocal inside_gmm, gmm_calls
        gmm_calls += 1
        assert kwargs.get("prestacked_weights") is not None
        inside_gmm = True
        try:
            return orig_gmm_swiglu(*args, **kwargs)
        finally:
            inside_gmm = False

    monkeypatch.setattr(torch, "stack", _counting_stack)
    monkeypatch.setattr(bench_mod, "_grouped_mm_swiglu", _spy_gmm_swiglu)

    probes = {
        "grouped_mm": {"available": True, "reason": "ok", "detail": "ref grouped_mm"},
        "sonic_moe": {"available": False, "reason": "missing_package", "detail": "absent"},
    }
    res = run_moe_bench(
        torch, cfg, device_type="cpu", probes=probes, warmup=1, iters=3, seed=0, smoke=True
    )
    gmm = res["arms"]["torch_grouped_mm"]
    assert gmm["status"] == "ok"
    assert gmm["grads_finite"] is True
    assert gmm["speedup_vs_gather"] > 0.0
    parity = gmm["parity_vs_dense_oracle"]
    assert parity["passed"] is True
    assert parity["fwd_max_abs_diff"] < 1e-4
    assert parity["bwd_x_max_abs_diff"] < 1e-4
    assert parity["bwd_router_max_abs_diff"] < 1e-4
    assert parity["bwd_expert_max_abs_diff"] < 1e-4
    # 1 parity + 1 warmup + 3 timed = 5 calls, all using pre-stacked weights with 0 torch.stack calls inside
    assert gmm_calls == 5
    assert stack_calls_inside_gmm == 0

    # Verify parity exception detail is recorded (not swallowed) when fp32 grouped_mm fails
    def _bf16_only_grouped_mm(a, b, *, offs):
        if a.dtype == torch.float32:
            raise RuntimeError("fp32 grouped_mm unsupported on mock device")
        return _ref_grouped_mm(a, b, offs=offs)

    # Trigger parity failure by raising only on the first call (parity) while allowing timing
    call_idx = 0

    def _fail_first_grouped_mm(a, b, *, offs):
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            raise RuntimeError("fp32 grouped_mm unsupported on mock device")
        return _ref_grouped_mm(a, b, offs=offs)

    monkeypatch.setattr(torch.nn.functional, "grouped_mm", _fail_first_grouped_mm, raising=False)
    res_err = run_moe_bench(
        torch, cfg, device_type="cpu", probes=probes, warmup=1, iters=1, seed=0, smoke=True
    )
    err_parity = res_err["arms"]["torch_grouped_mm"]["parity_vs_dense_oracle"]
    assert err_parity["passed"] is None
    assert "fp32 grouped_mm unsupported" in err_parity["detail"]


def test_soft_mtp_compatibility_runs_single_trunk_forward(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    from scripts.bench_cuda_moe_fp8 import _build_bench_config, run_ce_bench
    from src.model.cuda_backend import CUDAMambaModel

    cfg = _build_bench_config(REPO_ROOT / "config" / "gorgon-0.1.0.yaml", smoke=True)
    orig_run_layers = CUDAMambaModel._run_layers
    trunk_calls = 0

    def _spy_run_layers(self, ids, h, seg):
        nonlocal trunk_calls
        trunk_calls += 1
        return orig_run_layers(self, ids, h, seg)

    monkeypatch.setattr(CUDAMambaModel, "_run_layers", _spy_run_layers)
    probes = {
        "liger_kernel": {"available": False, "reason": "missing_package", "detail": "absent"},
        "cut_cross_entropy": {"available": False, "reason": "missing_package", "detail": "absent"},
    }
    res = run_ce_bench(
        torch, cfg, device_type="cpu", probes=probes, warmup=1, iters=1, seed=0, smoke=True
    )
    assert res["soft_mtp_compatibility"]["status"] == "ok"
    assert res["soft_mtp_compatibility"]["grads_finite"] is True
    assert trunk_calls == 1


def test_fp8_arms_clone_bf16_weights_and_gate_speedup_on_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    torch = pytest.importorskip("torch")
    from scripts.bench_cuda_moe_fp8 import _build_bench_config, run_fp8_bench

    cfg = _build_bench_config(REPO_ROOT / "config" / "gorgon-0.1.0.yaml", smoke=True)

    class _FakeFloat8Config:
        def __init__(self, recipe: str):
            self.recipe = recipe

        @classmethod
        def from_recipe_name(cls, recipe: str):
            return cls(recipe)

    def _fake_convert(mod, config):
        # Corrupt tensorwise weights so its parity MUST fail and be excluded from best_sm90_fp8_speedup,
        # while rowwise preserves the cloned BF16 weights so its parity passes.
        if config.recipe == "tensorwise":
            with torch.no_grad():
                for p in mod.parameters():
                    p.neg_()
        return mod

    tao_pkg = types.ModuleType("torchao")
    tao_f8 = types.ModuleType("torchao.float8")
    tao_f8.Float8LinearConfig = _FakeFloat8Config  # type: ignore[attr-defined]
    tao_f8.convert_to_float8_training = _fake_convert  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torchao", tao_pkg)
    monkeypatch.setitem(sys.modules, "torchao.float8", tao_f8)

    probes = {
        "torchao": {"available": True, "reason": "ok", "detail": "mocked torchao"},
        "transformer_engine": {
            "available": False,
            "reason": "requires_sm90",
            "detail": "mocked off",
        },
    }
    res = run_fp8_bench(
        torch, cfg, device_type="cpu", probes=probes, warmup=1, iters=2, seed=0, smoke=True
    )
    row_arm = res["arms"]["torchao_rowwise"]
    ten_arm = res["arms"]["torchao_tensorwise"]
    assert row_arm["status"] == "ok"
    assert row_arm["parity_vs_bf16"]["passed"] is True
    assert row_arm["parity_vs_bf16"]["loss_rel_err"] < 1e-5
    assert row_arm["parity_vs_bf16"]["out_cos_sim"] > 0.9999
    assert ten_arm["status"] == "ok"
    assert ten_arm["parity_vs_bf16"]["passed"] is False
    # Only the parity-passing rowwise arm is eligible for best_sm90_fp8_speedup
    assert res["best_sm90_fp8_speedup"] == pytest.approx(row_arm["speedup_vs_bf16"])


def test_fp8_grouped_gemm_expert_probe_matches_bf16_reference() -> None:
    torch = pytest.importorskip("torch")
    from scripts.bench_cuda_moe_fp8 import _build_bench_config, _run_fp8_grouped_gemm_expert_probe

    cfg = _build_bench_config(REPO_ROOT / "config" / "gorgon-0.1.0.yaml", smoke=True)

    # Differentiable mock `_scaled_grouped_mm` using dequantized fp8 tensors to test the SwiGLU expert probe
    def _mock_scaled_grouped_mm(a_q, b_q, *, scale_a, scale_b, offs, out_dtype):
        a_deq = a_q.float() * scale_a.float()
        b_deq = b_q.float() * scale_b.float()
        outs = []
        start = 0
        for e, end_t in enumerate(offs.tolist()):
            end = int(end_t)
            outs.append(a_deq[start:end] @ b_deq[e])
            start = end
        return torch.cat(outs, dim=0).to(out_dtype)

    res = _run_fp8_grouped_gemm_expert_probe(
        torch, cfg, torch.device("cpu"), _mock_scaled_grouped_mm, dtype=torch.float32, seed=0
    )
    assert res["status"] == "ok"
    assert res["supported"] is True
    assert res["grads_finite"] is True
    assert res["expert_shapes"] == {
        "n_experts": cfg.n_experts,
        "d_model": cfg.d_model,
        "moe_d_ff": cfg.moe_d_ff_resolved,
        "tokens_per_expert": 16,
    }
    parity = res["parity_vs_bf16_experts"]
    assert parity["passed"] is True
    assert parity["fwd_cos_sim"] > 0.99
    assert parity["bwd_x_cos_sim"] > 0.99
    assert parity["bwd_weight_min_cos_sim"] > 0.99


def test_ep_bench_verifies_real_model_resident_experts_vs_fsdp2_dense() -> None:
    pytest.importorskip("torch")
    from scripts.bench_cuda_moe_fp8 import parse_args, run_benchmark

    args = parse_args(["--mode", "ep", "--device", "cpu", "--smoke", "--ep-size", "4"])
    report = run_benchmark(args)
    ep = report["results"]["ep"]
    assert ep["status"] == "ok"
    assert ep["model_verified"] is True
    assert ep["verification_mode"] == "single_rank_gloo_smoke"
    assert ep["effective_ep_size"] == 4
    assert ep["experts_are_non_dtensor"] is True
    assert ep["dense_submodules_fsdp_wrapped"] is True
    assert ep["local_expert_keys_match"] is True
    assert ep["resident_expert_param_count"] > 0
    assert ep["dtensor_expert_param_count"] == 0
    assert ep["fsdp_dense_param_count"] > 0
    assert ep["non_fsdp_dense_param_count"] == 0


def test_stability_bench_uses_dp_size_not_world_size_for_ep_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    import scripts.bench_cuda_moe_fp8 as bench_mod

    cfg = bench_mod._build_bench_config(REPO_ROOT / "config" / "gorgon-0.1.0.yaml", smoke=True)

    # Simulate world_size=4, eff_ep=4 => dp_size=1 (all 4 ranks cooperate on the same batch)
    monkeypatch.setattr(
        bench_mod,
        "_build_training_model_and_step",
        lambda *_a, **_kw: (
            object(),
            object(),
            lambda _m, _b, lr: {"loss": 1.0, "grad_norm": 0.5},
            4,
            4,
        ),
    )
    ticks = iter([100.0, 101.0])
    monkeypatch.setattr(bench_mod.time, "perf_counter", lambda: next(ticks))

    res = bench_mod.run_stability_bench(
        torch, cfg, device_type="cpu", steps=2, seq_lens=[32], seed=0, smoke=True, ep_size=4
    )
    assert res["world_size"] == 4
    assert res["effective_ep_size"] == 4
    assert res["dp_size"] == 1
    # batch=2 (smoke), seq=32, steps=2, dp_size=1 over 1.0s => 128 tok/s (not 512 tok/s)
    assert res["tokens_per_sec"] == pytest.approx(128.0)


def test_probe_optional_packages_handles_non_import_error_load_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import builtins
    import importlib

    torch = pytest.importorskip("torch")
    from scripts.bench_cuda_moe_fp8 import _probe_optional_packages

    real_import = builtins.__import__
    real_import_module = importlib.import_module
    broken_prefixes = (
        "sonicmoe",
        "sonic_moe",
        "torchao",
        "transformer_engine",
        "liger_kernel",
        "cut_cross_entropy",
    )

    def _failing_import(name, globals=None, locals=None, fromlist=(), level=0):
        if any(name == p or name.startswith(f"{p}.") for p in broken_prefixes):
            raise OSError(f"simulated incompatible binary extension for {name}")
        return real_import(name, globals, locals, fromlist, level)

    def _failing_import_module(name, package=None):
        if any(name == p or name.startswith(f"{p}.") for p in broken_prefixes):
            raise OSError(f"simulated incompatible binary extension for {name}")
        return real_import_module(name, package=package)

    for key in list(sys.modules):
        if any(key == p or key.startswith(f"{p}.") for p in broken_prefixes):
            monkeypatch.delitem(sys.modules, key, raising=False)
    monkeypatch.setattr(builtins, "__import__", _failing_import)
    monkeypatch.setattr(importlib, "import_module", _failing_import_module)

    probes = _probe_optional_packages(torch, "cpu")
    for pkg in ("sonic_moe", "torchao", "transformer_engine", "liger_kernel", "cut_cross_entropy"):
        assert probes[pkg]["available"] is False
        assert "OSError" in probes[pkg]["detail"]
    assert probes["torchao"]["reason"] == "requires_sm90"
    assert probes["transformer_engine"]["reason"] == "requires_sm90"
    assert probes["sonic_moe"]["reason"] == "requires_cuda"
    assert probes["liger_kernel"]["reason"] == "import_error"
    assert probes["cut_cross_entropy"]["reason"] == "import_error"


def test_ep_bench_verifies_latent_projections_and_reports_unverified_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import dataclasses

    torch = pytest.importorskip("torch")
    import src.model.cuda_distributed as dist_mod
    from scripts.bench_cuda_moe_fp8 import _build_bench_config, run_ep_bench

    cfg = dataclasses.replace(
        _build_bench_config(REPO_ROOT / "config" / "gorgon-0.1.0.yaml", smoke=True),
        moe_latent_dim=64,
    )
    ep_ok = run_ep_bench(torch, cfg, device_type="cpu", ep_size=4, seed=0, smoke=True)
    assert ep_ok["status"] == "ok"
    assert ep_ok["model_verified"] is True
    assert ep_ok["dense_submodules_fsdp_wrapped"] is True
    assert ep_ok["non_fsdp_dense_param_count"] == 0

    # If wrap_backbone fails to shard dense submodules (e.g., latent projections),
    # status must be "fail" and model_verified must be False.
    monkeypatch.setattr(dist_mod, "wrap_backbone", lambda model, *_a, **_kw: model)
    ep_fail = run_ep_bench(torch, cfg, device_type="cpu", ep_size=4, seed=0, smoke=True)
    assert ep_fail["status"] == "fail"
    assert ep_fail["model_verified"] is False
    assert ep_fail["dense_submodules_fsdp_wrapped"] is False
    assert ep_fail["non_fsdp_dense_param_count"] > 0




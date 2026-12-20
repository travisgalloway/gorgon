"""Tests for Stage 4 on-policy SDPO / GKD self-distillation & telemetry (#551)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from src.model.backend import get_backend
from src.model.blocks import MambaConfig
from src.train.checkpoint import save_stage_provenance
from src.train.post_sft_guard import StageProvenanceError, build_stage_provenance
from src.train.sdpo import (
    SDPOConfig,
    compute_pass_at_k,
    evaluate_coverage_and_entropy,
    sdpo_token_kl,
    token_entropy_from_logits,
    verify_sdpo_post_sft,
)

try:
    import mlx.core  # noqa: F401
    HAVE_MLX = True
except ImportError:
    HAVE_MLX = False

try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


def _tiny_cfg() -> MambaConfig:
    return MambaConfig(
        d_model=32,
        n_layers=2,
        vocab_size=48,
        seq_len=16,
        d_state=8,
        d_conv=4,
        expand=2,
        head_dim=16,
        precision="fp32",
    )


@pytest.mark.parametrize("kl_mode", ["reverse_kl", "forward_kl", "jsd"])
def test_portable_sdpo_identical_logits_produce_zero_kl(kl_mode: str):
    rng = np.random.default_rng(7)
    logits = rng.standard_normal((2, 6, 16)).astype(np.float32)
    mask = np.array([[0, 0, 1, 1, 1, 0], [0, 1, 1, 1, 1, 1]], dtype=np.float32)
    loss, stats = sdpo_token_kl(logits, logits.copy(), mask, kl_mode=kl_mode, temperature=1.5)
    assert loss == pytest.approx(0.0, abs=1e-6)
    assert stats["kl_loss"] == pytest.approx(0.0, abs=1e-6)
    assert stats["ce_loss"] == 0.0
    assert stats["n_tokens"] == pytest.approx(8.0)


@pytest.mark.parametrize("kl_mode", ["reverse_kl", "forward_kl", "jsd"])
def test_portable_sdpo_distinct_logits_positive_and_respects_mask_and_ce(kl_mode: str):
    rng = np.random.default_rng(11)
    s_logits = rng.standard_normal((2, 5, 12)).astype(np.float32)
    t_logits = rng.standard_normal((2, 5, 12)).astype(np.float32)
    mask = np.array([[0, 0, 1, 1, 1], [0, 1, 1, 0, 0]], dtype=np.float32)
    targets = rng.integers(0, 12, size=(2, 5), dtype=np.int64)

    loss_kl, stats_kl = sdpo_token_kl(s_logits, t_logits, mask, kl_mode=kl_mode, temperature=1.0)
    assert loss_kl > 0.0
    assert math.isfinite(loss_kl)

    # Perturbing unmasked prompt tokens MUST NOT change loss
    s_perturbed = s_logits.copy()
    s_perturbed[0, 0, :] += 25.0
    s_perturbed[1, 4, :] -= 25.0
    loss_perturbed, _ = sdpo_token_kl(s_perturbed, t_logits, mask, kl_mode=kl_mode, temperature=1.0)
    assert loss_perturbed == pytest.approx(loss_kl, rel=1e-6, abs=1e-6)

    # Adding masked CE anchor increases loss by exact ce_weight * ce_loss
    loss_ce, stats_ce = sdpo_token_kl(
        s_logits, t_logits, mask, kl_mode=kl_mode, targets=targets, ce_weight=0.25
    )
    assert stats_ce["ce_loss"] > 0.0
    assert loss_ce == pytest.approx(stats_kl["kl_loss"] + 0.25 * stats_ce["ce_loss"], rel=1e-6)


def test_pass_at_k_matches_exact_combinatorial_estimator():
    for n, c, k in [(8, 0, 1), (8, 8, 1), (8, 2, 1), (8, 2, 4), (10, 3, 5), (16, 4, 8)]:
        expected = 1.0 - (math.comb(n - c, k) / math.comb(n, k)) if (n - c) >= k else 1.0
        assert compute_pass_at_k(n, c, k) == pytest.approx(expected, abs=1e-12)
    # Overflow safety on large n
    val = compute_pass_at_k(1000, 10, 50)
    assert 0.0 < val < 1.0 and math.isfinite(val)


def test_entropy_and_collapse_detection():
    V = 32
    uniform_logits = np.zeros((2, 6, V), dtype=np.float32)
    mask = np.array([[0, 0, 1, 1, 1, 1], [0, 1, 1, 1, 0, 0]], dtype=np.float32)
    ent_uniform = token_entropy_from_logits(uniform_logits, mask=mask)
    assert ent_uniform == pytest.approx(math.log(V), rel=1e-5)

    peaked_logits = np.full((2, 6, V), -50.0, dtype=np.float32)
    peaked_logits[:, :, 0] = 50.0
    summary_collapsed = evaluate_coverage_and_entropy(
        [(8, 2), (8, 4)],
        logits=peaked_logits,
        mask=mask,
        k_values=(1, 4, 8),
        min_entropy_threshold=0.05,
    )
    assert summary_collapsed["mean_token_entropy"] < 1e-4
    assert summary_collapsed["entropy_collapsed"] is True
    assert summary_collapsed["pass_at_k"]["pass@1"] == pytest.approx(0.375)
    assert summary_collapsed["pass_at_k"]["pass@8"] == pytest.approx(1.0)

    summary_healthy = evaluate_coverage_and_entropy(
        [(8, 2), (8, 4)],
        logits=uniform_logits,
        mask=mask,
        k_values=(1, 4),
        min_entropy_threshold=0.05,
    )
    assert summary_healthy["entropy_collapsed"] is False


def test_portable_sdpo_post_sft_guard_rejects_pretrain(tmp_path: Path):
    pretrain_ckpt = tmp_path / "pretrain.safetensors"
    save_stage_provenance(str(pretrain_ckpt), {"stage": "pretrain", "sft_completed": False})
    with pytest.raises(StageProvenanceError, match="stage='pretrain'"):
        verify_sdpo_post_sft(pretrain_ckpt)

    sft_ckpt = tmp_path / "sft.safetensors"
    save_stage_provenance(
        str(sft_ckpt),
        build_stage_provenance("sft", sft_completed=True, sft_steps=100, multi_turn=True),
    )
    prov = verify_sdpo_post_sft(sft_ckpt, teacher_checkpoint=sft_ckpt)
    assert prov["sft_completed"] is True
    assert SDPOConfig().kl_mode == "reverse_kl"


def _run_backend_sdpo_parity(backend_name: str, kl_mode: str, ce_weight: float):
    backend = get_backend(backend_name)
    cfg = _tiny_cfg()
    backend.seed(42)
    student = backend.model_cls(cfg)
    backend.seed(99)
    teacher = backend.model_cls(cfg)

    rng = np.random.default_rng(123)
    inputs = rng.integers(0, cfg.vocab_size, size=(2, 8), dtype=np.int64)
    targets = rng.integers(0, cfg.vocab_size, size=(2, 8), dtype=np.int64)
    mask = np.array([[0, 0, 1, 1, 1, 1, 1, 0], [0, 1, 1, 1, 1, 0, 0, 0]], dtype=np.float32)

    s_logits_np = np.asarray(backend.to_numpy(student.forward(inputs)), dtype=np.float32)
    t_logits_np = np.asarray(backend.to_numpy(teacher.forward(inputs)), dtype=np.float32)
    ref_loss, _ = sdpo_token_kl(
        s_logits_np,
        t_logits_np,
        mask,
        kl_mode=kl_mode,
        temperature=1.25,
        jsd_beta=0.4,
        targets=targets,
        ce_weight=ce_weight,
    )

    teacher_before = {k: np.array(v, copy=True) for k, v in teacher._portable_state_dict().items()}
    student_before = {k: np.array(v, copy=True) for k, v in student._portable_state_dict().items()}

    opt = backend.make_optimizer(student, 1e-3)
    step_fn = backend.make_sdpo_train_step(
        student,
        teacher,
        opt,
        kl_mode=kl_mode,
        temperature=1.25,
        jsd_beta=0.4,
        ce_weight=ce_weight,
    )
    metrics = step_fn(student, [(inputs, targets, mask)], 1e-3)

    assert math.isfinite(metrics["loss"])
    assert math.isfinite(metrics["grad_norm"]) and metrics["grad_norm"] > 0.0
    assert metrics["loss"] == pytest.approx(ref_loss, rel=1e-4, abs=1e-5)

    # Teacher weights MUST remain bit-for-bit frozen
    teacher_after = teacher._portable_state_dict()
    for k, before in teacher_before.items():
        np.testing.assert_array_equal(before, np.asarray(teacher_after[k]))

    # Student weights MUST update
    student_after = student._portable_state_dict()
    max_delta = max(
        float(np.max(np.abs(np.asarray(student_after[k]) - student_before[k])))
        for k in student_before
    )
    assert max_delta > 0.0


@pytest.mark.skipif(not HAVE_MLX, reason="mlx backend unavailable")
@pytest.mark.parametrize("kl_mode", ["reverse_kl", "forward_kl", "jsd"])
def test_mlx_sdpo_train_step_matches_portable_reference(kl_mode: str):
    _run_backend_sdpo_parity("mlx", kl_mode, ce_weight=0.1 if kl_mode == "reverse_kl" else 0.0)


@pytest.mark.skipif(not HAVE_TORCH, reason="torch/cuda backend unavailable")
@pytest.mark.parametrize("kl_mode", ["reverse_kl", "forward_kl", "jsd"])
def test_cuda_sdpo_train_step_matches_portable_reference(kl_mode: str):
    _run_backend_sdpo_parity("cuda", kl_mode, ce_weight=0.1 if kl_mode == "reverse_kl" else 0.0)


@pytest.mark.skipif(not (HAVE_MLX and HAVE_TORCH), reason="requires both mlx and torch backends")
@pytest.mark.parametrize("kl_mode", ["reverse_kl", "forward_kl", "jsd"])
def test_mlx_cuda_sdpo_fp32_parity(kl_mode: str):
    cfg = _tiny_cfg()
    mlx_b = get_backend("mlx")
    cuda_b = get_backend("cuda")
    mlx_b.seed(7)
    s_mlx = mlx_b.model_cls(cfg)
    mlx_b.seed(19)
    t_mlx = mlx_b.model_cls(cfg)

    s_cuda = cuda_b.model_cls(cfg)
    t_cuda = cuda_b.model_cls(cfg)
    s_cuda._load_portable(s_mlx._portable_state_dict())
    t_cuda._load_portable(t_mlx._portable_state_dict())

    rng = np.random.default_rng(55)
    inputs = rng.integers(0, cfg.vocab_size, size=(2, 8), dtype=np.int64)
    targets = rng.integers(0, cfg.vocab_size, size=(2, 8), dtype=np.int64)
    mask = np.array([[0, 0, 1, 1, 1, 1, 1, 0], [0, 1, 1, 1, 1, 1, 0, 0]], dtype=np.float32)

    opt_mlx = mlx_b.make_optimizer(s_mlx, 1e-3)
    opt_cuda = cuda_b.make_optimizer(s_cuda, 1e-3)
    step_mlx = mlx_b.make_sdpo_train_step(s_mlx, t_mlx, opt_mlx, kl_mode=kl_mode, temperature=1.2)
    step_cuda = cuda_b.make_sdpo_train_step(s_cuda, t_cuda, opt_cuda, kl_mode=kl_mode, temperature=1.2)

    m_mlx = step_mlx(s_mlx, [(inputs, targets, mask)], 1e-3)
    m_cuda = step_cuda(s_cuda, [(inputs, targets, mask)], 1e-3)
    assert m_mlx["loss"] == pytest.approx(m_cuda["loss"], rel=1e-4, abs=1e-5)
    assert m_mlx["grad_norm"] == pytest.approx(m_cuda["grad_norm"], rel=1e-3, abs=1e-4)


def test_azr_sdpo_driver_rejects_zero_sft_and_runs_hermetic_stub_e2e(tmp_path: Path):
    import json
    import scripts.azr_sdpo as azr_sdpo_cli

    pretrain_ckpt = tmp_path / "pretrain.safetensors"
    pretrain_ckpt.write_bytes(b"")
    save_stage_provenance(str(pretrain_ckpt), {"stage": "pretrain", "sft_completed": False})

    with pytest.raises(StageProvenanceError, match="stage='pretrain'"):
        azr_sdpo_cli.main([
            "--init", str(pretrain_ckpt),
            "--out", str(tmp_path / "out_fail"),
            "--steps", "2",
            "--stub-model",
        ])

    sft_ckpt = tmp_path / "sft.safetensors"
    sft_ckpt.write_bytes(b"")
    save_stage_provenance(
        str(sft_ckpt),
        build_stage_provenance("sft", sft_completed=True, sft_steps=80, multi_turn=True),
    )

    out_dir = tmp_path / "out_ok"
    summary = azr_sdpo_cli.main([
        "--init", str(sft_ckpt),
        "--out", str(out_dir),
        "--steps", "3",
        "--group-size", "4",
        "--kl-mode", "reverse_kl",
        "--stub-model",
    ])
    assert summary["steps"] == 3
    assert summary["n_step_records"] == 3
    assert summary["coverage_and_entropy"]["pass_at_k"]["pass@1"] == pytest.approx(0.5)
    assert summary["coverage_and_entropy"]["entropy_collapsed"] is False

    metrics_lines = (out_dir / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(metrics_lines) == 3
    first_rec = json.loads(metrics_lines[0])
    assert first_rec["proposer_reward"] == pytest.approx(1.0)
    assert first_rec["train_metrics"]["sdpo_loss"] > 0.0
    assert (out_dir / "telemetry.json").exists()


def test_pass_at_k_edge_cases():
    assert compute_pass_at_k(5, 0, 1) == 0.0
    assert compute_pass_at_k(5, 0, 5) == 0.0
    assert compute_pass_at_k(5, 5, 1) == 1.0
    assert compute_pass_at_k(5, 5, 5) == 1.0
    with pytest.raises(ValueError, match="n_total"):
        compute_pass_at_k(0, 0, 1)
    with pytest.raises(ValueError, match="k must be"):
        compute_pass_at_k(3, 1, 4)
    with pytest.raises(ValueError, match="n_correct"):
        compute_pass_at_k(3, 4, 1)

    # evaluate_coverage_and_entropy skips n < k and n == 0 cleanly
    cov = evaluate_coverage_and_entropy([(0, 0), (2, 1)], k_values=(1, 4, 8))
    assert cov["pass_at_k"] == {"pass@1": pytest.approx(0.5)}


@pytest.mark.parametrize("kl_mode", ["reverse_kl", "forward_kl", "jsd"])
def test_portable_sdpo_all_zero_and_single_token_masks(kl_mode: str):
    rng = np.random.default_rng(21)
    s_logits = rng.standard_normal((2, 6, 12)).astype(np.float32)
    t_logits = rng.standard_normal((2, 6, 12)).astype(np.float32)
    targets = rng.integers(0, 12, size=(2, 6), dtype=np.int64)

    zero_mask = np.zeros((2, 6), dtype=np.float32)
    loss_z, stats_z = sdpo_token_kl(
        s_logits, t_logits, zero_mask, kl_mode=kl_mode, targets=targets, ce_weight=0.2
    )
    assert loss_z == 0.0 and math.isfinite(loss_z)
    assert stats_z["n_tokens"] == 0.0
    assert token_entropy_from_logits(s_logits, mask=zero_mask) == 0.0

    single_mask = np.zeros((2, 6), dtype=np.float32)
    single_mask[1, 3] = 1.0
    loss_1, stats_1 = sdpo_token_kl(
        s_logits, t_logits, single_mask, kl_mode=kl_mode, targets=targets, ce_weight=0.2
    )
    assert math.isfinite(loss_1) and loss_1 > 0.0
    assert stats_1["n_tokens"] == 1.0


@pytest.mark.skipif(not (HAVE_MLX and HAVE_TORCH), reason="requires both mlx and torch backends")
@pytest.mark.parametrize("kl_mode", ["reverse_kl", "forward_kl", "jsd"])
@pytest.mark.parametrize("mask_kind", ["all_zero", "single_token"])
def test_mlx_cuda_sdpo_mask_edge_cases_and_alias_guard(kl_mode: str, mask_kind: str):
    cfg = _tiny_cfg()
    mlx_b = get_backend("mlx")
    cuda_b = get_backend("cuda")
    mlx_b.seed(31)
    s_mlx = mlx_b.model_cls(cfg)
    mlx_b.seed(37)
    t_mlx = mlx_b.model_cls(cfg)

    s_cuda = cuda_b.model_cls(cfg)
    t_cuda = cuda_b.model_cls(cfg)
    s_cuda._load_portable(s_mlx._portable_state_dict())
    t_cuda._load_portable(t_mlx._portable_state_dict())

    opt_mlx = mlx_b.make_optimizer(s_mlx, 1e-3)
    opt_cuda = cuda_b.make_optimizer(s_cuda, 1e-3)

    # Alias guard: student_model is teacher_model must be rejected on both backends
    with pytest.raises(ValueError, match="distinct instances"):
        mlx_b.make_sdpo_train_step(s_mlx, s_mlx, opt_mlx, kl_mode=kl_mode)
    with pytest.raises(ValueError, match="distinct instances"):
        cuda_b.make_sdpo_train_step(s_cuda, s_cuda, opt_cuda, kl_mode=kl_mode)

    rng = np.random.default_rng(73)
    inputs = rng.integers(0, cfg.vocab_size, size=(2, 6), dtype=np.int64)
    targets = rng.integers(0, cfg.vocab_size, size=(2, 6), dtype=np.int64)
    mask = np.zeros((2, 6), dtype=np.float32)
    if mask_kind == "single_token":
        mask[0, 4] = 1.0

    t_mlx_before = {k: np.array(v, copy=True) for k, v in t_mlx._portable_state_dict().items()}
    t_cuda_before = {k: np.array(v, copy=True) for k, v in t_cuda._portable_state_dict().items()}

    step_mlx = mlx_b.make_sdpo_train_step(s_mlx, t_mlx, opt_mlx, kl_mode=kl_mode, ce_weight=0.1)
    step_cuda = cuda_b.make_sdpo_train_step(s_cuda, t_cuda, opt_cuda, kl_mode=kl_mode, ce_weight=0.1)
    m_mlx = step_mlx(s_mlx, [(inputs, targets, mask)], 1e-3)
    m_cuda = step_cuda(s_cuda, [(inputs, targets, mask)], 1e-3)

    assert math.isfinite(m_mlx["loss"]) and math.isfinite(m_cuda["loss"])
    assert math.isfinite(m_mlx["grad_norm"]) and math.isfinite(m_cuda["grad_norm"])
    if mask_kind == "all_zero":
        assert m_mlx["loss"] == pytest.approx(0.0, abs=1e-7)
        assert m_cuda["loss"] == pytest.approx(0.0, abs=1e-7)
        assert m_mlx["grad_norm"] == pytest.approx(0.0, abs=1e-7)
        assert m_cuda["grad_norm"] == pytest.approx(0.0, abs=1e-7)
    else:
        assert m_mlx["loss"] == pytest.approx(m_cuda["loss"], rel=1e-4, abs=1e-5)
        assert m_mlx["grad_norm"] == pytest.approx(m_cuda["grad_norm"], rel=1e-3, abs=1e-4)

    for k, before in t_mlx_before.items():
        np.testing.assert_array_equal(before, np.asarray(t_mlx._portable_state_dict()[k]))
    for k, before in t_cuda_before.items():
        np.testing.assert_array_equal(before, np.asarray(t_cuda._portable_state_dict()[k]))


@pytest.mark.skipif(not (HAVE_MLX or HAVE_TORCH), reason="requires mlx or torch backend")
def test_azr_sdpo_driver_real_backend_r3_tis_and_entropy_without_sdpo(tmp_path: Path):
    import json
    import scripts.azr_sdpo as azr_sdpo_cli
    from src.runtime.sandbox import ExecutionResult, SandboxProvider
    from src.train.checkpoint import save_weights

    backend_name = "mlx" if HAVE_MLX else "cuda"
    backend = get_backend(backend_name)
    cfg = MambaConfig(
        d_model=32,
        n_layers=2,
        vocab_size=48,
        seq_len=32,
        d_state=8,
        d_conv=4,
        expand=2,
        head_dim=16,
        n_experts=4,
        top_k=2,
        precision="fp32",
    )
    cfg_path = tmp_path / "tiny_moe.yaml"
    cfg_path.write_text(
        "\n".join([
            "d_model: 32",
            "n_layers: 2",
            "vocab_size: 48",
            "seq_len: 32",
            "d_state: 8",
            "d_conv: 4",
            "expand: 2",
            "head_dim: 16",
            "n_experts: 4",
            "top_k: 2",
            "precision: fp32",
        ]) + "\n",
        encoding="utf-8",
    )
    backend.seed(13)
    init_model = backend.model_cls(cfg)
    sft_ckpt = tmp_path / "sft_moe.safetensors"
    save_weights(
        init_model._portable_state_dict(),
        str(sft_ckpt),
        config=cfg,
        stage_meta=build_stage_provenance("sft", sft_completed=True, sft_steps=10, multi_turn=True),
    )

    # Alternate pass/fail on solver completions so DAPO keeps the group and runs GRPO+R3+TIS.
    call_state = {"solver_calls": 0}

    class _AlternatingSandbox(SandboxProvider):
        def __init__(self, workspace_dir: Path, test_harness_dir: Path) -> None:
            self.workspace_dir = workspace_dir
            self.test_harness_dir = test_harness_dir

        def run_command(self, cmd, *, cwd=None, timeout=None, env=None) -> ExecutionResult:
            # Verify proposed seed task passes determinism check (contains "def solve" or "export function solve")
            sol_py = self.workspace_dir / "solution.py"
            sol_ts = self.workspace_dir / "solution.mts"
            code = sol_py.read_text(encoding="utf-8") if sol_py.exists() else (
                sol_ts.read_text(encoding="utf-8") if sol_ts.exists() else ""
            )
            if "def solve(" in code or "export function solve(" in code:
                return ExecutionResult(exit_code=0, stdout="AZR_OK\n")
            call_state["solver_calls"] += 1
            if call_state["solver_calls"] % 2 == 1:
                return ExecutionResult(exit_code=0, stdout="AZR_OK\n")
            return ExecutionResult(exit_code=1, stderr="fail")

    # 1. Real backend with --no-use-sdpo, --use-r3, --use-tis, --no-propose-from-model
    out_dir = tmp_path / "real_out"
    summary = azr_sdpo_cli.main(
        [
            "--config", str(cfg_path),
            "--init", str(sft_ckpt),
            "--out", str(out_dir),
            "--backend", backend_name,
            "--steps", "1",
            "--group-size", "2",
            "--max-new-tokens", "6",
            "--no-use-sdpo",
            "--use-r3",
            "--use-tis",
            "--no-propose-from-model",
        ],
        sandbox_factory=_AlternatingSandbox,
    )
    assert summary["stub_model"] is False
    assert summary["backend"] == backend_name
    # Entropy MUST be reported even when --no-use-sdpo is set
    cov = summary["coverage_and_entropy"]
    assert cov["mean_token_entropy"] is not None
    assert math.isfinite(cov["mean_token_entropy"])
    assert cov["mean_token_entropy"] > 0.0
    assert cov["entropy_collapsed"] is False

    rec = json.loads((out_dir / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()[0])
    assert rec["dapo_skipped"] is False
    assert "grpo_loss" in rec["train_metrics"]
    assert "tis_mean_weight" in rec["train_metrics"]
    assert rec["mean_token_entropy"] is not None

    # 2. Missing explicit --tokenizer path fails fast
    with pytest.raises(FileNotFoundError, match="--tokenizer path not found"):
        azr_sdpo_cli.main(
            [
                "--config", str(cfg_path),
                "--init", str(sft_ckpt),
                "--out", str(tmp_path / "bad_tok"),
                "--backend", backend_name,
                "--tokenizer", str(tmp_path / "does_not_exist.json"),
                "--steps", "1",
            ],
            sandbox_factory=_AlternatingSandbox,
        )

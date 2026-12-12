"""Tests for state-tracking probes, 1x->16x state-norm audit, and scalar stability (#484).

Split cleanly into:
  1. Portable unit tests (NumPy/stdlib only — run in `portable` CI with zero backends).
  2. Backend-gated integration & regression tests (run in `cuda-cpu` CI and on Apple
     Silicon with MLX/PyTorch).
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.conformance.scalar_stability import (
    audit_inv_softplus,
    audit_l2_norm,
    audit_rmsnorm,
    format_scalar_audit_table,
    run_all_scalar_audits,
    safe_l2_norm_numpy,
)
from src.conformance.state_norm_audit import (
    audit_model_state_norms,
    check_state_norm_trajectory,
    format_state_norm_table,
)
from src.eval.state_tracking import (
    S5_ORDER,
    evaluate_state_tracking,
    format_state_tracking_table,
    make_state_tracking_batch,
    s5_cayley_table,
    task_vocab_size,
)
from src.model.backend import get_backend
from src.model.blocks import MambaConfig

try:
    import torch

    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

try:
    import mlx.core as mx

    HAVE_MLX = True
except ImportError:
    HAVE_MLX = False

AVAILABLE_BACKENDS = [
    name
    for name, present in (("cuda", HAVE_TORCH), ("mlx", HAVE_MLX))
    if present
]


# --------------------------------------------------------------------------- #
# 1. Portable state-tracking unit tests (no backend required)
# --------------------------------------------------------------------------- #


def test_portable_s5_cayley_table_group_axioms():
    table = s5_cayley_table()
    assert table.shape == (S5_ORDER, S5_ORDER)
    assert table.dtype == np.int64
    assert not table.flags.writeable

    # Identity is index 0: (0, 1, 2, 3, 4)
    elems = np.arange(S5_ORDER, dtype=np.int64)
    assert np.array_equal(table[0, :], elems)
    assert np.array_equal(table[:, 0], elems)

    # Every element has a unique left and right inverse
    for a in range(S5_ORDER):
        right_inv = np.where(table[a, :] == 0)[0]
        left_inv = np.where(table[:, a] == 0)[0]
        assert len(right_inv) == 1
        assert len(left_inv) == 1
        assert right_inv[0] == left_inv[0]

    # Sampled associativity: (a o b) o c == a o (b o c)
    rng = np.random.default_rng(42)
    triples = rng.integers(0, S5_ORDER, size=(500, 3))
    for a, b, c in triples:
        lhs = table[table[a, b], c]
        rhs = table[a, table[b, c]]
        assert lhs == rhs

    # Non-abelian witness: S_5 is non-commutative
    assert np.any(table != table.T)


@pytest.mark.parametrize("seq_len", [8, 16, 32])
def test_portable_state_tracking_targets_and_extrapolation(seq_len):
    rng = np.random.default_rng(123)

    # Parity (Z_2)
    inp, tgt, mask = make_state_tracking_batch(rng, 6, seq_len, task="parity")
    assert inp.shape == tgt.shape == mask.shape == (6, seq_len)
    assert inp.dtype == tgt.dtype == mask.dtype == np.int64
    assert task_vocab_size("parity") == 2
    assert np.all((inp >= 0) & (inp < 2))
    assert np.array_equal(tgt, np.cumsum(inp, axis=1) % 2)
    assert np.all(mask == 1)

    # Modular arithmetic (Z_7)
    inp_m, tgt_m, mask_m = make_state_tracking_batch(
        rng, 6, seq_len, task="mod_arith", modulus=7
    )
    assert task_vocab_size("mod_arith", modulus=7) == 7
    assert np.all((inp_m >= 0) & (inp_m < 7))
    assert np.array_equal(tgt_m, np.cumsum(inp_m, axis=1) % 7)
    assert np.all(mask_m == 1)

    # S_5 full group
    table = s5_cayley_table()
    inp_s, tgt_s, mask_s = make_state_tracking_batch(rng, 4, seq_len, task="s5")
    assert task_vocab_size("s5") == 120
    assert np.all((inp_s >= 0) & (inp_s < 120))
    assert np.all((tgt_s >= 0) & (tgt_s < 120))
    for b in range(4):
        state = int(inp_s[b, 0])
        assert tgt_s[b, 0] == state
        for t in range(1, seq_len):
            state = int(table[inp_s[b, t], state])
            assert tgt_s[b, t] == state

    # S_5 with 2-generator restriction still spans >2 target group elements
    inp_g, tgt_g, _ = make_state_tracking_batch(
        rng, 16, seq_len, task="s5", n_generators=2
    )
    assert len(np.unique(inp_g)) <= 2
    assert len(np.unique(tgt_g)) > 2


def test_portable_state_tracking_supervision_masks_and_evaluator():
    rng = np.random.default_rng(7)
    _, tgt_d, mask_d = make_state_tracking_batch(
        rng, 4, 10, task="mod_arith", modulus=5, supervision="dense"
    )
    _, tgt_f, mask_f = make_state_tracking_batch(
        rng, 4, 10, task="mod_arith", modulus=5, supervision="final"
    )
    assert int(mask_d.sum()) == 40
    assert int(mask_f.sum()) == 4
    assert np.all(mask_f[:, :-1] == 0)
    assert np.all(mask_f[:, -1] == 1)

    # Perfect logits -> 1.0 on all metrics
    logits = np.full((4, 10, 5), -10.0, dtype=np.float32)
    for b in range(4):
        for t in range(10):
            logits[b, t, tgt_d[b, t]] = 10.0
    m_perfect = evaluate_state_tracking(logits, tgt_d, mask_d)
    assert m_perfect["token_acc"] == 1.0
    assert m_perfect["final_acc"] == 1.0
    assert m_perfect["seq_exact_acc"] == 1.0
    assert m_perfect["n_supervised"] == 40

    # Corrupt one non-final token in batch 0 -> seq_exact drops to 0.75, final_acc stays 1.0
    logits_bad = logits.copy()
    wrong_cls = (tgt_d[0, 0] + 1) % 5
    logits_bad[0, 0, tgt_d[0, 0]] = -10.0
    logits_bad[0, 0, wrong_cls] = 10.0
    m_partial = evaluate_state_tracking(logits_bad, tgt_d, mask_d)
    assert m_partial["final_acc"] == 1.0
    assert m_partial["seq_exact_acc"] == pytest.approx(0.75)
    assert m_partial["token_acc"] == pytest.approx(39.0 / 40.0)

    # Final-only supervision ignores non-final corruption
    logits_f = np.full((4, 10, 5), -10.0, dtype=np.float32)
    for b in range(4):
        logits_f[b, -1, tgt_f[b, -1]] = 10.0
    m_final = evaluate_state_tracking(logits_f, tgt_f, mask_f)
    assert m_final["token_acc"] == 1.0
    assert m_final["final_acc"] == 1.0
    assert m_final["seq_exact_acc"] == 1.0
    assert m_final["n_supervised"] == 4


def test_portable_state_tracking_anti_vacuity_and_validation():
    rng = np.random.default_rng(0)
    logits = np.zeros((2, 4, 2), dtype=np.float32)
    targets = np.zeros((2, 4), dtype=np.int64)
    empty_mask = np.zeros((2, 4), dtype=np.int64)

    res = evaluate_state_tracking(logits, targets, empty_mask)
    assert res["n_supervised"] == 0
    assert math.isnan(res["token_acc"])
    assert math.isnan(res["final_acc"])
    assert math.isnan(res["seq_exact_acc"])

    # All-NaN logits must score 0.0 even when targets are all class 0
    nan_logits = np.full((2, 4, 2), np.nan, dtype=np.float32)
    dense_mask = np.ones((2, 4), dtype=np.int64)
    res_nan = evaluate_state_tracking(nan_logits, targets, dense_mask)
    assert res_nan["token_acc"] == 0.0
    assert res_nan["final_acc"] == 0.0
    assert res_nan["seq_exact_acc"] == 0.0

    with pytest.raises(ValueError, match="unknown state-tracking task"):
        task_vocab_size("not_a_task")
    with pytest.raises(ValueError, match="modulus"):
        task_vocab_size("mod_arith", modulus=1)
    with pytest.raises(ValueError, match="modulus"):
        make_state_tracking_batch(rng, 2, 4, task="mod_arith", modulus=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="supervision"):
        make_state_tracking_batch(rng, 2, 4, task="parity", supervision="middle")
    with pytest.raises(ValueError, match="n_generators"):
        make_state_tracking_batch(rng, 2, 4, task="s5", n_generators=0)
    with pytest.raises(ValueError, match="batch_size"):
        make_state_tracking_batch(rng, 0, 4, task="parity")
    with pytest.raises(ValueError, match="seq_len"):
        make_state_tracking_batch(rng, 2, 0, task="parity")

    table_str = format_state_tracking_table(
        [
            {
                "variant": "gdn2",
                "task": "parity",
                "eval_len": 16,
                "multiple": 1,
                "token_acc": 0.99,
                "final_acc": 1.0,
                "seq_exact_acc": 0.95,
                "chance": 0.5,
            }
        ]
    )
    assert "gdn2" in table_str and "parity" in table_str


# --------------------------------------------------------------------------- #
# 2. Portable state-norm audit unit tests
# --------------------------------------------------------------------------- #


def test_portable_state_norm_trajectory_bounded_and_defects():
    good = [
        {"multiple": 1, "seq_len": 16, "layer_norms": {"layer_0": 1.5, "layer_1": 2.0}},
        {"multiple": 4, "seq_len": 64, "layer_norms": {"layer_0": 1.8, "layer_1": 2.2}},
        {"multiple": 16, "seq_len": 256, "layer_norms": {"layer_0": 2.1, "layer_1": 2.4}},
    ]
    summary = check_state_norm_trajectory(good, max_norm=1e4, max_growth_ratio=50.0)
    assert summary["ok"] is True
    assert summary["n_checkpoints"] == 3
    assert summary["n_recurrent_layers"] == 2
    assert summary["max_norm_seen"] == pytest.approx(2.4)
    assert summary["max_growth_ratio_seen"] == pytest.approx(2.1 / 1.5)

    # Empty trajectory -> vacuous fail
    with pytest.raises(AssertionError, match="VACUOUS"):
        check_state_norm_trajectory([])

    # Empty layer_norms -> vacuous fail
    with pytest.raises(AssertionError, match="VACUOUS"):
        check_state_norm_trajectory([{"multiple": 1, "seq_len": 16, "layer_norms": {}}])

    # NaN norm -> explicit failure naming layer & multiple
    with pytest.raises(AssertionError, match=r"layer_1 at 4x"):
        check_state_norm_trajectory(
            [
                {"multiple": 1, "seq_len": 16, "layer_norms": {"layer_0": 1.0, "layer_1": 1.0}},
                {"multiple": 4, "seq_len": 64, "layer_norms": {"layer_0": 1.1, "layer_1": float("nan")}},
            ]
        )

    # Inf norm -> explicit failure naming layer & multiple
    with pytest.raises(AssertionError, match=r"layer_0 at 8x"):
        check_state_norm_trajectory(
            [
                {"multiple": 1, "seq_len": 16, "layer_norms": {"layer_0": 1.0}},
                {"multiple": 8, "seq_len": 128, "layer_norms": {"layer_0": float("inf")}},
            ]
        )

    # Ceiling violation
    with pytest.raises(AssertionError, match=r"layer_0 at 16x.*exceeds max_norm"):
        check_state_norm_trajectory(
            [
                {"multiple": 1, "seq_len": 16, "layer_norms": {"layer_0": 10.0}},
                {"multiple": 16, "seq_len": 256, "layer_norms": {"layer_0": 2e4}},
            ],
            max_norm=1e4,
        )

    # Exponential blow-up exceeding growth_ratio
    with pytest.raises(AssertionError, match=r"layer_1 at 16x.*growth_ratio"):
        check_state_norm_trajectory(
            [
                {"multiple": 1, "seq_len": 16, "layer_norms": {"layer_0": 1.0, "layer_1": 1.0}},
                {"multiple": 16, "seq_len": 256, "layer_norms": {"layer_0": 1.5, "layer_1": 100.0}},
            ],
            max_norm=1e4,
            max_growth_ratio=50.0,
        )

    tbl = format_state_norm_table(
        [
            {
                "variant": "gdn2",
                "mode": "prefill",
                "ok": True,
                "max_growth_ratio_seen": 1.4,
                "snapshots": [
                    {
                        "multiple": 1,
                        "seq_len": 16,
                        "max_layer_norm": 2.0,
                        "mean_layer_norm": 1.75,
                    }
                ],
            }
        ]
    )
    assert format_state_norm_table([{"variant": "gdn2", "mode": "prefill", "snapshots": []}]) == "(no state-norm rows)"
    assert "gdn2" in tbl and "1x" in tbl


# --------------------------------------------------------------------------- #
# 3. Portable scalar numerical stability audit tests
# --------------------------------------------------------------------------- #


def test_portable_scalar_stability_audits():
    res = run_all_scalar_audits()
    assert res["ok"] is True

    inv = res["inv_softplus"]
    assert inv["ok"] is True
    assert inv["stable_nonfinite_count"] == 0
    assert inv["naive_nonfinite_count"] > 0
    assert inv["subnormal_finite"] is True
    assert inv["max_ulp_error"] <= 128
    assert inv["max_rel_error"] < 1e-5

    l2 = res["l2_norm"]
    assert l2["ok"] is True
    assert l2["unit_range_bit_identical"] is True
    assert l2["zero_exact"] is True
    assert l2["subnormal_finite"] is True
    assert l2["extreme_safe_finite"] is True
    assert l2["extreme_safe_norm_error"] < 1e-5
    assert l2["naive_overflow_detected"] is True

    rms = res["rmsnorm"]
    assert rms["ok"] is True
    assert rms["zero_exact"] is True
    assert rms["subnormal_finite"] is True
    assert rms["fp16_raw_overflow_detected"] is True
    assert rms["fp16_upcast_finite"] is True

    tbl = format_scalar_audit_table(res)
    assert "inv_softplus" in tbl and "gdn2_l2_norm" in tbl and "rmsnorm" in tbl


# --------------------------------------------------------------------------- #
# 4. Backend-gated integration & regression tests (CPU torch and/or MLX)
# --------------------------------------------------------------------------- #


@pytest.mark.skipif(not AVAILABLE_BACKENDS, reason="no hardware backend (torch/mlx) installed")
@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
@pytest.mark.parametrize("mixer", ["mamba2", "gdn2"])
@pytest.mark.parametrize("mode", ["prefill", "step"])
def test_state_norm_1x_to_16x_mamba2_and_gdn2(backend_name, mixer, mode):
    backend = get_backend(backend_name)
    cfg = MambaConfig(
        d_model=32,
        n_layers=2,
        head_dim=16,
        d_state=8,
        vocab_size=64,
        seq_len=8,
        chunk_size=8,
        precision="fp32",
        recurrent_mixer=mixer,
        gdn_head_dim=16,
        gdn_use_rope_phase=True,
    )
    cfg.validate()
    backend.seed(0)
    model = backend.model_cls(cfg)

    res = audit_model_state_norms(
        backend,
        model,
        train_seq_len=8,
        multiples=(1, 2, 4, 8, 16),
        mode=mode,
        batch_size=2,
        seed=0,
        max_norm=1e4,
        max_growth_ratio=50.0,
        context=f"{backend_name}/{mixer}/{mode}",
    )
    assert res["ok"] is True
    assert res["n_checkpoints"] == 5
    assert res["n_recurrent_layers"] == 2
    assert math.isfinite(res["max_norm_seen"])


@pytest.mark.skipif(not AVAILABLE_BACKENDS, reason="no hardware backend (torch/mlx) installed")
@pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
def test_state_norm_hybrid_attention_moe_engram_and_paired(backend_name):
    backend = get_backend(backend_name)

    # Sequential hybrid with attention + MoE + Engram: only layer 0 is recurrent
    cfg_seq = MambaConfig(
        d_model=32,
        n_layers=3,
        head_dim=16,
        d_state=8,
        vocab_size=64,
        seq_len=8,
        chunk_size=8,
        precision="fp32",
        recurrent_mixer="gdn2",
        gdn_head_dim=16,
        attn_every=2,
        n_attn_heads=2,
        moe_every=3,
        n_experts=2,
        top_k=1,
        use_engram=True,
        engram_layers=[0],
        engram_n_heads=2,
        engram_head_dim=8,
        engram_table_size=31,
    )
    cfg_seq.validate()
    backend.seed(1)
    model_seq = backend.model_cls(cfg_seq)
    res_seq = audit_model_state_norms(
        backend,
        model_seq,
        train_seq_len=8,
        multiples=(1, 4, 8),
        mode="prefill",
        batch_size=2,
        seed=1,
    )
    assert res_seq["ok"] is True
    assert res_seq["n_recurrent_layers"] == 1
    assert list(res_seq["per_layer_growth"].keys()) == ["layer_0"]

    # Paired GDN-2 + MoE with 1 attention layer: layer 0 is recurrent, layer 1 is attention
    cfg_paired = MambaConfig(
        d_model=32,
        n_layers=2,
        head_dim=16,
        d_state=8,
        vocab_size=64,
        seq_len=8,
        chunk_size=8,
        precision="fp32",
        recurrent_mixer="gdn2",
        gdn_head_dim=16,
        block_mode="paired",
        attn_every=2,
        n_attn_heads=2,
        moe_every=1,
        n_experts=2,
        top_k=1,
    )
    cfg_paired.validate()
    backend.seed(2)
    model_paired = backend.model_cls(cfg_paired)
    res_paired = audit_model_state_norms(
        backend,
        model_paired,
        train_seq_len=8,
        multiples=(1, 4, 8),
        mode="step",
        batch_size=2,
        seed=2,
    )
    assert res_paired["ok"] is True
    assert res_paired["n_recurrent_layers"] == 1
    assert list(res_paired["per_layer_growth"].keys()) == ["layer_0"]


@pytest.mark.skipif(not HAVE_TORCH, reason="torch unavailable")
def test_l2_norm_overflow_and_gradient_guard_cuda():
    from src.model.cuda_backend import _safe_l2_norm

    rng = np.random.default_rng(0)
    base = rng.standard_normal((8, 16)).astype(np.float32)

    # Normal range max(|x|) <= 1.0: bit-identical to naive formula
    unit_np = (base / np.maximum(np.max(np.abs(base), axis=-1, keepdims=True), np.float32(1.0))).astype(
        np.float32
    )
    unit_t = torch.tensor(unit_np, dtype=torch.float32)
    got_unit = _safe_l2_norm(unit_t, eps=1e-6)
    naive_unit = unit_t / torch.sqrt(torch.sum(unit_t * unit_t, dim=-1, keepdim=True) + 1e-6)
    assert torch.equal(got_unit, naive_unit)

    # Zero vector -> exact zeros, finite gradient
    zero_t = torch.zeros((4, 16), dtype=torch.float32, requires_grad=True)
    zero_out = _safe_l2_norm(zero_t, eps=1e-6)
    assert torch.all(torch.isfinite(zero_out))
    assert torch.all(zero_out == 0.0)
    zero_out.sum().backward()
    assert zero_t.grad is not None and torch.all(torch.isfinite(zero_t.grad))

    # Extreme magnitude |q| = 1e20 -> finite unit vectors + finite non-zero gradients
    ext_np = (base * np.float32(1e20)).astype(np.float32)
    ext_t = torch.tensor(ext_np, dtype=torch.float32, requires_grad=True)
    ext_out = _safe_l2_norm(ext_t, eps=1e-6)
    assert torch.all(torch.isfinite(ext_out))
    norms = torch.linalg.vector_norm(ext_out, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    # Compare against NumPy reference
    ref_np = safe_l2_norm_numpy(ext_np, eps=1e-6)
    np.testing.assert_allclose(ext_out.detach().numpy(), ref_np, rtol=1e-5, atol=1e-6)

    # Gradient check on non-trivial weighted projection
    weights = torch.arange(1, 17, dtype=torch.float32)
    loss = (ext_out * weights).sum()
    loss.backward()
    assert ext_t.grad is not None
    assert torch.all(torch.isfinite(ext_t.grad))
    assert torch.any(ext_t.grad != 0.0)


@pytest.mark.skipif(not HAVE_MLX, reason="mlx unavailable")
def test_l2_norm_overflow_and_gradient_guard_mlx():
    from src.model.mlx_backend import _safe_l2_norm

    rng = np.random.default_rng(0)
    base = rng.standard_normal((8, 16)).astype(np.float32)

    # Normal range max(|x|) <= 1.0: bit-identical to naive formula
    unit_np = (base / np.maximum(np.max(np.abs(base), axis=-1, keepdims=True), np.float32(1.0))).astype(
        np.float32
    )
    unit_m = mx.array(unit_np)
    got_unit = _safe_l2_norm(unit_m, eps=1e-6)
    naive_unit = unit_m / mx.sqrt(mx.sum(unit_m * unit_m, axis=-1, keepdims=True) + 1e-6)
    assert np.array_equal(np.array(got_unit), np.array(naive_unit))

    # Zero vector -> exact zeros, finite gradient
    zero_m = mx.zeros((4, 16), dtype=mx.float32)
    zero_out = _safe_l2_norm(zero_m, eps=1e-6)
    zero_np = np.array(zero_out)
    assert np.all(np.isfinite(zero_np)) and np.all(zero_np == 0.0)
    zero_grad = np.array(mx.grad(lambda z: mx.sum(_safe_l2_norm(z, eps=1e-6)))(zero_m))
    assert np.all(np.isfinite(zero_grad))

    # Extreme magnitude |q| = 1e20 -> finite unit vectors + finite non-zero gradients
    ext_np = (base * np.float32(1e20)).astype(np.float32)
    ext_m = mx.array(ext_np)
    ext_out = np.array(_safe_l2_norm(ext_m, eps=1e-6))
    assert np.all(np.isfinite(ext_out))
    norms = np.linalg.norm(ext_out.astype(np.float64), axis=-1)
    np.testing.assert_allclose(norms, np.ones_like(norms), atol=1e-5)

    ref_np = safe_l2_norm_numpy(ext_np, eps=1e-6)
    np.testing.assert_allclose(ext_out, ref_np, rtol=1e-5, atol=1e-6)

    weights = mx.arange(1, 17, dtype=mx.float32)
    ext_grad = np.array(mx.grad(lambda z: mx.sum(_safe_l2_norm(z, eps=1e-6) * weights))(ext_m))
    assert np.all(np.isfinite(ext_grad))
    assert np.any(ext_grad != 0.0)


@pytest.mark.skipif(not AVAILABLE_BACKENDS, reason="no hardware backend (torch/mlx) installed")
def test_cli_eval_state_tracking_end_to_end(tmp_path):
    backend_name = AVAILABLE_BACKENDS[0]
    json_out = tmp_path / "state_tracking_report.json"
    repo_root = Path(__file__).resolve().parents[1]
    cmd = [
        sys.executable,
        str(repo_root / "scripts" / "eval_state_tracking.py"),
        "--mode",
        "all",
        "--backend",
        backend_name,
        "--tasks",
        "parity,mod_arith",
        "--steps",
        "4",
        "--batch-size",
        "8",
        "--eval-batch-size",
        "16",
        "--train-seq-len",
        "8",
        "--eval-multiples",
        "1,2",
        "--norm-multiples",
        "1,2,4",
        "--norm-modes",
        "prefill,step",
        "--d-model",
        "32",
        "--n-layers",
        "2",
        "--gdn-head-dim",
        "16",
        "--chunk-size",
        "8",
        "--json-out",
        str(json_out),
    ]
    res = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"CLI failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert json_out.exists()

    def _reject_nonfinite(tok: str) -> None:
        raise ValueError(f"non-RFC-8259 JSON constant: {tok}")

    payload = json.loads(json_out.read_text(), parse_constant=_reject_nonfinite)
    assert payload["backend"] == backend_name
    assert payload["variants"] == ["mamba2", "gdn2"]
    assert len(payload["state_tracking"]) == 2 * 2 * 2  # 2 tasks x 2 variants x 2 multiples
    for row in payload["state_tracking"]:
        assert math.isfinite(row["token_acc"])
        assert math.isfinite(row["final_acc"])
        assert math.isfinite(row["seq_exact_acc"])
    assert len(payload["state_norm"]) == 2 * 2  # 2 variants x 2 modes
    for item in payload["state_norm"]:
        assert item["ok"] is True
        assert math.isfinite(item["max_norm_seen"])
    assert payload["scalar_audit"]["ok"] is True

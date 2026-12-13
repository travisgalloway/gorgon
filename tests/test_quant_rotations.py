"""Tests for Quamba2 / MambaQuant offline outlier rotations & W4+KV8 (#462).

Covers:
1. Plain Hadamard prohibition (arXiv:2501.13484) and unknown-method rejection.
2. Exact FP32 forward equivalence (`rtol=1e-4, atol=1e-4`) and identical key/shape
   preservation (zero runtime rotation overhead) for `"smooth_klt"` and `"quamba2"`
   on dense and MoE hybrid Mamba-2 models (sequential & paired, tied & untied).
3. Strictly lower W4 group-64 reconstruction error and logit KL on heavy-tailed
   outlier weights compared to naive unrotated W4.
4. Expert-balanced calibration sampling for skewed MoE routing and zero-traffic
   expert finite fallback.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from src.eval.quant_rotations import (
    ALLOWED_ROTATION_METHODS,
    apply_offline_rotations,
    expert_balanced_calibration_sample,
    validate_rotation_method,
)
from src.eval.quantize import (
    dequantize_portable_state_dict,
    mlx_affine_dequantize,
    mlx_affine_quantize,
    quant_error,
    quant_targets,
    quantize_portable_state_dict,
)
from src.model.backend import get_backend
from src.model.blocks import MambaConfig

_BACKENDS = [
    name
    for name, mod in (("mlx", "mlx"), ("cuda", "torch"))
    if importlib.util.find_spec(mod) is not None
]


def _build_model(backend, cfg: MambaConfig, seed: int):
    backend.seed(seed)
    return backend.model_cls(cfg)


def _make_config(
    *,
    block_mode: str = "sequential",
    tie_embeddings: bool = True,
    with_moe: bool = False,
    with_attn: bool = True,
    n_kv_heads: int | None = None,
    kv_cache_bits: int | None = None,
) -> MambaConfig:
    kw = dict(
        d_model=64,
        n_layers=3 if (block_mode == "sequential" and with_moe) else 2,
        d_state=8,
        expand=2,
        d_conv=4,
        head_dim=32,
        dt_rank=4,
        vocab_size=128,
        seq_len=32,
        tie_embeddings=tie_embeddings,
        precision="fp32",
        block_mode=block_mode,
    )
    if with_attn:
        kw["attn_layers"] = [1]
        kw["n_attn_heads"] = 4
        if n_kv_heads is not None:
            kw["n_kv_heads"] = n_kv_heads
    if with_moe:
        if block_mode == "sequential":
            kw["moe_every"] = 3
        kw["n_experts"] = 4
        kw["top_k"] = 2
        kw["moe_d_ff"] = 128
        kw["n_shared_experts"] = 1
    if kv_cache_bits is not None:
        kw["kv_cache_bits"] = kv_cache_bits
    cfg = MambaConfig(**kw)
    cfg.validate()
    return cfg


# --------------------------------------------------------------------------- #
# 1. Plain Hadamard prohibition & validation (portable — no backend required)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "forbidden",
    ["hadamard", "plain_hadamard", "quarot", "walsh_hadamard", "wht", "Hadamard", "QuaRot"],
)
def test_plain_hadamard_aliases_are_explicitly_forbidden(forbidden):
    with pytest.raises(ValueError, match="2501.13484|variance heterogeneity"):
        validate_rotation_method(forbidden)

    cfg = _make_config(with_moe=False, with_attn=False)
    sd = {"embedding.weight": np.zeros((128, 64), dtype=np.float32)}
    with pytest.raises(ValueError, match="forbidden"):
        apply_offline_rotations(sd, cfg, method=forbidden)


@pytest.mark.parametrize("bad_method", ["svd_only", "smoothquant", "", "rot123"])
def test_unknown_rotation_method_raises_value_error(bad_method):
    with pytest.raises(ValueError, match="Unsupported rotation method"):
        validate_rotation_method(bad_method)


@pytest.mark.parametrize("method", ALLOWED_ROTATION_METHODS)
def test_allowed_rotation_methods_validate_cleanly(method):
    assert validate_rotation_method(method) == method
    assert validate_rotation_method(f"  {method.upper()} ") == method


# --------------------------------------------------------------------------- #
# 2. Expert-balanced MoE calibration sampling (portable)
# --------------------------------------------------------------------------- #
def test_expert_balanced_calibration_upsamples_rare_and_caps_dominant():
    rng = np.random.default_rng(7)
    n_tokens, d, n_experts = 200, 16, 4
    acts = rng.standard_normal((n_tokens, d)).astype(np.float32)

    # Highly skewed routing: expert 0 gets ~185 tokens, expert 1 gets 10,
    # expert 2 gets 3, expert 3 gets 2.
    topk = np.zeros((n_tokens, 1), dtype=np.int64)
    topk[185:195, 0] = 1
    topk[195:198, 0] = 2
    topk[198:200, 0] = 3

    res = expert_balanced_calibration_sample(
        acts,
        topk,
        n_experts,
        min_tokens_per_expert=32,
        max_tokens_per_expert=64,
        seed=42,
    )
    assert res["raw_counts"] == [185, 10, 3, 2]
    assert res["zero_traffic_experts"] == []
    assert res["balanced_counts"][0] == 64
    assert res["balanced_counts"][1] == 32
    assert res["balanced_counts"][2] == 32
    assert res["balanced_counts"][3] == 32
    assert res["min_count"] == 32
    assert res["max_count"] == 64
    for e in range(n_experts):
        assert res["per_expert_activations"][e].shape == (res["balanced_counts"][e], d)
        assert np.all(np.isfinite(res["per_expert_absmax"][e]))
        assert np.all(res["per_expert_absmax"][e] > 0.0)


def test_expert_balanced_calibration_zero_traffic_fallback_is_finite():
    rng = np.random.default_rng(11)
    acts = rng.standard_normal((40, 16)).astype(np.float32)
    # Only experts 0 and 1 receive tokens; experts 2 and 3 have zero traffic.
    topk = rng.integers(0, 2, size=(40, 2), dtype=np.int64)

    res = expert_balanced_calibration_sample(
        acts, topk, n_experts=4, min_tokens_per_expert=16, max_tokens_per_expert=32, seed=0
    )
    assert res["zero_traffic_experts"] == [2, 3]
    for e in (2, 3):
        assert res["per_expert_activations"][e].shape == (0, 16)
        absmax = res["per_expert_absmax"][e]
        assert absmax.shape == (16,)
        assert np.all(np.isfinite(absmax))
        assert np.all(absmax == 1.0)


# --------------------------------------------------------------------------- #
# 3. Exact FP32 forward equivalence & zero runtime overhead (backend)
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not _BACKENDS, reason="no hardware backend installed")
@pytest.mark.parametrize("method", ["smooth_klt", "quamba2"])
@pytest.mark.parametrize(
    "block_mode,tie_embeddings,with_moe,n_kv_heads",
    [
        ("sequential", True, False, None),
        ("sequential", False, False, 2),
        ("sequential", True, True, None),
        ("paired", True, True, 2),
        ("paired", False, True, None),
    ],
)
def test_offline_rotations_preserve_exact_fp32_equivalence_and_zero_extra_params(
    method, block_mode, tie_embeddings, with_moe, n_kv_heads
):
    backend = get_backend(_BACKENDS[0])
    cfg = _make_config(
        block_mode=block_mode,
        tie_embeddings=tie_embeddings,
        with_moe=with_moe,
        with_attn=True,
        n_kv_heads=n_kv_heads,
    )
    model_fp = _build_model(backend, cfg, seed=13)
    sd_orig = model_fp._portable_state_dict()
    # Make norm_f.weight explicitly non-uniform so the tied-embedding fallback path is tested.
    rng = np.random.default_rng(19)
    sd_orig["norm_f.weight"] = (1.0 + 0.25 * rng.standard_normal(cfg.d_model)).astype(np.float32)
    model_fp._load_portable(sd_orig)

    # Pass synthetic calibration stats to exercise calibration-guided folding
    cal = {
        "residual": (1.0 + np.abs(rng.standard_normal(cfg.d_model))).astype(np.float32),
    }
    sd_rot = apply_offline_rotations(sd_orig, cfg, method=method, calibration=cal, alpha=0.5)

    # Zero runtime rotation overhead: identical parameter keys and shapes
    assert set(sd_rot.keys()) == set(sd_orig.keys())
    for k in sd_orig:
        assert sd_rot[k].shape == sd_orig[k].shape, f"shape drift on {k}"
        assert np.all(np.isfinite(sd_rot[k])), f"non-finite rotated weight {k}"

    model_rot = _build_model(backend, cfg, seed=99)
    model_rot._load_portable(sd_rot)

    tokens = rng.integers(0, cfg.vocab_size, size=(2, 16), dtype=np.int64)
    logits_fp = np.asarray(backend.to_numpy(model_fp.forward(tokens)), dtype=np.float32)
    logits_rot = np.asarray(backend.to_numpy(model_rot.forward(tokens)), dtype=np.float32)

    np.testing.assert_allclose(logits_rot, logits_fp, rtol=1e-4, atol=1e-4)


# --------------------------------------------------------------------------- #
# 4. Heavy-tailed outlier suppression improves W4 quantization error
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not _BACKENDS, reason="no hardware backend installed")
@pytest.mark.parametrize("method", ["smooth_klt", "quamba2"])
def test_offline_rotations_reduce_w4_error_on_heavy_tailed_outliers(method):
    backend = get_backend(_BACKENDS[0])
    cfg = _make_config(block_mode="sequential", tie_embeddings=True, with_moe=True, with_attn=False)
    model = _build_model(backend, cfg, seed=23)
    sd = model._portable_state_dict()

    # Inject heavy-tailed channel-wise outliers into Mamba in_proj / out_proj and MoE down weights
    outlier_cols_in = [3, 19, 37, 55]
    for c in outlier_cols_in:
        sd["layers.0.in_proj.weight"][:, c] *= 40.0
        sd["layers.2.experts.0.gate.weight"][:, c] *= 30.0
        sd["layers.2.experts.0.up.weight"][:, c] *= 30.0

    # Scatter outliers across Mamba out_proj columns in different group-64 buckets
    for c in (5, 70):
        sd["layers.0.out_proj.weight"][:, c] *= 35.0
    # Scatter outliers across MoE down columns
    for c in (2, 66):
        sd["layers.2.experts.0.down.weight"][:, c] *= 35.0

    model._load_portable(sd)
    rng = np.random.default_rng(29)
    tokens = rng.integers(0, cfg.vocab_size, size=(2, 16), dtype=np.int64)
    logits_fp = np.asarray(backend.to_numpy(model.forward(tokens)), dtype=np.float32)

    # Naive unrotated W4 (g64)
    targets_naive = quant_targets(sd, group_size=64, bits=4, head_bits=8)
    qsd_naive, qb_naive = quantize_portable_state_dict(sd, targets_naive, group_size=64)
    deq_naive = dequantize_portable_state_dict(qsd_naive, qb_naive)
    m_naive = _build_model(backend, cfg, seed=0)
    m_naive._load_portable(deq_naive)
    logits_naive = np.asarray(backend.to_numpy(m_naive.forward(tokens)), dtype=np.float32)

    # Rotated W4 (g64)
    sd_rot = apply_offline_rotations(sd, cfg, method=method, alpha=0.5)
    targets_rot = quant_targets(sd_rot, group_size=64, bits=4, head_bits=8)
    qsd_rot, qb_rot = quantize_portable_state_dict(sd_rot, targets_rot, group_size=64)
    deq_rot = dequantize_portable_state_dict(qsd_rot, qb_rot)
    m_rot = _build_model(backend, cfg, seed=0)
    m_rot._load_portable(deq_rot)
    logits_rot = np.asarray(backend.to_numpy(m_rot.forward(tokens)), dtype=np.float32)

    # Compare W4 reconstruction error on layers.0.in_proj.weight AND logit KL drift
    c_n, s_n, b_n = mlx_affine_quantize(sd["layers.0.in_proj.weight"], bits=4, group_size=64)
    err_naive = quant_error(
        sd["layers.0.in_proj.weight"], mlx_affine_dequantize(c_n, s_n, b_n, 64)
    )["rel_rms"]
    c_r, s_r, b_r = mlx_affine_quantize(sd_rot["layers.0.in_proj.weight"], bits=4, group_size=64)
    err_rot = quant_error(
        sd_rot["layers.0.in_proj.weight"], mlx_affine_dequantize(c_r, s_r, b_r, 64)
    )["rel_rms"]

    from src.conformance.quant_parity import check_quant_parity

    kl_naive = check_quant_parity(logits_fp, logits_naive, bits=4)["mean_kl"]
    kl_rot = check_quant_parity(logits_fp, logits_rot, bits=4)["mean_kl"]

    assert err_rot < err_naive, f"{method}: expected lower W4 rel_rms ({err_rot} vs {err_naive})"
    assert kl_rot < kl_naive, f"{method}: expected lower W4 logit KL ({kl_rot} vs {kl_naive})"


# --------------------------------------------------------------------------- #
# 5. Optional KV8 attention cache quantization (#462)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("bad_bits", [4, 2, 16, 0, -8, True, False, "8", 8.0])
def test_kv8_config_rejects_invalid_kv_cache_bits(bad_bits):
    cfg = MambaConfig(
        d_model=64, n_layers=2, d_state=8, expand=2, d_conv=4, head_dim=32,
        dt_rank=4, vocab_size=128, seq_len=32, attn_layers=[1], n_attn_heads=4,
        kv_cache_bits=bad_bits,
    )
    with pytest.raises(ValueError, match="kv_cache_bits"):
        cfg.validate()


def test_kv8_config_accepts_none_and_8():
    for val in (None, 8):
        cfg = _make_config(with_attn=True, kv_cache_bits=val)
        assert cfg.kv_cache_bits == val


@pytest.mark.skipif(not _BACKENDS, reason="no hardware backend installed")
@pytest.mark.parametrize("backend_name", _BACKENDS)
@pytest.mark.parametrize("use_mla", [False, True])
def test_kv8_forward_prefill_step_parity_and_none_byte_identity(backend_name, use_mla):
    backend = get_backend(backend_name)
    base_kw = dict(
        d_model=64, n_layers=2, d_state=8, expand=2, d_conv=4, head_dim=32,
        dt_rank=4, vocab_size=128, seq_len=32, precision="fp32",
        attn_layers=[1], n_attn_heads=4, use_mla=use_mla,
    )
    if use_mla:
        base_kw["mla_latent_dim"] = 32
        base_kw["mla_rope_dim"] = 16
    else:
        base_kw["n_kv_heads"] = 2

    cfg_off = MambaConfig(**base_kw, kv_cache_bits=None)
    cfg_off.validate()
    cfg_kv8 = MambaConfig(**base_kw, kv_cache_bits=8)
    cfg_kv8.validate()

    m_off_a = _build_model(backend, cfg_off, seed=41)
    sd = m_off_a._portable_state_dict()
    m_off_b = _build_model(backend, cfg_off, seed=99)
    m_off_b._load_portable(sd)
    m_kv8 = _build_model(backend, cfg_kv8, seed=99)
    m_kv8._load_portable(sd)

    rng = np.random.default_rng(43)
    tokens = rng.integers(0, cfg_off.vocab_size, size=(2, 12), dtype=np.int64)

    # 1. kv_cache_bits=None is byte-identical across repeated runs
    out_a = np.asarray(backend.to_numpy(m_off_a.forward(tokens)), dtype=np.float32)
    out_b = np.asarray(backend.to_numpy(m_off_b.forward(tokens)), dtype=np.float32)
    np.testing.assert_array_equal(out_a, out_b)

    # 2. kv_cache_bits=8 preserves forward == prefill == step parity
    logits_fwd = np.asarray(backend.to_numpy(m_kv8.forward(tokens)), dtype=np.float32)
    logits_pre, pre_state = m_kv8.prefill(tokens)
    logits_pre_np = np.asarray(backend.to_numpy(logits_pre), dtype=np.float32)
    np.testing.assert_allclose(logits_pre_np, logits_fwd, rtol=1e-4, atol=1e-4)

    state = m_kv8.init_state(batch_size=2)
    step_logits = []
    for t in range(tokens.shape[1]):
        l_t, state = m_kv8.step(tokens[:, t], state)
        step_logits.append(np.asarray(backend.to_numpy(l_t), dtype=np.float32))
    logits_step = np.stack(step_logits, axis=1)
    np.testing.assert_allclose(logits_step, logits_fwd, rtol=1e-4, atol=1e-4)

    # 3. KV8 introduces small bounded quantization difference vs FP32 (proving it is active)
    assert not np.array_equal(logits_fwd, out_a)
    np.testing.assert_allclose(logits_fwd, out_a, rtol=5e-2, atol=5e-2)


# --------------------------------------------------------------------------- #
# 6. End-to-end dense & MoE W4+KV8 integration (BPB <= 2% + state-drift gate)
# --------------------------------------------------------------------------- #
def _eval_bpb(model, backend, tokens: np.ndarray) -> float:
    logits = np.asarray(backend.to_numpy(model.forward(tokens[:, :-1])), dtype=np.float64)
    targets = tokens[:, 1:]
    logits = logits - logits.max(axis=-1, keepdims=True)
    log_probs = logits - np.log(np.exp(logits).sum(axis=-1, keepdims=True))
    b_idx = np.arange(targets.shape[0])[:, None]
    t_idx = np.arange(targets.shape[1])[None, :]
    nll = -log_probs[b_idx, t_idx, targets]
    return float(np.mean(nll) / np.log(2.0))


@pytest.mark.skipif(not _BACKENDS, reason="no hardware backend installed")
@pytest.mark.parametrize("method", ["smooth_klt", "quamba2"])
@pytest.mark.parametrize("with_moe", [False, True])
def test_e2e_w4_kv8_dense_and_moe_bpb_and_state_drift(method, with_moe):
    from src.conformance.quant_parity import check_bpb_degradation
    from src.eval.code_needle import build_needle_instances, evaluate_code_needle_state_drift
    from src.eval.code_suite import load_code_files, make_byte_encoder
    from src.eval.quantize import w4_kv8_quant_targets

    backend = get_backend(_BACKENDS[0])
    cfg_fp = MambaConfig(
        d_model=64,
        n_layers=3 if with_moe else 2,
        d_state=8,
        expand=2,
        d_conv=4,
        head_dim=32,
        dt_rank=4,
        vocab_size=256,
        seq_len=64,
        precision="fp32",
        attn_layers=[1],
        n_attn_heads=4,
        moe_every=3 if with_moe else None,
        n_experts=4 if with_moe else 0,
        top_k=2,
        moe_d_ff=128 if with_moe else None,
        n_shared_experts=1 if with_moe else 0,
        kv_cache_bits=None,
    )
    cfg_fp.validate()

    cfg_q = MambaConfig(**{**cfg_fp.to_dict(), "kv_cache_bits": 8})
    cfg_q.validate()

    model_fp = _build_model(backend, cfg_fp, seed=101)
    sd_fp = model_fp._portable_state_dict()

    # Build calibration dict using expert-balanced calibration sampling for MoE
    rng = np.random.default_rng(103)
    cal = {}
    if with_moe:
        acts = rng.standard_normal((128, cfg_fp.d_model)).astype(np.float32)
        topk = rng.integers(0, cfg_fp.n_experts, size=(128, cfg_fp.top_k), dtype=np.int64)
        cal["layers.2.moe_balanced"] = expert_balanced_calibration_sample(
            acts, topk, cfg_fp.n_experts, min_tokens_per_expert=16, max_tokens_per_expert=64, seed=0
        )

    # 1. Offline rotation (zero runtime overhead: identical keys/shapes)
    sd_rot = apply_offline_rotations(sd_fp, cfg_fp, method=method, calibration=cal, alpha=0.5)
    assert set(sd_rot.keys()) == set(sd_fp.keys())

    model_fp_rot = _build_model(backend, cfg_fp, seed=0)
    model_fp_rot._load_portable(sd_rot)

    # 2. Pack + dequantize with W4+KV8 mixed-precision policy
    targets = w4_kv8_quant_targets(sd_rot, group_size=64)
    assert targets["embedding"] == 8
    assert targets["layers.0.ssm.x_proj"] == 8
    assert targets["layers.0.in_proj"] == 4
    qsd, qb = quantize_portable_state_dict(sd_rot, targets, group_size=64)
    deq_sd = dequantize_portable_state_dict(qsd, qb)

    model_q = _build_model(backend, cfg_q, seed=0)
    model_q._load_portable(deq_sd)

    # 3. Verify <= 2% relative BPB degradation vs FP reference
    eval_tokens = rng.integers(0, cfg_fp.vocab_size, size=(2, 64), dtype=np.int64)
    fp_bpb = _eval_bpb(model_fp, backend, eval_tokens)
    q_bpb = _eval_bpb(model_q, backend, eval_tokens)
    bpb_res = check_bpb_degradation(fp_bpb, q_bpb, max_rel_degradation=0.02)
    assert bpb_res["ok"] is True, f"BPB gate failed: {bpb_res}"

    # 4. Verify code_needle recurrent state-drift gate (scaled ladder for fast CI)
    fillers = load_code_files("eval_sets/code_needle/haystack.jsonl")
    instances = build_needle_instances(
        fillers,
        make_byte_encoder(),
        np.random.default_rng(107),
        context_lens=(256,),
        depths=(0.5,),
    )
    drift_res = evaluate_code_needle_state_drift(
        model_fp_rot,
        model_q,
        instances,
        max_rel_state_drift=0.25,
        to_numpy=backend.to_numpy,
        context_lens=(256,),
        depths=(0.5,),
    )
    assert drift_res["ok"] is True, f"state-drift gate failed: {drift_res}"
    assert "layer_0" in drift_res["per_layer_max_drift"]


@pytest.mark.skipif(not _BACKENDS, reason="no hardware backend installed")
def test_smooth_klt_rotated_residual_uses_2d_moe_balanced_calibration_and_preserves_fp32():
    """When residual KLT rotates the residual stream (q_d is not None), 2-D
    `{prefix}.moe_balanced` activations must be rotated into the Q_d basis and
    influence pre-norm Smooth-Fused scales while preserving exact FP32 equivalence."""
    backend = get_backend(_BACKENDS[0])
    # tie_embeddings=False guarantees _apply_residual_klt runs (residual_q is not None).
    cfg = _make_config(
        block_mode="sequential",
        tie_embeddings=False,
        with_moe=True,
        with_attn=True,
    )
    model_fp = _build_model(backend, cfg, seed=31)
    sd_orig = model_fp._portable_state_dict()

    rng = np.random.default_rng(37)
    acts = rng.standard_normal((96, cfg.d_model)).astype(np.float32)
    # Inject strong anisotropic activation outliers so rotated absmax differs sharply
    # from weight-only scaling.
    acts[:, 0] *= 50.0
    acts[:, 7] *= 25.0
    topk = rng.integers(0, cfg.n_experts, size=(96, cfg.top_k), dtype=np.int64)
    cal = {
        "layers.2.moe_balanced": expert_balanced_calibration_sample(
            acts, topk, cfg.n_experts, min_tokens_per_expert=16, max_tokens_per_expert=64, seed=0
        )
    }

    sd_no_cal = apply_offline_rotations(sd_orig, cfg, method="smooth_klt", calibration=None, alpha=0.5)
    sd_with_cal = apply_offline_rotations(sd_orig, cfg, method="smooth_klt", calibration=cal, alpha=0.5)

    # 2-D moe_balanced calibration must actually change the MoE pre-norm Smooth-Fused scales
    assert not np.allclose(sd_with_cal["layers.2.norm.weight"], sd_no_cal["layers.2.norm.weight"])

    # Exact FP32 forward equivalence is preserved
    model_rot = _build_model(backend, cfg, seed=0)
    model_rot._load_portable(sd_with_cal)
    tokens = rng.integers(0, cfg.vocab_size, size=(2, 16), dtype=np.int64)
    logits_fp = np.asarray(backend.to_numpy(model_fp.forward(tokens)), dtype=np.float32)
    logits_rot = np.asarray(backend.to_numpy(model_rot.forward(tokens)), dtype=np.float32)
    np.testing.assert_allclose(logits_rot, logits_fp, rtol=1e-4, atol=1e-4)


def test_fp16_smooth_clamping_prevents_overflow_and_handles_empty_norm_f():
    """Portable guard: float16 weights/norms never overflow to inf during Smooth-Fused
    folding, and an empty `norm_f.weight` does not crash `norm_f.flat[0]`."""
    cfg = _make_config(block_mode="sequential", tie_embeddings=True, with_moe=False, with_attn=False)
    rng = np.random.default_rng(51)
    sd = {
        "embedding.weight": rng.standard_normal((cfg.vocab_size, cfg.d_model)).astype(np.float16),
        "norm_f.weight": np.empty((0,), dtype=np.float16),
        "layers.0.norm.weight": np.full((cfg.d_model,), 500.0, dtype=np.float16),
        "layers.0.in_proj.weight": (
            rng.standard_normal((2 * cfg.d_inner, cfg.d_model)) * 500.0
        ).astype(np.float16),
        "layers.0.out_proj.weight": rng.standard_normal((cfg.d_model, cfg.d_inner)).astype(np.float16),
    }
    # Force huge channel disparity to push raw Smooth-Fused scales toward extremes
    sd["layers.0.in_proj.weight"][:, 0] = np.float16(20000.0)
    sd["layers.0.in_proj.weight"][:, 1] = np.float16(1e-3)

    sd_rot = apply_offline_rotations(sd, cfg, method="quamba2", alpha=0.5)
    for k, v in sd_rot.items():
        assert v.dtype == np.float16
        assert np.all(np.isfinite(v)), f"non-finite float16 weight in {k}"




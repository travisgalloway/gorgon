"""Tests for the v2 paired [Mixer + MoE] backbone, GQA, QK-Norm, and SDPA Output Gating (#489)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from src.conformance.doc_boundary_parity import check_doc_boundary_parity
from src.model.blocks import MambaConfig, load_config
from src.model import sizing
from src.serve import sessions

try:
    import mlx.core as mx
    HAVE_MLX = True
except ImportError:
    HAVE_MLX = False

try:
    import torch
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


def _paired_cfg(*, recurrent_mixer: str = "mamba2", use_engram: bool = False) -> MambaConfig:
    kw = dict(
        block_mode="paired",
        recurrent_mixer=recurrent_mixer,
        d_model=64,
        n_layers=4,
        d_state=32,
        expand=2,
        d_conv=4,
        head_dim=16,
        attn_every=2,
        n_attn_heads=4,
        n_kv_heads=2,
        attn_qk_norm=True,
        attn_output_gate=True,
        n_experts=4,
        top_k=2,
        n_shared_experts=1,
        moe_d_ff=64,
        vocab_size=128,
        seq_len=32,
        chunk_size=8,
        precision="fp32",
    )
    if recurrent_mixer == "gdn2":
        kw.update(
            gdn_n_heads=4,
            gdn_head_dim=16,
            gdn_use_rope_phase=True,
            gdn_use_trapezoidal=True,
            gdn_conv_width=4,
        )
    if use_engram:
        kw.update(
            use_engram=True,
            engram_layers=[1],
            engram_orders=[2, 3],
            engram_n_heads=2,
            engram_head_dim=8,
            engram_table_size=127,
            engram_conv_width=4,
        )
    cfg = MambaConfig(**kw)
    cfg.validate()
    return cfg


# --------------------------------------------------------------------------- #
# Config validation, sizing, and v2 production/ablation configs
# --------------------------------------------------------------------------- #

def test_config_validation_rejects_invalid_paired_and_gqa():
    base = dict(
        d_model=64, n_layers=4, head_dim=16, vocab_size=128,
        attn_every=2, n_attn_heads=4, n_experts=4, top_k=2, moe_d_ff=64,
    )
    # Invalid block_mode
    with pytest.raises(ValueError, match="block_mode"):
        MambaConfig(**base, block_mode="parallel").validate()

    # Paired mode without experts
    with pytest.raises(ValueError, match="n_experts"):
        MambaConfig(**{**base, "n_experts": 0}, block_mode="paired").validate()

    # Paired mode with moe_every != 1
    with pytest.raises(ValueError, match="moe_every"):
        MambaConfig(**base, block_mode="paired", moe_every=2).validate()

    # Invalid n_kv_heads: <= 0, > n_attn_heads, non-divisor, bool
    for bad_kv in (0, -2, 8, 3, True):
        with pytest.raises(ValueError, match="n_kv_heads"):
            MambaConfig(**base, n_kv_heads=bad_kv).validate()

    # Non-boolean attn_qk_norm / attn_output_gate
    with pytest.raises(ValueError, match="attn_qk_norm"):
        MambaConfig(**base, attn_qk_norm=1).validate()  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="attn_output_gate"):
        MambaConfig(**base, attn_output_gate="yes").validate()  # type: ignore[arg-type]

    # GQA incompatible with MLA when n_kv_heads < n_attn_heads
    with pytest.raises(ValueError, match="use_mla"):
        MambaConfig(**base, use_mla=True, n_kv_heads=2).validate()

    # QK-Norm incompatible with MLA
    with pytest.raises(ValueError, match="attn_qk_norm"):
        MambaConfig(**base, use_mla=True, attn_qk_norm=True).validate()


def test_balancer_for_config_paired_and_dense():
    from src.train.moe_balance import MoEBalancer, balancer_for_config

    v2 = load_config(CONFIG_DIR / "code-large-v2.yaml")
    bal = balancer_for_config(v2)
    assert isinstance(bal, MoEBalancer)
    assert bal.n_layers == 28

    dense = MambaConfig(d_model=64, n_layers=4, head_dim=16, vocab_size=128)
    dense.validate()
    assert balancer_for_config(dense) is None


def test_config_gqa_kv_cache_and_paired_session_sizing():
    mha = MambaConfig(
        block_mode="paired", d_model=64, n_layers=4, head_dim=16, vocab_size=128,
        attn_every=2, n_attn_heads=4, n_experts=4, top_k=2, moe_d_ff=64,
    )
    gqa = MambaConfig(
        block_mode="paired", d_model=64, n_layers=4, head_dim=16, vocab_size=128,
        attn_every=2, n_attn_heads=4, n_kv_heads=1, n_experts=4, top_k=2, moe_d_ff=64,
    )
    mha.validate()
    gqa.validate()
    assert sizing.kv_cache_elements_per_token(mha) == 4 * sizing.kv_cache_elements_per_token(gqa)
    assert sessions.kv_cache_elements_per_token(gqa) == sizing.kv_cache_elements_per_token(gqa)
    # Paired mode has n_layers - n_attention_layers recurrent layers (2 of 4 here)
    per_mamba = (gqa.d_conv - 1) * gqa.d_inner + gqa.n_heads * gqa.head_dim * gqa.d_state
    assert sessions.per_session_state_floats(gqa) == 2 * per_mamba


def test_config_code_large_v2_and_ablation_configs():
    v2 = load_config(CONFIG_DIR / "code-large-v2.yaml")
    assert v2.block_mode == "paired"
    assert v2.d_model == 1536
    assert v2.n_layers == 28
    assert v2.d_state == 128
    assert v2.n_attention_layers == 4
    assert v2.n_moe_layers == 28
    assert v2.n_attn_heads_resolved == 16
    assert v2.n_kv_heads_resolved == 4
    assert v2.attn_qk_norm is True
    assert v2.attn_output_gate is True
    assert v2.engram_layers == [2, 14]
    # #487 Moonlight / MuonClip defaults
    assert v2.muon_rms_scale is True
    assert v2.muon_weight_decay == pytest.approx(0.1)
    assert v2.qk_clip_threshold == pytest.approx(100.0)

    bd = v2.parameter_breakdown()
    abd = v2.active_parameter_breakdown()
    total_no_engram = sum(v for k, v in bd.items() if k != "engram")
    active_no_engram = sum(v for k, v in abd.items() if k != "engram")
    assert 4.6e9 <= total_no_engram <= 4.9e9, f"total_no_engram={total_no_engram/1e9:.3f}B"
    assert 1.0e9 <= active_no_engram <= 1.15e9, f"active_no_engram={active_no_engram/1e9:.3f}B"

    # Small-rung ablation configs load, validate, and stay within matched ~9M-10M budget
    for name in (
        "ablations/ablation-v2-paired-mamba2.yaml",
        "ablations/ablation-v2-paired-gdn2.yaml",
        "ablations/ablation-v2-seq-upcycle.yaml",
    ):
        acfg = load_config(CONFIG_DIR / name)
        assert acfg.muon_rms_scale is True
        assert acfg.muon_weight_decay == pytest.approx(0.1)
        assert acfg.qk_clip_threshold == pytest.approx(100.0)
        assert 8.0e6 <= acfg.num_parameters() <= 10.5e6


# --------------------------------------------------------------------------- #
# MLX backend: paired [Mixer + MoE] + GQA + QK-Norm + SDPA Output Gate
# --------------------------------------------------------------------------- #

@pytest.mark.skipif(not HAVE_MLX, reason="mlx unavailable")
@pytest.mark.parametrize("recurrent_mixer", ["mamba2", "gdn2"])
def test_mlx_paired_gated_gqa_conformance(recurrent_mixer):
    from src.model.mlx_backend import MLXMambaModel

    cfg = _paired_cfg(recurrent_mixer=recurrent_mixer)
    mx.random.seed(0)
    model = MLXMambaModel(cfg)

    # 1) Parameter breakdown matches realized weights
    sd = model._portable_state_dict()
    realized = sum(v.size for v in sd.values())
    assert realized == cfg.num_parameters(), (realized, cfg.num_parameters())
    assert len(model.moe_blocks()) == cfg.n_layers

    # 2) forward == step parity in fp32
    rng = np.random.default_rng(3)
    tokens = rng.integers(0, cfg.vocab_size, size=(2, 12), dtype=np.int32)
    y_fwd = np.array(model.forward(tokens))

    st = model.init_state(batch_size=2)
    # Check GQA KV cache head dim on attention layer (layer 1)
    assert st[1][0].shape == (2, cfg.n_kv_heads_resolved, 0, cfg.attn_head_dim)
    step_logits = []
    for t in range(tokens.shape[1]):
        lt, st = model.step(tokens[:, t], st)
        step_logits.append(np.array(lt))
    y_step = np.stack(step_logits, axis=1)
    np.testing.assert_allclose(y_fwd, y_step, rtol=1e-4, atol=1e-5)

    # 3) prefill == forward and prefill+decode == pure step
    y_pre, st_pre = model.prefill(tokens[:, :7])
    np.testing.assert_allclose(np.array(y_pre), y_fwd[:, :7], rtol=1e-4, atol=1e-5)
    # Verify clone_state independence
    snap = model.clone_state(st_pre)
    for t in range(7, 12):
        lt, st_pre = model.step(tokens[:, t], st_pre)
        np.testing.assert_allclose(np.array(lt), y_fwd[:, t], rtol=1e-4, atol=1e-5)
    lt_snap, _ = model.step(tokens[:, 7], snap)
    np.testing.assert_allclose(np.array(lt_snap), y_fwd[:, 7], rtol=1e-4, atol=1e-5)

    # 4) doc_boundary parity: chunk-aligned packed multi-doc matches standalone per-doc forward
    docs = [tokens[0, :5].tolist(), tokens[0, 5:12].tolist()]
    db = check_doc_boundary_parity(
        model, docs, chunk_size=cfg.chunk_size, to_numpy=np.array, rtol=1e-4, atol=1e-5
    )
    assert db["ok"], db


# --------------------------------------------------------------------------- #
# CUDA/PyTorch backend: paired [Mixer + MoE] + GQA + QK-Norm + SDPA Gate + QK-clip
# --------------------------------------------------------------------------- #

@pytest.mark.skipif(not HAVE_TORCH, reason="torch unavailable")
@pytest.mark.parametrize("recurrent_mixer", ["mamba2", "gdn2"])
def test_cuda_paired_gated_gqa_conformance(recurrent_mixer):
    from src.model.cuda_backend import CUDAMambaModel

    cfg = _paired_cfg(recurrent_mixer=recurrent_mixer)
    torch.manual_seed(0)
    model = CUDAMambaModel(cfg)
    model.eval()

    # 1) Parameter breakdown matches realized weights
    sd = model._portable_state_dict()
    realized = sum(v.size for v in sd.values())
    assert realized == cfg.num_parameters(), (realized, cfg.num_parameters())
    assert len(model.moe_blocks()) == cfg.n_layers
    assert len(model.attention_blocks()) == cfg.n_attention_layers

    rng = np.random.default_rng(5)
    tokens = rng.integers(0, cfg.vocab_size, size=(2, 12), dtype=np.int32)
    with torch.no_grad():
        y_fwd = model.forward(tokens).cpu().numpy()

        st = model.init_state(batch_size=2)
        assert st[1][0].shape == (2, cfg.n_kv_heads_resolved, 0, cfg.attn_head_dim)
        step_logits = []
        for t in range(tokens.shape[1]):
            lt, st = model.step(tokens[:, t], st)
            step_logits.append(lt.cpu().numpy())
        y_step = np.stack(step_logits, axis=1)
        np.testing.assert_allclose(y_fwd, y_step, rtol=1e-4, atol=1e-5)

        y_pre, st_pre = model.prefill(tokens[:, :7])
        np.testing.assert_allclose(y_pre.cpu().numpy(), y_fwd[:, :7], rtol=1e-4, atol=1e-5)
        snap = model.clone_state(st_pre)
        for t in range(7, 12):
            lt, st_pre = model.step(tokens[:, t], st_pre)
            np.testing.assert_allclose(lt.cpu().numpy(), y_fwd[:, t], rtol=1e-4, atol=1e-5)
        lt_snap, _ = model.step(tokens[:, 7], snap)
        np.testing.assert_allclose(lt_snap.cpu().numpy(), y_fwd[:, 7], rtol=1e-4, atol=1e-5)

        docs = [tokens[0, :5].tolist(), tokens[0, 5:12].tolist()]
        db = check_doc_boundary_parity(
            model,
            docs,
            chunk_size=cfg.chunk_size,
            to_numpy=lambda t: t.detach().cpu().numpy(),
            rtol=1e-4,
            atol=1e-5,
        )
        assert db["ok"], db


@pytest.mark.skipif(not HAVE_TORCH, reason="torch unavailable")
def test_cuda_qk_clip_gqa_paired_scales_only_triggered_query_heads():
    from src.model.cuda_backend import CUDAMambaModel
    from src.model.cuda_muon import apply_qk_clip

    cfg = _paired_cfg(recurrent_mixer="mamba2")
    cfg.attn_qk_norm = False
    cfg.qk_clip_threshold = 50.0
    torch.manual_seed(7)
    model = CUDAMambaModel(cfg)
    model.train()

    attn_blocks = model.attention_blocks()
    assert len(attn_blocks) == 2
    blk0 = attn_blocks[0]
    w_before = blk0.qkv_proj.weight.detach().clone()

    # Trigger head 1 on layer 0 only (s_max=100 > threshold=50 -> gamma=0.5)
    max_logits = [
        torch.tensor([10.0, 100.0, 20.0, 30.0]),
        torch.tensor([10.0, 10.0, 10.0, 10.0]),
    ]
    metrics = apply_qk_clip(model, max_logits, threshold=50.0)
    assert metrics["qk_clip_triggers"] == 1
    assert metrics["qk_clip_max_logit"] == pytest.approx(100.0)

    w_after = blk0.qkv_proj.weight.detach()
    Dh = blk0.Dh
    H = blk0.H
    # Triggered query head 1 scaled by gamma=0.5
    torch.testing.assert_close(w_after[1 * Dh:2 * Dh], w_before[1 * Dh:2 * Dh] * 0.5)
    # Non-triggered query heads untouched
    torch.testing.assert_close(w_after[0 * Dh:1 * Dh], w_before[0 * Dh:1 * Dh])
    torch.testing.assert_close(w_after[2 * Dh:4 * Dh], w_before[2 * Dh:4 * Dh])
    # Shared KV rows untouched (starts at H * Dh)
    torch.testing.assert_close(w_after[H * Dh:], w_before[H * Dh:])


@pytest.mark.skipif(not HAVE_TORCH, reason="torch unavailable")
def test_cuda_qk_clip_qk_norm_scales_norm_weights_and_reduces_logits():
    from src.model.cuda_backend import CUDAMambaModel
    from src.model.cuda_muon import apply_qk_clip

    cfg = _paired_cfg(recurrent_mixer="mamba2")
    assert cfg.attn_qk_norm is True
    cfg.qk_clip_threshold = 1.0
    torch.manual_seed(11)
    model = CUDAMambaModel(cfg)
    model.train()

    attn_blocks = model.attention_blocks()
    assert len(attn_blocks) == 2
    blk0 = attn_blocks[0]
    # Inflate q_norm / k_norm so pre-softmax logits comfortably exceed threshold
    with torch.no_grad():
        blk0.q_norm.weight.fill_(4.0)
        blk0.k_norm.weight.fill_(4.0)

    tokens = np.random.default_rng(11).integers(0, cfg.vocab_size, size=(2, 8), dtype=np.int32)
    for b in attn_blocks:
        b.set_qk_clip_tracking(True)

    with torch.no_grad():
        model.forward(tokens)
    before_logits = [b.pop_qk_max_logits() for b in attn_blocks]
    pre_max0 = float(before_logits[0].max().item())
    threshold = pre_max0 * 0.5
    expected_min_gamma = threshold / pre_max0
    expected_scale = math.sqrt(expected_min_gamma)

    qkv_before = blk0.qkv_proj.weight.detach().clone()
    qn_before = blk0.q_norm.weight.detach().clone()
    kn_before = blk0.k_norm.weight.detach().clone()

    metrics = apply_qk_clip(model, before_logits, threshold=threshold)
    assert metrics["qk_clip_triggers"] >= 1
    assert metrics["qk_clip_max_logit"] >= pre_max0 - 1e-5

    # Pre-norm qkv_proj must be untouched; q_norm and k_norm scaled by sqrt(min_gamma)
    torch.testing.assert_close(blk0.qkv_proj.weight.detach(), qkv_before)
    torch.testing.assert_close(blk0.q_norm.weight.detach(), qn_before * expected_scale)
    torch.testing.assert_close(blk0.k_norm.weight.detach(), kn_before * expected_scale)

    # Re-run forward on the same tokens and verify layer 0 max logits actually dropped to <= threshold
    with torch.no_grad():
        model.forward(tokens)
    after_logits = [b.pop_qk_max_logits() for b in attn_blocks]
    post_max0 = float(after_logits[0].max().item())
    assert post_max0 < pre_max0
    assert post_max0 <= threshold + 1e-4


@pytest.mark.skipif(not HAVE_TORCH, reason="torch unavailable")
def test_cuda_paired_grad_checkpoint_backward_finite():
    from src.model.cuda_backend import CUDAMambaModel

    cfg = _paired_cfg(recurrent_mixer="mamba2")
    cfg.grad_checkpoint = True
    torch.manual_seed(9)
    model = CUDAMambaModel(cfg)
    model.train()
    tokens = np.random.default_rng(9).integers(0, cfg.vocab_size, size=(2, 8), dtype=np.int32)
    logits = model.forward(tokens)
    loss = logits.pow(2).mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)


@pytest.mark.skipif(not (HAVE_MLX or HAVE_TORCH), reason="needs mlx or torch")
def test_ablation_script_smoke():
    """Fast smoke test for scripts/eval_v2_backbone_ablation.py JSON schema & metrics."""
    from scripts.eval_v2_backbone_ablation import run_ablation

    report = run_ablation(
        backend_name="mlx" if HAVE_MLX else "cuda",
        steps=2,
        batch_size=1,
        seq_len=64,
        prompt_len=64,
        decode_tokens=4,
        trials=1,
        seed=0,
        config_dir=CONFIG_DIR,
    )
    assert set(report["arms"].keys()) == {"paired_mamba2", "paired_gdn2", "seq_upcycle"}
    for arm_name, metrics in report["arms"].items():
        assert np.isfinite(metrics["val_bpb"]) and metrics["val_bpb"] > 0, arm_name
        assert 0.0 <= metrics["code_recall_mrr"] <= 1.0, arm_name
        assert 0.0 <= metrics["code_needle_token_acc"] <= 1.0, arm_name
        assert metrics["decode_tok_s"] > 0, arm_name
    assert report["best_val_bpb_arm"] in report["arms"]
    assert report["best_decode_arm"] in report["arms"]


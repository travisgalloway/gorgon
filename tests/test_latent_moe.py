"""Tests for Stable LatentMoE (`moe_latent_dim`, #548).

Covers:
  - Config schema, defaults, validation errors, parameter accounting, and Muon taxonomy.
  - Default-off byte-identity (no latent projection/norm weights).
  - MLX and CUDA/torch forward == step, prefill == decode, dense vs gather/SwitchGLU parity,
    ID Balancing load/entropy/seq_aux/bias updates, full-width shared experts, and finite grads.
  - Stage 2 small-rung A/B gate script and production config/code-large-v2.yaml guard.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

try:
    import mlx.core as mx
    import mlx.nn as mx_nn
    HAVE_MLX = True
except ImportError:
    HAVE_MLX = False

try:
    import torch
    import torch.nn.functional as F
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

from src.conformance.forward_step_parity import check_forward_step_parity
from src.conformance.prefill_decode_parity import check_prefill_decode_parity
from src.model.blocks import MambaConfig, is_muon_param, load_config
from src.train.moe_balance import MoEBalancer


def _latent_moe_cfg(
    *,
    moe_latent_dim: int | None = 16,
    moe_impl: str = "gather",
    n_experts: int = 8,
    top_k: int = 2,
    n_shared_experts: int = 1,
    moe_balance_rate: float | None = 0.01,
    moe_seq_aux_loss_alpha: float = 0.001,
) -> MambaConfig:
    cfg = MambaConfig(
        block_mode="paired",
        recurrent_mixer="mamba2",
        d_model=32,
        n_layers=2,
        d_state=8,
        expand=2,
        d_conv=4,
        head_dim=16,
        attn_every=2,
        n_attn_heads=2,
        n_kv_heads=1,
        attn_qk_norm=True,
        attn_output_gate=True,
        n_experts=n_experts,
        top_k=top_k,
        n_shared_experts=n_shared_experts,
        moe_d_ff=32,
        moe_latent_dim=moe_latent_dim,
        moe_impl=moe_impl,
        moe_balance_rate=moe_balance_rate,
        moe_balance_mode="id",
        moe_seq_aux_loss_alpha=moe_seq_aux_loss_alpha,
        vocab_size=64,
        seq_len=32,
        precision="fp32",
        chunk_size=8,
    )
    cfg.validate()
    return cfg


# ── Portable config, sizing & Muon taxonomy ───────────────────────────────────


def test_latent_moe_config_defaults_and_validation():
    base = _latent_moe_cfg(moe_latent_dim=None)
    assert base.moe_latent_dim is None
    assert base.moe_expert_dim == base.d_model

    # Reject invalid moe_latent_dim values
    for bad in (0, -4, True, 1.5, 32, 64):
        with pytest.raises(ValueError, match="moe_latent_dim"):
            dataclasses.replace(base, moe_latent_dim=bad).validate()  # type: ignore[arg-type]

    # Reject moe_latent_dim on non-MoE model
    dense_cfg = MambaConfig(
        d_model=32,
        n_layers=2,
        d_state=8,
        head_dim=16,
        vocab_size=64,
        moe_latent_dim=16,
    )
    with pytest.raises(ValueError, match="MoE"):
        dense_cfg.validate()


def test_latent_moe_param_breakdown_and_muon_taxonomy():
    # Matched routed budget: 32 top-4 at d=192 vs 64 top-8 at l=96
    c_base = load_config("config/ablations/ablation-v2-latent-moe-baseline.yaml")
    c_lat = load_config("config/ablations/ablation-v2-latent-moe-64top8.yaml")
    assert c_base.moe_latent_dim is None
    assert c_lat.moe_latent_dim == c_lat.d_model // 2

    # Routed expert params are strictly identical: 32 * 3 * 192 * 128 == 64 * 3 * 96 * 128
    # Only difference in MoE params is router (+32*192) + latent_down/up/norm (2*192*96 + 96) per layer
    expected_diff_per_layer = (64 - 32) * 192 + (2 * 192 * 96 + 96)
    actual_diff = c_lat.parameter_breakdown()["moe"] - c_base.parameter_breakdown()["moe"]
    assert actual_diff == c_lat.n_moe_layers * expected_diff_per_layer
    actual_active_diff = (
        c_lat.active_parameter_breakdown()["moe"] - c_base.active_parameter_breakdown()["moe"]
    )
    assert actual_active_diff == c_lat.n_moe_layers * expected_diff_per_layer

    # Muon taxonomy: latent_down/up -> Muon, latent_norm/router -> AdamW
    assert is_muon_param("layers.0.moe.latent_down.weight", 2) is True
    assert is_muon_param("layers.0.moe.latent_up.weight", 2) is True
    assert is_muon_param("layers.0.moe.latent_norm.weight", 1) is False
    assert is_muon_param("layers.0.moe.router.weight", 2) is False
    assert is_muon_param("layers.0.moe.experts.0.gate.weight", 2) is True


def test_production_config_unchanged_for_latent_moe():
    cfg = load_config("config/code-large-v2.yaml")
    assert cfg.moe_latent_dim is None
    assert cfg.n_experts == 32
    assert cfg.top_k == 4


# ── MLX backend tests ─────────────────────────────────────────────────────────


@pytest.mark.skipif(not HAVE_MLX, reason="needs mlx")
def test_mlx_latent_moe_parity_and_id_balancing(tmp_path):
    from src.model.mlx_backend import MLXMambaModel

    cfg_gather = _latent_moe_cfg(moe_latent_dim=16, moe_impl="gather")
    cfg_dense = dataclasses.replace(cfg_gather, moe_impl="dense")

    mx.random.seed(0)
    m_gather = MLXMambaModel(cfg_gather)
    sd = m_gather._portable_state_dict()
    assert sum(v.size for v in sd.values()) == cfg_gather.num_parameters()
    assert "layers.0.moe.latent_down.weight" in sd
    assert "layers.0.moe.latent_norm.weight" in sd
    assert "layers.0.moe.latent_up.weight" in sd
    assert sd["layers.0.moe.experts.0.gate.weight"].shape == (cfg_gather.moe_d_ff_resolved, 16)
    assert sd["layers.0.moe.shared_experts.0.gate.weight"].shape == (cfg_gather.moe_d_ff_resolved, 32)

    # Activate ID Balancing route biases
    balancer = MoEBalancer(
        n_layers=len(m_gather.moe_blocks()),
        n_experts=cfg_gather.n_experts,
        rate=cfg_gather.moe_balance_rate,
        mode="id",
    )
    m_gather.set_moe_biases([[0.05 * (e - 3.5) for e in range(cfg_gather.n_experts)] for _ in range(2)])

    path = str(tmp_path / "latent_moe_mlx.safetensors")
    m_gather.save(path)
    m_dense = MLXMambaModel(cfg_dense)
    m_dense.load(path)

    tokens = np.random.default_rng(1).integers(0, cfg_gather.vocab_size, size=(2, 16), dtype=np.int32)
    y_g = np.array(m_gather.forward(tokens))
    y_d = np.array(m_dense.forward(tokens))
    np.testing.assert_allclose(y_g, y_d, rtol=1e-4, atol=1e-5)

    # forward == step and prefill == decode (also exercises SwitchGLU in prefill/step)
    res_fs = check_forward_step_parity(m_gather, tokens, to_numpy=np.array)
    assert res_fs["ok"], res_fs
    res_pd = check_prefill_decode_parity(m_gather, tokens, to_numpy=np.array, n_decode=4)
    assert res_pd["ok"], res_pd

    # ID Balancing diagnostics + sequence aux loss + finite grads
    m_gather.set_moe_load_counting(True)
    tgt = mx.array(tokens[:, 1:].astype(np.int32))

    def loss_fn(m):
        logits = m.forward(tokens)
        ce = mx_nn.losses.cross_entropy(
            logits[:, :-1, :].reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="mean"
        )
        aux = m.pop_moe_seq_aux_loss()
        return ce + (aux if aux is not None else 0.0)

    loss, grads = mx_nn.value_and_grad(m_gather, loss_fn)(m_gather)
    mx.eval(loss, grads)
    assert np.isfinite(float(loss.item()))
    stats = m_gather.pop_moe_routing_stats()
    assert len(stats) == 2
    assert all(s["entropy"] is not None and s["entropy"] > 0.0 for s in stats)
    balancer.update([s["load"] for s in stats])
    assert any(abs(b) > 0.0 for layer_b in balancer.biases() for b in layer_b)


@pytest.mark.skipif(not HAVE_MLX, reason="needs mlx")
def test_mlx_latent_moe_default_off():
    from src.model.mlx_backend import MLXMambaModel

    cfg_off = _latent_moe_cfg(moe_latent_dim=None)
    m = MLXMambaModel(cfg_off)
    sd = m._portable_state_dict()
    assert not any("latent_" in k for k in sd)
    assert sum(v.size for v in sd.values()) == cfg_off.num_parameters()


# ── CUDA / PyTorch backend tests ──────────────────────────────────────────────


@pytest.mark.skipif(not HAVE_TORCH, reason="needs torch")
def test_cuda_latent_moe_parity_and_grad(tmp_path):
    from src.model.cuda_backend import CUDAMambaModel

    cfg_gather = _latent_moe_cfg(moe_latent_dim=16, moe_impl="gather")
    cfg_dense = dataclasses.replace(cfg_gather, moe_impl="dense")

    torch.manual_seed(0)
    m_gather = CUDAMambaModel(cfg_gather)
    sd = m_gather._portable_state_dict()
    assert sum(v.size for v in sd.values()) == cfg_gather.num_parameters()

    m_gather.set_moe_biases([[0.05 * (e - 3.5) for e in range(cfg_gather.n_experts)] for _ in range(2)])
    path = str(tmp_path / "latent_moe_cuda.safetensors")
    m_gather.save(path)
    m_dense = CUDAMambaModel(cfg_dense)
    m_dense.load(path)

    tokens = np.random.default_rng(2).integers(0, cfg_gather.vocab_size, size=(2, 16), dtype=np.int32)
    to_np = lambda x: x.detach().cpu().numpy()

    with torch.no_grad():
        np.testing.assert_allclose(to_np(m_gather.forward(tokens)), to_np(m_dense.forward(tokens)), rtol=1e-4, atol=1e-5)
        res_fs = check_forward_step_parity(m_gather, tokens, to_numpy=to_np)
        assert res_fs["ok"], res_fs
        res_pd = check_prefill_decode_parity(m_gather, tokens, to_numpy=to_np, n_decode=4)
        assert res_pd["ok"], res_pd

    # Backward + seq_aux + load counting
    m_gather.set_moe_load_counting(True)
    m_gather.zero_grad(set_to_none=True)
    logits = m_gather.forward(tokens)
    tgt = torch.as_tensor(tokens[:, 1:], dtype=torch.long)
    loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), tgt.reshape(-1))
    aux = m_gather.pop_moe_seq_aux_loss()
    assert aux is not None and torch.isfinite(aux).item()
    (loss + aux).backward()
    for name, p in m_gather.named_parameters():
        assert p.grad is not None, f"missing grad for {name}"
        assert torch.all(torch.isfinite(p.grad)).item(), f"non-finite grad for {name}"


# ── Adversarial edge-case tests ───────────────────────────────────────────────


@pytest.mark.skipif(not HAVE_TORCH, reason="needs torch")
def test_latent_moe_norm_position_shared_isolation_and_edge_dims():
    """Verify latent_norm scales only routed output before latent_up while shared_experts stays full-width,
    and test extreme latent widths (l=1, top_k==n_experts, n_shared_experts=0, R3 replay)."""
    from src.model.cuda_backend import CUDAMambaModel

    cfg = _latent_moe_cfg(moe_latent_dim=16, n_experts=4, top_k=2, n_shared_experts=1)
    torch.manual_seed(99)
    m = CUDAMambaModel(cfg)
    moe_blk = m.layers[0].moe
    x = torch.randn(2, 8, cfg.d_model)
    to_t = lambda t: t.detach().cpu().numpy()

    with torch.no_grad():
        xn = moe_blk.norm(x)
        shared_out = sum(se(xn, torch.float32) for se in moe_blk.shared_experts)
        routed_1 = moe_blk._moe(xn) - shared_out
        moe_blk.latent_norm.weight.mul_(2.0)
        routed_2 = moe_blk._moe(xn) - shared_out
        np.testing.assert_allclose(to_t(routed_2), 2.0 * to_t(routed_1), rtol=1e-5, atol=1e-6)

    # Edge cases: moe_latent_dim=1, top_k==n_experts, n_shared_experts=0, R3 routing replay
    tokens = np.random.default_rng(5).integers(0, cfg.vocab_size, size=(2, 12), dtype=np.int32)
    for l_dim, k, n_sh in [(1, 2, 1), (16, 4, 1), (16, 2, 0)]:
        c = _latent_moe_cfg(moe_latent_dim=l_dim, n_experts=4, top_k=k, n_shared_experts=n_sh)
        me = CUDAMambaModel(c)
        assert sum(v.size for v in me._portable_state_dict().values()) == c.num_parameters()
        with torch.no_grad():
            y = me.forward(tokens)
            assert torch.all(torch.isfinite(y)).item()
            if k < 4:
                replay = [np.tile(np.array([0, 2], dtype=np.int32), (2, 12, 1)) for _ in range(2)]
                me.set_moe_replay_routing(replay)
                y_rep = me.forward(tokens)
                assert torch.all(torch.isfinite(y_rep)).item()
                me.set_moe_replay_routing(None)


# ── Stage 2 A/B gate script smoke test ────────────────────────────────────────


def test_latent_moe_ablation_gate_configs():
    for name in (
        "config/ablations/ablation-v2-latent-moe-baseline.yaml",
        "config/ablations/ablation-v2-latent-moe-64top8.yaml",
    ):
        cfg = load_config(name)
        cfg.validate()


@pytest.mark.skipif(not (HAVE_MLX or HAVE_TORCH), reason="no hardware backend (torch/mlx) installed")
def test_latent_moe_ablation_gate_report():
    from scripts.eval_latent_moe_ablation import run_ablation

    report = run_ablation(steps=2, seq_len=32, prompt_len=16, decode_tokens=4, trials=1, seed=0)
    assert report["gate"] == "stage2_stable_latent_moe"
    assert report["production_config_modified"] is False
    assert set(report["arms"].keys()) == {"baseline_32top4", "latent_64top8"}
    assert report["decision"] in ("go", "no_go")
    assert "decode_m1_tok_s" in report["arms"]["latent_64top8"]

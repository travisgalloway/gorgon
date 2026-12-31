"""Tests for Block Attention Residuals (Block AttnRes, #547).

Covers:
  - Config schema, defaults, validation errors, parameter accounting, and Muon taxonomy.
  - Default-off byte-identity (no extra params, identical forward/prefill/step).
  - MLX and CUDA/torch forward == step, prefill == decode, doc_boundary parity,
    zero-initialized pseudo-queries, dt_bias bounds preservation, and finite grads
    across both "layer" and "sublayer" granularities (and grad_checkpoint=True).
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

from src.conformance.doc_boundary_parity import check_doc_boundary_parity
from src.conformance.forward_step_parity import check_forward_step_parity
from src.conformance.prefill_decode_parity import check_prefill_decode_parity
from src.model.blocks import MambaConfig, is_muon_param, load_config


def _paired_cfg(
    *,
    use_block_attn_res: bool = True,
    attn_res_block_size: int = 2,
    attn_res_granularity: str = "layer",
    grad_checkpoint: bool = False,
    n_layers: int = 4,
) -> MambaConfig:
    cfg = MambaConfig(
        block_mode="paired",
        recurrent_mixer="mamba2",
        d_model=32,
        n_layers=n_layers,
        d_state=8,
        expand=2,
        d_conv=4,
        head_dim=16,
        attn_every=2,
        n_attn_heads=2,
        n_kv_heads=1,
        attn_qk_norm=True,
        attn_output_gate=True,
        n_experts=4,
        top_k=2,
        n_shared_experts=1,
        moe_d_ff=32,
        vocab_size=64,
        seq_len=32,
        precision="fp32",
        chunk_size=8,
        grad_checkpoint=grad_checkpoint,
        use_block_attn_res=use_block_attn_res,
        attn_res_block_size=attn_res_block_size,
        attn_res_granularity=attn_res_granularity,
    )
    cfg.validate()
    return cfg


# ── Portable config, sizing & Muon taxonomy ───────────────────────────────────


def test_block_attn_res_config_defaults_and_validation():
    base = _paired_cfg(use_block_attn_res=False)
    assert base.use_block_attn_res is False
    assert base.attn_res_block_size == 2
    assert base.attn_res_granularity == "layer"
    assert base.attn_res_n_reads == 0
    assert "attn_res" not in base.parameter_breakdown()

    # Non-bool use_block_attn_res
    with pytest.raises(ValueError, match="use_block_attn_res"):
        dataclasses.replace(base, use_block_attn_res=1).validate()  # type: ignore[arg-type]

    # Invalid attn_res_block_size (<=0, bool, float)
    for bad in (0, -2, True, 1.5):
        with pytest.raises(ValueError, match="attn_res_block_size"):
            dataclasses.replace(base, attn_res_block_size=bad).validate()  # type: ignore[arg-type]

    # Unknown granularity
    with pytest.raises(ValueError, match="attn_res_granularity"):
        dataclasses.replace(base, attn_res_granularity="block").validate()

    # Sublayer requires block_mode == "paired"
    seq_cfg = MambaConfig(
        d_model=32,
        n_layers=4,
        d_state=8,
        head_dim=16,
        vocab_size=64,
        use_block_attn_res=True,
        attn_res_block_size=2,
        attn_res_granularity="sublayer",
    )
    with pytest.raises(ValueError, match="paired"):
        seq_cfg.validate()

    # Layer granularity IS allowed in sequential mode
    seq_layer = dataclasses.replace(seq_cfg, attn_res_granularity="layer")
    seq_layer.validate()
    assert seq_layer.attn_res_n_reads == 5


def test_block_attn_res_param_breakdown_and_muon_taxonomy():
    cfg_layer = _paired_cfg(use_block_attn_res=True, attn_res_granularity="layer", n_layers=4)
    cfg_sub = _paired_cfg(use_block_attn_res=True, attn_res_granularity="sublayer", n_layers=4)
    cfg_off = _paired_cfg(use_block_attn_res=False, n_layers=4)

    assert cfg_layer.attn_res_n_blocks == 2
    assert cfg_layer.attn_res_n_reads == 5
    assert cfg_sub.attn_res_n_reads == 9
    assert cfg_layer.parameter_breakdown()["attn_res"] == (1 + 5) * cfg_layer.d_model
    assert cfg_sub.parameter_breakdown()["attn_res"] == (1 + 9) * cfg_sub.d_model
    assert cfg_layer.num_parameters() - cfg_off.num_parameters() == (1 + 5) * cfg_layer.d_model
    assert cfg_layer.active_num_parameters() - cfg_off.active_num_parameters() == (1 + 5) * cfg_layer.d_model

    # Every Block AttnRes parameter (1D or even hypothetical 2D) routes to AdamW
    assert is_muon_param("attn_res.key_norm.weight", 1) is False
    assert is_muon_param("attn_res.queries.0.weight", 1) is False
    assert is_muon_param("attn_res.queries.4.weight", 1) is False
    assert is_muon_param("attn_res.queries.0.weight", 2) is False


def test_production_config_unchanged_for_block_attn_res():
    cfg = load_config("config/code-large-v2.yaml")
    assert cfg.use_block_attn_res is False


# ── MLX backend tests ─────────────────────────────────────────────────────────


@pytest.mark.skipif(not HAVE_MLX, reason="needs mlx")
@pytest.mark.parametrize("granularity", ["layer", "sublayer"])
def test_mlx_block_attn_res_parity_and_init(granularity):
    from src.model.mlx_backend import MLXMambaModel

    cfg = _paired_cfg(use_block_attn_res=True, attn_res_granularity=granularity, attn_res_block_size=2)
    mx.random.seed(0)
    model = MLXMambaModel(cfg)

    sd = model._portable_state_dict()
    assert sum(v.size for v in sd.values()) == cfg.num_parameters()
    assert "attn_res.key_norm.weight" in sd
    for idx in range(cfg.attn_res_n_reads):
        q = sd[f"attn_res.queries.{idx}.weight"]
        assert q.shape == (cfg.d_model,)
        assert np.all(q == 0.0), f"query {idx} must be zero-initialized"
        assert is_muon_param(f"attn_res.queries.{idx}.weight", q.ndim) is False

    # dt_bias init remains intact within baseline inverse-softplus bounds
    for i, layer in enumerate(model.layers):
        if not cfg.is_attention_layer(i):
            dt_b = np.array(layer.mixer.ssm.dt_proj.bias)
            dt_vals = np.log1p(np.exp(dt_b))
            assert np.all(dt_vals >= cfg.dt_init_floor * 0.99)
            assert np.all(dt_vals <= cfg.dt_max * 1.01)

    tokens = np.random.default_rng(1).integers(0, cfg.vocab_size, size=(2, 16), dtype=np.int32)
    res_fs = check_forward_step_parity(model, tokens, to_numpy=np.array)
    assert res_fs["ok"], res_fs

    res_pd = check_prefill_decode_parity(model, tokens, to_numpy=np.array, n_decode=4)
    assert res_pd["ok"], res_pd

    docs = [tokens[0, :8].tolist(), tokens[1, :6].tolist()]
    res_doc = check_doc_boundary_parity(model, docs, cfg.chunk_size, to_numpy=np.array)
    assert res_doc["ok"], res_doc


@pytest.mark.skipif(not HAVE_MLX, reason="needs mlx")
def test_mlx_block_attn_res_default_off_and_grad():
    from src.model.mlx_backend import MLXMambaModel

    cfg_off = _paired_cfg(use_block_attn_res=False)
    mx.random.seed(42)
    m_off = MLXMambaModel(cfg_off)
    sd = m_off._portable_state_dict()
    assert not any(k.startswith("attn_res.") for k in sd)
    assert sum(v.size for v in sd.values()) == cfg_off.num_parameters()

    # Check finite grads with grad_checkpoint=True
    cfg_on = _paired_cfg(use_block_attn_res=True, attn_res_granularity="sublayer", grad_checkpoint=True)
    mx.random.seed(42)
    m_on = MLXMambaModel(cfg_on)
    tokens = np.random.default_rng(3).integers(0, cfg_on.vocab_size, size=(2, 12), dtype=np.int32)
    tgt = mx.array(tokens[:, 1:].astype(np.int32))

    def loss_fn(m):
        logits = m.forward(tokens)
        return mx_nn.losses.cross_entropy(
            logits[:, :-1, :].reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="mean"
        )

    loss, grads = mx_nn.value_and_grad(m_on, loss_fn)(m_on)
    mx.eval(loss, grads)
    assert np.isfinite(float(loss.item()))
    from mlx.utils import tree_flatten
    for k, g in tree_flatten(grads):
        arr = np.array(g)
        assert np.all(np.isfinite(arr)), f"non-finite grad for {k}"


# ── CUDA / PyTorch backend tests ──────────────────────────────────────────────


@pytest.mark.skipif(not HAVE_TORCH, reason="needs torch")
@pytest.mark.parametrize("granularity", ["layer", "sublayer"])
def test_cuda_block_attn_res_parity_and_grad(granularity):
    from src.model.cuda_backend import CUDAMambaModel

    cfg = _paired_cfg(
        use_block_attn_res=True,
        attn_res_granularity=granularity,
        attn_res_block_size=2,
        grad_checkpoint=True,
    )
    torch.manual_seed(0)
    model = CUDAMambaModel(cfg)

    sd = model._portable_state_dict()
    assert sum(v.size for v in sd.values()) == cfg.num_parameters()
    for name, p in model.named_parameters():
        if name.startswith("attn_res."):
            assert is_muon_param(name, p.ndim) is False

    tokens = np.random.default_rng(2).integers(0, cfg.vocab_size, size=(2, 16), dtype=np.int32)
    to_np = lambda x: x.detach().cpu().numpy()

    with torch.no_grad():
        res_fs = check_forward_step_parity(model, tokens, to_numpy=to_np)
        assert res_fs["ok"], res_fs

        res_pd = check_prefill_decode_parity(model, tokens, to_numpy=to_np, n_decode=4)
        assert res_pd["ok"], res_pd

        docs = [tokens[0, :8].tolist(), tokens[1, :6].tolist()]
        res_doc = check_doc_boundary_parity(model, docs, cfg.chunk_size, to_numpy=to_np)
        assert res_doc["ok"], res_doc

    # Backward with grad_checkpoint=True
    model.zero_grad(set_to_none=True)
    logits = model.forward(tokens)
    tgt = torch.as_tensor(tokens[:, 1:], dtype=torch.long)
    loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), tgt.reshape(-1))
    loss.backward()
    assert torch.isfinite(loss).item()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"missing grad for {name}"
        assert torch.all(torch.isfinite(p.grad)).item(), f"non-finite grad for {name}"


# ── Adversarial edge-case & regression tests ──────────────────────────────────


@pytest.mark.skipif(not (HAVE_TORCH and HAVE_MLX), reason="needs torch and mlx")
@pytest.mark.parametrize(
    "n_layers,block_size,granularity",
    [
        (5, 2, "layer"),     # partial final block (2+2+1)
        (5, 2, "sublayer"),  # partial final block in sublayer mode
        (4, 1, "layer"),     # block_size == 1 (snapshot every layer)
        (3, 8, "sublayer"),  # block_size > n_layers (single partial block)
    ],
)
def test_block_attn_res_non_divisible_and_extreme_block_sizes(tmp_path, n_layers, block_size, granularity):
    from src.conformance.backend_parity import check_backend_parity
    from src.model.cuda_backend import CUDAMambaModel
    from src.model.mlx_backend import MLXMambaModel

    cfg = _paired_cfg(
        use_block_attn_res=True,
        attn_res_block_size=block_size,
        attn_res_granularity=granularity,
        n_layers=n_layers,
    )
    torch.manual_seed(n_layers * 10 + block_size)
    cu = CUDAMambaModel(cfg)
    with torch.no_grad():
        for idx, q in enumerate(cu.attn_res.queries):
            q.weight.copy_(torch.linspace(-0.15, 0.15, cfg.d_model) * (idx + 1) * 0.2)
    path = str(tmp_path / f"ar_{n_layers}_{block_size}_{granularity}.safetensors")
    cu.save(path)
    ml = MLXMambaModel(cfg)
    ml.load(path)

    assert sum(v.size for v in cu._portable_state_dict().values()) == cfg.num_parameters()
    assert sum(v.size for v in ml._portable_state_dict().values()) == cfg.num_parameters()

    tokens = np.random.default_rng(11).integers(1, cfg.vocab_size, size=(2, 16), dtype=np.int32)
    to_t = lambda x: x.detach().cpu().numpy()
    assert check_backend_parity(ml, cu, tokens, np.array, to_t)["ok"]
    with torch.no_grad():
        assert check_forward_step_parity(cu, tokens, to_numpy=to_t, atol=5e-5)["ok"]
        assert check_prefill_decode_parity(cu, tokens, to_numpy=to_t, n_decode=4)["ok"]
    assert check_forward_step_parity(ml, tokens, to_numpy=np.array, atol=5e-5)["ok"]
    assert check_prefill_decode_parity(ml, tokens, to_numpy=np.array, n_decode=4)["ok"]


@pytest.mark.skipif(not HAVE_TORCH, reason="needs torch")
def test_block_attn_res_adversarial_doc_boundary_and_reset_mask():
    """Verify zero cross-document leakage through BlockAttnRes bank with GDN2 + Engram + LatentMoE."""
    from src.model.cuda_backend import CUDAMambaModel

    cfg = MambaConfig(
        block_mode="paired",
        recurrent_mixer="gdn2",
        d_model=32,
        n_layers=3,
        d_state=8,
        expand=2,
        d_conv=4,
        head_dim=16,
        attn_every=None,
        n_experts=4,
        top_k=2,
        n_shared_experts=1,
        moe_d_ff=32,
        moe_latent_dim=16,
        use_engram=True,
        engram_layers=[1],
        engram_orders=[2, 3],
        engram_n_heads=2,
        engram_head_dim=8,
        engram_table_size=67,
        engram_conv_width=4,
        use_block_attn_res=True,
        attn_res_block_size=2,
        attn_res_granularity="sublayer",
        vocab_size=64,
        seq_len=32,
        precision="fp32",
        chunk_size=8,
    )
    cfg.validate()
    torch.manual_seed(77)
    model = CUDAMambaModel(cfg)
    with torch.no_grad():
        for idx, q in enumerate(model.attn_res.queries):
            q.weight.copy_(torch.linspace(-0.2, 0.2, cfg.d_model) * (idx + 1) * 0.2)

    to_t = lambda x: x.detach().cpu().numpy()
    doc_a1 = np.array([3, 5, 7, 9, 11, 13, 15, 17], dtype=np.int32)
    doc_a2 = np.array([60, 58, 56, 54, 52, 50, 48, 46], dtype=np.int32)
    doc_b = np.array([20, 21, 22, 23, 24, 25, 26, 27], dtype=np.int32)
    seg = np.array([[0] * 8 + [1] * 8], dtype=np.int32)

    with torch.no_grad():
        y1 = to_t(model.forward(np.concatenate([doc_a1, doc_b])[None, :], seg))[:, 8:, :]
        y2 = to_t(model.forward(np.concatenate([doc_a2, doc_b])[None, :], seg))[:, 8:, :]
        np.testing.assert_allclose(y1, y2, rtol=1e-4, atol=1e-5)

        # step(..., reset_mask=True) on doc_b after doc_a1 must match fresh state on doc_b
        st_fresh = model.init_state(1)
        out_fresh = []
        for tok in doc_b:
            y, st_fresh = model.step(np.array([tok], dtype=np.int32), st_fresh)
            out_fresh.append(to_t(y))

        st_rst = model.init_state(1)
        for tok in doc_a1:
            _, st_rst = model.step(np.array([tok], dtype=np.int32), st_rst)
        out_rst = []
        for idx, tok in enumerate(doc_b):
            rm = np.array([idx == 0], dtype=bool)
            y, st_rst = model.step(np.array([tok], dtype=np.int32), st_rst, reset_mask=rm)
            out_rst.append(to_t(y))
        np.testing.assert_allclose(np.stack(out_rst), np.stack(out_fresh), rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not HAVE_TORCH, reason="needs torch")
def test_block_attn_res_checkpoint_resume_and_fsdp_module_call_hooks(tmp_path):
    """Verify exact CheckpointStore resume for BlockAttnRes+LatentMoE and FSDP2 __call__ hook firing."""
    from src.model.backend import get_backend
    from src.model.cuda_backend import CUDAMambaModel
    from src.train.checkpoint import CheckpointStore

    cfg = dataclasses.replace(
        _paired_cfg(use_block_attn_res=True, attn_res_granularity="sublayer", grad_checkpoint=True),
        moe_latent_dim=16,
        moe_balance_rate=0.01,
        moe_balance_mode="id",
        moe_seq_aux_loss_alpha=0.001,
    )
    cfg.validate()

    # 1. FSDP2 regression guard: forward with use_block_attn_res=True must invoke
    # nn.Module.__call__ pre-forward hooks on every wrapped mixer and moe submodule.
    m = CUDAMambaModel(cfg)
    fired = []
    handles = []
    for i, layer in enumerate(m.layers):
        handles.append(layer.mixer.register_forward_pre_hook(lambda _mod, _inp, idx=i: fired.append(("mixer", idx))))
        handles.append(layer.moe.register_forward_pre_hook(lambda _mod, _inp, idx=i: fired.append(("moe", idx))))
    try:
        tokens = np.random.default_rng(19).integers(0, cfg.vocab_size, size=(2, 16), dtype=np.int32)
        logits = m.forward(tokens)
        loss = F.cross_entropy(
            logits[:, :-1, :].reshape(-1, logits.shape[-1]),
            torch.as_tensor(tokens[:, 1:], dtype=torch.long).reshape(-1),
        )
        loss.backward()
    finally:
        for h in handles:
            h.remove()
    assert {("mixer", i) for i in range(cfg.n_layers)}.issubset(set(fired))
    assert {("moe", i) for i in range(cfg.n_layers)}.issubset(set(fired))

    # 2. Exact CheckpointStore resume (portable safetensors + optimizer state)
    be = get_backend("cuda")
    rng = np.random.default_rng(23)
    batches = [
        (rng.integers(0, cfg.vocab_size, size=(2, 16), dtype=np.int32),
         rng.integers(0, cfg.vocab_size, size=(2, 16), dtype=np.int32))
        for _ in range(4)
    ]
    store = CheckpointStore(str(tmp_path / "ckpt"))
    be.seed(42)
    m_ref = be.model_cls(cfg)
    opt_ref = be.make_optimizer(m_ref, base_lr=1e-3)
    step_ref = be.make_train_step(m_ref, opt_ref, grad_clip=1.0)
    ref_losses = []
    for s in range(4):
        ref_losses.append(float(step_ref(m_ref, [batches[s]], lr=1e-3)["loss"]))
        if s == 1:
            store.save(
                step=2,
                loss_scale_state=None,
                weights_serializer=m_ref.save,
                optimizer_serializer=lambda p, o=opt_ref: be.save_optimizer(o, p),
            )
    be.seed(999)
    m_res = be.model_cls(cfg)
    opt_res = be.make_optimizer(m_res, base_lr=1e-3)
    meta = store.load(
        weights_deserializer=m_res.load,
        optimizer_deserializer=lambda p, o=opt_res: be.load_optimizer(o, p),
    )
    assert meta["step"] == 2
    step_res = be.make_train_step(m_res, opt_res, grad_clip=1.0)
    res_losses = [float(step_res(m_res, [batches[s]], lr=1e-3)["loss"]) for s in range(2, 4)]
    assert max(abs(a - b) for a, b in zip(ref_losses[2:], res_losses)) < 1e-5


# ── Stage 2 A/B gate script smoke test ────────────────────────────────────────


def test_attnres_ablation_gate_configs():
    for name in (
        "config/ablations/ablation-v2-attnres-baseline.yaml",
        "config/ablations/ablation-v2-attnres-layer.yaml",
        "config/ablations/ablation-v2-attnres-sublayer.yaml",
    ):
        cfg = load_config(name)
        cfg.validate()


@pytest.mark.skipif(not (HAVE_MLX or HAVE_TORCH), reason="no hardware backend (torch/mlx) installed")
def test_attnres_ablation_gate_report():
    from scripts.eval_attnres_ablation import run_ablation

    report = run_ablation(steps=2, seq_len=32, prompt_len=16, decode_tokens=4, trials=1, seed=0)
    assert report["gate"] == "stage2_block_attn_res"
    assert report["production_config_modified"] is False
    assert set(report["arms"].keys()) == {"baseline", "layer", "sublayer"}
    for cand in ("layer", "sublayer"):
        assert report["decisions"][cand]["verdict"] in ("promote", "reject")
        assert "train_step_overhead_pct" in report["decisions"][cand]
        assert "decode_overhead_pct" in report["decisions"][cand]

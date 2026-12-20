"""Backend parity (#38): MLX and torch agree, and portable weights round-trip.

Because the CUDA backend runs on torch-CPU, the cross-backend checks are runnable
entirely on a Mac (mlx + torch both present) — no GPU. On a single-backend host they
SKIP cleanly, so the suite stays green:
  * a Linux container (torch present, mlx not installable) — cross-backend tests skip;
    the torch-only harness self-check below still runs;
  * a CUDA host without mlx — same;
  * a Mac without torch — all skip.

**One host is exempt from that, deliberately (#303).** Skipping is the right default,
but it is also how these five comparisons sat dormant in *every* CI job for the whole
M12 build: a check that cannot observe its target reads identical to the good outcome.
So the CI job designated as the cross-backend gate (`parity-macos`, which installs
`.[dev,data,mlx,cuda]`) sets ``GORGON_REQUIRE_BOTH_BACKENDS=1``. Under that flag
``requires_both_backends`` attaches **no marker at all**, so a missing backend raises
ImportError from the test body — an error, not a silent `s`.

All comparisons are fp32, ~1e-4 rel (the documented tolerance; bf16/fp16 epsilon is too
coarse to be meaningful), per src/conformance/backend_parity.py.
"""

import os

import numpy as np
import pytest

try:
    import mlx.core  # noqa: F401
    HAVE_MLX = True
except ImportError:
    HAVE_MLX = False

try:
    import torch
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

from src.model.blocks import load_config
from src.conformance.backend_parity import check_backend_parity
from src.conformance.grad_parity import compare_param_grads

CFG = "config/toy.yaml"

# #303/#315: set by exactly one CI job (ci.yml's `parity-macos`, guarded by
# tests/test_ci_backend_matrix.py). On that host a missing backend must be an ERROR.
REQUIRE_BOTH = os.environ.get("GORGON_REQUIRE_BOTH_BACKENDS") == "1"

# The contract: these five are the real MLX-vs-torch comparisons. Named literally so a
# rename that drops one from the gate is a loud KeyError, not a quiet coverage hole.
# (`test_parity_harness_torch_self` is deliberately NOT here — it compares torch against
# itself and keeps the Linux `cuda-cpu` job meaningful.)
CROSS_BACKEND_TESTS = (
    "test_backend_parity_mlx_vs_torch",
    "test_backend_parity_hybrid",
    "test_backend_parity_mla",
    "test_backend_parity_engram",
    "test_backend_parity_seg_ids",
    "test_portable_weights_roundtrip_both_directions",
    "test_moe_routing_entropy_parity_mlx_vs_torch",
    "test_critic_heads_backend_parity_mlx_vs_torch",
    "test_backend_parity_paired_mamba2_gated_gqa",
    "test_backend_parity_paired_gdn2_gated_gqa",
    "test_backend_grad_parity_mamba2",
    "test_backend_grad_parity_hybrid_mla",
    "test_backend_grad_parity_moe",
    "test_backend_grad_parity_engram",
    "test_backend_grad_parity_paired_gdn2_gated_gqa",
    "test_backend_grad_parity_seg_ids_grad_checkpoint",
    "test_backend_parity_block_attn_res_layer",
    "test_backend_parity_block_attn_res_sublayer",
    "test_backend_grad_parity_block_attn_res",
    "test_backend_parity_latent_moe",
    "test_backend_grad_parity_latent_moe",
    "test_backend_parity_block_attn_res_plus_latent_moe",
    "test_backend_grad_parity_selective_loss",
    "test_backend_parity_engram_1048573_hash",
    "test_backend_parity_engram_int8_checkpoint",
    "test_backend_parity_prefill_with_state",
)


def requires_both_backends(fn):
    """Skip on a single-backend host; on the designated both-backends job, do not.

    Returning ``fn`` unwrapped is the whole mechanism: with no skipif marker there is
    nothing that *can* skip, so an absent backend surfaces as the ImportError each test
    body raises on its first line.
    """
    if REQUIRE_BOTH:
        return fn
    return pytest.mark.skipif(
        not (HAVE_MLX and HAVE_TORCH),
        reason="needs both mlx and torch (set GORGON_REQUIRE_BOTH_BACKENDS=1 to make this an error)",
    )(fn)


def _tokens(cfg, B=2, L=24, seed=0):
    return np.random.default_rng(seed).integers(0, cfg.vocab_size, size=(B, L)).astype(np.int32)


def _mlx_np(a):
    return np.array(a)


def _torch_np(a):
    return a.detach().cpu().numpy()


def _torch_param_grads(model, tokens, seg_ids=None):
    """Run next-token CE backward on CUDAMambaModel and return canonicalized numpy grads.

    Aligns PyTorch depthwise `*.conv.weight` `(out, 1, k)` to MLX `(out, k, 1)` via
    `.transpose(1, 2)` — mirroring `_portable_state_dict()`.
    """
    import torch.nn.functional as F

    model.zero_grad(set_to_none=True)
    logits = model.forward(tokens, seg_ids)
    tgt = torch.as_tensor(tokens[:, 1:], dtype=torch.long)
    loss = F.cross_entropy(
        logits[:, :-1, :].reshape(-1, logits.shape[-1]),
        tgt.reshape(-1),
    )
    loss.backward()
    grads = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        g = (
            p.grad.detach().cpu().numpy()
            if p.grad is not None
            else np.zeros_like(p.detach().cpu().numpy())
        )
        if name.endswith(".conv.weight") and g.ndim == 3:
            g = g.transpose(0, 2, 1)
        grads[name] = g
    return grads


def _mlx_param_grads(model, tokens, seg_ids=None):
    """Run next-token CE backward on MLXMambaModel and return numpy grads."""
    import mlx.core as mx
    import mlx.nn as mx_nn
    from mlx.utils import tree_flatten

    ids = mx.array(tokens)
    tgt = mx.array(tokens[:, 1:])
    seg = mx.array(seg_ids) if seg_ids is not None else None

    def loss_fn(m):
        logits = m.forward(ids, seg)
        return mx_nn.losses.cross_entropy(logits[:, :-1, :], tgt, reduction="mean")

    loss, grads = mx_nn.value_and_grad(model, loss_fn)(model)
    mx.eval(loss, grads)
    return {k: np.array(v) for k, v in tree_flatten(grads)}


@requires_both_backends
def test_backend_parity_mlx_vs_torch(tmp_path):
    """Identical portable weights in both backends -> `forward` agrees in fp32."""
    from src.model.mlx_backend import MLXMambaModel
    from src.model.cuda_backend import CUDAMambaModel

    cfg = load_config(CFG)
    # One source of weights -> both backends (torch is the source here; the round-trip
    # test below proves the other direction).
    torch.manual_seed(0)
    src = CUDAMambaModel(cfg)
    path = str(tmp_path / "weights.safetensors")
    src.save(path)

    mlx_m = MLXMambaModel(cfg)
    mlx_m.load(path)
    cuda_m = CUDAMambaModel(cfg)
    cuda_m.load(path)

    tokens = _tokens(cfg)
    with torch.no_grad():
        result = check_backend_parity(mlx_m, cuda_m, tokens,
                                      to_numpy_a=_mlx_np, to_numpy_b=_torch_np,
                                      rtol=1e-4, atol=1e-5)
    assert result["ok"], result


@requires_both_backends
def test_backend_parity_hybrid(tmp_path):
    """Hybrid (attention layers present): identical portable weights in both backends ->
    `forward` agrees in fp32. Proves the attention block ports MLX<->torch, including the
    qkv_proj/o_proj weights round-tripping through the portable state dict."""
    from src.model.mlx_backend import MLXMambaModel
    from src.model.cuda_backend import CUDAMambaModel

    cfg = load_config("config/toy-hybrid.yaml")
    torch.manual_seed(0)
    src = CUDAMambaModel(cfg)
    assert any(type(l).__name__ == "AttentionBlock" for l in src.layers)
    path = str(tmp_path / "weights.safetensors")
    src.save(path)

    mlx_m = MLXMambaModel(cfg); mlx_m.load(path)
    cuda_m = CUDAMambaModel(cfg); cuda_m.load(path)

    tokens = _tokens(cfg, B=2, L=24)
    with torch.no_grad():
        result = check_backend_parity(mlx_m, cuda_m, tokens,
                                      to_numpy_a=_mlx_np, to_numpy_b=_torch_np,
                                      rtol=1e-4, atol=1e-5)
    assert result["ok"], result


@requires_both_backends
def test_backend_parity_mla(tmp_path):
    """Multi-Head Latent Attention (MLA #355): identical portable weights in both backends ->
    `forward` agrees in fp32 within 1e-4 relative tolerance. Proves the MLA projection
    matrices (W_DKV, W_UK, W_UV, W_KR, q_proj, q_rope_proj, o_proj) port MLX<->torch."""
    import dataclasses
    from src.model.mlx_backend import MLXMambaModel
    from src.model.cuda_backend import CUDAMambaModel

    cfg = load_config("config/toy-hybrid.yaml")
    cfg = dataclasses.replace(cfg, use_mla=True)
    cfg.validate()

    torch.manual_seed(0)
    src = CUDAMambaModel(cfg)
    assert any(type(l).__name__ == "AttentionBlock" and getattr(l, "use_mla", False) for l in src.layers)
    path = str(tmp_path / "weights.safetensors")
    src.save(path)

    mlx_m = MLXMambaModel(cfg); mlx_m.load(path)
    cuda_m = CUDAMambaModel(cfg); cuda_m.load(path)

    tokens = _tokens(cfg, B=2, L=24)
    with torch.no_grad():
        result = check_backend_parity(mlx_m, cuda_m, tokens,
                                      to_numpy_a=_mlx_np, to_numpy_b=_torch_np,
                                      rtol=1e-4, atol=1e-5)
    assert result["ok"], result


@requires_both_backends
def test_backend_parity_seg_ids(tmp_path):
    """Packed multi-doc forward with seg_ids (#68/#111) agrees MLX<->torch in fp32. Proves
    the CUDA seg_ids path (inter-chunk mask + boundary-aware conv + block-diagonal attn)
    matches the MLX reference, not just each backend's own doc-boundary self-consistency."""
    from src.model.mlx_backend import MLXMambaModel
    from src.model.cuda_backend import CUDAMambaModel

    cfg = load_config("config/toy-hybrid.yaml")        # exercises both Mamba + attention
    Q = cfg.chunk_size or 64
    torch.manual_seed(0)
    src = CUDAMambaModel(cfg)
    path = str(tmp_path / "weights.safetensors")
    src.save(path)
    mlx_m = MLXMambaModel(cfg); mlx_m.load(path)
    cuda_m = CUDAMambaModel(cfg); cuda_m.load(path)

    # Pack two chunk-aligned docs into one sequence with seg_ids (doc boundaries on chunks).
    rng = np.random.default_rng(0)
    packed, seg = [], []
    for d, n in enumerate([Q, 2 * Q]):
        packed.extend(rng.integers(0, cfg.vocab_size, size=n).tolist())
        seg.extend([d] * n)
    packed = np.asarray(packed, dtype=np.int32)[None]
    seg = np.asarray(seg, dtype=np.int32)[None]

    with torch.no_grad():
        a = _mlx_np(mlx_m.forward(packed, seg)).astype(np.float64)
        b = _torch_np(cuda_m.forward(packed, seg)).astype(np.float64)
    max_abs = float(np.abs(a - b).max())
    assert np.allclose(a, b, rtol=1e-4, atol=1e-5), f"seg_ids parity drift {max_abs:.3e}"


@requires_both_backends
def test_portable_weights_roundtrip_both_directions(tmp_path):
    """MLX save -> torch _load_portable -> torch save -> load back into MLX; the MLX
    logits are unchanged. Proves the cross-backend bridge in both directions (a
    CUDA-trained model can come back to the Mac)."""
    from src.model.mlx_backend import MLXMambaModel
    from src.model.cuda_backend import CUDAMambaModel

    cfg = load_config(CFG)
    import mlx.core as mx
    mx.random.seed(0)
    mlx_src = MLXMambaModel(cfg)
    tokens = _tokens(cfg)
    before = _mlx_np(mlx_src.forward(tokens))

    p_mlx = str(tmp_path / "from_mlx.safetensors")
    mlx_src.save(p_mlx)                         # MLX -> portable
    bridge = CUDAMambaModel(cfg)
    bridge.load(p_mlx)                          # portable -> torch
    p_torch = str(tmp_path / "from_torch.safetensors")
    bridge.save(p_torch)                        # torch -> portable

    mlx_back = MLXMambaModel(cfg)
    mlx_back.load(p_torch)                      # portable -> MLX
    after = _mlx_np(mlx_back.forward(tokens))

    max_abs = float(np.abs(before.astype(np.float64) - after.astype(np.float64)).max())
    assert np.allclose(before, after, rtol=1e-4, atol=1e-5), f"round-trip drift {max_abs:.3e}"


@requires_both_backends
def test_moe_routing_entropy_parity_mlx_vs_torch(tmp_path):
    """#217: the two backends' routing-entropy diagnostic must agree, not just the
    logits. Identical portable weights, identical input, load counting on in both --
    per-layer mean entropy compared at fp32 ~1e-4 (same tolerance as the logits parity
    tests above)."""
    from src.model.mlx_backend import MLXMambaModel
    from src.model.cuda_backend import CUDAMambaModel

    cfg = load_config("config/toy-moe.yaml")
    torch.manual_seed(0)
    src = CUDAMambaModel(cfg)
    path = str(tmp_path / "weights.safetensors")
    src.save(path)

    mlx_m = MLXMambaModel(cfg)
    mlx_m.load(path)
    cuda_m = CUDAMambaModel(cfg)
    cuda_m.load(path)
    mlx_m.set_moe_load_counting(True)
    cuda_m.set_moe_load_counting(True)

    tokens = _tokens(cfg)
    mlx_m.forward(tokens)
    with torch.no_grad():
        cuda_m.forward(tokens)
    mlx_stats = mlx_m.pop_moe_routing_stats()
    cuda_stats = cuda_m.pop_moe_routing_stats()

    assert len(mlx_stats) == len(cuda_stats) == cfg.n_moe_layers > 0
    for a, b in zip(mlx_stats, cuda_stats):
        assert a["entropy"] is not None and b["entropy"] is not None
        assert a["entropy"] == pytest.approx(b["entropy"], rel=1e-4, abs=1e-5)
        assert a["n_tokens"] == b["n_tokens"]


@requires_both_backends
def test_critic_heads_backend_parity_mlx_vs_torch(tmp_path):
    """Auxiliary decision critic heads (#386): identical portable weights in both
    backends -> forward_with_critics agrees in fp32 within 1e-4 relative tolerance
    across logits and calibrated critic outputs (noul, score, choice).
    """
    from src.model.critic import CriticConfig, DecisionCriticHead as RefHead
    from src.model.mlx_backend import MLXMambaModel, DecisionCriticHead as MLXCriticHead
    from src.model.cuda_backend import CUDAMambaModel, DecisionCriticHead as TorchCriticHead

    cfg = load_config(CFG)
    cfg.critic_heads = {
        "gate": CriticConfig(d_model=cfg.d_model, hidden_dim=16, primitive="noul", temperature=1.2),
        "score": CriticConfig(d_model=cfg.d_model, hidden_dim=16, primitive="score", n_classes=4, temperature=0.9),
        "choice": CriticConfig(d_model=cfg.d_model, hidden_dim=16, primitive="choice", n_classes=3,
                                choice_names=["a", "b", "c"], temperature=1.1),
    }

    # 1. Standalone parity against portable reference
    for name, c_cfg in cfg.critic_heads.items():
        ref = RefHead(c_cfg, rng=np.random.default_rng(42))
        mlx_h = MLXCriticHead(c_cfg)
        mlx_h.copy_from_reference(ref)
        th_h = TorchCriticHead(c_cfg)
        th_h.copy_from_reference(ref)

        x_test = np.random.default_rng(0).normal(size=(5, c_cfg.d_model)).astype(np.float32)
        y_ref = ref.forward_logits(x_test)
        y_mlx = np.array(mlx_h.forward_logits(x_test))
        with torch.no_grad():
            y_th = th_h.forward_logits(torch.from_numpy(x_test)).detach().cpu().numpy()

        assert np.allclose(y_ref, y_mlx, rtol=1e-4, atol=1e-5)
        assert np.allclose(y_ref, y_th, rtol=1e-4, atol=1e-5)
        assert np.allclose(y_mlx, y_th, rtol=1e-4, atol=1e-5)

    # 2. End-to-end model forward_with_critics parity
    torch.manual_seed(0)
    src = CUDAMambaModel(cfg)
    path = str(tmp_path / "weights.safetensors")
    src.save(path)

    mlx_m = MLXMambaModel(cfg)
    mlx_m.load(path)
    cuda_m = CUDAMambaModel(cfg)
    cuda_m.load(path)

    tokens = _tokens(cfg, B=2, L=24)
    mlx_logits, mlx_critics = mlx_m.forward_with_critics(tokens)
    with torch.no_grad():
        cuda_logits, cuda_critics = cuda_m.forward_with_critics(tokens)

    # LM vocabulary logits parity
    assert np.allclose(_mlx_np(mlx_logits), _torch_np(cuda_logits), rtol=1e-4, atol=1e-5)

    # Critic heads parity
    assert set(mlx_critics.keys()) == set(cuda_critics.keys()) == set(cfg.critic_heads.keys())
    for name in cfg.critic_heads:
        m_c = mlx_critics[name]
        c_c = cuda_critics[name]

        # Logits parity
        assert np.allclose(_mlx_np(m_c["logits"]), _torch_np(c_c["logits"]), rtol=1e-4, atol=1e-5)

        # Calibrated outputs parity
        if "prob" in m_c:
            assert np.allclose(m_c["prob"], c_c["prob"], rtol=1e-4, atol=1e-5)
            assert m_c["decision"] == c_c["decision"]
        if "score" in m_c:
            assert np.allclose(m_c["score"], c_c["score"], rtol=1e-4, atol=1e-5)
            assert m_c["best_level"] == c_c["best_level"]
        if "choice" in m_c:
            assert m_c["choice"] == c_c["choice"]
            assert m_c["choice_idx"] == c_c["choice_idx"]
        assert np.allclose(m_c["confidence"], c_c["confidence"], rtol=1e-4, atol=1e-5)


@requires_both_backends
def test_backend_parity_engram(tmp_path):
    """Engram conditional N-gram memory (#461): bit-identical uint64 hash indices and
    fp32 forward / seg_ids / prefill / step parity between MLX and CUDA."""
    import dataclasses
    import mlx.core as mx
    from src.model.mlx_backend import MLXMambaModel
    from src.model.cuda_backend import CUDAMambaModel

    base = load_config(CFG)
    cfg = dataclasses.replace(
        base,
        n_layers=4,
        attn_every=2,
        chunk_size=8,
        use_engram=True,
        engram_layers=[1, 3],
        engram_orders=[2, 3],
        engram_n_heads=4,
        engram_head_dim=8,
        engram_table_size=257,
        engram_conv_width=4,
    )
    cfg.validate()

    torch.manual_seed(0)
    src = CUDAMambaModel(cfg)
    # Activate w_v and conv.bias so Engram actively contributes to logits.
    with torch.no_grad():
        for blk in src.engram_blocks:
            blk.w_v.weight.normal_(0.0, 0.1)
            blk.conv.bias.normal_(0.0, 0.05)
    path = str(tmp_path / "engram.safetensors")
    src.save(path)

    mlx_m = MLXMambaModel(cfg)
    mlx_m.load(path)
    cuda_m = CUDAMambaModel(cfg)
    cuda_m.load(path)

    tokens = _tokens(cfg, B=2, L=16, seed=13)
    seg = np.array([[0] * 8 + [1] * 8, [0] * 8 + [1] * 8], dtype=np.int64)

    # 1) Bit-identical hash indices
    mlx_idx = _mlx_np(mlx_m._engram_indices_seq(mx.array(tokens), mx.array(seg)))
    cuda_idx = _torch_np(
        cuda_m._engram_indices_seq(
            torch.as_tensor(tokens, dtype=torch.long),
            torch.as_tensor(seg, dtype=torch.long),
        )
    )
    np.testing.assert_array_equal(mlx_idx, cuda_idx)

    # 2) Forward, seg_ids, prefill, and step fp32 parity
    with torch.no_grad():
        res = check_backend_parity(
            mlx_m, cuda_m, tokens,
            to_numpy_a=_mlx_np, to_numpy_b=_torch_np,
            rtol=1e-4, atol=1e-5,
        )
        assert res["ok"], res

        y_mlx_seg = _mlx_np(mlx_m.forward(tokens, seg))
        y_cuda_seg = _torch_np(cuda_m.forward(tokens, seg))
        np.testing.assert_allclose(y_mlx_seg, y_cuda_seg, rtol=1e-4, atol=1e-5)

        pre_mlx, st_mlx = mlx_m.prefill(tokens[:, :12])
        pre_cuda, st_cuda = cuda_m.prefill(tokens[:, :12])
        np.testing.assert_allclose(_mlx_np(pre_mlx), _torch_np(pre_cuda), rtol=1e-4, atol=1e-5)
        for t in range(12, 16):
            lt_m, st_mlx = mlx_m.step(tokens[:, t], st_mlx)
            lt_c, st_cuda = cuda_m.step(tokens[:, t], st_cuda)
            np.testing.assert_allclose(_mlx_np(lt_m), _torch_np(lt_c), rtol=1e-4, atol=1e-5)


@requires_both_backends
def test_backend_parity_paired_mamba2_gated_gqa(tmp_path):
    """Paired [Mamba-2 + MoE] with GQA + QK-Norm + SDPA Output Gating (#489):
    fp32 forward, seg_ids, prefill/step, active MoE route bias, and bidirectional
    MLX <-> CUDA portable safetensors round-trip."""
    from src.model.blocks import MambaConfig
    from src.model.mlx_backend import MLXMambaModel
    from src.model.cuda_backend import CUDAMambaModel

    cfg = MambaConfig(
        block_mode="paired",
        recurrent_mixer="mamba2",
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
        moe_balance_rate=0.05,
        vocab_size=128,
        seq_len=32,
        precision="fp32",
    )
    cfg.validate()

    torch.manual_seed(11)
    cuda_src = CUDAMambaModel(cfg)
    # Activate non-zero MoE route biases across all 4 paired layers
    biases = [[0.1 * (e - 1.5) + 0.05 * l for e in range(4)] for l in range(4)]
    cuda_src.set_moe_biases(biases)

    # CUDA -> MLX round-trip
    p_c2m = str(tmp_path / "paired_mamba2_c2m.safetensors")
    cuda_src.save(p_c2m)
    mlx_m = MLXMambaModel(cfg)
    mlx_m.load(p_c2m)
    np.testing.assert_allclose(mlx_m.moe_biases(), biases, rtol=1e-6, atol=1e-6)

    # MLX -> CUDA round-trip
    p_m2c = str(tmp_path / "paired_mamba2_m2c.safetensors")
    mlx_m.save(p_m2c)
    cuda_m = CUDAMambaModel(cfg)
    cuda_m.load(p_m2c)
    np.testing.assert_allclose(cuda_m.moe_biases(), biases, rtol=1e-6, atol=1e-6)

    tokens = _tokens(cfg, B=2, L=16, seed=11)
    seg = np.array([[0] * 6 + [1] * 10, [0] * 9 + [1] * 7], dtype=np.int32)
    with torch.no_grad():
        res = check_backend_parity(
            mlx_m, cuda_m, tokens,
            to_numpy_a=_mlx_np, to_numpy_b=_torch_np,
            rtol=1e-4, atol=1e-5,
        )
        assert res["ok"], res

        y_mlx_seg = _mlx_np(mlx_m.forward(tokens, seg))
        y_cuda_seg = _torch_np(cuda_m.forward(tokens, seg))
        np.testing.assert_allclose(y_mlx_seg, y_cuda_seg, rtol=1e-4, atol=1e-5)

        pre_mlx, st_mlx = mlx_m.prefill(tokens[:, :10])
        pre_cuda, st_cuda = cuda_m.prefill(tokens[:, :10])
        np.testing.assert_allclose(_mlx_np(pre_mlx), _torch_np(pre_cuda), rtol=1e-4, atol=1e-5)
        for t in range(10, 16):
            lt_m, st_mlx = mlx_m.step(tokens[:, t], st_mlx)
            lt_c, st_cuda = cuda_m.step(tokens[:, t], st_cuda)
            np.testing.assert_allclose(_mlx_np(lt_m), _torch_np(lt_c), rtol=1e-4, atol=1e-5)


@requires_both_backends
def test_backend_parity_paired_gdn2_gated_gqa(tmp_path):
    """Paired [Phase-GDN-2 + MoE] with GQA + QK-Norm + SDPA Output Gating (#489):
    fp32 forward, seg_ids, prefill/step, and bidirectional MLX <-> CUDA round-trip."""
    from src.model.blocks import MambaConfig
    from src.model.mlx_backend import MLXMambaModel
    from src.model.cuda_backend import CUDAMambaModel

    cfg = MambaConfig(
        block_mode="paired",
        recurrent_mixer="gdn2",
        d_model=64,
        n_layers=4,
        head_dim=16,
        gdn_n_heads=4,
        gdn_head_dim=16,
        gdn_use_rope_phase=True,
        gdn_use_trapezoidal=True,
        gdn_conv_width=4,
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
        precision="fp32",
    )
    cfg.validate()

    torch.manual_seed(17)
    cuda_src = CUDAMambaModel(cfg)
    p_c2m = str(tmp_path / "paired_gdn2_c2m.safetensors")
    cuda_src.save(p_c2m)
    mlx_m = MLXMambaModel(cfg)
    mlx_m.load(p_c2m)

    p_m2c = str(tmp_path / "paired_gdn2_m2c.safetensors")
    mlx_m.save(p_m2c)
    cuda_m = CUDAMambaModel(cfg)
    cuda_m.load(p_m2c)

    tokens = _tokens(cfg, B=2, L=16, seed=17)
    seg = np.array([[0] * 7 + [1] * 9, [0] * 5 + [1] * 11], dtype=np.int32)
    with torch.no_grad():
        res = check_backend_parity(
            mlx_m, cuda_m, tokens,
            to_numpy_a=_mlx_np, to_numpy_b=_torch_np,
            rtol=1e-4, atol=1e-5,
        )
        assert res["ok"], res

        y_mlx_seg = _mlx_np(mlx_m.forward(tokens, seg))
        y_cuda_seg = _torch_np(cuda_m.forward(tokens, seg))
        np.testing.assert_allclose(y_mlx_seg, y_cuda_seg, rtol=1e-4, atol=1e-5)

        pre_mlx, st_mlx = mlx_m.prefill(tokens[:, :10])
        pre_cuda, st_cuda = cuda_m.prefill(tokens[:, :10])
        np.testing.assert_allclose(_mlx_np(pre_mlx), _torch_np(pre_cuda), rtol=1e-4, atol=1e-5)
        for t in range(10, 16):
            lt_m, st_mlx = mlx_m.step(tokens[:, t], st_mlx)
            lt_c, st_cuda = cuda_m.step(tokens[:, t], st_cuda)
            np.testing.assert_allclose(_mlx_np(lt_m), _torch_np(lt_c), rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not HAVE_TORCH, reason="needs torch")
def test_parity_harness_torch_self(tmp_path):
    """Runnable without mlx: identical weights in two torch instances pass the parity
    harness (exercises check_backend_parity + the to_numpy plumbing on this host)."""
    from src.model.cuda_backend import CUDAMambaModel

    cfg = load_config(CFG)
    torch.manual_seed(0)
    src = CUDAMambaModel(cfg)
    path = str(tmp_path / "weights.safetensors")
    src.save(path)

    a = CUDAMambaModel(cfg)
    a.load(path)
    b = CUDAMambaModel(cfg)
    b.load(path)

    tokens = _tokens(cfg)
    with torch.no_grad():
        result = check_backend_parity(a, b, tokens,
                                      to_numpy_a=_torch_np, to_numpy_b=_torch_np,
                                      rtol=1e-4, atol=1e-5)
    assert result["ok"], result


# ── #481: Cross-backend CUDA <-> MLX fp32 per-parameter backward parity ─────


@requires_both_backends
def test_backend_grad_parity_mamba2(tmp_path):
    """Mamba-2 SSD: identical portable weights -> fp32 per-param p.grad agrees CUDA<->MLX."""
    from src.model.mlx_backend import MLXMambaModel
    from src.model.cuda_backend import CUDAMambaModel

    cfg = load_config(CFG)
    torch.manual_seed(0)
    src = CUDAMambaModel(cfg)
    path = str(tmp_path / "mamba2_grad.safetensors")
    src.save(path)

    mlx_m = MLXMambaModel(cfg); mlx_m.load(path)
    cuda_m = CUDAMambaModel(cfg); cuda_m.load(path)

    tokens = _tokens(cfg, B=2, L=24, seed=3)
    res = compare_param_grads(
        _mlx_param_grads(mlx_m, tokens),
        _torch_param_grads(cuda_m, tokens),
        context="grad-parity/mamba2",
    )
    assert res["ok"], res


@requires_both_backends
def test_backend_grad_parity_hybrid_mla(tmp_path):
    """Hybrid + MLA: identical portable weights -> fp32 per-param p.grad agrees CUDA<->MLX."""
    import dataclasses
    from src.model.mlx_backend import MLXMambaModel
    from src.model.cuda_backend import CUDAMambaModel

    cfg = dataclasses.replace(load_config("config/toy-hybrid.yaml"), use_mla=True)
    cfg.validate()
    torch.manual_seed(1)
    src = CUDAMambaModel(cfg)
    path = str(tmp_path / "hybrid_mla_grad.safetensors")
    src.save(path)

    mlx_m = MLXMambaModel(cfg); mlx_m.load(path)
    cuda_m = CUDAMambaModel(cfg); cuda_m.load(path)

    tokens = _tokens(cfg, B=2, L=24, seed=5)
    res = compare_param_grads(
        _mlx_param_grads(mlx_m, tokens),
        _torch_param_grads(cuda_m, tokens),
        context="grad-parity/hybrid-mla",
    )
    assert res["ok"], res


@requires_both_backends
def test_backend_grad_parity_moe(tmp_path):
    """Interleaved MoE: identical portable weights -> fp32 per-param p.grad agrees CUDA<->MLX."""
    from src.model.mlx_backend import MLXMambaModel
    from src.model.cuda_backend import CUDAMambaModel

    cfg = load_config("config/toy-moe.yaml")
    torch.manual_seed(2)
    src = CUDAMambaModel(cfg)
    path = str(tmp_path / "moe_grad.safetensors")
    src.save(path)

    mlx_m = MLXMambaModel(cfg); mlx_m.load(path)
    cuda_m = CUDAMambaModel(cfg); cuda_m.load(path)

    tokens = _tokens(cfg, B=2, L=24, seed=7)
    res = compare_param_grads(
        _mlx_param_grads(mlx_m, tokens),
        _torch_param_grads(cuda_m, tokens),
        context="grad-parity/moe",
    )
    assert res["ok"], res


@requires_both_backends
def test_backend_grad_parity_engram(tmp_path):
    """Engram (active w_v & conv.bias): fp32 per-param p.grad agrees CUDA<->MLX."""
    import dataclasses
    from src.model.mlx_backend import MLXMambaModel
    from src.model.cuda_backend import CUDAMambaModel

    base = load_config(CFG)
    cfg = dataclasses.replace(
        base,
        n_layers=4,
        attn_every=2,
        chunk_size=8,
        use_engram=True,
        engram_layers=[1, 3],
        engram_orders=[2, 3],
        engram_n_heads=4,
        engram_head_dim=8,
        engram_table_size=257,
        engram_conv_width=4,
    )
    cfg.validate()

    torch.manual_seed(3)
    src = CUDAMambaModel(cfg)
    with torch.no_grad():
        for blk in src.engram_blocks:
            blk.w_v.weight.normal_(0.0, 0.1)
            blk.conv.bias.normal_(0.0, 0.05)
    path = str(tmp_path / "engram_grad.safetensors")
    src.save(path)

    mlx_m = MLXMambaModel(cfg); mlx_m.load(path)
    cuda_m = CUDAMambaModel(cfg); cuda_m.load(path)

    Q = cfg.chunk_size
    assert Q > 3
    tokens = _tokens(cfg, B=2, L=2 * Q, seed=13)
    seg = np.array(
        [[0] * Q + [1] * Q, [0] * (Q - 3) + [1] * (Q + 3)],
        dtype=np.int32,
    )
    res = compare_param_grads(
        _mlx_param_grads(mlx_m, tokens, seg),
        _torch_param_grads(cuda_m, tokens, seg),
        context="grad-parity/engram",
    )
    assert res["ok"], res


@requires_both_backends
def test_backend_grad_parity_paired_gdn2_gated_gqa(tmp_path):
    """Paired [Option C GDN-2 + MoE] + Gated GQA: fp32 per-param p.grad agrees CUDA<->MLX."""
    from src.model.blocks import MambaConfig
    from src.model.mlx_backend import MLXMambaModel
    from src.model.cuda_backend import CUDAMambaModel

    cfg = MambaConfig(
        block_mode="paired",
        recurrent_mixer="gdn2",
        d_model=64,
        n_layers=4,
        head_dim=16,
        gdn_n_heads=4,
        gdn_head_dim=16,
        gdn_use_rope_phase=True,
        gdn_use_trapezoidal=True,
        gdn_conv_width=4,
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
        precision="fp32",
    )
    cfg.validate()

    torch.manual_seed(17)
    src = CUDAMambaModel(cfg)
    path = str(tmp_path / "paired_gdn2_grad.safetensors")
    src.save(path)

    mlx_m = MLXMambaModel(cfg); mlx_m.load(path)
    cuda_m = CUDAMambaModel(cfg); cuda_m.load(path)

    tokens = _tokens(cfg, B=2, L=16, seed=17)
    res = compare_param_grads(
        _mlx_param_grads(mlx_m, tokens),
        _torch_param_grads(cuda_m, tokens),
        context="grad-parity/paired-gdn2-gated-gqa",
    )
    assert res["ok"], res


@requires_both_backends
def test_backend_grad_parity_seg_ids_grad_checkpoint(tmp_path):
    """Packed seg_ids with grad_checkpoint=True: fp32 per-param p.grad agrees CUDA<->MLX."""
    import dataclasses
    from src.model.mlx_backend import MLXMambaModel
    from src.model.cuda_backend import CUDAMambaModel

    cfg = dataclasses.replace(
        load_config("config/toy-hybrid.yaml"),
        chunk_size=8,
        grad_checkpoint=True,
    )
    cfg.validate()

    torch.manual_seed(21)
    src = CUDAMambaModel(cfg)
    path = str(tmp_path / "seg_ckpt_grad.safetensors")
    src.save(path)

    mlx_m = MLXMambaModel(cfg); mlx_m.load(path)
    cuda_m = CUDAMambaModel(cfg); cuda_m.load(path)

    Q = cfg.chunk_size
    assert Q > 3
    tokens = _tokens(cfg, B=2, L=2 * Q, seed=21)
    seg = np.array(
        [[0] * Q + [1] * Q, [0] * (Q - 3) + [1] * (Q + 3)],
        dtype=np.int32,
    )
    res = compare_param_grads(
        _mlx_param_grads(mlx_m, tokens, seg),
        _torch_param_grads(cuda_m, tokens, seg),
        context="grad-parity/seg-ids-grad-checkpoint",
    )
    assert res["ok"], res


def _block_attn_res_cfg(*, granularity="layer", grad_checkpoint=False, moe_latent_dim=None):
    from src.model.blocks import MambaConfig

    cfg = MambaConfig(
        block_mode="paired",
        recurrent_mixer="mamba2",
        d_model=32,
        n_layers=4,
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
        moe_latent_dim=moe_latent_dim,
        vocab_size=64,
        seq_len=32,
        precision="fp32",
        chunk_size=8,
        grad_checkpoint=grad_checkpoint,
        use_block_attn_res=True,
        attn_res_block_size=2,
        attn_res_granularity=granularity,
    )
    cfg.validate()
    return cfg


@requires_both_backends
def test_backend_parity_block_attn_res_layer(tmp_path):
    """Block AttnRes (granularity='layer'): MLX<->CUDA fp32 forward, seg_ids, prefill, step & round-trip (#547)."""
    from src.model.mlx_backend import MLXMambaModel
    from src.model.cuda_backend import CUDAMambaModel

    cfg = _block_attn_res_cfg(granularity="layer")
    torch.manual_seed(31)
    src = CUDAMambaModel(cfg)
    # Perturb pseudo-queries to non-zero so depth-wise softmax attention is non-trivial
    with torch.no_grad():
        for idx, q in enumerate(src.attn_res.queries):
            q.weight.copy_(torch.linspace(-0.2, 0.2, cfg.d_model) * (idx + 1) * 0.25)
    p1 = str(tmp_path / "attnres_layer.safetensors")
    src.save(p1)

    mlx_m = MLXMambaModel(cfg); mlx_m.load(p1)
    p2 = str(tmp_path / "attnres_layer_rt.safetensors")
    mlx_m.save(p2)
    cuda_m = CUDAMambaModel(cfg); cuda_m.load(p2)

    tokens = _tokens(cfg, B=2, L=16, seed=31)
    res = check_backend_parity(mlx_m, cuda_m, tokens, _mlx_np, _torch_np)
    assert res["ok"], res

    # Cross-backend prefill + step parity
    ml_pre, ml_st = mlx_m.prefill(tokens[:, :10], last_only=True)
    cu_pre, cu_st = cuda_m.prefill(tokens[:, :10], last_only=True)
    np.testing.assert_allclose(_mlx_np(ml_pre), _torch_np(cu_pre), rtol=1e-4, atol=1e-5)
    ml_s, _ = mlx_m.step(tokens[:, 10], ml_st)
    cu_s, _ = cuda_m.step(tokens[:, 10], cu_st)
    np.testing.assert_allclose(_mlx_np(ml_s), _torch_np(cu_s), rtol=1e-4, atol=1e-5)

    seg = np.array([[0] * 8 + [1] * 8, [0] * 6 + [1] * 10], dtype=np.int32)
    np.testing.assert_allclose(
        _mlx_np(mlx_m.forward(tokens, seg)),
        _torch_np(cuda_m.forward(tokens, seg)),
        rtol=1e-4, atol=1e-5,
    )


@requires_both_backends
def test_backend_parity_block_attn_res_sublayer(tmp_path):
    """Block AttnRes (granularity='sublayer'): MLX<->CUDA fp32 forward, seg_ids, prefill, step & round-trip (#547)."""
    from src.model.mlx_backend import MLXMambaModel
    from src.model.cuda_backend import CUDAMambaModel

    cfg = _block_attn_res_cfg(granularity="sublayer")
    torch.manual_seed(32)
    src = CUDAMambaModel(cfg)
    with torch.no_grad():
        for idx, q in enumerate(src.attn_res.queries):
            q.weight.copy_(torch.linspace(-0.15, 0.15, cfg.d_model) * (idx + 1) * 0.2)
    p1 = str(tmp_path / "attnres_sub.safetensors")
    src.save(p1)

    mlx_m = MLXMambaModel(cfg); mlx_m.load(p1)
    cuda_m = CUDAMambaModel(cfg); cuda_m.load(p1)

    tokens = _tokens(cfg, B=2, L=16, seed=32)
    res = check_backend_parity(mlx_m, cuda_m, tokens, _mlx_np, _torch_np)
    assert res["ok"], res

    ml_pre, ml_st = mlx_m.prefill(tokens[:, :10], last_only=True)
    cu_pre, cu_st = cuda_m.prefill(tokens[:, :10], last_only=True)
    np.testing.assert_allclose(_mlx_np(ml_pre), _torch_np(cu_pre), rtol=1e-4, atol=1e-5)
    ml_s, _ = mlx_m.step(tokens[:, 10], ml_st)
    cu_s, _ = cuda_m.step(tokens[:, 10], cu_st)
    np.testing.assert_allclose(_mlx_np(ml_s), _torch_np(cu_s), rtol=1e-4, atol=1e-5)

    seg = np.array([[0] * 8 + [1] * 8, [0] * 5 + [1] * 11], dtype=np.int32)
    np.testing.assert_allclose(
        _mlx_np(mlx_m.forward(tokens, seg)),
        _torch_np(cuda_m.forward(tokens, seg)),
        rtol=1e-4, atol=1e-5,
    )


@requires_both_backends
def test_backend_grad_parity_block_attn_res(tmp_path):
    """Block AttnRes backward parity (layer & sublayer, grad_checkpoint=False & True) (#547)."""
    from src.model.mlx_backend import MLXMambaModel
    from src.model.cuda_backend import CUDAMambaModel

    for granularity, ckpt in (("layer", False), ("layer", True), ("sublayer", False), ("sublayer", True)):
        cfg = _block_attn_res_cfg(granularity=granularity, grad_checkpoint=ckpt)
        torch.manual_seed(33)
        src = CUDAMambaModel(cfg)
        with torch.no_grad():
            for idx, q in enumerate(src.attn_res.queries):
                q.weight.copy_(torch.linspace(-0.1, 0.1, cfg.d_model) * (idx + 1) * 0.2)
        path = str(tmp_path / f"attnres_grad_{granularity}_{ckpt}.safetensors")
        src.save(path)

        mlx_m = MLXMambaModel(cfg); mlx_m.load(path)
        cuda_m = CUDAMambaModel(cfg); cuda_m.load(path)

        tokens = _tokens(cfg, B=2, L=16, seed=33)
        res = compare_param_grads(
            _mlx_param_grads(mlx_m, tokens),
            _torch_param_grads(cuda_m, tokens),
            context=f"grad-parity/block-attn-res-{granularity}-ckpt={ckpt}",
        )
        assert res["ok"], res


def _latent_moe_parity_cfg():
    from src.model.blocks import MambaConfig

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
        n_experts=8,
        top_k=2,
        n_shared_experts=1,
        moe_d_ff=32,
        moe_latent_dim=16,
        moe_balance_rate=0.01,
        moe_balance_mode="id",
        vocab_size=64,
        seq_len=32,
        precision="fp32",
        chunk_size=8,
    )
    cfg.validate()
    return cfg


@requires_both_backends
def test_backend_parity_latent_moe(tmp_path):
    """Stable LatentMoE (with shared experts & active route biases): MLX<->CUDA fp32 parity & round-trip (#548)."""
    from src.model.mlx_backend import MLXMambaModel
    from src.model.cuda_backend import CUDAMambaModel

    cfg = _latent_moe_parity_cfg()
    torch.manual_seed(41)
    src = CUDAMambaModel(cfg)
    src.set_moe_biases([[0.03 * (e - 3.5) for e in range(cfg.n_experts)] for _ in range(cfg.n_layers)])
    p1 = str(tmp_path / "latent_moe.safetensors")
    src.save(p1)

    mlx_m = MLXMambaModel(cfg); mlx_m.load(p1)
    p2 = str(tmp_path / "latent_moe_rt.safetensors")
    mlx_m.save(p2)
    cuda_m = CUDAMambaModel(cfg); cuda_m.load(p2)

    np.testing.assert_allclose(mlx_m.moe_biases(), cuda_m.moe_biases(), rtol=1e-6, atol=1e-6)
    tokens = _tokens(cfg, B=2, L=16, seed=41)
    res = check_backend_parity(mlx_m, cuda_m, tokens, _mlx_np, _torch_np)
    assert res["ok"], res

    ml_pre, ml_st = mlx_m.prefill(tokens[:, :10], last_only=True)
    cu_pre, cu_st = cuda_m.prefill(tokens[:, :10], last_only=True)
    np.testing.assert_allclose(_mlx_np(ml_pre), _torch_np(cu_pre), rtol=1e-4, atol=1e-5)
    ml_s, _ = mlx_m.step(tokens[:, 10], ml_st)
    cu_s, _ = cuda_m.step(tokens[:, 10], cu_st)
    np.testing.assert_allclose(_mlx_np(ml_s), _torch_np(cu_s), rtol=1e-4, atol=1e-5)


@requires_both_backends
def test_backend_grad_parity_latent_moe(tmp_path):
    """Stable LatentMoE backward parity: MLX<->CUDA fp32 per-param gradients (#548)."""
    from src.model.mlx_backend import MLXMambaModel
    from src.model.cuda_backend import CUDAMambaModel

    cfg = _latent_moe_parity_cfg()
    torch.manual_seed(42)
    src = CUDAMambaModel(cfg)
    src.set_moe_biases([[0.03 * (e - 3.5) for e in range(cfg.n_experts)] for _ in range(cfg.n_layers)])
    path = str(tmp_path / "latent_moe_grad.safetensors")
    src.save(path)

    mlx_m = MLXMambaModel(cfg); mlx_m.load(path)
    cuda_m = CUDAMambaModel(cfg); cuda_m.load(path)

    tokens = _tokens(cfg, B=2, L=16, seed=42)
    res = compare_param_grads(
        _mlx_param_grads(mlx_m, tokens),
        _torch_param_grads(cuda_m, tokens),
        context="grad-parity/latent-moe",
    )
    assert res["ok"], res


@requires_both_backends
def test_backend_parity_block_attn_res_plus_latent_moe(tmp_path):
    """Combined Block AttnRes (sublayer) + Stable LatentMoE (d/2): forward, step, prefill & grad parity."""
    from src.model.mlx_backend import MLXMambaModel
    from src.model.cuda_backend import CUDAMambaModel

    cfg = _block_attn_res_cfg(granularity="sublayer", grad_checkpoint=True, moe_latent_dim=16)
    torch.manual_seed(51)
    src = CUDAMambaModel(cfg)
    with torch.no_grad():
        for idx, q in enumerate(src.attn_res.queries):
            q.weight.copy_(torch.linspace(-0.1, 0.1, cfg.d_model) * (idx + 1) * 0.2)
    path = str(tmp_path / "combined.safetensors")
    src.save(path)

    mlx_m = MLXMambaModel(cfg); mlx_m.load(path)
    cuda_m = CUDAMambaModel(cfg); cuda_m.load(path)

    tokens = _tokens(cfg, B=2, L=16, seed=51)
    res = check_backend_parity(mlx_m, cuda_m, tokens, _mlx_np, _torch_np)
    assert res["ok"], res

    ml_pre, ml_st = mlx_m.prefill(tokens[:, :10], last_only=True)
    cu_pre, cu_st = cuda_m.prefill(tokens[:, :10], last_only=True)
    np.testing.assert_allclose(_mlx_np(ml_pre), _torch_np(cu_pre), rtol=1e-4, atol=1e-5)
    ml_s, _ = mlx_m.step(tokens[:, 10], ml_st)
    cu_s, _ = cuda_m.step(tokens[:, 10], cu_st)
    np.testing.assert_allclose(_mlx_np(ml_s), _torch_np(cu_s), rtol=1e-4, atol=1e-5)

    gres = compare_param_grads(
        _mlx_param_grads(mlx_m, tokens),
        _torch_param_grads(cuda_m, tokens),
        context="grad-parity/block-attn-res-plus-latent-moe",
    )
    assert gres["ok"], gres


@pytest.mark.skipif(not HAVE_TORCH, reason="needs torch")
def test_grad_parity_harness_torch_self(tmp_path):
    """Runnable without mlx (Linux `cuda-cpu`): two identical torch instances pass
    `compare_param_grads` (exercises `_torch_param_grads` + `grad_parity` on CPU)."""
    from src.model.cuda_backend import CUDAMambaModel

    cfg = load_config(CFG)
    torch.manual_seed(0)
    src = CUDAMambaModel(cfg)
    path = str(tmp_path / "torch_self_grad.safetensors")
    src.save(path)

    a = CUDAMambaModel(cfg); a.load(path)
    b = CUDAMambaModel(cfg); b.load(path)

    tokens = _tokens(cfg, B=2, L=24, seed=9)
    res = compare_param_grads(
        _torch_param_grads(a, tokens),
        _torch_param_grads(b, tokens),
        context="grad-parity/torch-self",
    )
    assert res["ok"], res


@requires_both_backends
def test_backend_grad_parity_selective_loss(tmp_path):
    """Selective token loss (#549): MLX and CUDA agree in fp32 on eval_token_ce,
    weighted CE scalar loss, and parameter gradients under a sparse per-token weight mask."""
    import mlx.core as mx
    import mlx.nn as mx_nn
    from mlx.utils import tree_flatten
    import torch.nn.functional as F
    from src.model.mlx_backend import MLXMambaModel
    from src.model.cuda_backend import CUDAMambaModel
    from src.train.selective_loss import SelectiveLossConfig, SelectiveLossController

    cfg = load_config(CFG)
    torch.manual_seed(0)
    src = CUDAMambaModel(cfg)
    path = str(tmp_path / "selective_loss_parity.safetensors")
    src.save(path)

    mlx_m = MLXMambaModel(cfg); mlx_m.load(path)
    cuda_m = CUDAMambaModel(cfg); cuda_m.load(path)

    rng = np.random.default_rng(23)
    inputs = rng.integers(0, cfg.vocab_size, size=(2, 16), dtype=np.int32)
    targets = rng.integers(0, cfg.vocab_size, size=(2, 16), dtype=np.int32)

    # 1. Per-token CE parity
    ce_mlx = mlx_m.eval_token_ce(inputs, targets)
    ce_cuda = cuda_m.eval_token_ce(inputs, targets)
    np.testing.assert_allclose(ce_mlx, ce_cuda, rtol=1e-4, atol=1e-5)

    # 2. Sparse per-token weights via portable ESLM controller
    ctrl = SelectiveLossController(
        SelectiveLossConfig(mode="eslm", keep_ratio=0.5, min_weight=0.0, weighting="hard")
    )
    weights, _ = ctrl.compute_weights(ce_mlx, step=0)

    # MLX weighted CE grads
    def mlx_loss_fn(m):
        logits = m.forward(mx.array(inputs))
        V = logits.shape[-1]
        t = mx.array(targets).reshape(-1).astype(mx.int32)
        ce = mx_nn.losses.cross_entropy(logits.reshape(-1, V).astype(mx.float32), t, reduction="none")
        w = mx.array(weights).reshape(-1).astype(mx.float32)
        return (ce * w).sum() / mx.maximum(w.sum(), 1e-8)

    mlx_loss, mlx_grads_tree = mx_nn.value_and_grad(mlx_m, mlx_loss_fn)(mlx_m)
    mx.eval(mlx_loss, mlx_grads_tree)
    mlx_grads = {k: np.array(v) for k, v in tree_flatten(mlx_grads_tree)}

    # CUDA weighted CE grads
    cuda_m.zero_grad(set_to_none=True)
    logits_c = cuda_m.forward(inputs)
    V = logits_c.shape[-1]
    t_c = torch.as_tensor(targets, dtype=torch.long, device=logits_c.device).reshape(-1)
    ce_c = F.cross_entropy(logits_c.reshape(-1, V).float(), t_c, reduction="none")
    w_c = torch.as_tensor(weights, dtype=torch.float32, device=logits_c.device).reshape(-1)
    cuda_loss = (ce_c * w_c).sum() / torch.clamp(w_c.sum(), min=1e-8)
    cuda_loss.backward()
    cuda_grads = {}
    for name, p in cuda_m.named_parameters():
        if not p.requires_grad:
            continue
        g = p.grad.detach().cpu().numpy() if p.grad is not None else np.zeros_like(p.detach().cpu().numpy())
        if name.endswith(".conv.weight") and g.ndim == 3:
            g = g.transpose(0, 2, 1)
        cuda_grads[name] = g

    assert float(mlx_loss) == pytest.approx(float(cuda_loss.detach()), rel=1e-4, abs=1e-5)
    res = compare_param_grads(mlx_grads, cuda_grads, context="grad-parity/selective-loss")
    assert res["ok"], res


@requires_both_backends
def test_backend_parity_engram_1048573_hash():
    """Scaled prime Engram table (#550): SplitMix64 uint64 hashing at table_size=1,048,573
    matches bit-identically across Python NumPy, MLX, and CUDA without allocating 1B params."""
    import dataclasses
    import mlx.core as mx
    from src.model.engram import compute_engram_indices_np, reset_mask_to_seg_ids
    from src.model.mlx_backend import MLXMambaModel
    from src.model.cuda_backend import CUDAMambaModel

    # Build lightweight models with small table_size, then override engram_table_size to 1,048,573
    # strictly for hashing parity (avoids allocating 1.07B-param tables in CI).
    cfg = dataclasses.replace(
        load_config(CFG),
        n_layers=2,
        use_engram=True,
        engram_layers=[1],
        engram_orders=[2, 3],
        engram_n_heads=8,
        engram_head_dim=4,
        engram_table_size=31,
        engram_conv_width=4,
    )
    cfg.validate()
    mlx_m = MLXMambaModel(cfg)
    cuda_m = CUDAMambaModel(cfg)
    scaled_cfg = dataclasses.replace(cfg, engram_table_size=1_048_573)
    mlx_m.config = scaled_cfg
    mlx_m._engram_prime = mx.array(np.uint64(1_048_573))
    cuda_m.config = scaled_cfg

    rng = np.random.default_rng(550)
    toks = rng.integers(0, 65_536, size=(2, 24), dtype=np.int64)
    reset_mask = np.zeros((2, 24), dtype=bool)
    reset_mask[0, 12] = True
    reset_mask[1, 8] = True
    seg_ids = reset_mask_to_seg_ids(reset_mask)

    ref = compute_engram_indices_np(toks, [2, 3], 8, 1_048_573, seg_ids=seg_ids)
    got_mlx = np.array(
        mlx_m._engram_indices_seq(mx.array(toks, dtype=mx.int64), mx.array(seg_ids, dtype=mx.int64))
    )
    got_cuda = (
        cuda_m._engram_indices_seq(
            torch.as_tensor(toks, dtype=torch.long),
            torch.as_tensor(seg_ids, dtype=torch.long),
        )
        .detach()
        .cpu()
        .numpy()
    )
    np.testing.assert_array_equal(got_mlx, ref)
    np.testing.assert_array_equal(got_cuda, ref)


@requires_both_backends
def test_backend_parity_engram_int8_checkpoint(tmp_path):
    """INT8 Engram checkpoint (#550): MLX and CUDA load an INT8 Engram checkpoint with
    `keep_engram_int8=True` and agree on forward, prefill, and step within fp32 tolerance."""
    import dataclasses
    from scripts.quantize_checkpoint import main as quant_cli
    from src.model.mlx_backend import MLXMambaModel
    from src.model.cuda_backend import CUDAMambaModel
    from src.train.checkpoint import load_weights

    cfg = dataclasses.replace(
        load_config(CFG),
        n_layers=2,
        use_engram=True,
        engram_layers=[1],
        engram_orders=[2, 3],
        engram_n_heads=4,
        engram_head_dim=32,
        engram_table_size=101,
        engram_conv_width=4,
    )
    cfg.validate()

    torch.manual_seed(0)
    src = CUDAMambaModel(cfg)
    # Make Engram residual active (non-zero w_v).
    with torch.no_grad():
        for blk in src.engram_blocks:
            blk.w_v.weight.normal_(mean=0.0, std=0.05)
    fp_path = str(tmp_path / "engram_fp.safetensors")
    src.save(fp_path)

    i8_path = str(tmp_path / "engram_i8.safetensors")
    quant_cli(["--weights", fp_path, "--engram-int8-only", "--out", i8_path])

    mlx_m = MLXMambaModel(cfg)
    load_weights(mlx_m, i8_path, keep_engram_int8=True)
    cuda_m = CUDAMambaModel(cfg)
    load_weights(cuda_m, i8_path, keep_engram_int8=True)

    tokens = _tokens(cfg, B=2, L=16, seed=7)
    with torch.no_grad():
        res = check_backend_parity(
            mlx_m, cuda_m, tokens, to_numpy_a=_mlx_np, to_numpy_b=_torch_np,
            rtol=1e-4, atol=1e-5,
        )
        assert res["ok"], res

        pf_mlx, st_mlx = mlx_m.prefill(tokens[:, :-1], last_only=True)
        pf_cuda, st_cuda = cuda_m.prefill(tokens[:, :-1], last_only=True)
        np.testing.assert_allclose(_mlx_np(pf_mlx), _torch_np(pf_cuda), rtol=1e-4, atol=1e-5)

        step_mlx, _ = mlx_m.step(tokens[:, -1], st_mlx)
        step_cuda, _ = cuda_m.step(tokens[:, -1], st_cuda)
        np.testing.assert_allclose(_mlx_np(step_mlx), _torch_np(step_cuda), rtol=1e-4, atol=1e-5)


@requires_both_backends
def test_backend_parity_prefill_with_state(tmp_path):
    """Cross-backend MLX vs CUDA parity for `prefill_with_state` (#555)."""
    import mlx.core as mx
    from src.model.blocks import MambaConfig
    from src.model.mlx_backend import MLXMambaModel
    from src.model.cuda_backend import CUDAMambaModel

    cfg = MambaConfig(
        vocab_size=128,
        d_model=64,
        n_layers=4,
        d_state=8,
        d_conv=4,
        expand=2,
        chunk_size=8,
        seq_len=32,
        recurrent_mixer="gdn2",
        gdn_n_heads=4,
        gdn_head_dim=16,
        gdn_conv_width=4,
        gdn_use_trapezoidal=True,
        gdn_use_rope_phase=True,
        attn_layers=[1, 3],
        n_attn_heads=4,
        use_mla=True,
        mla_latent_dim=16,
        mla_rope_dim=8,
        block_mode="paired",
        n_experts=4,
        top_k=2,
        moe_d_ff=32,
        moe_latent_dim=16,
        use_engram=True,
        engram_layers=[0, 2],
        engram_orders=[2, 3],
        engram_n_heads=2,
        engram_head_dim=8,
        engram_table_size=64,
        engram_conv_width=4,
        use_block_attn_res=True,
        attn_res_block_size=2,
        attn_res_granularity="layer",
        precision="fp32",
    )

    mx.random.seed(11)
    mlx_m = MLXMambaModel(cfg)
    weights_path = str(tmp_path / "prefill_with_state_parity.safetensors")
    mlx_m.save(weights_path)

    cuda_m = CUDAMambaModel(cfg)
    cuda_m.load(weights_path)
    cuda_m.eval()

    tokens = _tokens(cfg, B=2, L=24, seed=19)
    prefix, suffix = tokens[:, :10], tokens[:, 10:]

    with torch.no_grad():
        _, st_mlx_pre = mlx_m.prefill(prefix)
        _, st_cuda_pre = cuda_m.prefill(prefix)

        suf_mlx, st_mlx_post = mlx_m.prefill_with_state(suffix, st_mlx_pre)
        suf_cuda, st_cuda_post = cuda_m.prefill_with_state(suffix, st_cuda_pre)
        np.testing.assert_allclose(_mlx_np(suf_mlx), _torch_np(suf_cuda), rtol=1e-4, atol=1e-5)

        last_mlx, _ = mlx_m.prefill_with_state(suffix, st_mlx_pre, last_only=True)
        last_cuda, _ = cuda_m.prefill_with_state(suffix, st_cuda_pre, last_only=True)
        np.testing.assert_allclose(_mlx_np(last_mlx), _torch_np(last_cuda), rtol=1e-4, atol=1e-5)

        # Continue decoding 2 tokens from the carry-out state to verify state parity.
        tail = tokens[:, -2:]
        for t in range(2):
            l_mlx, st_mlx_post = mlx_m.step(tail[:, t], st_mlx_post)
            l_cuda, st_cuda_post = cuda_m.step(tail[:, t], st_cuda_post)
            np.testing.assert_allclose(_mlx_np(l_mlx), _torch_np(l_cuda), rtol=1e-4, atol=1e-5)

        # Empty suffix (seq_len == 0) must raise a clean ValueError on both backends.
        empty = np.zeros((2, 0), dtype=np.int64)
        for last_only in (False, True):
            with pytest.raises(ValueError):
                mlx_m.prefill_with_state(empty, st_mlx_pre, last_only=last_only)
            with pytest.raises(ValueError):
                cuda_m.prefill_with_state(empty, st_cuda_pre, last_only=last_only)


# ── #303 guards: the gate must be observable, not merely present ──────────────
def test_designated_job_has_both_backends():
    """Layer 1. On the host that *declares* it carries both backends, not having them is
    a failure with a message naming the cause — never a skip.

    Without this, a botched install line on `parity-macos` would leave the five comparisons
    erroring only via ImportError deep in a test body; this says it once, up front.
    """
    if not REQUIRE_BOTH:
        pytest.skip("not the designated both-backends host (GORGON_REQUIRE_BOTH_BACKENDS unset)")
    assert HAVE_MLX, (
        "GORGON_REQUIRE_BOTH_BACKENDS=1 but `import mlx.core` failed — this job is the "
        "cross-backend parity gate and its install step must resolve an mlx wheel "
        "(ci.yml `parity-macos`: pip install -e '.[dev,data,mlx,cuda]')"
    )
    assert HAVE_TORCH, (
        "GORGON_REQUIRE_BOTH_BACKENDS=1 but `import torch` failed — this job is the "
        "cross-backend parity gate and its install step must resolve a torch wheel "
        "(the macOS arm64 PyPI wheel is CPU-only, which is the surface cuda_backend.py "
        "is compared on)"
    )


def test_cross_backend_tests_carry_no_skip_marker_when_required():
    """Layer 2. On the designated job the five must actually RUN, so none of them may
    carry a skip/skipif marker — re-adding one is a red test, not a quiet skip.

    ``globals()[name]`` raising KeyError on a rename is intentional: the tuple is the
    contract, and a rename that silently drops a comparison from the gate is precisely
    the regression #303 exists to prevent.
    """
    if not REQUIRE_BOTH:
        pytest.skip("not the designated both-backends host (GORGON_REQUIRE_BOTH_BACKENDS unset)")
    for name in CROSS_BACKEND_TESTS:
        fn = globals()[name]
        marks = {m.name for m in getattr(fn, "pytestmark", [])}
        assert not ({"skip", "skipif"} & marks), (
            f"{name} carries {sorted({'skip', 'skipif'} & marks)} and would skip on the "
            f"both-backends job — the cross-backend comparison must execute here"
        )

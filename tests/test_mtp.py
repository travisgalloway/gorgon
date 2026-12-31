"""Comprehensive tests for Sequential Multi-Token Prediction (MTP) (#356).

Covers:
1. MambaConfig MTP configuration, validation, and parameter_breakdown.
2. Portable MTPBlock specification and reference evaluation.
3. MTP forward pass outputting auxiliary logits with shape (batch, seq_len - k, vocab_size).
4. Gradient propagation across all active MTP heads without loss scale collapse (MLX + CUDA).
5. Native MTP speculative decoding proposals and synthetic repeating-cycle acceptance mechanics.
"""

import numpy as np
import pytest

from src.model.blocks import MambaConfig
from src.model.blocks import MTPBlock as PortableMTPBlock

try:
    import mlx.core as mx
    import mlx.optimizers as optim

    from src.model.mlx_backend import MLXMambaModel
    from src.model.mlx_backend import MTPBlock as MLXMTPBlock
    from src.model.mlx_train_step import make_sft_train_step as make_mlx_sft_train_step
    from src.model.mlx_train_step import make_train_step as make_mlx_train_step
    HAVE_MLX = True
except ImportError:
    mx = None
    HAVE_MLX = False

try:
    import torch

    from src.model.cuda_backend import CUDAMambaModel
    from src.model.cuda_backend import MTPBlock as CUDAMTPBlock
    from src.model.cuda_train_step import make_sft_train_step as make_cuda_sft_train_step
    from src.model.cuda_train_step import make_train_step as make_cuda_train_step
    HAVE_TORCH = True
except ImportError:
    torch = None
    HAVE_TORCH = False

from src.serve.spec_decode import spec_decode
from src.train.loss_scale import DynamicLossScaler


def test_mtp_config_defaults_and_validation():
    cfg = MambaConfig(d_model=64, n_layers=2, head_dim=16, d_state=8, vocab_size=128, seq_len=32)
    assert cfg.mtp_depth == 0
    assert cfg.mtp_loss_weight == 0.3
    assert cfg.mtp_soft_kl_weight == 0.0
    cfg.validate()

    cfg_mtp = MambaConfig(
        d_model=64, n_layers=2, head_dim=16, d_state=8, vocab_size=128, seq_len=32,
        mtp_depth=2, mtp_loss_weight=0.5, mtp_soft_kl_weight=1.0
    )
    assert cfg_mtp.mtp_depth == 2
    assert cfg_mtp.mtp_loss_weight == 0.5
    assert cfg_mtp.mtp_soft_kl_weight == 1.0
    cfg_mtp.validate()

    cfg_blend = MambaConfig(
        d_model=64, n_layers=2, head_dim=16, d_state=8, vocab_size=128, seq_len=32,
        mtp_depth=2, mtp_loss_weight=0.3, mtp_soft_kl_weight=0.5
    )
    assert cfg_blend.mtp_soft_kl_weight == 0.5
    cfg_blend.validate()

    with pytest.raises(ValueError):
        bad_cfg = MambaConfig(
            d_model=64, n_layers=2, head_dim=16, d_state=8, vocab_size=128, seq_len=32, mtp_depth=-1
        )
        bad_cfg.validate()

    with pytest.raises(ValueError):
        bad_weight = MambaConfig(
            d_model=64, n_layers=2, head_dim=16, d_state=8, vocab_size=128, seq_len=32, mtp_loss_weight=-0.1
        )
        bad_weight.validate()

    for bad_soft_kl in (-0.1, 1.01, float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError):
            MambaConfig(
                d_model=64, n_layers=2, head_dim=16, d_state=8, vocab_size=128, seq_len=32,
                mtp_soft_kl_weight=bad_soft_kl,
            )

    # Post-mutation validate() check
    cfg_mut = MambaConfig(
        d_model=64, n_layers=2, head_dim=16, d_state=8, vocab_size=128, seq_len=32,
        mtp_depth=1, mtp_soft_kl_weight=0.5,
    )
    cfg_mut.mtp_soft_kl_weight = -0.1
    with pytest.raises(ValueError):
        cfg_mut.validate()


def test_mtp_parameter_breakdown():
    cfg_dense = MambaConfig(d_model=64, n_layers=2, head_dim=16, d_state=8, vocab_size=128, seq_len=32, mtp_depth=0)
    cfg_mtp = MambaConfig(d_model=64, n_layers=2, head_dim=16, d_state=8, vocab_size=128, seq_len=32, mtp_depth=2)

    bd_dense = cfg_dense.parameter_breakdown()
    bd_mtp = cfg_mtp.parameter_breakdown()

    assert "mtp" not in bd_dense
    assert "mtp" in bd_mtp
    assert bd_mtp["mtp"] > 0
    assert cfg_mtp.num_parameters() == sum(bd_mtp.values())
    assert cfg_mtp.num_parameters() > cfg_dense.num_parameters()

    # Portable MTPBlock parameter calculation matches breakdown per layer
    portable_block = PortableMTPBlock(cfg_mtp, depth=1)
    assert bd_mtp["mtp"] == 2 * portable_block.num_parameters


def test_portable_mtp_block_eval():
    cfg = MambaConfig(d_model=32, n_layers=2, head_dim=16, d_state=8, vocab_size=64, seq_len=16, mtp_depth=1)
    block = PortableMTPBlock(cfg, depth=1)
    h = np.ones((2, 8, 32), dtype=np.float32)
    embed = np.ones((2, 8, 32), dtype=np.float32)
    out = block(h, embed)
    assert out.shape == (2, 8, 32)
    assert np.all(np.isfinite(out))

    shared_w = np.ones((64, 32), dtype=np.float32)
    logits = block(h, embed, shared_embedding_weight=shared_w)
    assert logits.shape == (2, 8, 64)
    assert np.all(np.isfinite(logits))


@pytest.mark.skipif(not HAVE_MLX, reason="requires mlx")
def test_mlx_mtp_forward_shapes():
    """Acceptance criterion: MTP forward pass outputs auxiliary logits with shape
    (batch, seq_len - k, vocab_size) for each depth k."""
    B, L, V = 3, 20, 128
    K = 3
    cfg = MambaConfig(d_model=64, n_layers=2, head_dim=16, d_state=8, vocab_size=V, seq_len=32, mtp_depth=K)
    mx.random.seed(0)
    model = MLXMambaModel(cfg)

    rng = np.random.default_rng(42)
    token_batch = rng.integers(0, V, size=(B, L)).astype(np.int64)

    logits, aux_logits = model.forward_with_mtp(token_batch)
    assert logits.shape == (B, L, V)
    assert len(aux_logits) == K

    for k in range(1, K + 1):
        aux = aux_logits[k - 1]
        assert aux.shape == (B, L - k, V), f"Depth {k} expected shape {(B, L - k, V)}, got {aux.shape}"

    # Also test forward_mtp standalone
    standalone_aux = model.forward_mtp(token_batch)
    assert len(standalone_aux) == K
    for k in range(1, K + 1):
        assert standalone_aux[k - 1].shape == (B, L - k, V)


@pytest.mark.skipif(not HAVE_TORCH, reason="requires torch")
def test_cuda_mtp_forward_shapes():
    """Acceptance criterion: MTP forward pass outputs auxiliary logits with shape
    (batch, seq_len - k, vocab_size) for each depth k (CUDA/PyTorch)."""
    B, L, V = 3, 20, 128
    K = 3
    cfg = MambaConfig(d_model=64, n_layers=2, head_dim=16, d_state=8, vocab_size=V, seq_len=32, mtp_depth=K)
    torch.manual_seed(0)
    model = CUDAMambaModel(cfg, device="cpu")

    rng = np.random.default_rng(42)
    token_batch = rng.integers(0, V, size=(B, L)).astype(np.int64)

    logits, aux_logits = model.forward_with_mtp(token_batch)
    assert logits.shape == (B, L, V)
    assert len(aux_logits) == K

    for k in range(1, K + 1):
        aux = aux_logits[k - 1]
        assert aux.shape == (B, L - k, V), f"Depth {k} expected shape {(B, L - k, V)}, got {aux.shape}"

    standalone_aux = model.forward_mtp(token_batch)
    assert len(standalone_aux) == K
    for k in range(1, K + 1):
        assert standalone_aux[k - 1].shape == (B, L - k, V)


@pytest.mark.skipif(not HAVE_MLX, reason="requires mlx")
def test_mlx_mtp_training_gradients_and_loss_scale_stability():
    """Acceptance criterion: mlx_train_step computes gradients across all active MTP heads
    without loss scale collapse."""
    cfg = MambaConfig(
        d_model=64, n_layers=2, head_dim=16, d_state=8, vocab_size=128, seq_len=32,
        mtp_depth=2, mtp_loss_weight=0.3
    )
    model = MLXMambaModel(cfg)
    opt = optim.AdamW(learning_rate=1e-3)
    scaler = DynamicLossScaler(init_scale=1024.0)
    step_fn = make_mlx_train_step(model, opt, grad_clip=1.0, scaler=scaler)

    rng = np.random.default_rng(42)
    inp = rng.integers(0, 128, size=(4, 16)).astype(np.int64)
    tgt = rng.integers(0, 128, size=(4, 16)).astype(np.int64)

    # Perform multiple steps to verify stability
    for step in range(3):
        res = step_fn(model, [(inp, tgt)], 1e-3)
        assert not res.get("skipped", False), "Step should not be skipped"
        assert np.isfinite(res["loss"]), f"Loss is non-finite: {res['loss']}"
        assert np.isfinite(res["grad_norm"]), f"Grad norm is non-finite: {res['grad_norm']}"
        assert res["loss_scale"] == 1024.0, f"Loss scale collapsed from 1024.0 to {res['loss_scale']}"


@pytest.mark.skipif(not HAVE_TORCH, reason="requires torch")
def test_cuda_mtp_training_gradients_and_loss_scale_stability():
    """Acceptance criterion: cuda_train_step computes gradients across all active MTP heads
    without loss scale collapse."""
    cfg = MambaConfig(
        d_model=64, n_layers=2, head_dim=16, d_state=8, vocab_size=128, seq_len=32,
        mtp_depth=2, mtp_loss_weight=0.3
    )
    model = CUDAMambaModel(cfg, device="cpu")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = DynamicLossScaler(init_scale=1024.0)
    step_fn = make_cuda_train_step(model, opt, grad_clip=1.0, scaler=scaler)

    rng = np.random.default_rng(42)
    inp = rng.integers(0, 128, size=(4, 16)).astype(np.int64)
    tgt = rng.integers(0, 128, size=(4, 16)).astype(np.int64)

    for step in range(3):
        res = step_fn(model, [(inp, tgt)], 1e-3)
        assert not res.get("skipped", False), "Step should not be skipped"
        assert np.isfinite(res["loss"]), f"Loss is non-finite: {res['loss']}"
        assert np.isfinite(res["grad_norm"]), f"Grad norm is non-finite: {res['grad_norm']}"
        assert res["loss_scale"] == 1024.0, f"Loss scale collapsed from 1024.0 to {res['loss_scale']}"

    # Verify gradients exist and are finite on each active MTP block
    assert len(model.mtp_blocks) == 2
    for k, block in enumerate(model.mtp_blocks, start=1):
        grads = [p.grad for p in block.parameters() if p.grad is not None]
        assert len(grads) > 0, f"No gradients on MTP head depth {k}"
        assert all(torch.isfinite(g).all() for g in grads), f"Non-finite gradients on MTP head depth {k}"


@pytest.mark.skipif(not HAVE_MLX, reason="requires mlx")
def test_spec_decode_native_mtp_synthetic_cycle():
    """Verify native MTP speculative decoding mechanics on a synthetic repeating 6-token cycle.

    Trains a 2-layer toy model on a deterministic repeating 6-integer cycle to exercise
    native MTP drafting and verification mechanics (not a real code completion benchmark;
    see ``scripts/eval_mtp_code_bench.py`` and ``results/mtp_code_benchmark.json`` for real
    code-completion acceptance measurements).
    """
    cfg = MambaConfig(
        d_model=32, n_layers=2, head_dim=16, d_state=8,
        vocab_size=64, seq_len=32, mtp_depth=1, mtp_loss_weight=0.5, precision="fp32"
    )
    mx.random.seed(42)
    model = MLXMambaModel(cfg)

    # Synthetic repeating 6-token cycle for fast deterministic MTP mechanics verification
    synthetic_cycle = [1, 2, 4, 8, 16, 32, 1, 2, 4, 8, 16, 32] * 6
    train_step = make_mlx_train_step(model, optim.AdamW(learning_rate=3e-3))
    batch_inp = np.array([synthetic_cycle[:-1]], dtype=np.int64)
    batch_tgt = np.array([synthetic_cycle[1:]], dtype=np.int64)
    for _ in range(70):
        train_step(model, [(batch_inp, batch_tgt)], 3e-3)

    prompt = synthetic_cycle[:6]
    gen, _elapsed, stats = spec_decode(model, prompt, max_new=36, use_mtp=True)

    assert len(gen) == 36
    assert stats["drafted"] > 0
    assert stats["accept_rate"] > 0.60, f"Synthetic cycle acceptance rate {stats['accept_rate']:.2%} is below 60%"
    assert stats["tokens_per_second"] > 0.0


@pytest.mark.skipif(not HAVE_MLX, reason="requires mlx")
def test_mlx_mtp_block_direct():
    cfg = MambaConfig(d_model=32, n_layers=2, head_dim=16, d_state=8, vocab_size=64, seq_len=16, mtp_depth=1)
    block = MLXMTPBlock(cfg, depth=1)
    h = mx.ones((2, 8, 32))
    embed = mx.ones((2, 8, 32))
    out = block(h, embed)
    assert out.shape == (2, 8, 32)


@pytest.mark.skipif(not HAVE_TORCH, reason="requires torch")
def test_cuda_mtp_block_direct():
    cfg = MambaConfig(d_model=32, n_layers=2, head_dim=16, d_state=8, vocab_size=64, seq_len=16, mtp_depth=1)
    block = CUDAMTPBlock(cfg, depth=1)
    h = torch.ones((2, 8, 32))
    embed = torch.ones((2, 8, 32))
    out = block(h, embed)
    assert out.shape == (2, 8, 32)


@pytest.mark.skipif(not HAVE_TORCH, reason="requires torch")
def test_cuda_soft_mtp_forward_exact_and_no_extra_logits():
    """Soft-MTP STE shift must be an identity in forward and allocate zero extra vocab-sized logits."""
    B, L, V, K = 2, 16, 64, 2
    cfg_hard = MambaConfig(
        d_model=32, n_layers=2, head_dim=16, d_state=8, vocab_size=V, seq_len=L,
        mtp_depth=K, mtp_loss_weight=0.3, mtp_soft_kl_weight=0.0, precision="fp32",
    )
    cfg_soft = MambaConfig(
        d_model=32, n_layers=2, head_dim=16, d_state=8, vocab_size=V, seq_len=L,
        mtp_depth=K, mtp_loss_weight=0.3, mtp_soft_kl_weight=1.0, precision="fp32",
    )
    torch.manual_seed(7)
    m_hard = CUDAMambaModel(cfg_hard, device="cpu")
    m_soft = CUDAMambaModel(cfg_soft, device="cpu")
    m_soft.load_state_dict(m_hard.state_dict())

    rng = np.random.default_rng(123)
    inp = rng.integers(0, V, size=(B, L)).astype(np.int64)

    head_calls = 0
    orig_head = m_soft._head

    def _counted_head(h):
        nonlocal head_calls
        head_calls += 1
        return orig_head(h)

    m_soft._head = _counted_head
    logits_hard, aux_hard = m_hard.forward_with_mtp(inp)
    logits_soft, aux_soft = m_soft.forward_with_mtp(inp)

    assert head_calls == 1, f"Expected exactly 1 _head projection, got {head_calls}"
    assert len(aux_soft) == K
    assert torch.equal(logits_hard, logits_soft), "Soft-MTP changed forward NTP logits"
    for k in range(K):
        assert aux_soft[k].shape == (B, L - (k + 1), V)
        assert torch.equal(aux_hard[k], aux_soft[k]), f"Soft-MTP changed forward aux logits at depth {k + 1}"


@pytest.mark.skipif(not HAVE_TORCH, reason="requires torch")
def test_cuda_soft_mtp_exact_kl_gradient_recovery_pretrain_and_sft():
    """Soft-MTP recovers the exact KL(sg(q) || p_k) gradient for MTP blocks and trunk layers
    in both pretraining and masked SFT, and interpolates linearly for 0 < alpha < 1."""
    import torch.nn.functional as F

    B, L, V, K = 2, 14, 48, 2
    lam = 0.3
    rng = np.random.default_rng(99)
    inp = rng.integers(0, V, size=(B, L)).astype(np.int64)
    tgt = rng.integers(0, V, size=(B, L)).astype(np.int64)
    tgt_t = torch.as_tensor(tgt, dtype=torch.long)

    def _make_model(alpha: float, state_dict=None):
        cfg = MambaConfig(
            d_model=32, n_layers=2, head_dim=16, d_state=8, vocab_size=V, seq_len=L,
            mtp_depth=K, mtp_loss_weight=lam, mtp_soft_kl_weight=alpha, precision="fp32",
        )
        m = CUDAMambaModel(cfg, device="cpu")
        if state_dict is not None:
            m.load_state_dict(state_dict)
        return m

    torch.manual_seed(11)
    base = _make_model(0.0)
    sd = {k: v.clone() for k, v in base.state_dict().items()}

    # 1. Pretraining: compare alpha=1.0 against explicit KL(sg(q) || p_k)
    m_soft = _make_model(1.0, sd)
    logits, aux = m_soft.forward_with_mtp(inp)
    loss_soft = F.cross_entropy(logits.reshape(-1, V), tgt_t.reshape(-1))
    for k, a in enumerate(aux, start=1):
        loss_soft = loss_soft + lam * F.cross_entropy(a.reshape(-1, V), tgt_t[:, k:].reshape(-1))
    loss_soft.backward()

    m_ref = _make_model(0.0, sd)
    logits_r, aux_r = m_ref.forward_with_mtp(inp)
    loss_ref = F.cross_entropy(logits_r.reshape(-1, V), tgt_t.reshape(-1))
    for k, a in enumerate(aux_r, start=1):
        q_k = F.softmax(logits_r[:, k:, :].detach(), dim=-1)
        log_p_k = F.log_softmax(a, dim=-1)
        kl_k = -(q_k * log_p_k).sum(dim=-1).mean()
        loss_ref = loss_ref + lam * kl_k
    loss_ref.backward()

    # Standard hard MTP (alpha=0.0) and half blend (alpha=0.5)
    m_hard = _make_model(0.0, sd)
    logits_h, aux_h = m_hard.forward_with_mtp(inp)
    loss_hard = F.cross_entropy(logits_h.reshape(-1, V), tgt_t.reshape(-1))
    for k, a in enumerate(aux_h, start=1):
        loss_hard = loss_hard + lam * F.cross_entropy(a.reshape(-1, V), tgt_t[:, k:].reshape(-1))
    loss_hard.backward()

    m_blend = _make_model(0.5, sd)
    logits_b, aux_b = m_blend.forward_with_mtp(inp)
    loss_blend = F.cross_entropy(logits_b.reshape(-1, V), tgt_t.reshape(-1))
    for k, a in enumerate(aux_b, start=1):
        loss_blend = loss_blend + lam * F.cross_entropy(a.reshape(-1, V), tgt_t[:, k:].reshape(-1))
    loss_blend.backward()

    checked = 0
    hard_diff_found = False
    for (name, p_s), (_, p_r), (_, p_h), (_, p_b) in zip(
        m_soft.named_parameters(),
        m_ref.named_parameters(),
        m_hard.named_parameters(),
        m_blend.named_parameters(),
    ):
        if name.startswith("embedding.") or name.startswith("lm_head."):
            continue
        assert p_s.grad is not None and p_r.grad is not None
        assert torch.isfinite(p_s.grad).all(), f"Non-finite Soft-MTP grad on {name}"
        torch.testing.assert_close(p_s.grad, p_r.grad, rtol=1e-4, atol=1e-5)
        expected_blend = 0.5 * p_h.grad + 0.5 * p_r.grad
        torch.testing.assert_close(p_b.grad, expected_blend, rtol=1e-4, atol=1e-5)
        if name.startswith("mtp_blocks.") and (p_h.grad - p_r.grad).abs().max().item() > 1e-3:
            hard_diff_found = True
        checked += 1
    assert checked > 0
    assert hard_diff_found, "Hard MTP and KL gradients should differ materially on MTP blocks"

    # 2. Masked SFT: verify mask-adjusted soft_kl_scales with M_0 > M_1 > M_2 recovers exact masked KL
    mask = np.zeros((B, L), dtype=np.float32)
    mask[0, 0] = 1.0
    mask[0, 1] = 1.0
    mask[:, 4:] = 1.0
    mask_t = torch.as_tensor(mask, dtype=torch.float32)
    m0 = max(float(mask.sum()), 1.0)
    m1 = float(mask[:, 1:].sum())
    m2 = float(mask[:, 2:].sum())
    assert m0 > m1 > m2 > 0.0, "Test mask must exercise distinct M_0 > M_1 > M_2 denominators"
    scales = [
        lam * (m0 / m_k) if (m_k := float(mask[:, k:].sum())) > 0.0 else 0.0
        for k in range(1, K + 1)
    ]

    m_sft = _make_model(1.0, sd)
    logits_s, aux_s = m_sft.forward_with_mtp(inp, soft_kl_scales=scales)
    ce_s = F.cross_entropy(logits_s.reshape(-1, V), tgt_t.reshape(-1), reduction="none")
    loss_sft = (ce_s * mask_t.reshape(-1)).sum() / torch.clamp(mask_t.sum(), min=1.0)
    for k, a in enumerate(aux_s, start=1):
        m_k = mask_t[:, k:].reshape(-1)
        ce_k = F.cross_entropy(a.reshape(-1, V), tgt_t[:, k:].reshape(-1), reduction="none")
        loss_sft = loss_sft + lam * (ce_k * m_k).sum() / torch.clamp(m_k.sum(), min=1.0)
    loss_sft.backward()

    m_sft_ref = _make_model(0.0, sd)
    logits_sr, aux_sr = m_sft_ref.forward_with_mtp(inp)
    ce_sr = F.cross_entropy(logits_sr.reshape(-1, V), tgt_t.reshape(-1), reduction="none")
    loss_sft_ref = (ce_sr * mask_t.reshape(-1)).sum() / torch.clamp(mask_t.sum(), min=1.0)
    for k, a in enumerate(aux_sr, start=1):
        m_k = mask_t[:, k:]
        q_k = F.softmax(logits_sr[:, k:, :].detach(), dim=-1)
        log_p_k = F.log_softmax(a, dim=-1)
        kl_tok = -(q_k * log_p_k).sum(dim=-1)
        loss_sft_ref = loss_sft_ref + lam * (kl_tok * m_k).sum() / torch.clamp(m_k.sum(), min=1.0)
    loss_sft_ref.backward()

    for (name, p_s), (_, p_r) in zip(m_sft.named_parameters(), m_sft_ref.named_parameters()):
        if name.startswith("embedding.") or name.startswith("lm_head."):
            continue
        torch.testing.assert_close(p_s.grad, p_r.grad, rtol=1e-4, atol=1e-5)

    # 3. Masked SFT edge case: M_k == 0 (all response tokens at position 0) yields finite zero MTP grads
    mask_zero_tail = np.zeros((B, L), dtype=np.float32)
    mask_zero_tail[:, 0] = 1.0
    m_zt = _make_model(1.0, sd)
    opt_zt = torch.optim.AdamW(m_zt.parameters(), lr=1e-3)
    sft_step_zt = make_cuda_sft_train_step(m_zt, opt_zt, grad_clip=1.0)
    res_zt = sft_step_zt(m_zt, [(inp, tgt, mask_zero_tail)], 1e-3)
    assert np.isfinite(res_zt["loss"]) and np.isfinite(res_zt["grad_norm"])
    for block in m_zt.mtp_blocks:
        for p in block.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()
                assert torch.allclose(p.grad, torch.zeros_like(p.grad), atol=1e-6)


@pytest.mark.skipif(not HAVE_TORCH, reason="requires torch")
def test_cuda_soft_mtp_training_finite_and_loss_scale_stability():
    """CUDA pretrain and SFT train_steps with Soft-MTP keep finite grads and stable loss scale."""
    cfg = MambaConfig(
        d_model=64, n_layers=2, head_dim=16, d_state=8, vocab_size=128, seq_len=32,
        mtp_depth=2, mtp_loss_weight=0.3, mtp_soft_kl_weight=1.0,
    )
    rng = np.random.default_rng(42)
    inp = rng.integers(0, 128, size=(4, 16)).astype(np.int64)
    tgt = rng.integers(0, 128, size=(4, 16)).astype(np.int64)
    mask = np.zeros((4, 16), dtype=np.float32)
    mask[:, 4:] = 1.0

    # Pretraining step
    model = CUDAMambaModel(cfg, device="cpu")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = DynamicLossScaler(init_scale=1024.0)
    step_fn = make_cuda_train_step(model, opt, grad_clip=1.0, scaler=scaler)
    for _ in range(3):
        res = step_fn(model, [(inp, tgt)], 1e-3)
        assert not res.get("skipped", False)
        assert np.isfinite(res["loss"])
        assert np.isfinite(res["grad_norm"])
        assert res["loss_scale"] == 1024.0
    for k, block in enumerate(model.mtp_blocks, start=1):
        grads = [p.grad for p in block.parameters() if p.grad is not None]
        assert len(grads) > 0, f"No gradients on MTP head depth {k}"
        assert all(torch.isfinite(g).all() for g in grads)

    # SFT step
    model_sft = CUDAMambaModel(cfg, device="cpu")
    opt_sft = torch.optim.AdamW(model_sft.parameters(), lr=1e-3)
    scaler_sft = DynamicLossScaler(init_scale=1024.0)
    sft_step_fn = make_cuda_sft_train_step(model_sft, opt_sft, grad_clip=1.0, scaler=scaler_sft)
    for _ in range(3):
        res = sft_step_fn(model_sft, [(inp, tgt, mask)], 1e-3)
        assert not res.get("skipped", False)
        assert np.isfinite(res["loss"])
        assert np.isfinite(res["grad_norm"])
        assert res["loss_scale"] == 1024.0


@pytest.mark.skipif(not HAVE_MLX, reason="requires mlx")
def test_mlx_soft_mtp_forward_exact_and_no_extra_logits():
    """Soft-MTP STE shift must be an identity in forward and allocate zero extra vocab-sized logits (MLX)."""
    B, L, V, K = 2, 16, 64, 2
    cfg_hard = MambaConfig(
        d_model=32, n_layers=2, head_dim=16, d_state=8, vocab_size=V, seq_len=L,
        mtp_depth=K, mtp_loss_weight=0.3, mtp_soft_kl_weight=0.0, precision="fp32",
    )
    cfg_soft = MambaConfig(
        d_model=32, n_layers=2, head_dim=16, d_state=8, vocab_size=V, seq_len=L,
        mtp_depth=K, mtp_loss_weight=0.3, mtp_soft_kl_weight=1.0, precision="fp32",
    )
    mx.random.seed(7)
    m_hard = MLXMambaModel(cfg_hard)
    m_soft = MLXMambaModel(cfg_soft)
    from mlx.utils import tree_flatten
    m_soft.load_weights(tree_flatten(m_hard.parameters()))

    rng = np.random.default_rng(123)
    inp = rng.integers(0, V, size=(B, L)).astype(np.int64)

    head_calls = 0
    orig_head = m_soft._head

    def _counted_head(h):
        nonlocal head_calls
        head_calls += 1
        return orig_head(h)

    m_soft._head = _counted_head
    logits_hard, aux_hard = m_hard.forward_with_mtp(inp)
    logits_soft, aux_soft = m_soft.forward_with_mtp(inp)
    mx.eval(logits_hard, logits_soft, *aux_hard, *aux_soft)

    assert head_calls == 1, f"Expected exactly 1 _head projection, got {head_calls}"
    assert len(aux_soft) == K
    np.testing.assert_array_equal(np.asarray(logits_hard), np.asarray(logits_soft))
    for k in range(K):
        assert aux_soft[k].shape == (B, L - (k + 1), V)
        np.testing.assert_array_equal(np.asarray(aux_hard[k]), np.asarray(aux_soft[k]))


@pytest.mark.skipif(not HAVE_MLX, reason="requires mlx")
def test_mlx_soft_mtp_exact_kl_gradient_recovery_pretrain_and_sft():
    """Soft-MTP recovers the exact KL(sg(q) || p_k) gradient for MTP blocks and trunk layers
    in both pretraining and masked SFT on MLX, and interpolates linearly for 0 < alpha < 1."""
    import mlx.nn as mx_nn
    from mlx.utils import tree_flatten

    B, L, V, K = 2, 14, 48, 2
    lam = 0.3
    rng = np.random.default_rng(99)
    inp = rng.integers(0, V, size=(B, L)).astype(np.int64)
    tgt = rng.integers(0, V, size=(B, L)).astype(np.int64)

    def _make_model(alpha: float, weights=None):
        cfg = MambaConfig(
            d_model=32, n_layers=2, head_dim=16, d_state=8, vocab_size=V, seq_len=L,
            mtp_depth=K, mtp_loss_weight=lam, mtp_soft_kl_weight=alpha, precision="fp32",
        )
        m = MLXMambaModel(cfg)
        if weights is not None:
            m.load_weights(weights)
        return m

    mx.random.seed(11)
    base = _make_model(0.0)
    mx.eval(base.parameters())
    weights = [(k, mx.array(np.asarray(v))) for k, v in tree_flatten(base.parameters())]

    def _ce_loss(model):
        logits, aux = model.forward_with_mtp(inp)
        t = mx.array(tgt).reshape(-1).astype(mx.int32)
        loss = mx_nn.losses.cross_entropy(logits.reshape(-1, V).astype(mx.float32), t, reduction="mean")
        t_arr = mx.array(tgt)
        for k, a in enumerate(aux, start=1):
            t_k = t_arr[:, k:].reshape(-1).astype(mx.int32)
            loss = loss + lam * mx_nn.losses.cross_entropy(a.reshape(-1, V).astype(mx.float32), t_k, reduction="mean")
        return loss

    def _explicit_kl_loss(model):
        logits, aux = model.forward_with_mtp(inp)
        t = mx.array(tgt).reshape(-1).astype(mx.int32)
        loss = mx_nn.losses.cross_entropy(logits.reshape(-1, V).astype(mx.float32), t, reduction="mean")
        for k, a in enumerate(aux, start=1):
            q_k = mx.softmax(mx.stop_gradient(logits[:, k:, :].astype(mx.float32)), axis=-1)
            a_f32 = a.astype(mx.float32)
            log_p_k = a_f32 - mx.logsumexp(a_f32, axis=-1, keepdims=True)
            kl_k = mx.mean(-mx.sum(q_k * log_p_k, axis=-1))
            loss = loss + lam * kl_k
        return loss

    m_soft = _make_model(1.0, weights)
    _, g_soft_tree = mx_nn.value_and_grad(m_soft, _ce_loss)(m_soft)
    m_ref = _make_model(0.0, weights)
    _, g_ref_tree = mx_nn.value_and_grad(m_ref, _explicit_kl_loss)(m_ref)
    m_hard = _make_model(0.0, weights)
    _, g_hard_tree = mx_nn.value_and_grad(m_hard, _ce_loss)(m_hard)
    m_blend = _make_model(0.5, weights)
    _, g_blend_tree = mx_nn.value_and_grad(m_blend, _ce_loss)(m_blend)
    mx.eval(g_soft_tree, g_ref_tree, g_hard_tree, g_blend_tree)

    g_soft = dict(tree_flatten(g_soft_tree))
    g_ref = dict(tree_flatten(g_ref_tree))
    g_hard = dict(tree_flatten(g_hard_tree))
    g_blend = dict(tree_flatten(g_blend_tree))

    checked = 0
    hard_diff_found = False
    for name in g_soft:
        if name.startswith("embedding.") or name.startswith("lm_head."):
            continue
        gs = np.asarray(g_soft[name])
        gr = np.asarray(g_ref[name])
        gh = np.asarray(g_hard[name])
        gb = np.asarray(g_blend[name])
        assert np.all(np.isfinite(gs)), f"Non-finite Soft-MTP grad on {name}"
        np.testing.assert_allclose(gs, gr, rtol=1e-4, atol=1e-5, err_msg=f"Soft-MTP != KL on {name}")
        np.testing.assert_allclose(gb, 0.5 * gh + 0.5 * gr, rtol=1e-4, atol=1e-5, err_msg=f"Blend mismatch on {name}")
        if name.startswith("mtp_blocks.") and np.max(np.abs(gh - gr)) > 1e-3:
            hard_diff_found = True
        checked += 1
    assert checked > 0
    assert hard_diff_found, "Hard MTP and KL gradients should differ materially on MTP blocks"

    # Masked SFT parity with distinct M_0 > M_1 > M_2 denominators
    mask = np.zeros((B, L), dtype=np.float32)
    mask[0, 0] = 1.0
    mask[0, 1] = 1.0
    mask[:, 4:] = 1.0
    m0 = max(float(mask.sum()), 1.0)
    m1 = float(mask[:, 1:].sum())
    m2 = float(mask[:, 2:].sum())
    assert m0 > m1 > m2 > 0.0, "Test mask must exercise distinct M_0 > M_1 > M_2 denominators"
    scales = [
        lam * (m0 / m_k) if (m_k := float(mask[:, k:].sum())) > 0.0 else 0.0
        for k in range(1, K + 1)
    ]

    def _sft_soft_loss(model):
        logits, aux = model.forward_with_mtp(inp, soft_kl_scales=scales)
        t = mx.array(tgt).reshape(-1).astype(mx.int32)
        m = mx.array(mask).reshape(-1).astype(mx.float32)
        ce = mx_nn.losses.cross_entropy(logits.reshape(-1, V).astype(mx.float32), t, reduction="none")
        loss = (ce * m).sum() / mx.maximum(m.sum(), 1.0)
        t_arr = mx.array(tgt)
        m_arr = mx.array(mask)
        for k, a in enumerate(aux, start=1):
            t_k = t_arr[:, k:].reshape(-1).astype(mx.int32)
            m_k = m_arr[:, k:].reshape(-1).astype(mx.float32)
            ce_k = mx_nn.losses.cross_entropy(a.reshape(-1, V).astype(mx.float32), t_k, reduction="none")
            loss = loss + lam * (ce_k * m_k).sum() / mx.maximum(m_k.sum(), 1.0)
        return loss

    def _sft_explicit_kl_loss(model):
        logits, aux = model.forward_with_mtp(inp)
        t = mx.array(tgt).reshape(-1).astype(mx.int32)
        m = mx.array(mask).reshape(-1).astype(mx.float32)
        ce = mx_nn.losses.cross_entropy(logits.reshape(-1, V).astype(mx.float32), t, reduction="none")
        loss = (ce * m).sum() / mx.maximum(m.sum(), 1.0)
        m_arr = mx.array(mask).astype(mx.float32)
        for k, a in enumerate(aux, start=1):
            m_k = m_arr[:, k:]
            q_k = mx.softmax(mx.stop_gradient(logits[:, k:, :].astype(mx.float32)), axis=-1)
            a_f32 = a.astype(mx.float32)
            log_p_k = a_f32 - mx.logsumexp(a_f32, axis=-1, keepdims=True)
            kl_tok = -mx.sum(q_k * log_p_k, axis=-1)
            loss = loss + lam * (kl_tok * m_k).sum() / mx.maximum(m_k.sum(), 1.0)
        return loss

    m_sft = _make_model(1.0, weights)
    _, g_sft_tree = mx_nn.value_and_grad(m_sft, _sft_soft_loss)(m_sft)
    m_sft_ref = _make_model(0.0, weights)
    _, g_sft_ref_tree = mx_nn.value_and_grad(m_sft_ref, _sft_explicit_kl_loss)(m_sft_ref)
    mx.eval(g_sft_tree, g_sft_ref_tree)

    g_sft = dict(tree_flatten(g_sft_tree))
    g_sft_ref = dict(tree_flatten(g_sft_ref_tree))
    for name in g_sft:
        if name.startswith("embedding.") or name.startswith("lm_head."):
            continue
        np.testing.assert_allclose(
            np.asarray(g_sft[name]), np.asarray(g_sft_ref[name]), rtol=1e-4, atol=1e-5,
            err_msg=f"SFT Soft-MTP != masked KL on {name}",
        )

    # Masked SFT edge case: M_k == 0 (all response tokens at position 0) yields finite zero MTP grads
    mask_zero_tail = np.zeros((B, L), dtype=np.float32)
    mask_zero_tail[:, 0] = 1.0

    def _sft_zero_tail_loss(model):
        logits, aux = model.forward_with_mtp(inp, soft_kl_scales=[0.0] * K)
        t = mx.array(tgt).reshape(-1).astype(mx.int32)
        m = mx.array(mask_zero_tail).reshape(-1).astype(mx.float32)
        ce = mx_nn.losses.cross_entropy(logits.reshape(-1, V).astype(mx.float32), t, reduction="none")
        loss = (ce * m).sum() / mx.maximum(m.sum(), 1.0)
        t_arr = mx.array(tgt)
        m_arr = mx.array(mask_zero_tail)
        for k, a in enumerate(aux, start=1):
            t_k = t_arr[:, k:].reshape(-1).astype(mx.int32)
            m_k = m_arr[:, k:].reshape(-1).astype(mx.float32)
            ce_k = mx_nn.losses.cross_entropy(a.reshape(-1, V).astype(mx.float32), t_k, reduction="none")
            loss = loss + lam * (ce_k * m_k).sum() / mx.maximum(m_k.sum(), 1.0)
        return loss

    m_zt = _make_model(1.0, weights)
    loss_zt, g_zt_tree = mx_nn.value_and_grad(m_zt, _sft_zero_tail_loss)(m_zt)
    mx.eval(loss_zt, g_zt_tree)
    assert np.isfinite(float(loss_zt))
    for name, g in tree_flatten(g_zt_tree):
        arr = np.asarray(g)
        assert np.all(np.isfinite(arr)), f"Non-finite grad on {name} for M_k==0"
        if name.startswith("mtp_blocks."):
            np.testing.assert_allclose(arr, np.zeros_like(arr), atol=1e-6)


@pytest.mark.skipif(not HAVE_MLX, reason="requires mlx")
def test_mlx_soft_mtp_training_finite_and_loss_scale_stability():
    """MLX pretrain and SFT train_steps with Soft-MTP keep finite grads and stable loss scale."""
    cfg = MambaConfig(
        d_model=64, n_layers=2, head_dim=16, d_state=8, vocab_size=128, seq_len=32,
        mtp_depth=2, mtp_loss_weight=0.3, mtp_soft_kl_weight=1.0,
    )
    rng = np.random.default_rng(42)
    inp = rng.integers(0, 128, size=(4, 16)).astype(np.int64)
    tgt = rng.integers(0, 128, size=(4, 16)).astype(np.int64)
    mask = np.zeros((4, 16), dtype=np.float32)
    mask[:, 4:] = 1.0

    # Pretraining step
    model = MLXMambaModel(cfg)
    opt = optim.AdamW(learning_rate=1e-3)
    scaler = DynamicLossScaler(init_scale=1024.0)
    step_fn = make_mlx_train_step(model, opt, grad_clip=1.0, scaler=scaler)
    for _ in range(3):
        res = step_fn(model, [(inp, tgt)], 1e-3)
        assert not res.get("skipped", False)
        assert np.isfinite(res["loss"])
        assert np.isfinite(res["grad_norm"])
        assert res["loss_scale"] == 1024.0

    # SFT step
    model_sft = MLXMambaModel(cfg)
    opt_sft = optim.AdamW(learning_rate=1e-3)
    scaler_sft = DynamicLossScaler(init_scale=1024.0)
    sft_step_fn = make_mlx_sft_train_step(model_sft, opt_sft, grad_clip=1.0, scaler=scaler_sft)
    for _ in range(3):
        res = sft_step_fn(model_sft, [(inp, tgt, mask)], 1e-3)
        assert not res.get("skipped", False)
        assert np.isfinite(res["loss"])
        assert np.isfinite(res["grad_norm"])
        assert res["loss_scale"] == 1024.0


@pytest.mark.skipif(not (HAVE_MLX and HAVE_TORCH), reason="requires both mlx and torch")
def test_soft_mtp_cuda_mlx_gradient_parity():
    """CUDA and MLX Soft-MTP pretraining losses and MTP gradients match in fp32 (~1e-4 rel)."""
    import mlx.nn as mx_nn
    import torch.nn.functional as F
    from mlx.utils import tree_flatten

    B, L, V, K = 2, 12, 48, 2
    lam = 0.3
    cfg = MambaConfig(
        d_model=32, n_layers=2, head_dim=16, d_state=8, vocab_size=V, seq_len=L,
        mtp_depth=K, mtp_loss_weight=lam, mtp_soft_kl_weight=1.0, precision="fp32",
    )
    torch.manual_seed(5)
    m_cuda = CUDAMambaModel(cfg, device="cpu")
    m_mlx = MLXMambaModel(cfg)
    # Copy weights via portable safetensors roundtrip (or matching state_dict keys)
    cuda_sd = {k: v.detach().cpu().numpy() for k, v in m_cuda.state_dict().items()}
    mlx_weights = []
    for k, v in tree_flatten(m_mlx.parameters()):
        if k in cuda_sd:
            arr = cuda_sd[k]
            if arr.shape != tuple(v.shape) and arr.ndim == 3 and arr.transpose(0, 2, 1).shape == tuple(v.shape):
                arr = arr.transpose(0, 2, 1)
            mlx_weights.append((k, mx.array(arr)))
    m_mlx.load_weights(mlx_weights)

    rng = np.random.default_rng(77)
    inp = rng.integers(0, V, size=(B, L)).astype(np.int64)
    tgt = rng.integers(0, V, size=(B, L)).astype(np.int64)
    tgt_t = torch.as_tensor(tgt, dtype=torch.long)

    logits_c, aux_c = m_cuda.forward_with_mtp(inp)
    loss_c = F.cross_entropy(logits_c.reshape(-1, V), tgt_t.reshape(-1))
    for k, a in enumerate(aux_c, start=1):
        loss_c = loss_c + lam * F.cross_entropy(a.reshape(-1, V), tgt_t[:, k:].reshape(-1))
    loss_c.backward()

    def _mlx_loss(model):
        logits_m, aux_m = model.forward_with_mtp(inp)
        t = mx.array(tgt).reshape(-1).astype(mx.int32)
        loss_m = mx_nn.losses.cross_entropy(logits_m.reshape(-1, V).astype(mx.float32), t, reduction="mean")
        t_arr = mx.array(tgt)
        for k, a in enumerate(aux_m, start=1):
            t_k = t_arr[:, k:].reshape(-1).astype(mx.int32)
            loss_m = loss_m + lam * mx_nn.losses.cross_entropy(a.reshape(-1, V).astype(mx.float32), t_k, reduction="mean")
        return loss_m

    loss_m, g_m_tree = mx_nn.value_and_grad(m_mlx, _mlx_loss)(m_mlx)
    mx.eval(loss_m, g_m_tree)
    np.testing.assert_allclose(float(loss_m), float(loss_c.detach()), rtol=1e-4, atol=1e-5)

    g_m = dict(tree_flatten(g_m_tree))
    checked = 0
    for name, p in m_cuda.named_parameters():
        if name.startswith("mtp_blocks.") and name in g_m and p.grad is not None:
            gc = p.grad.detach().cpu().numpy()
            gm = np.asarray(g_m[name])
            if gc.shape != gm.shape and gc.ndim == 3 and gc.transpose(0, 2, 1).shape == gm.shape:
                gc = gc.transpose(0, 2, 1)
            np.testing.assert_allclose(gm, gc, rtol=1e-4, atol=1e-4, err_msg=f"CUDA/MLX mismatch on {name}")
            checked += 1
    assert checked > 0, "Expected at least one matched MTP parameter between CUDA and MLX"


# ==============================================================================
# MTP Code-Completion Benchmark (#446)
# ==============================================================================


class _PortableMockMTPModel:
    """Deterministic pure-numpy mock exposing the ModelInterface MTP step contract."""

    def __init__(self, *, vocab_size: int = 256, mtp_depth: int = 1, mtp_hit_every: int = 1):
        self.cfg = MambaConfig(
            d_model=16, n_layers=1, head_dim=8, d_state=4,
            vocab_size=vocab_size, seq_len=32, mtp_depth=mtp_depth, mtp_soft_kl_weight=1.0,
        )
        self.mtp_blocks = [object() for _ in range(mtp_depth)]
        self.vocab_size = vocab_size
        self.mtp_hit_every = mtp_hit_every

    def init_state(self, batch_size: int = 1):
        return {"last_tok": 0, "step": 0}

    def _next_token(self, tok: int) -> int:
        return (int(tok) + 1) % self.vocab_size

    def _one_hot(self, idx: int) -> np.ndarray:
        logits = np.full((1, self.vocab_size), -10.0, dtype=np.float32)
        logits[0, idx % self.vocab_size] = 10.0
        return logits

    def step(self, tokens, state, return_hidden: bool = False):
        tok = int(np.asarray(tokens).reshape(-1)[0])
        nxt = self._next_token(tok)
        new_state = {"last_tok": tok, "step": state["step"] + 1}
        logits = self._one_hot(nxt)
        if return_hidden:
            h = np.array([[float(tok), float(new_state["step"])]], dtype=np.float32)
            return logits, new_state, h
        return logits, new_state

    def step_mtp(self, h_last, next_token: int, depth: int = 1):
        step_idx = int(np.asarray(h_last)[0, 1])
        true_next = self._next_token(next_token)
        if self.mtp_hit_every > 0 and (step_idx % self.mtp_hit_every == 0):
            pred = true_next
        else:
            pred = (true_next + 7) % self.vocab_size
        return self._one_hot(pred), h_last


def test_mtp_code_bench_loaders_and_fail_fast_without_mtp_heads(tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    from src.eval.mtp_code_bench import load_code_prompts, validate_mtp_model

    repo_root = Path(__file__).resolve().parents[1]
    he_prompts = load_code_prompts("humaneval_ts", limit=5, repo_root=repo_root)
    assert len(he_prompts) == 5
    assert all(p.prompt_id and p.text for p in he_prompts)

    cr_prompts = load_code_prompts("code_recall", limit=4, repo_root=repo_root)
    assert len(cr_prompts) == 4
    assert all(p.prompt_id and len(p.text) >= 16 for p in cr_prompts)

    no_mtp = _PortableMockMTPModel(mtp_depth=0)
    with pytest.raises(ValueError, match="mtp_depth >= 1"):
        validate_mtp_model(no_mtp)

    # CLI must also fail fast when config has mtp_depth == 0 (requires a model backend)
    if HAVE_MLX or HAVE_TORCH:
        res = subprocess.run(
            [
                sys.executable,
                str(repo_root / "scripts/eval_mtp_code_bench.py"),
                "--config", str(repo_root / "config/toy.yaml"),
                "--byte-tokenizer",
                "--limit", "1",
            ],
            cwd=repo_root, capture_output=True, text=True,
        )
        assert res.returncode != 0
        assert "mtp_depth >= 1" in (res.stderr + res.stdout)

    # CLI must fail fast on negative --train-local-steps
    res_neg = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts/eval_mtp_code_bench.py"),
            "--config", str(repo_root / "config/toy.yaml"),
            "--train-local-steps", "-1",
        ],
        cwd=repo_root, capture_output=True, text=True,
    )
    assert res_neg.returncode != 0
    assert "non-negative" in (res_neg.stderr + res_neg.stdout)
    assert "Traceback" not in res_neg.stderr

    # CLI must reject --train-local-steps paired with --tokenizer-json
    res_tok = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts/eval_mtp_code_bench.py"),
            "--train-local-steps", "1",
            "--tokenizer-json", "artifacts/tokenizer.json",
        ],
        cwd=repo_root, capture_output=True, text=True,
    )
    assert res_tok.returncode != 0
    assert "--tokenizer-json" in (res_tok.stderr + res_tok.stdout)
    assert "Traceback" not in res_tok.stderr

    # CLI must reject --train-local-steps combined with --config or --checkpoint
    for extra_flag in (["--config", str(repo_root / "config/toy.yaml")], ["--checkpoint", "fake.safetensors"]):
        res_combo = subprocess.run(
            [
                sys.executable,
                str(repo_root / "scripts/eval_mtp_code_bench.py"),
                "--train-local-steps", "1",
                "--byte-tokenizer",
                *extra_flag,
            ],
            cwd=repo_root, capture_output=True, text=True,
        )
        assert res_combo.returncode != 0
        assert "cannot be combined" in (res_combo.stderr + res_combo.stdout)
        assert "Traceback" not in res_combo.stderr

    # CLI must exit cleanly (no raw traceback) on missing config file
    res_missing = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts/eval_mtp_code_bench.py"),
            "--config", str(repo_root / "config/does_not_exist_mtp.yaml"),
            "--byte-tokenizer",
        ],
        cwd=repo_root, capture_output=True, text=True,
    )
    assert res_missing.returncode != 0
    assert "Traceback" not in res_missing.stderr

    # CLI must fail fast when --config has mtp_depth >= 1 but --checkpoint is omitted
    mtp_cfg_path = tmp_path / "mtp_only.yaml"
    mtp_cfg_path.write_text(
        "d_model: 32\nn_layers: 2\nhead_dim: 16\nd_state: 8\nvocab_size: 256\nseq_len: 64\nmtp_depth: 1\n",
        encoding="utf-8",
    )
    res_no_ckpt = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts/eval_mtp_code_bench.py"),
            "--config", str(mtp_cfg_path),
            "--byte-tokenizer",
            "--limit", "1",
        ],
        cwd=repo_root, capture_output=True, text=True,
    )
    assert res_no_ckpt.returncode != 0
    assert "--checkpoint" in (res_no_ckpt.stderr + res_no_ckpt.stdout)
    assert "Traceback" not in res_no_ckpt.stderr

    # CLI must exit cleanly (no raw traceback) on invalid --max-new / --eval-path
    res_bad_val = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts/eval_mtp_code_bench.py"),
            "--train-local-steps", "1",
            "--byte-tokenizer",
            "--eval-path", str(repo_root / "eval_sets/does_not_exist_mtp.jsonl"),
        ],
        cwd=repo_root, capture_output=True, text=True,
    )
    assert res_bad_val.returncode != 0
    assert "Traceback" not in res_bad_val.stderr


def test_mtp_code_bench_portable_acceptance_and_greedy_equivalence():
    from pathlib import Path
    from src.eval.code_suite import make_byte_encoder
    from src.eval.mtp_code_bench import evaluate_mtp_code_benchmark, load_code_prompts

    repo_root = Path(__file__).resolve().parents[1]
    prompts = load_code_prompts("humaneval_ts", limit=3, repo_root=repo_root)
    enc = make_byte_encoder()

    # 100% hit mock -> meets_60pct_claim == True, greedy equivalence verified
    perfect_model = _PortableMockMTPModel(mtp_depth=1, mtp_hit_every=1)
    rep_hi = evaluate_mtp_code_benchmark(
        perfect_model, prompts, enc,
        max_new=12, gamma=1, verify_greedy=True,
        eval_set="humaneval_ts", checkpoint="mock/perfect", config_path="mock.yaml",
        backend="numpy", command="eval_mtp_code_bench.py ...",
    )
    assert rep_hi["total_drafted"] > 0
    assert rep_hi["accept_rate"] == pytest.approx(1.0)
    assert rep_hi["claim_eligible"] is True
    assert rep_hi["meets_60pct_claim"] is True

    # Non-claimable provenance (untrained_init / in-memory smoke) must never satisfy >60% claim
    for non_claimable in ("untrained_init", "local_trained_in_memory_smoke"):
        rep_nc = evaluate_mtp_code_benchmark(
            perfect_model, prompts[:1], enc,
            max_new=8, gamma=1, verify_greedy=True,
            provenance_kind=non_claimable,
        )
        assert rep_nc["accept_rate"] == pytest.approx(1.0)
        assert rep_nc["claim_eligible"] is False
        assert rep_nc["meets_60pct_claim"] is False

    # Disabling greedy equivalence verification (--no-verify-greedy) must also fail closed on >60% claim
    rep_no_greedy = evaluate_mtp_code_benchmark(
        perfect_model, prompts[:1], enc,
        max_new=8, gamma=1, verify_greedy=False,
        provenance_kind="trained_checkpoint",
    )
    assert rep_no_greedy["accept_rate"] == pytest.approx(1.0)
    assert rep_no_greedy["greedy_verified"] is False
    assert rep_no_greedy["claim_eligible"] is False
    assert rep_no_greedy["meets_60pct_claim"] is False
    assert rep_hi["greedy_verified"] is True
    assert rep_hi["mtp_depth"] == 1
    assert rep_hi["mtp_soft_kl_weight"] == pytest.approx(1.0)
    assert rep_hi["gamma"] == 1
    assert rep_hi["effective_gamma"] == 1

    # gamma > 1 still records effective_gamma == 1 because spec_decode(use_mtp=True) drafts 1 token/round
    rep_g3 = evaluate_mtp_code_benchmark(
        perfect_model, prompts[:1], enc,
        max_new=6, gamma=3, verify_greedy=True,
    )
    assert rep_g3["gamma"] == 3
    assert rep_g3["effective_gamma"] == 1

    # Out-of-range token IDs must raise ValueError instead of silently modulo-wrapping
    small_vocab_model = _PortableMockMTPModel(vocab_size=32, mtp_depth=1, mtp_hit_every=1)
    with pytest.raises(ValueError, match="vocab_size mismatch"):
        evaluate_mtp_code_benchmark(
            small_vocab_model, prompts[:1], lambda _s: [1, 2, 32], max_new=4, gamma=1
        )
    with pytest.raises(ValueError, match="vocab_size mismatch"):
        evaluate_mtp_code_benchmark(
            small_vocab_model, prompts[:1], lambda _s: [-1, 2, 3], max_new=4, gamma=1
        )

    # 0% hit mock -> meets_60pct_claim == False, still greedy-equivalent
    miss_model = _PortableMockMTPModel(mtp_depth=1, mtp_hit_every=0)
    rep_lo = evaluate_mtp_code_benchmark(
        miss_model, prompts, enc,
        max_new=12, gamma=1, verify_greedy=True,
        eval_set="humaneval_ts", checkpoint="mock/miss", config_path="mock.yaml",
        backend="numpy", command="eval_mtp_code_bench.py ...",
    )
    assert rep_lo["total_drafted"] > 0
    assert rep_lo["accept_rate"] == pytest.approx(0.0)
    assert rep_lo["meets_60pct_claim"] is False
    assert rep_lo["greedy_verified"] is True

    # Invalid max_prompt_tokens fails fast
    for bad_mpt in (0, -4):
        with pytest.raises(ValueError, match="max_prompt_tokens"):
            evaluate_mtp_code_benchmark(
                perfect_model, prompts[:1], enc, max_new=4, max_prompt_tokens=bad_mpt
            )

    # Exact 60.0% boundary (3/5) must NOT satisfy strict > 60% claim
    class _Exact60Mock(_PortableMockMTPModel):
        def __init__(self):
            super().__init__(mtp_depth=1, mtp_hit_every=1)
            self._calls = 0

        def step_mtp(self, h_last, next_token: int, depth: int = 1):
            self._calls += 1
            true_next = self._next_token(next_token)
            pred = true_next if (self._calls % 5 in (1, 2, 3)) else (true_next + 7) % self.vocab_size
            return self._one_hot(pred), h_last

    rep_60 = evaluate_mtp_code_benchmark(
        _Exact60Mock(), prompts[:1], enc, max_new=9, gamma=1, verify_greedy=True
    )
    assert rep_60["total_drafted"] == 5 and rep_60["total_accepted"] == 3
    assert rep_60["accept_rate"] == pytest.approx(0.60)
    assert rep_60["meets_60pct_claim"] is False

    # Greedy-equivalence mismatch must raise RuntimeError when verify_greedy=True
    class _DivergentMock(_PortableMockMTPModel):
        def step(self, tokens, state, return_hidden: bool = False):
            logits, new_state = super().step(tokens, state, return_hidden=False)[:2]
            if return_hidden:
                # Corrupt logits when called via spec_decode's return_hidden=True path
                bad_tok = (int(np.argmax(logits)) + 3) % self.vocab_size
                h = np.array([[float(new_state["last_tok"]), float(new_state["step"])]], dtype=np.float32)
                return self._one_hot(bad_tok), new_state, h
            return logits, new_state

    with pytest.raises(RuntimeError, match="Greedy equivalence mismatch"):
        evaluate_mtp_code_benchmark(
            _DivergentMock(mtp_depth=1), prompts[:1], enc, max_new=6, gamma=1, verify_greedy=True
        )


@pytest.mark.skipif(not HAVE_MLX, reason="requires mlx")
def test_mtp_code_bench_mlx_greedy_equivalence_on_humaneval_ts():
    from pathlib import Path
    from src.eval.code_suite import make_byte_encoder
    from src.eval.mtp_code_bench import evaluate_mtp_code_benchmark, load_code_prompts

    repo_root = Path(__file__).resolve().parents[1]
    cfg = MambaConfig(
        d_model=32, n_layers=2, head_dim=16, d_state=8,
        vocab_size=256, seq_len=64, mtp_depth=1, mtp_loss_weight=0.5,
        mtp_soft_kl_weight=1.0, precision="fp32",
    )
    mx.random.seed(0)
    model = MLXMambaModel(cfg)
    prompts = load_code_prompts("humaneval_ts", limit=2, repo_root=repo_root)
    rep = evaluate_mtp_code_benchmark(
        model, prompts, make_byte_encoder(),
        max_new=8, gamma=1, max_prompt_tokens=32, verify_greedy=True,
        eval_set="humaneval_ts", backend="mlx",
    )
    assert rep["n_prompts"] == 2
    assert rep["total_drafted"] > 0
    assert rep["greedy_verified"] is True
    assert 0.0 <= rep["accept_rate"] <= 1.0

"""Selective token loss tests (#549, Rho-1 / online ESLM).

Covers:
  - Portable `SelectiveLossConfig` validation and `SelectiveLossController` (`off`, `rho1`,
    `eslm`, hard/soft weighting, warmup steps, zero-NaN guards, and JSON `state_dict()` /
    `load_state_dict()` exact round-trip).
  - Backend `eval_token_ce`, 3-tuple `(inputs, targets, loss_weights)` weighted CE in
    `make_train_step` (uniform ones == 2-tuple, zero-weight finite fallback, MTP support),
    and `train()` interrupted-vs-uninterrupted exact resume (guarded so portable CI passes
    without `mlx` or `torch`).
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.train.selective_loss import SelectiveLossConfig, SelectiveLossController

try:
    import mlx.core as mx  # noqa: F401
    HAVE_MLX = True
except ImportError:
    HAVE_MLX = False

try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


# --------------------------------------------------------------------------- #
# 1. Portable config validation & controller behavior (zero backend imports)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"mode": "unknown"},
        {"keep_ratio": 0.0},
        {"keep_ratio": -0.2},
        {"keep_ratio": 1.1},
        {"keep_ratio": float("nan")},
        {"min_weight": -0.01},
        {"min_weight": 1.01},
        {"min_weight": float("inf")},
        {"weighting": "linear"},
        {"temperature": 0.0},
        {"temperature": -1.0},
        {"temperature": float("nan")},
        {"ema_decay": -0.1},
        {"ema_decay": 1.0},
        {"ema_decay": 1.5},
        {"warmup_steps": -1},
        {"warmup_steps": True},
    ],
)
def test_selective_loss_config_rejects_invalid(bad_kwargs):
    with pytest.raises(ValueError):
        SelectiveLossConfig(**bad_kwargs)


def test_selective_loss_portable_off_passthrough():
    cfg = SelectiveLossConfig()
    assert cfg.mode == "off"
    ctrl = SelectiveLossController(cfg)
    ce = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    w, stats = ctrl.compute_weights(ce, step=0)
    assert w.dtype == np.float32
    assert w.shape == ce.shape
    np.testing.assert_array_equal(w, np.ones_like(ce))
    assert stats["selective_kept_frac"] == 1.0
    assert stats["selective_mean_weight"] == 1.0


def test_selective_loss_portable_rho1_requires_ref_and_masks_topk():
    cfg = SelectiveLossConfig(mode="rho1", keep_ratio=0.5, min_weight=0.0, weighting="hard")
    ctrl = SelectiveLossController(cfg)
    train_ce = np.array([[1.0, 4.0, 2.0, 5.0]], dtype=np.float32)
    ref_ce = np.array([[0.9, 1.0, 1.8, 1.0]], dtype=np.float32)
    # excess = [0.1, 3.0, 0.2, 4.0] -> top 50% are indices 3 and 1.

    with pytest.raises(ValueError, match="requires ref_ce"):
        ctrl.compute_weights(train_ce, step=0)

    with pytest.raises(ValueError, match="does not match"):
        ctrl.compute_weights(train_ce, ref_ce=ref_ce[:, :2], step=0)

    w, stats = ctrl.compute_weights(train_ce, ref_ce=ref_ce, step=0)
    np.testing.assert_array_equal(w, np.array([[0.0, 1.0, 0.0, 1.0]], dtype=np.float32))
    assert stats["selective_kept_frac"] == pytest.approx(0.5)
    assert stats["selective_mean_weight"] == pytest.approx(0.5)


def test_selective_loss_portable_rho1_min_weight_and_soft():
    cfg = SelectiveLossConfig(
        mode="rho1", keep_ratio=0.5, min_weight=0.2, weighting="soft", temperature=1.0
    )
    ctrl = SelectiveLossController(cfg)
    train_ce = np.array([[1.0, 5.0, 3.0, 2.0]], dtype=np.float32)
    ref_ce = np.array([[3.0, 1.0, 3.0, 2.0]], dtype=np.float32)
    # excess = [-2.0, +4.0, 0.0, 0.0]
    w, stats = ctrl.compute_weights(train_ce, ref_ce=ref_ce, step=0)
    assert w.shape == (1, 4)
    assert np.all(w >= 0.2) and np.all(w <= 1.0)
    assert w[0, 1] > w[0, 2] > w[0, 0]
    assert np.isclose(w[0, 2], 0.2 + 0.8 * 0.5, atol=1e-6)
    assert stats["selective_mean_weight"] == pytest.approx(float(np.mean(w)))


def test_selective_loss_portable_eslm_online_ema_and_warmup():
    cfg = SelectiveLossConfig(
        mode="eslm", keep_ratio=0.5, min_weight=0.0, weighting="hard", ema_decay=0.5, warmup_steps=1
    )
    ctrl = SelectiveLossController(cfg)
    batch0 = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)  # mean 2.5
    batch1 = np.array([[0.5, 5.0, 1.0, 6.0]], dtype=np.float32)  # mean 3.125

    # Step 0 is in warmup: all weights 1.0, but EMA still initializes to 2.5.
    w0, s0 = ctrl.compute_weights(batch0, step=0)
    np.testing.assert_array_equal(w0, np.ones_like(batch0))
    assert s0["selective_warmup_active"] is True
    assert ctrl.ema_loss == pytest.approx(2.5)
    assert ctrl.num_updates == 1

    # Step 1 is active: top 2 excess tokens over EMA=2.5 are indices 3 (6.0) and 1 (5.0).
    w1, s1 = ctrl.compute_weights(batch1, step=1)
    np.testing.assert_array_equal(w1, np.array([[0.0, 1.0, 0.0, 1.0]], dtype=np.float32))
    assert s1["selective_kept_frac"] == pytest.approx(0.5)
    assert ctrl.ema_loss == pytest.approx(0.5 * 2.5 + 0.5 * 3.125)
    assert ctrl.num_updates == 2


def test_selective_loss_portable_eslm_guarantees_at_least_one_token_and_handles_nonfinite():
    cfg = SelectiveLossConfig(mode="eslm", keep_ratio=0.01, min_weight=0.0, weighting="hard")
    ctrl = SelectiveLossController(cfg)
    ce = np.array([[np.nan, 2.0, np.inf, 1.0]], dtype=np.float32)
    w, _ = ctrl.compute_weights(ce, step=0)
    assert np.isfinite(w).all()
    assert float(w.sum()) >= 1.0
    # Index 1 (2.0) is the highest finite CE.
    assert w[0, 1] == 1.0


def test_selective_loss_state_dict_exact_json_roundtrip():
    cfg = SelectiveLossConfig(mode="eslm", keep_ratio=0.5, ema_decay=0.9)
    rng = np.random.default_rng(7)
    batches = [rng.uniform(0.5, 5.0, size=(2, 8)).astype(np.float32) for _ in range(6)]

    # Uninterrupted run
    full = SelectiveLossController(cfg)
    full_weights = []
    for step, b in enumerate(batches):
        w, _ = full.compute_weights(b, step=step)
        full_weights.append(w)

    # Interrupted at step 3, serialized through JSON, and resumed
    part1 = SelectiveLossController(cfg)
    for step in range(3):
        part1.compute_weights(batches[step], step=step)
    blob = json.dumps(part1.state_dict())

    part2 = SelectiveLossController(cfg)
    part2.load_state_dict(json.loads(blob))
    for step in range(3, 6):
        w, _ = part2.compute_weights(batches[step], step=step)
        np.testing.assert_array_equal(w, full_weights[step])
    assert part2.state_dict() == full.state_dict()


# --------------------------------------------------------------------------- #
# 2. Backend eval_token_ce, 3-tuple weighted train_step, and exact resume
# --------------------------------------------------------------------------- #
def _available_backends() -> list[str]:
    out = []
    if HAVE_MLX:
        out.append("mlx")
    if HAVE_TORCH:
        out.append("cuda")
    return out


class _FixedBatchLoader:
    """Deterministic in-memory loader matching PackedLoader's interface for tests."""

    def __init__(self, tokens: np.ndarray, seq_len: int, batch_size: int):
        self.tokens = np.asarray(tokens, dtype=np.int32)
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.n_chunks = (len(self.tokens) - 1) // seq_len
        self.n_batches = max(1, self.n_chunks // batch_size)
        self.n_bytes = int(self.tokens.size)
        self.n_tokens = int(self.tokens.size)

    def __len__(self) -> int:
        return self.n_batches

    def epoch(self, reseed: int = 0, skip_batches: int = 0):
        rng = np.random.default_rng(reseed)
        order = rng.permutation(self.n_chunks)
        for bi in range(skip_batches, self.n_batches):
            idxs = order[bi * self.batch_size : (bi + 1) * self.batch_size]
            xs = np.stack([self.tokens[i * self.seq_len : (i + 1) * self.seq_len] for i in idxs])
            ys = np.stack([self.tokens[i * self.seq_len + 1 : (i + 1) * self.seq_len + 1] for i in idxs])
            yield xs, ys


@pytest.mark.skipif(not (HAVE_MLX or HAVE_TORCH), reason="no backend available")
@pytest.mark.parametrize("backend_name", _available_backends())
def test_eval_token_ce_matches_eval_batch_ce_and_clears_moe_stats(backend_name):
    import dataclasses
    from src.model.backend import get_backend
    from src.model.blocks import load_config

    backend = get_backend(backend_name)
    cfg = dataclasses.replace(
        load_config("config/toy.yaml"),
        n_layers=2,
        n_experts=4,
        top_k=2,
        moe_every=1,
        moe_d_ff=64,
    )
    cfg.validate()
    model = backend.model_cls(cfg)
    rng = np.random.default_rng(11)
    x = rng.integers(0, cfg.vocab_size, size=(2, 16), dtype=np.int32)
    y = rng.integers(0, cfg.vocab_size, size=(2, 16), dtype=np.int32)

    tok_ce = model.eval_token_ce(x, y)
    assert isinstance(tok_ce, np.ndarray)
    assert tok_ce.dtype == np.float32
    assert tok_ce.shape == (2, 16)
    assert np.isfinite(tok_ce).all()

    mean_ce = model.eval_batch_ce(x, y)
    assert float(tok_ce.mean()) == pytest.approx(mean_ce, rel=1e-4, abs=1e-5)

    # Calling eval_token_ce must not mutate MoE route_bias or leave stats/aux buffers populated.
    for layer in model.layers:
        moe_blk = getattr(layer, "moe", layer)
        if hasattr(moe_blk, "set_route_bias"):
            moe_blk.set_route_bias([0.1, -0.2, 0.05, 0.05])
    before_sd = {k: np.array(v, copy=True) for k, v in model._portable_state_dict().items()}
    _ = model.eval_token_ce(x, y)
    stats = model.pop_moe_routing_stats()
    assert all(float(np.sum(s["load"])) == 0.0 for s in stats)
    assert model.pop_moe_seq_aux_loss() is None
    after_sd = model._portable_state_dict()
    for k in before_sd:
        np.testing.assert_array_equal(after_sd[k], before_sd[k])


@pytest.mark.skipif(not (HAVE_MLX or HAVE_TORCH), reason="no backend available")
@pytest.mark.parametrize("backend_name", _available_backends())
def test_selective_loss_train_step_ones_matches_unweighted_and_zero_safe(backend_name, tmp_path):
    from src.model.backend import get_backend
    from src.model.blocks import load_config

    backend = get_backend(backend_name)
    cfg = load_config("config/toy.yaml")
    m_base = backend.model_cls(cfg)
    ckpt = str(tmp_path / f"init_{backend_name}.safetensors")
    m_base.save(ckpt)

    m_ones = backend.model_cls(cfg)
    m_ones.load(ckpt)
    m_zero = backend.model_cls(cfg)
    m_zero.load(ckpt)

    opt_base = backend.make_optimizer(m_base, 1e-3)
    opt_ones = backend.make_optimizer(m_ones, 1e-3)
    opt_zero = backend.make_optimizer(m_zero, 1e-3)

    step_base = backend.make_train_step(m_base, opt_base, grad_clip=1.0)
    step_ones = backend.make_train_step(m_ones, opt_ones, grad_clip=1.0)
    step_zero = backend.make_train_step(m_zero, opt_zero, grad_clip=1.0)

    rng = np.random.default_rng(19)
    x = rng.integers(0, cfg.vocab_size, size=(2, 16), dtype=np.int32)
    y = rng.integers(0, cfg.vocab_size, size=(2, 16), dtype=np.int32)
    w_ones = np.ones_like(y, dtype=np.float32)
    w_zero = np.zeros_like(y, dtype=np.float32)

    out_base = step_base(m_base, [(x, y)], 1e-3)
    out_ones = step_ones(m_ones, [(x, y, w_ones)], 1e-3)
    out_zero = step_zero(m_zero, [(x, y, w_zero)], 1e-3)

    assert out_ones["loss"] == pytest.approx(out_base["loss"], rel=1e-5, abs=1e-6)
    assert out_ones["grad_norm"] == pytest.approx(out_base["grad_norm"], rel=1e-4, abs=1e-5)

    sd_base = m_base._portable_state_dict()
    sd_ones = m_ones._portable_state_dict()
    for k in sd_base:
        np.testing.assert_allclose(sd_ones[k], sd_base[k], rtol=1e-4, atol=1e-5)

    # Zero-weight batch must produce finite 0.0 loss and finite zero grad norm.
    assert np.isfinite(out_zero["loss"]) and out_zero["loss"] == pytest.approx(0.0, abs=1e-7)
    assert np.isfinite(out_zero["grad_norm"]) and out_zero["grad_norm"] == pytest.approx(0.0, abs=1e-7)


@pytest.mark.skipif(not (HAVE_MLX or HAVE_TORCH), reason="no backend available")
@pytest.mark.parametrize("backend_name", _available_backends())
@pytest.mark.parametrize("mode", ["off", "eslm", "rho1"])
def test_selective_loss_exact_checkpoint_resume(backend_name, mode, tmp_path):
    from src.model.backend import get_backend
    from src.model.blocks import load_config
    from src.train.checkpoint import CheckpointStore
    from src.train.loop import TrainConfig, train

    backend = get_backend(backend_name)
    cfg = load_config("config/toy.yaml")

    rng = np.random.default_rng(42)
    tokens = rng.integers(0, cfg.vocab_size, size=4096, dtype=np.int32)
    loader_full = _FixedBatchLoader(tokens, seq_len=16, batch_size=2)
    loader_p1 = _FixedBatchLoader(tokens, seq_len=16, batch_size=2)
    loader_p2 = _FixedBatchLoader(tokens, seq_len=16, batch_size=2)

    m_init = backend.model_cls(cfg)
    init_path = str(tmp_path / f"init_{backend_name}_{mode}.safetensors")
    m_init.save(init_path)

    ref_scorer = None
    if mode == "rho1":
        m_ref = backend.model_cls(cfg)
        m_ref.load(init_path)
        ref_scorer = lambda x, y: m_ref.eval_token_ce(x, y)

    tcfg = TrainConfig(
        total_steps=6,
        base_lr=1e-3,
        warmup_steps=2,
        grad_accum=2,
        grad_clip=1.0,
        log_every=1,
        ckpt_every=3,
        seed=5,
        selective_loss_mode=mode,
        selective_loss_keep_ratio=0.5,
        selective_loss_ema_decay=0.8,
        # Resume at step 3 happens mid-warmup when warmup_steps=4 (eslm) or active (rho1).
        selective_loss_warmup_steps=4 if mode == "eslm" else (1 if mode == "rho1" else 0),
    )

    # Uninterrupted 6-step run
    m_full = backend.model_cls(cfg)
    m_full.load(init_path)
    opt_full = backend.make_optimizer(m_full, tcfg.base_lr)
    full_logs = []
    train(
        m_full,
        loader_full,
        tcfg,
        backend.make_train_step(m_full, opt_full, grad_clip=tcfg.grad_clip),
        logger=full_logs.append,
        ref_scorer=ref_scorer,
    )

    # Interrupted at step 3, resumed to step 6
    store = CheckpointStore(str(tmp_path / f"ckpt_{backend_name}_{mode}"))
    m_part = backend.model_cls(cfg)
    m_part.load(init_path)
    opt_part = backend.make_optimizer(m_part, tcfg.base_lr)

    def _on_ckpt(step, data_state):
        if mode == "off":
            assert "selective_loss_state" not in data_state
        else:
            assert "selective_loss_state" in data_state
        store.save(
            step=step,
            loss_scale_state=None,
            weights_serializer=m_part.save,
            optimizer_serializer=lambda p: backend.save_optimizer(opt_part, p),
            data_state=data_state,
        )

    part1_cfg = TrainConfig(**{**tcfg.__dict__, "total_steps": 3})
    part1_logs = []
    train(
        m_part,
        loader_p1,
        part1_cfg,
        backend.make_train_step(m_part, opt_part, grad_clip=tcfg.grad_clip),
        logger=part1_logs.append,
        on_checkpoint=_on_ckpt,
        ref_scorer=ref_scorer,
    )

    m_res = backend.model_cls(cfg)
    opt_res = backend.make_optimizer(m_res, tcfg.base_lr)
    meta = store.load(
        weights_deserializer=m_res.load,
        optimizer_deserializer=lambda p: backend.load_optimizer(opt_res, p),
    )
    part2_logs = []
    train(
        m_res,
        loader_p2,
        tcfg,
        backend.make_train_step(m_res, opt_res, grad_clip=tcfg.grad_clip),
        logger=part2_logs.append,
        start_step=meta["step"],
        start_data_state=meta["data_state"],
        ref_scorer=ref_scorer,
    )

    resumed_losses = [r["loss"] for r in part1_logs + part2_logs]
    full_losses = [r["loss"] for r in full_logs]
    np.testing.assert_allclose(resumed_losses, full_losses, rtol=1e-5, atol=1e-6)

    sd_full = m_full._portable_state_dict()
    sd_res = m_res._portable_state_dict()
    for k in sd_full:
        np.testing.assert_allclose(sd_res[k], sd_full[k], rtol=1e-5, atol=1e-6)


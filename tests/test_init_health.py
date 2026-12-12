"""Stage 2 initialization health, overfit-one-batch, and coord-check tests (#483).

Structure:
  1. Portable harness self-tests (`*harness*`) — pure numpy/stdlib, run in `ci.yml: portable`.
  2. Cross-backend (CPU torch + MLX) step-0 init health & CUDA `dt_bias` checks (`*step0*`, `*dt_bias*`).
  3. Fast deterministic overfit-one-batch gate across all 6 active architecture toggles (`*overfit*`).
  4. End-to-end `scripts/coord_check.py` width-sweep, Wortsman LR-sweep, and CLI tests (`*coord_check*`).
"""

from __future__ import annotations

import importlib.util
import json
import math

import numpy as np
import pytest

from scripts import coord_check
from src.conformance.init_health import (
    check_activation_rms,
    check_dt_bias_timescales,
    check_moe_router_entropy,
    check_step0_grads,
    check_step0_loss,
    compute_grad_spike_score,
    compute_moe_load_cv,
    format_lr_sweep_table,
    format_width_sweep_table,
)
from src.model.backend import get_backend
from src.model.blocks import MambaConfig, load_config

HAVE_TORCH = importlib.util.find_spec("torch") is not None
HAVE_MLX = importlib.util.find_spec("mlx") is not None


def _require_backend(name: str) -> None:
    if name == "cuda" and not HAVE_TORCH:
        pytest.skip("torch unavailable")
    if name == "mlx" and not HAVE_MLX:
        pytest.skip("mlx unavailable")


def _synthetic_batch(
    vocab_size: int, batch_size: int = 2, seq_len: int = 16, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    toks = rng.integers(0, vocab_size, size=(batch_size, seq_len + 1), dtype=np.int32)
    return toks[:, :-1].copy(), toks[:, 1:].copy()


# =============================================================================
# 1. Portable Harness Self-Tests (zero hardware backends required)
# =============================================================================


def test_harness_check_step0_loss():
    res = check_step0_loss(math.log(256) + 0.1, 256, context="unit")
    assert res["ok"] is True
    assert math.isclose(res["expected"], math.log(256), rel_tol=1e-9)

    with pytest.raises(AssertionError, match="non-finite"):
        check_step0_loss(float("nan"), 256)
    with pytest.raises(AssertionError, match="non-finite"):
        check_step0_loss(float("inf"), 256)
    with pytest.raises(AssertionError, match="deviates"):
        check_step0_loss(25.0, 256)
    with pytest.raises(AssertionError, match="vocab_size"):
        check_step0_loss(1.0, 1)


def test_harness_check_activation_rms():
    res = check_activation_rms({"embedding": 0.2, "layer_0": 0.5, "logits": 1.1})
    assert res["ok"] is True
    assert res["n_layers"] == 3

    with pytest.raises(AssertionError, match="VACUOUS"):
        check_activation_rms({})
    with pytest.raises(AssertionError, match="non-finite"):
        check_activation_rms({"embedding": 0.2, "layer_0": float("nan")})
    with pytest.raises(AssertionError, match="outside"):
        check_activation_rms({"embedding": 1e-6})
    with pytest.raises(AssertionError, match="outside"):
        check_activation_rms({"logits": 500.0})


def test_harness_check_step0_grads():
    grads = {
        "a": np.array([0.1, -0.2], dtype=np.float32),
        "b": np.array([0.3, 0.4], dtype=np.float32),
    }
    res = check_step0_grads(grads)
    assert res["ok"] is True
    assert res["n_nonzero"] == 2
    assert res["global_norm"] > 0.0

    with pytest.raises(AssertionError, match="VACUOUS"):
        check_step0_grads({})
    with pytest.raises(AssertionError, match="VACUOUS"):
        check_step0_grads({"a": np.zeros(4), "b": np.zeros(4)})
    with pytest.raises(AssertionError, match="non-finite"):
        check_step0_grads({"a": np.array([1.0, np.nan])})
    with pytest.raises(AssertionError, match="min_nonzero_fraction"):
        check_step0_grads(
            {"a": np.ones(2), "b": np.zeros(2), "c": np.zeros(2), "d": np.zeros(2)},
            min_nonzero_fraction=0.5,
        )


def test_harness_check_moe_router_entropy():
    max_ent = math.log(4)
    res = check_moe_router_entropy([0.98 * max_ent, 0.95 * max_ent], n_experts=4)
    assert res["ok"] is True
    assert res["n_layers"] == 2

    with pytest.raises(AssertionError, match="VACUOUS"):
        check_moe_router_entropy([], n_experts=4)
    with pytest.raises(AssertionError, match="n_experts"):
        check_moe_router_entropy([0.5], n_experts=1)
    with pytest.raises(AssertionError, match="None"):
        check_moe_router_entropy([None], n_experts=4)
    with pytest.raises(AssertionError, match="non-finite"):
        check_moe_router_entropy([float("nan")], n_experts=4)
    with pytest.raises(AssertionError, match="FAILED"):
        check_moe_router_entropy([0.1], n_experts=4, min_ratio=0.75)
    with pytest.raises(AssertionError, match="FAILED"):
        check_moe_router_entropy([max_ent + 0.5], n_experts=4)


def test_harness_check_dt_bias_timescales():
    rng = np.random.default_rng(0)
    dt = np.exp(rng.uniform(math.log(1e-3), math.log(1e-1), size=(8,)))
    bias = dt + np.log(-np.expm1(-dt))
    res = check_dt_bias_timescales(
        bias, n_heads=8, dt_min=1e-3, dt_max=1e-1, dt_init_floor=1e-4
    )
    assert res["ok"] is True
    assert res["max_inv_softplus_err"] < 1e-4

    with pytest.raises(AssertionError, match="shape mismatch"):
        check_dt_bias_timescales(
            bias[:4], n_heads=8, dt_min=1e-3, dt_max=1e-1, dt_init_floor=1e-4
        )
    with pytest.raises(AssertionError, match="non-finite"):
        bad = bias.copy()
        bad[0] = np.nan
        check_dt_bias_timescales(
            bad, n_heads=8, dt_min=1e-3, dt_max=1e-1, dt_init_floor=1e-4
        )
    with pytest.raises(AssertionError, match="dt_max"):
        too_large = np.full((8,), 5.0)  # softplus(5) ~ 5.0 >> 0.1
        check_dt_bias_timescales(
            too_large, n_heads=8, dt_min=1e-3, dt_max=1e-1, dt_init_floor=1e-4
        )


def test_harness_spike_score_and_moe_load_cv():
    assert math.isclose(compute_grad_spike_score([1.0, 2.0, 1.0, 10.0]), 10.0 / 1.5)
    assert compute_grad_spike_score([]) == 0.0
    assert compute_grad_spike_score([0.0, 0.0]) == 0.0
    assert math.isinf(compute_grad_spike_score([1.0, float("nan")]))
    assert math.isinf(compute_grad_spike_score([1.0, float("inf")]))

    # BLIND guard: empty or zero-load returns None, never 0.0.
    assert compute_moe_load_cv([]) is None
    assert compute_moe_load_cv([[0.0, 0.0, 0.0, 0.0]]) is None
    assert compute_moe_load_cv([[10.0, 10.0, 10.0, 10.0]]) == 0.0
    imbalanced = compute_moe_load_cv([[10.0, 10.0], [40.0, 0.0]])
    assert imbalanced is not None and math.isclose(imbalanced, 1.0)
    assert math.isinf(compute_moe_load_cv([[1.0, float("nan")]]))


def test_harness_ascii_table_formatters():
    assert "no width sweep" in format_width_sweep_table([])
    assert "no LR sweep" in format_lr_sweep_table([])

    w_table = format_width_sweep_table([
        {
            "width": 32,
            "step0_loss": 5.55,
            "final_loss": 4.21,
            "layer_rms": {"embedding": 0.18, "layer_0": 0.25, "logits": 1.01},
        }
    ])
    assert "width" in w_table and "embedding" in w_table and "32" in w_table

    lr_table = format_lr_sweep_table([
        {
            "lr": 1e-3,
            "step0_loss": 5.55,
            "final_loss": 3.80,
            "diverged": False,
            "max_qk_logit": 1.45,
            "grad_spike_score": 1.20,
            "moe_load_cv": None,
        },
        {
            "lr": 1.0,
            "step0_loss": 5.55,
            "final_loss": float("nan"),
            "diverged": True,
            "max_qk_logit": None,
            "grad_spike_score": float("inf"),
            "moe_load_cv": 0.35,
        },
    ])
    assert "DIVERGED" in lr_table
    assert "N/A" in lr_table
    assert "1.00e-03" in lr_table


# =============================================================================
# 2. Cross-Backend Step-0 Init Health & CUDA dt_bias Validation
# =============================================================================


def _compute_step0_loss_and_grads(
    model, inp: np.ndarray, tgt: np.ndarray, backend_name: str
) -> tuple[float, dict[str, np.ndarray]]:
    if backend_name == "cuda":
        import torch
        import torch.nn.functional as F

        model.zero_grad(set_to_none=True)
        logits = model.forward(inp)
        t = torch.as_tensor(tgt, dtype=torch.long, device=logits.device)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), t.reshape(-1))
        loss.backward()
        grads = {
            name: (
                p.grad.detach().cpu().numpy()
                if p.grad is not None
                else np.zeros_like(p.detach().cpu().numpy())
            )
            for name, p in model.named_parameters()
            if p.requires_grad
        }
        return float(loss.detach().item()), grads

    if backend_name == "mlx":
        import mlx.core as mx
        import mlx.nn as nn
        from mlx.utils import tree_flatten

        def loss_fn(m):
            logits = m.forward(inp)
            V = logits.shape[-1]
            t = mx.array(tgt).reshape(-1).astype(mx.int32)
            return nn.losses.cross_entropy(
                logits.reshape(-1, V).astype(mx.float32), t, reduction="mean"
            )

        loss, grads_tree = nn.value_and_grad(model, loss_fn)(model)
        mx.eval(loss, grads_tree)
        grads = {k: np.array(v) for k, v in tree_flatten(grads_tree)}
        return float(loss.item()), grads

    raise ValueError(f"unsupported backend {backend_name!r}")


@pytest.mark.parametrize("backend_name", ["cuda", "mlx"])
@pytest.mark.parametrize("cfg_path", ["config/toy.yaml", "config/toy-hybrid.yaml"])
def test_step0_loss_activation_rms_and_grads(backend_name: str, cfg_path: str):
    _require_backend(backend_name)
    cfg = load_config(cfg_path)
    backend = get_backend(backend_name)
    backend.seed(0)
    model = backend.model_cls(cfg)
    inp, tgt = _synthetic_batch(cfg.vocab_size, batch_size=2, seq_len=16, seed=0)

    layer_rms = coord_check.collect_layer_activation_rms(model, inp, backend_name)
    check_activation_rms(layer_rms, min_rms=1e-3, max_rms=1e2, context=f"{backend_name}:{cfg_path}")

    loss0, grads = _compute_step0_loss_and_grads(model, inp, tgt, backend_name)
    # Shallow 2-layer tied-embedding models (toy.yaml) carry an ~O(1) self-dot-product
    # offset through norm_f (up to ~sqrt(d_model) ~ 8.0 vs ln(256) = 5.55); deeper/hybrid
    # configs stay within the tight default band.
    rtol = 0.5 if cfg.n_layers <= 2 and cfg.tie_embeddings else 0.25
    check_step0_loss(loss0, cfg.vocab_size, rtol=rtol, context=f"{backend_name}:{cfg_path}")
    check_step0_grads(grads, min_nonzero_fraction=0.5, context=f"{backend_name}:{cfg_path}")


@pytest.mark.parametrize("backend_name", ["cuda", "mlx"])
def test_step0_moe_router_entropy(backend_name: str):
    _require_backend(backend_name)
    cfg = load_config("config/toy-moe.yaml")
    backend = get_backend(backend_name)
    backend.seed(0)
    model = backend.model_cls(cfg)
    inp, _ = _synthetic_batch(cfg.vocab_size, batch_size=4, seq_len=16, seed=0)

    model.set_moe_load_counting(True)
    try:
        out = model.forward(inp)
        if backend_name == "mlx":
            import mlx.core as mx
            mx.eval(out)
        stats = model.pop_moe_routing_stats()
    finally:
        model.set_moe_load_counting(False)

    assert len(stats) == cfg.n_moe_layers
    entropies = [s["entropy"] for s in stats]
    check_moe_router_entropy(entropies, cfg.n_experts, min_ratio=0.75, context=backend_name)


@pytest.mark.parametrize("backend_name", ["cuda", "mlx"])
@pytest.mark.parametrize("use_mla", [False, True])
def test_step0_qk_max_logits_tracking(backend_name: str, use_mla: bool):
    _require_backend(backend_name)
    cfg = MambaConfig(
        d_model=32,
        n_layers=2,
        d_state=8,
        expand=2,
        head_dim=16,
        vocab_size=64,
        seq_len=16,
        precision="fp32",
        attn_every=2,
        n_attn_heads=2,
        use_mla=use_mla,
        mla_latent_dim=16 if use_mla else None,
        mla_rope_dim=8 if use_mla else None,
    )
    cfg.validate()
    backend = get_backend(backend_name)
    backend.seed(0)
    model = backend.model_cls(cfg)
    inp, _ = _synthetic_batch(cfg.vocab_size, batch_size=2, seq_len=16, seed=0)

    # Off by default -> zero recorded logits.
    out = model.forward(inp)
    if backend_name == "mlx":
        import mlx.core as mx
        mx.eval(out)
    assert all(v is None for v in model.pop_attention_max_logits())

    # Enabled -> finite per-head max logits of shape (n_attn_heads,), then cleared on pop.
    model.set_qk_clip_tracking(True)
    try:
        out = model.forward(inp)
        if backend_name == "mlx":
            import mlx.core as mx
            mx.eval(out)
        popped = model.pop_attention_max_logits()
    finally:
        model.set_qk_clip_tracking(False)

    assert len(popped) == cfg.n_attention_layers == 1
    assert popped[0] is not None
    arr = np.asarray(backend.to_numpy(popped[0]), dtype=np.float64)
    assert arr.shape == (cfg.n_attn_heads_resolved,)
    assert np.all(np.isfinite(arr))
    assert all(v is None for v in model.pop_attention_max_logits())

    if backend_name == "mlx":
        # Even when qk_clip_threshold is configured, MLX tracking must remain strictly
        # opt-in via set_qk_clip_tracking(True) so unpopped lazy graphs cannot accumulate.
        cfg_clip = MambaConfig(
            d_model=32,
            n_layers=2,
            d_state=8,
            expand=2,
            head_dim=16,
            vocab_size=64,
            seq_len=16,
            precision="fp32",
            attn_every=2,
            n_attn_heads=2,
            use_mla=use_mla,
            mla_latent_dim=16 if use_mla else None,
            mla_rope_dim=8 if use_mla else None,
            qk_clip_threshold=100.0,
        )
        cfg_clip.validate()
        model_clip = backend.model_cls(cfg_clip)
        assert all(not blk._track_qk_max for blk in model_clip.attention_blocks())


def test_cuda_dt_bias_timescales_and_long_range_memory():
    _require_backend("cuda")
    import torch
    from src.model.cuda_backend import SelectiveSSM

    cfg = load_config("config/toy.yaml")
    torch.manual_seed(0)
    ssm = SelectiveSSM(cfg)
    bias = ssm.dt_proj.bias.detach().cpu().numpy()
    check_dt_bias_timescales(
        bias,
        n_heads=cfg.n_heads,
        dt_min=cfg.dt_min,
        dt_max=cfg.dt_max,
        dt_init_floor=cfg.dt_init_floor,
        context="cuda_SelectiveSSM",
    )

    # Load-bearing long-range memory probe (mirrors tests/test_dt_bias.py).
    # Average over 3 deterministic seeds so an individual 8-head random draw cannot
    # flake around the 1e-3 floor while still proving the load-bearing gap.
    def _memory_influence(seed: int, bias_const=None) -> float:
        L, di = cfg.seq_len, cfg.d_inner
        torch.manual_seed(seed)
        mod = SelectiveSSM(cfg)
        if bias_const is not None:
            with torch.no_grad():
                mod.dt_proj.bias.fill_(float(bias_const))
        rng = np.random.default_rng(1)
        query = rng.standard_normal((di,)).astype(np.float32)
        v0 = rng.standard_normal((di,)).astype(np.float32)
        xa = np.zeros((1, L, di), np.float32)
        xa[0, -1] = query
        xa[0, 0] = v0
        xb = np.zeros((1, L, di), np.float32)
        xb[0, -1] = query
        with torch.no_grad():
            ya = mod.parallel(torch.from_numpy(xa)).cpu().numpy()
            yb = mod.parallel(torch.from_numpy(xb)).cpu().numpy()
        return float(np.linalg.norm(ya[0, -1] - yb[0, -1]))

    proper = float(np.mean([_memory_influence(s, bias_const=None) for s in (0, 1, 2)]))
    constant = float(np.mean([_memory_influence(s, bias_const=-3.0) for s in (0, 1, 2)]))
    assert proper > 1e-3, f"proper CUDA dt_bias init lost long-range signal: {proper:.3e}"
    assert proper > 5.0 * constant, (
        f"log-uniform CUDA dt_bias ({proper:.3e}) failed to beat constant baseline ({constant:.3e})"
    )


# =============================================================================
# 3. Fast Overfit-One-Batch Gate Across All Active Architecture Toggles
# =============================================================================


def _overfit_config(toggle: str) -> MambaConfig:
    base = dict(
        d_model=32,
        n_layers=2,
        d_state=8,
        expand=2,
        head_dim=16,
        vocab_size=64,
        seq_len=16,
        precision="fp32",
    )
    if toggle == "mamba2":
        pass
    elif toggle == "gdn2":
        base.update(recurrent_mixer="gdn2", gdn_head_dim=16, gdn_n_heads=2)
    elif toggle == "use_mla":
        base.update(
            attn_every=2,
            n_attn_heads=2,
            use_mla=True,
            mla_latent_dim=16,
            mla_rope_dim=8,
        )
    elif toggle == "moe_every":
        base.update(moe_every=2, n_experts=4, top_k=2)
    elif toggle == "use_engram":
        base.update(
            use_engram=True,
            engram_layers=[0],
            engram_orders=[2, 3],
            engram_n_heads=2,
            engram_head_dim=8,
            engram_table_size=127,
        )
    elif toggle == "mtp_depth":
        base.update(mtp_depth=2, mtp_loss_weight=0.3)
    else:
        raise ValueError(f"unknown toggle {toggle!r}")
    cfg = MambaConfig(**base)
    cfg.validate()
    return cfg


@pytest.mark.parametrize("backend_name", ["cuda", "mlx"])
@pytest.mark.parametrize(
    "toggle", ["mamba2", "gdn2", "use_mla", "moe_every", "use_engram", "mtp_depth"]
)
def test_overfit_one_batch_toggle(backend_name: str, toggle: str):
    _require_backend(backend_name)
    cfg = _overfit_config(toggle)
    backend = get_backend(backend_name)
    backend.seed(0)
    model = backend.model_cls(cfg)
    inp, tgt = _synthetic_batch(cfg.vocab_size, batch_size=2, seq_len=cfg.seq_len, seed=0)

    lr = 1e-2
    opt = backend.make_optimizer(model, lr)
    train_step = backend.make_train_step(model, opt, grad_clip=1.0, scaler=None)

    losses: list[float] = []
    for _ in range(30):
        res = train_step(model, [(inp, tgt)], lr)
        loss = float(res["loss"])
        assert math.isfinite(loss), f"[{backend_name}:{toggle}] non-finite loss {loss}"
        losses.append(loss)

    assert losses[-1] < 0.5 * losses[0], (
        f"[{backend_name}:{toggle}] failed to overfit single batch: "
        f"step0={losses[0]:.4f} -> final={losses[-1]:.4f}"
    )


# =============================================================================
# 4. End-to-End scripts/coord_check.py Tests
# =============================================================================


def test_coord_check_scale_config_width_portable():
    configs = [
        load_config("config/toy.yaml"),
        load_config("config/toy-hybrid.yaml"),
        load_config("config/toy-moe.yaml"),
        _overfit_config("gdn2"),
        _overfit_config("use_mla"),
    ]
    for cfg in configs:
        for w in (32, 48, 64, 128):
            scaled = coord_check.scale_config_width(cfg, w)
            assert scaled.d_model == w
            scaled.validate()


def test_coord_check_extract_qk_logit_and_json_sanitize_portable():
    class _DummyModel:
        def pop_attention_max_logits(self):
            return [None]

    assert coord_check._extract_max_qk_logit(
        _DummyModel(), {"qk_clip_max_logit": 42.5}, backend=None
    ) == pytest.approx(42.5)
    assert coord_check._extract_max_qk_logit(
        _DummyModel(), {"qk_max_logit": 12.25}, backend=None
    ) == pytest.approx(12.25)
    assert coord_check._extract_max_qk_logit(
        _DummyModel(), {"qk_clip_max_logit": 10.0, "qk_max_logit": 25.0}, backend=None
    ) == pytest.approx(25.0)

    sanitized = coord_check._sanitize_json({
        "lr_sweep": [
            {
                "lr": 1.0,
                "final_loss": float("nan"),
                "grad_spike_score": float("inf"),
                "neg_inf": float("-inf"),
                "finite": 1.5,
            }
        ]
    })
    encoded = json.dumps(sanitized, allow_nan=False)
    decoded = json.loads(encoded)
    row = decoded["lr_sweep"][0]
    assert row["final_loss"] is None
    assert row["grad_spike_score"] is None
    assert row["neg_inf"] is None
    assert row["finite"] == 1.5


def test_coord_check_lr_sweep_cuda_with_qk_clip_threshold():
    _require_backend("cuda")
    cfg = load_config("config/toy-hybrid.yaml")
    cfg.qk_clip_threshold = 100.0
    cfg.validate()
    rows = coord_check.run_lr_sweep(
        cfg,
        backend_name="cuda",
        lrs=(1e-3,),
        steps=2,
        batch_size=2,
        seq_len=16,
        seed=0,
    )
    assert len(rows) == 1
    assert not rows[0]["diverged"]
    assert rows[0]["max_qk_logit"] is not None and math.isfinite(rows[0]["max_qk_logit"])


@pytest.mark.parametrize("backend_name", ["cuda", "mlx"])
def test_coord_check_width_sweep(backend_name: str):
    _require_backend(backend_name)
    cfg = load_config("config/toy-hybrid.yaml")
    rows = coord_check.run_width_sweep(
        cfg,
        backend_name=backend_name,
        widths=(32, 64),
        steps=2,
        batch_size=2,
        seq_len=16,
        seed=0,
    )
    assert [r["width"] for r in rows] == [32, 64]
    expected_keys = {"embedding", "layer_0", "layer_1", "layer_2", "layer_3", "norm_f", "logits"}
    for r in rows:
        assert not r["diverged"]
        assert math.isfinite(r["step0_loss"]) and math.isfinite(r["final_loss"])
        assert set(r["layer_rms"].keys()) == expected_keys
        check_activation_rms(r["layer_rms"], min_rms=1e-4, max_rms=1e2)


@pytest.mark.parametrize("backend_name", ["cuda", "mlx"])
def test_coord_check_lr_sweep_hybrid_and_moe(backend_name: str):
    _require_backend(backend_name)

    hybrid_cfg = load_config("config/toy-hybrid.yaml")
    hybrid_rows = coord_check.run_lr_sweep(
        hybrid_cfg,
        backend_name=backend_name,
        lrs=(1e-4, 1e-3),
        steps=3,
        batch_size=2,
        seq_len=16,
        seed=0,
    )
    assert len(hybrid_rows) == 2
    for r in hybrid_rows:
        assert not r["diverged"]
        assert r["max_qk_logit"] is not None and math.isfinite(r["max_qk_logit"])
        assert math.isfinite(r["grad_spike_score"]) and r["grad_spike_score"] >= 1.0
        assert r["moe_load_cv"] is None

    moe_cfg = load_config("config/toy-moe.yaml")
    moe_rows = coord_check.run_lr_sweep(
        moe_cfg,
        backend_name=backend_name,
        lrs=(1e-4, 1e-3),
        steps=3,
        batch_size=2,
        seq_len=16,
        seed=0,
    )
    assert len(moe_rows) == 2
    for r in moe_rows:
        assert not r["diverged"]
        assert r["max_qk_logit"] is None
        assert math.isfinite(r["grad_spike_score"]) and r["grad_spike_score"] >= 1.0
        assert r["moe_load_cv"] is not None and math.isfinite(r["moe_load_cv"])


@pytest.mark.parametrize("backend_name", ["cuda", "mlx"])
def test_coord_check_cli_json_out(backend_name: str, tmp_path, capsys):
    _require_backend(backend_name)
    out_file = tmp_path / f"coord_{backend_name}.json"
    rc = coord_check.main([
        "--config", "config/toy-hybrid.yaml",
        "--backend", backend_name,
        "--mode", "all",
        "--widths", "32,64",
        "--lrs", "1e-4,1e-3",
        "--steps", "2",
        "--seq-len", "16",
        "--json-out", str(out_file),
    ])
    assert rc == 0
    captured = capsys.readouterr().out
    assert "Width-Sweep Coordinate Check" in captured
    assert "Wortsman LR-Sensitivity Sweep" in captured

    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["backend"] == backend_name
    assert len(payload["width_sweep"]) == 2
    assert len(payload["lr_sweep"]) == 2

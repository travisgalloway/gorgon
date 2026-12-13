"""Unit tests for portable annealing checkpoint souping (src/train/checkpoint_soup.py, #490)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict

import numpy as np
import pytest

from src.data.r2_sync import sha256_file
from src.model.blocks import MambaConfig
from src.train.checkpoint import load_weights_dict, save_weights
from src.train.checkpoint_soup import (
    average_weight_dicts,
    soup_checkpoints,
    validate_soup_weights,
    verify_soup_val_loss,
)


def _tiny_cfg(**overrides) -> MambaConfig:
    params = dict(
        d_model=16,
        n_layers=2,
        d_state=8,
        expand=2,
        d_conv=2,
        head_dim=8,
        vocab_size=32,
        seq_len=16,
        tie_embeddings=True,
    )
    params.update(overrides)
    cfg = MambaConfig(**params)
    cfg.validate()
    return cfg


def _make_ckpt(path: Path, cfg: MambaConfig, seed: int) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    weights = {
        "embed.weight": rng.standard_normal((cfg.vocab_size, cfg.d_model)).astype(np.float32),
        "proj.weight": rng.standard_normal((cfg.d_model, cfg.d_model)).astype(np.float16),
        "norm.weight": (1.0 + 0.05 * rng.standard_normal((cfg.d_model,))).astype(np.float32),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    save_weights(weights, str(path), config=cfg)
    return weights


class _FakeTinyModel:
    """Pure-numpy model double implementing the portable load + forward contract."""

    def __init__(self, cfg: MambaConfig) -> None:
        self.cfg = cfg
        self.state = {
            "embed.weight": np.zeros((cfg.vocab_size, cfg.d_model), dtype=np.float32),
            "proj.weight": np.zeros((cfg.d_model, cfg.d_model), dtype=np.float16),
            "norm.weight": np.ones((cfg.d_model,), dtype=np.float32),
        }

    def _portable_state_dict(self) -> Dict[str, np.ndarray]:
        return self.state

    def _load_portable(self, weights: Dict[str, np.ndarray]) -> None:
        self.state = {k: np.asarray(v) for k, v in weights.items()}

    def forward(self, tokens: np.ndarray) -> np.ndarray:
        tok = np.asarray(tokens, dtype=np.int64)
        emb = self.state["embed.weight"][tok]                              # (B, T, D)
        proj = self.state["proj.weight"].astype(np.float32)                # (D, D)
        h = (emb @ proj) * self.state["norm.weight"].astype(np.float32)    # (B, T, D)
        return h @ self.state["embed.weight"].T                            # (B, T, V)


def test_uniform_and_weighted_three_checkpoint_soup_exact_fp32_and_dtypes(tmp_path):
    cfg = _tiny_cfg()
    w1 = _make_ckpt(tmp_path / "c1" / "weights.safetensors", cfg, seed=1)
    w2 = _make_ckpt(tmp_path / "c2" / "weights.safetensors", cfg, seed=2)
    w3 = _make_ckpt(tmp_path / "c3" / "weights.safetensors", cfg, seed=3)

    # 1. Uniform soup across 3 checkpoints
    out_uniform = tmp_path / "soup_uniform"
    m_uniform = soup_checkpoints(
        [tmp_path / "c1", tmp_path / "c2", tmp_path / "c3"],
        out_uniform,
        verify_backends=(),
    )
    assert m_uniform["n_sources"] == 3
    assert (out_uniform / "weights.safetensors").is_file()
    assert (out_uniform / "weights.safetensors.config.json").is_file()
    assert (out_uniform / "soup_manifest.json").is_file()
    assert m_uniform["weights_sha256"] == sha256_file(out_uniform / "weights.safetensors")
    assert m_uniform["config_sha256"] == sha256_file(out_uniform / "weights.safetensors.config.json")

    loaded_u = load_weights_dict(str(out_uniform / "weights.safetensors"))
    for k in w1:
        expected = (
            (w1[k].astype(np.float32) + w2[k].astype(np.float32) + w3[k].astype(np.float32))
            / np.float32(3.0)
        ).astype(w1[k].dtype)
        assert loaded_u[k].dtype == w1[k].dtype
        np.testing.assert_allclose(loaded_u[k], expected, rtol=1e-6, atol=1e-6)

    # 2. Custom weighted soup summing to 1.0
    out_weighted = tmp_path / "soup_weighted"
    weights = [0.5, 0.3, 0.2]
    m_weighted = soup_checkpoints(
        [
            tmp_path / "c1" / "weights.safetensors",
            tmp_path / "c2" / "weights.safetensors",
            tmp_path / "c3" / "weights.safetensors",
        ],
        out_weighted,
        weights=weights,
        verify_backends=(),
    )
    assert [s["weight"] for s in m_weighted["sources"]] == pytest.approx(weights)
    loaded_w = load_weights_dict(str(out_weighted / "weights.safetensors"))
    for k in w1:
        expected = (
            0.5 * w1[k].astype(np.float64)
            + 0.3 * w2[k].astype(np.float64)
            + 0.2 * w3[k].astype(np.float64)
        ).astype(np.float32).astype(w1[k].dtype)
        assert loaded_w[k].dtype == w1[k].dtype
        np.testing.assert_allclose(loaded_w[k], expected, rtol=1e-6, atol=1e-6)


def test_soup_validation_errors_write_no_partial_output(tmp_path):
    cfg = _tiny_cfg()
    c1 = tmp_path / "c1" / "weights.safetensors"
    c2 = tmp_path / "c2" / "weights.safetensors"
    _make_ckpt(c1, cfg, seed=10)
    _make_ckpt(c2, cfg, seed=11)

    # Fewer than 2 checkpoints
    out_err = tmp_path / "out_err"
    with pytest.raises(ValueError, match="at least 2 sources"):
        soup_checkpoints([c1], out_err, verify_backends=())
    assert not out_err.exists()

    # Non-positive or unnormalized weights
    with pytest.raises(ValueError, match="finite and > 0"):
        validate_soup_weights(2, [1.0, 0.0])
    with pytest.raises(ValueError, match="sum to 1.0"):
        validate_soup_weights(2, [0.5, 0.2])

    # Mismatched keys
    bad_keys = tmp_path / "bad_keys" / "weights.safetensors"
    bad_keys.parent.mkdir(parents=True, exist_ok=True)
    save_weights({"embed.weight": np.zeros((cfg.vocab_size, cfg.d_model), dtype=np.float32)}, str(bad_keys), config=cfg)
    with pytest.raises(ValueError):
        soup_checkpoints([c1, bad_keys], out_err, verify_backends=())
    assert not out_err.exists()

    # Mismatched shapes
    bad_shape = tmp_path / "bad_shape" / "weights.safetensors"
    bad_shape.parent.mkdir(parents=True, exist_ok=True)
    save_weights(
        {
            "embed.weight": np.zeros((cfg.vocab_size, cfg.d_model + 4), dtype=np.float32),
            "proj.weight": np.zeros((cfg.d_model, cfg.d_model), dtype=np.float16),
            "norm.weight": np.ones((cfg.d_model,), dtype=np.float32),
        },
        str(bad_shape),
        config=cfg,
    )
    with pytest.raises(ValueError):
        soup_checkpoints([c1, bad_shape], out_err, verify_backends=())
    assert not out_err.exists()

    # Mismatched dtypes
    bad_dtype = tmp_path / "bad_dtype" / "weights.safetensors"
    bad_dtype.parent.mkdir(parents=True, exist_ok=True)
    save_weights(
        {
            "embed.weight": np.zeros((cfg.vocab_size, cfg.d_model), dtype=np.float16),
            "proj.weight": np.zeros((cfg.d_model, cfg.d_model), dtype=np.float16),
            "norm.weight": np.ones((cfg.d_model,), dtype=np.float32),
        },
        str(bad_dtype),
        config=cfg,
    )
    with pytest.raises(ValueError, match="dtype mismatch"):
        soup_checkpoints([c1, bad_dtype], out_err, verify_backends=())
    assert not out_err.exists()

    # NaN tensor
    nan_ckpt = tmp_path / "nan" / "weights.safetensors"
    nan_ckpt.parent.mkdir(parents=True, exist_ok=True)
    nan_w = _make_ckpt(nan_ckpt, cfg, seed=12)
    nan_w["embed.weight"][0, 0] = np.nan
    save_weights(nan_w, str(nan_ckpt), config=cfg)
    with pytest.raises(ValueError, match="Non-finite"):
        soup_checkpoints([c1, nan_ckpt], out_err, verify_backends=())
    assert not out_err.exists()

    # Inf tensor
    inf_ckpt = tmp_path / "inf" / "weights.safetensors"
    inf_ckpt.parent.mkdir(parents=True, exist_ok=True)
    inf_w = _make_ckpt(inf_ckpt, cfg, seed=14)
    inf_w["embed.weight"][0, 0] = np.inf
    save_weights(inf_w, str(inf_ckpt), config=cfg)
    with pytest.raises(ValueError, match="Non-finite"):
        soup_checkpoints([c1, inf_ckpt], out_err, verify_backends=())
    assert not out_err.exists()

    # Incompatible config sidecar (n_layers and rope_base)
    cfg_other = _tiny_cfg(n_layers=4)
    other_ckpt = tmp_path / "other_cfg" / "weights.safetensors"
    _make_ckpt(other_ckpt, cfg_other, seed=13)
    with pytest.raises(ValueError, match="incompatible"):
        soup_checkpoints([c1, other_ckpt], out_err, verify_backends=())
    assert not out_err.exists()

    cfg_rope = _tiny_cfg(rope_base=1_000_000.0)
    rope_ckpt = tmp_path / "rope_cfg" / "weights.safetensors"
    _make_ckpt(rope_ckpt, cfg_rope, seed=15)
    with pytest.raises(ValueError, match="incompatible"):
        soup_checkpoints([c1, rope_ckpt], out_err, verify_backends=())
    assert not out_err.exists()


def test_soup_finite_val_loss_verification(tmp_path):
    cfg = _tiny_cfg()
    c1 = tmp_path / "c1" / "weights.safetensors"
    c2 = tmp_path / "c2" / "weights.safetensors"
    _make_ckpt(c1, cfg, seed=21)
    _make_ckpt(c2, cfg, seed=22)

    tokens = np.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=np.int64)
    out_dir = tmp_path / "souped_verified"
    manifest = soup_checkpoints(
        [c1, c2],
        out_dir,
        verify_backends=("fake_np",),
        val_tokens=tokens,
        model_factory=_FakeTinyModel,
    )

    assert len(manifest["verified_backends"]) == 1
    chk = manifest["verified_backends"][0]
    assert chk["backend"] == "fake_np"
    assert chk["status"] == "passed"
    assert math.isfinite(chk["val_loss"]) and chk["val_loss"] > 0.0
    assert chk["n_tokens"] == 7

    # Direct verify_soup_val_loss call on persisted artifact
    direct = verify_soup_val_loss(
        out_dir / "weights.safetensors",
        cfg,
        tokens=tokens,
        backend_name="fake_np",
        model_factory=_FakeTinyModel,
    )
    assert direct["val_loss"] == pytest.approx(chk["val_loss"], rel=1e-6)


def test_soup_checkpoints_cli(tmp_path):
    from scripts.soup_checkpoints import main as soup_cli_main

    cfg = _tiny_cfg()
    c1 = tmp_path / "c1" / "weights.safetensors"
    c2 = tmp_path / "c2" / "weights.safetensors"
    _make_ckpt(c1, cfg, seed=31)
    _make_ckpt(c2, cfg, seed=32)

    out_dir = tmp_path / "cli_soup"
    rc = soup_cli_main([
        "--sources", str(c1), str(c2),
        "--weights", "3", "1",
        "--normalize-weights",
        "--out", str(out_dir),
        "--verify-backends", "none",
    ])
    assert rc == 0
    manifest = json.loads((out_dir / "soup_manifest.json").read_text(encoding="utf-8"))
    assert manifest["n_sources"] == 2
    assert [s["weight"] for s in manifest["sources"]] == pytest.approx([0.75, 0.25])
    assert (out_dir / "weights.safetensors").is_file()


def test_checkpoint_soup_respects_portable_seam():
    from tests.test_import_guard import _run_guard

    res = _run_guard(["src.train.checkpoint_soup"])
    assert res.returncode == 0, f"checkpoint_soup leaked backend import:\n{res.stderr}"


def test_soup_real_backend_verification(tmp_path):
    """End-to-end soup_checkpoints verification against real installed backend(s) (torch and/or mlx)."""
    from src.train.consolidate import available_backends

    backends = available_backends()
    if not backends:
        pytest.skip("neither torch nor mlx installed in this environment")

    from src.model.backend import get_backend

    cfg = _tiny_cfg()
    backend = get_backend(backends[0])
    c1 = tmp_path / "real_c1" / "weights.safetensors"
    c2 = tmp_path / "real_c2" / "weights.safetensors"
    c1.parent.mkdir(parents=True, exist_ok=True)
    c2.parent.mkdir(parents=True, exist_ok=True)

    m1 = backend.model_cls(cfg)
    m1.save(str(c1))
    m2 = backend.model_cls(cfg)
    m2.save(str(c2))

    tokens = np.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=np.int64)
    out_dir = tmp_path / "real_souped"
    manifest = soup_checkpoints(
        [c1, c2],
        out_dir,
        verify_backends=("auto",),
        val_tokens=tokens,
    )

    assert len(manifest["verified_backends"]) >= 1
    for chk in manifest["verified_backends"]:
        assert chk["status"] == "passed"
        assert math.isfinite(chk["val_loss"]) and chk["val_loss"] > 0.0

"""Portable tests (#168): the `quant` sidecar block round-trips through
`save_weights`/`load_config_sidecar`/`load_quant_sidecar`, its absence leaves the
sidecar byte-identical to before #168, and `quant_targets`/`quantize_portable_state_dict`
pick the right tensors and produce a loadable format. No backend required."""

import json

import numpy as np
import pytest

from src.eval.quantize import (
    dequantize_portable_state_dict,
    mlx_affine_dequantize,
    pack_uint32_codes,
    quant_targets,
    quantize_portable_state_dict,
    unpack_uint32_codes,
    w4_kv8_quant_targets,
)
from src.train.checkpoint import load_config_sidecar, load_quant_sidecar, save_weights


class _FakeConfig:
    """Minimal stand-in with the `to_dict()` shape `save_weights` expects, independent
    of the real `MambaConfig` so this stays a portable-only test."""

    def to_dict(self):
        return {"d_model": 64, "n_layers": 2, "vocab_size": 128}


# --------------------------------------------------------------------------- #
# quant_targets
# --------------------------------------------------------------------------- #
def _toy_moe_state_dict():
    rng = np.random.default_rng(0)
    return {
        "embedding.weight": rng.standard_normal((128, 64)).astype(np.float32),
        "layers.0.mamba.in_proj.weight": rng.standard_normal((256, 64)).astype(np.float32),
        "layers.0.mamba.dt_proj.weight": rng.standard_normal((8, 4)).astype(np.float32),
        "layers.0.mamba.conv1d.weight": rng.standard_normal((256, 4, 1)).astype(np.float32),  # 3-D
        "layers.0.mamba.norm.weight": np.ones((64,), np.float32),                              # 1-D
        "layers.0.mamba.ssm.A_log": np.zeros((8,), np.float32),                                # 1-D
        "layers.1.moe.router.weight": rng.standard_normal((4, 64)).astype(np.float32),
        "layers.1.moe.experts.0.up.weight": rng.standard_normal((128, 64)).astype(np.float32),
        "moe_route_bias.1": np.zeros((4,), np.float32),                                        # non-param
    }


def test_quant_targets_excludes_conv_1d_dt_proj_and_router():
    sd = _toy_moe_state_dict()
    targets = quant_targets(sd, group_size=64, bits=8)
    assert "embedding" in targets
    assert "layers.0.mamba.in_proj" in targets
    assert "layers.1.moe.experts.0.up" in targets
    assert "layers.0.mamba.dt_proj" not in targets       # excluded by name
    assert "layers.1.moe.router" not in targets           # excluded by name
    assert "layers.0.mamba.conv1d" not in targets          # 3-D
    assert "layers.0.mamba.norm" not in targets             # 1-D
    assert "layers.0.mamba.ssm" not in targets               # 1-D (A_log)
    assert all(b == 8 for b in targets.values())


def test_quant_targets_excludes_non_divisible_last_dim():
    sd = {"layers.0.x.weight": np.zeros((16, 100), np.float32)}  # 100 % 64 != 0
    assert quant_targets(sd, group_size=64, bits=8) == {}
    assert quant_targets(sd, group_size=50, bits=8) == {"layers.0.x": 8}


def test_quant_targets_head_bits_overrides_embedding_only():
    sd = _toy_moe_state_dict()
    targets = quant_targets(sd, group_size=64, bits=4, head_bits=8)
    assert targets["embedding"] == 8
    assert targets["layers.0.mamba.in_proj"] == 4


# --------------------------------------------------------------------------- #
# quantize_portable_state_dict / dequantize_portable_state_dict
# --------------------------------------------------------------------------- #
def test_quantized_state_dict_has_exactly_weight_scales_biases_per_target():
    sd = _toy_moe_state_dict()
    targets = quant_targets(sd, group_size=64, bits=8)
    qsd, quant_block = quantize_portable_state_dict(sd, targets, group_size=64)

    for path in targets:
        assert f"{path}.weight" in qsd
        assert f"{path}.scales" in qsd
        assert f"{path}.biases" in qsd
        assert qsd[f"{path}.weight"].dtype == np.uint32

    # untouched tensors pass through byte-identical
    for name in ("layers.0.mamba.dt_proj.weight", "layers.0.mamba.norm.weight",
                 "layers.0.mamba.ssm.A_log", "moe_route_bias.1"):
        assert np.array_equal(qsd[name], sd[name])

    assert quant_block == {"mode": "affine", "group_size": 64, "targets": targets}


def test_dequantize_portable_state_dict_reconstructs_original_up_to_quant_error():
    sd = _toy_moe_state_dict()
    targets = quant_targets(sd, group_size=64, bits=8)
    qsd, quant_block = quantize_portable_state_dict(sd, targets, group_size=64)
    deq = dequantize_portable_state_dict(qsd, quant_block)

    # Every original key is present, with original shapes, and no leftover
    # scales/biases keys leaked into the fake-quant reference dict.
    assert set(deq) == set(sd)
    for name in targets:
        key = f"{name}.weight"
        assert deq[key].shape == sd[key].shape
        # int8 group-wise affine on a random normal tensor should be a close, not exact,
        # reconstruction — this also implicitly checks we didn't accidentally return the
        # packed uint32 codes unconverted.
        assert deq[key].dtype == np.float32
        err = np.abs(deq[key] - sd[key]).max() / (np.abs(sd[key]).std() + 1e-8)
        assert err < 1.0
    for name in ("layers.0.mamba.dt_proj.weight", "moe_route_bias.1"):
        assert np.array_equal(deq[name], sd[name])


def test_pack_unpack_roundtrip_is_exact():
    rng = np.random.default_rng(1)
    codes = rng.integers(0, 16, size=(5, 64)).astype(np.uint32)
    packed = pack_uint32_codes(codes, bits=4)
    recovered = unpack_uint32_codes(packed, bits=4, cols=64)
    assert np.array_equal(codes, recovered)


# --------------------------------------------------------------------------- #
# sidecar round-trip
# --------------------------------------------------------------------------- #
def test_quant_sidecar_absent_leaves_config_sidecar_unaffected(tmp_path):
    path = tmp_path / "weights.safetensors"
    save_weights({"a": np.zeros((2, 2), np.float32)}, str(path), config=_FakeConfig())
    sidecar = json.loads((tmp_path / "weights.safetensors.config.json").read_text())
    assert "quant" not in sidecar
    assert load_quant_sidecar(str(path)) is None


def test_quant_sidecar_round_trips(tmp_path, capsys):
    path = tmp_path / "weights.safetensors"
    quant_block = {"mode": "affine", "group_size": 64, "targets": {"embedding": 8}}
    save_weights({"a": np.zeros((2, 2), np.float32)}, str(path), config=_FakeConfig(),
                 quant=quant_block)

    loaded_quant = load_quant_sidecar(str(path))
    assert loaded_quant == quant_block

    # load_config_sidecar must silently drop "quant" — no "dropping fields unknown"
    # note printed for the expected #168 key.
    cfg = load_config_sidecar(str(path))
    assert cfg is not None
    captured = capsys.readouterr()
    assert "dropping fields unknown" not in captured.out


def test_load_weights_transparently_dequantizes(tmp_path):
    from src.train.checkpoint import load_weights
    sd = _toy_moe_state_dict()
    targets = quant_targets(sd, group_size=64, bits=8)
    qsd, quant_block = quantize_portable_state_dict(sd, targets, group_size=64)

    path = tmp_path / "weights.safetensors"
    save_weights(qsd, str(path), config=_FakeConfig(), quant=quant_block)

    class DummyModel:
        def __init__(self):
            self.loaded = None

        def _load_portable(self, weights):
            self.loaded = weights

    model = DummyModel()
    load_weights(model, str(path))

    assert model.loaded is not None
    assert set(model.loaded) == set(sd)
    for name in targets:
        key = f"{name}.weight"
        assert model.loaded[key].dtype == np.float32
        assert model.loaded[key].shape == sd[key].shape


# --------------------------------------------------------------------------- #
# W4+KV8 mixed-precision policy & CLI (#462)
# --------------------------------------------------------------------------- #
def _hybrid_moe_state_dict(paired: bool = False):
    rng = np.random.default_rng(7)
    m_pfx = "layers.0.mixer" if paired else "layers.0"
    a_pfx = "layers.1.mixer" if paired else "layers.1"
    e_pfx = "layers.0.moe" if paired else "layers.2"
    return {
        "embedding.weight": rng.standard_normal((128, 64)).astype(np.float32),
        "norm_f.weight": np.ones((64,), np.float32),
        f"{m_pfx}.norm.weight": np.ones((64,), np.float32),
        f"{m_pfx}.in_proj.weight": rng.standard_normal((256, 64)).astype(np.float32),
        f"{m_pfx}.conv.weight": rng.standard_normal((128, 4, 1)).astype(np.float32),
        f"{m_pfx}.conv.bias": np.zeros((128,), np.float32),
        f"{m_pfx}.ssm.x_proj.weight": rng.standard_normal((20, 128)).astype(np.float32),
        f"{m_pfx}.ssm.dt_proj.weight": rng.standard_normal((4, 4)).astype(np.float32),
        f"{m_pfx}.ssm.dt_proj.bias": np.zeros((4,), np.float32),
        f"{m_pfx}.ssm.A_log": np.zeros((4,), np.float32),
        f"{m_pfx}.ssm.D": np.ones((4,), np.float32),
        f"{m_pfx}.out_proj.weight": rng.standard_normal((64, 128)).astype(np.float32),
        f"{a_pfx}.norm.weight": np.ones((64,), np.float32),
        f"{a_pfx}.qkv_proj.weight": rng.standard_normal((192, 64)).astype(np.float32),
        f"{a_pfx}.o_proj.weight": rng.standard_normal((64, 64)).astype(np.float32),
        f"{e_pfx}.norm.weight": np.ones((64,), np.float32),
        f"{e_pfx}.router.weight": rng.standard_normal((4, 64)).astype(np.float32),
        f"{e_pfx}.experts.0.gate.weight": rng.standard_normal((128, 64)).astype(np.float32),
        f"{e_pfx}.experts.0.up.weight": rng.standard_normal((128, 64)).astype(np.float32),
        f"{e_pfx}.experts.0.down.weight": rng.standard_normal((64, 128)).astype(np.float32),
        f"{e_pfx}.shared_experts.0.gate.weight": rng.standard_normal((128, 64)).astype(np.float32),
        f"{e_pfx}.shared_experts.0.up.weight": rng.standard_normal((128, 64)).astype(np.float32),
        f"{e_pfx}.shared_experts.0.down.weight": rng.standard_normal((64, 128)).astype(np.float32),
    }


@pytest.mark.parametrize("paired", [False, True])
def test_w4_kv8_quant_targets_assigns_expected_bit_widths(paired):
    sd = _hybrid_moe_state_dict(paired=paired)
    targets = w4_kv8_quant_targets(sd, group_size=64)
    m_pfx = "layers.0.mixer" if paired else "layers.0"
    a_pfx = "layers.1.mixer" if paired else "layers.1"
    e_pfx = "layers.0.moe" if paired else "layers.2"

    # INT8: tied embedding + SSM B/C x_proj
    assert targets["embedding"] == 8
    assert targets[f"{m_pfx}.ssm.x_proj"] == 8

    # W4 (g64): Mamba in/out, Attention qkv/o, MoE routed & shared experts
    for p in (
        f"{m_pfx}.in_proj",
        f"{m_pfx}.out_proj",
        f"{a_pfx}.qkv_proj",
        f"{a_pfx}.o_proj",
        f"{e_pfx}.experts.0.gate",
        f"{e_pfx}.experts.0.up",
        f"{e_pfx}.experts.0.down",
        f"{e_pfx}.shared_experts.0.gate",
        f"{e_pfx}.shared_experts.0.up",
        f"{e_pfx}.shared_experts.0.down",
    ):
        assert targets[p] == 4, f"expected 4-bit for {p}, got {targets.get(p)}"

    # FP16/FP32 (excluded): dt_proj, A_log, D, conv, router, norms
    for excluded in (
        f"{m_pfx}.ssm.dt_proj",
        f"{m_pfx}.ssm.A_log",
        f"{m_pfx}.ssm.D",
        f"{m_pfx}.conv",
        f"{m_pfx}.norm",
        f"{e_pfx}.router",
        "norm_f",
    ):
        assert excluded not in targets

    # Regression: single-char "D" exclude must match only an exact dot-delimited segment,
    # never substring-matching 2-D linears like `w_D_proj` or `Dense`.
    rng = np.random.default_rng(11)
    sd_with_d = dict(sd)
    sd_with_d["layers.0.attn.w_D_proj.weight"] = rng.standard_normal((64, 64)).astype(np.float32)
    sd_with_d["layers.0.attn.Dense.weight"] = rng.standard_normal((64, 64)).astype(np.float32)
    targets_d = w4_kv8_quant_targets(sd_with_d, group_size=64)
    assert targets_d["layers.0.attn.w_D_proj"] == 4
    assert targets_d["layers.0.attn.Dense"] == 4
    assert f"{m_pfx}.ssm.D" not in targets_d


def test_quantize_checkpoint_cli_rejects_hadamard_and_writes_quantspec_sidecar(tmp_path):
    from scripts.quantize_checkpoint import main as quant_cli_main
    from src.model.blocks import MambaConfig

    cfg = MambaConfig(
        d_model=64, n_layers=3, d_state=8, expand=2, d_conv=4, head_dim=32,
        dt_rank=4, vocab_size=128, seq_len=32, attn_layers=[1], n_attn_heads=4,
        moe_every=3, n_experts=4, top_k=2, moe_d_ff=128, n_shared_experts=1,
    )
    sd = _hybrid_moe_state_dict(paired=False)
    src_path = tmp_path / "weights.safetensors"
    out_path = tmp_path / "weights.w4kv8.safetensors"
    save_weights(sd, str(src_path), config=cfg)

    with pytest.raises(SystemExit, match="2501.13484|forbidden"):
        quant_cli_main([
            "--weights", str(src_path),
            "--out", str(out_path),
            "--w4-kv8-policy",
            "--rotation-method", "hadamard",
        ])

    quant_cli_main([
        "--weights", str(src_path),
        "--out", str(out_path),
        "--w4-kv8-policy",
        "--rotation-method", "smooth_klt",
    ])
    loaded_quant = load_quant_sidecar(str(out_path))
    assert loaded_quant is not None
    # Swift QuantSpec strict schema: exactly mode, group_size, targets
    assert set(loaded_quant.keys()) == {"mode", "group_size", "targets"}
    assert loaded_quant["mode"] == "affine"
    assert loaded_quant["group_size"] == 64
    assert loaded_quant["targets"]["embedding"] == 8
    assert loaded_quant["targets"]["layers.0.ssm.x_proj"] == 8
    assert loaded_quant["targets"]["layers.0.in_proj"] == 4



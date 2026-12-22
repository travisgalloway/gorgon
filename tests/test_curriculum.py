"""Length-curriculum spec parsing, batch derivation, step allocation, and lookup (#216).

Pure stdlib math — no backend, no data. The validation tests matter as much as the happy
path: `until_frac` is CUMULATIVE, which is easy to confuse with "share of the run", and a
silently-misread spec would produce a plausible-looking but wrong stage allocation.
"""

import pytest

from src.train.curriculum import (
    LengthCurriculum, Stage, build_curriculum, parse_curriculum_spec,
)


# --- spec parsing -----------------------------------------------------------
def test_parse_happy_path_without_batch_size():
    assert parse_curriculum_spec("0.25:2048,0.5:4096,1.0:16384") == [
        (0.25, 2048, None), (0.5, 4096, None), (1.0, 16384, None)]


def test_parse_happy_path_with_explicit_batch_size_and_whitespace():
    assert parse_curriculum_spec(" 0.5:1024:32 , 1.0:4096:8 ") == [
        (0.5, 1024, 32), (1.0, 4096, 8)]


def test_parse_single_stage():
    assert parse_curriculum_spec("1.0:512") == [(1.0, 512, None)]


@pytest.mark.parametrize("spec, match", [
    ("", "empty"),
    ("   ", "empty"),
    ("0.5:1024,,1.0:2048", "stage 1 is empty"),
    ("0.5,1.0:2048", "expected"),                       # too few fields
    ("0.5:1024:8:2,1.0:2048", "expected"),              # too many fields
    ("x:1024,1.0:2048", "malformed"),
    ("0.5:abc,1.0:2048", "malformed"),
    ("0.6:1024,0.5:2048,1.0:4096", "strictly increase"),
    ("0.5:1024,0.5:2048,1.0:4096", "strictly increase"),
    ("0.5:1024,0.9:2048", "last stage must end at until_frac 1.0"),
    ("0.0:1024,1.0:2048", r"until_frac must be in \(0, 1\]"),
    ("-0.5:1024,1.0:2048", r"until_frac must be in \(0, 1\]"),
    ("1.5:1024", r"until_frac must be in \(0, 1\]"),
    ("0.5:0,1.0:2048", "seq_len must be >= 1"),
    ("0.5:-8,1.0:2048", "seq_len must be >= 1"),
    ("0.5:1024:0,1.0:2048", "batch_size must be >= 1"),
])
def test_parse_rejects_bad_specs(spec, match):
    with pytest.raises(ValueError, match=match):
        parse_curriculum_spec(spec)


def test_parse_error_echoes_the_whole_spec():
    """An error naming only the field is useless when the spec came from a shell script."""
    spec = "0.6:1024,0.5:2048,1.0:4096"
    with pytest.raises(ValueError, match=r"0\.6:1024,0\.5:2048,1\.0:4096"):
        parse_curriculum_spec(spec)


# --- batch derivation -------------------------------------------------------
def test_derived_batch_holds_tokens_per_step_roughly_constant():
    c = build_curriculum("0.5:1024,1.0:4096", base_seq_len=2048, base_batch_size=32,
                         grad_accum=1, total_steps=100)
    # reference tokens = 32 * 2048 = 65536
    assert [s.batch_size for s in c.stages] == [64, 16]
    assert [s.tokens_per_step(1) for s in c.stages] == [65536, 65536]


def test_derived_batch_floors_so_a_stage_is_never_more_expensive():
    """Floor, not round: a derived stage can only get cheaper than the reference, so a
    long-context stage can never surprise-OOM by rounding its batch UP."""
    c = build_curriculum("1.0:3000", base_seq_len=1024, base_batch_size=8,
                         grad_accum=1, total_steps=10)
    assert c.stages[0].batch_size == 8192 // 3000 == 2          # not round(2.73) == 3
    assert c.stages[0].tokens_per_step(1) <= 8 * 1024


def test_derived_batch_never_drops_below_one():
    c = build_curriculum("1.0:65536", base_seq_len=128, base_batch_size=2,
                         grad_accum=1, total_steps=10)
    assert c.stages[0].batch_size == 1


def test_explicit_batch_size_overrides_derivation():
    c = build_curriculum("0.5:1024,1.0:4096:3", base_seq_len=2048, base_batch_size=32,
                         grad_accum=1, total_steps=100)
    assert [s.batch_size for s in c.stages] == [64, 3]


# --- step allocation --------------------------------------------------------
def test_allocation_from_total_steps_sums_and_splits_by_cumulative_frac():
    c = build_curriculum("0.25:64,0.75:128,1.0:256", base_seq_len=64, base_batch_size=4,
                         grad_accum=1, total_steps=100)
    assert [s.steps for s in c.stages] == [25, 50, 25]
    assert c.total_steps == 100
    assert c.first_steps == (0, 25, 75)


def test_allocation_from_total_tokens():
    # 1000 tokens; stage 0 gets 500 at 10 tokens/step -> 50 steps, stage 1 gets 500 at
    # 20 tokens/step -> 25 steps.
    c = build_curriculum("0.5:10:1,1.0:20:1", base_seq_len=10, base_batch_size=1,
                         grad_accum=1, total_tokens=1000)
    assert [s.steps for s in c.stages] == [50, 25]
    assert c.total_steps == 75


def test_allocation_gives_every_stage_at_least_one_step():
    """A degenerate spec must not produce a zero-step stage the stream can never leave."""
    c = build_curriculum("0.001:64,1.0:128", base_seq_len=64, base_batch_size=4,
                         grad_accum=1, total_steps=3)
    assert all(s.steps >= 1 for s in c.stages)
    assert c.total_steps >= 3          # max(1, ...) may push it past the requested S


def test_build_requires_exactly_one_budget():
    for kwargs in ({}, {"total_tokens": 100, "total_steps": 10}):
        with pytest.raises(ValueError, match="exactly one of total_tokens/total_steps"):
            build_curriculum("1.0:64", base_seq_len=64, base_batch_size=4,
                             grad_accum=1, **kwargs)


def test_grad_accum_multiplies_tokens_per_step_and_shrinks_step_count():
    c = build_curriculum("1.0:10:1", base_seq_len=10, base_batch_size=1,
                         grad_accum=4, total_tokens=1000)
    assert c.stages[0].tokens_per_step(4) == 40
    assert c.stages[0].steps == 25


# --- lookup -----------------------------------------------------------------
def _c3():
    return build_curriculum("0.25:64,0.75:128,1.0:256", base_seq_len=64,
                            base_batch_size=4, grad_accum=1, total_steps=100)


@pytest.mark.parametrize("step, want", [
    (0, 0), (24, 0),            # last step of stage 0
    (25, 1), (74, 1),           # first / last step of stage 1
    (75, 2), (99, 2),           # first / last step of stage 2
    (100, 2), (10_000, 2),      # past the end: clamped to the last stage
])
def test_stage_index_at(step, want):
    assert _c3().stage_index_at(step) == want


def test_stage_index_at_rejects_negative():
    with pytest.raises(ValueError, match="step must be >= 0"):
        _c3().stage_index_at(-1)


def test_tokens_at_and_tokens_before():
    c = _c3()                    # 25 steps @ 64*4, 50 @ 128*2, 25 @ 256*1
    assert [s.batch_size for s in c.stages] == [4, 2, 1]
    assert c.tokens_at(0) == 256 and c.tokens_at(25) == 256 and c.tokens_at(75) == 256
    assert c.tokens_before(0) == 0
    assert c.tokens_before(25) == 25 * 256
    assert c.tokens_before(100) == 100 * 256
    # Past the end charges the last stage's rate — the stream may sit there.
    assert c.tokens_before(101) == 101 * 256


def test_tokens_before_with_uneven_stage_rates():
    c = build_curriculum("0.5:10:4,1.0:20:1", base_seq_len=10, base_batch_size=4,
                         grad_accum=1, total_steps=20)
    assert [s.steps for s in c.stages] == [10, 10]
    assert c.tokens_before(10) == 10 * 40
    assert c.tokens_before(15) == 10 * 40 + 5 * 20


# --- fingerprint / identity -------------------------------------------------
def test_fingerprint_tracks_shape_but_not_steps():
    """Extending a run with a bigger budget must stay legal: the persisted position is in
    counters, not steps, so `steps` is deliberately out of the fingerprint."""
    a = build_curriculum("0.5:64,1.0:128", base_seq_len=64, base_batch_size=4,
                         grad_accum=1, total_steps=100)
    b = build_curriculum("0.5:64,1.0:128", base_seq_len=64, base_batch_size=4,
                         grad_accum=1, total_steps=400)
    assert a.total_steps != b.total_steps
    assert a.fingerprint() == b.fingerprint()

    c = build_curriculum("0.5:64,1.0:256", base_seq_len=64, base_batch_size=4,
                         grad_accum=1, total_steps=100)
    assert a.fingerprint() != c.fingerprint()


def test_single_is_the_degenerate_one_stage_curriculum():
    c = LengthCurriculum.single(seq_len=128, batch_size=8, steps=42, grad_accum=2)
    assert len(c.stages) == 1 and c.total_steps == 42
    assert c.stages[0] == Stage(index=0, until_frac=1.0, seq_len=128,
                                batch_size=8, steps=42)
    assert c.tokens_at(0) == 128 * 8 * 2
    assert c.stage_index_at(1_000_000) == 0


def test_curriculum_rejects_empty_stages_and_bad_grad_accum():
    with pytest.raises(ValueError, match="at least one stage"):
        LengthCurriculum(stages=(), grad_accum=1)
    with pytest.raises(ValueError, match="grad_accum must be >= 1"):
        LengthCurriculum.single(seq_len=8, batch_size=1, steps=1, grad_accum=0)


def test_describe_reports_every_stage():
    lines = _c3().describe()
    assert len(lines) == 3
    assert "seq_len=64" in lines[0] and "first_step=75" in lines[2]


# --- 3-stage WSD curriculum & RoPE base (#490) ------------------------------
def test_code_large_v2_yaml_loads_and_validates_wsd_curriculum():
    from pathlib import Path
    from src.model.blocks import load_config
    from src.train.curriculum import WSDCurriculumConfig, parse_wsd_curriculum, to_length_curriculum

    cfg_path = Path(__file__).resolve().parents[1] / "config" / "code-large-v2.yaml"
    cfg = load_config(cfg_path)
    assert cfg.rope_base == 10000.0
    assert cfg.wsd_curriculum is not None

    wsd = parse_wsd_curriculum(cfg.wsd_curriculum)
    assert isinstance(wsd, WSDCurriculumConfig)
    assert [s.name for s in wsd.stages] == ["stable_core", "mid_train_long_ctx", "anneal_decay"]
    assert sum(s.fraction for s in wsd.stages) == pytest.approx(1.0)

    s1, s2, s3 = wsd.stages
    assert s1.fraction == pytest.approx(0.78) and s1.seq_len == 8192 and s1.rope_base == 10000.0
    assert s1.lr_phase == "stable" and s1.fim_mode == "ast" and s1.repo_dag_sorted is False
    assert s2.fraction == pytest.approx(0.12) and s2.seq_len == 32768 and s2.rope_base == 1000000.0
    assert s2.lr_phase == "stable" and s2.repo_dag_sorted is True
    assert s3.fraction == pytest.approx(0.10) and s3.seq_len == 65536 and s3.rope_base == 1000000.0
    assert s3.lr_phase == "decay" and s3.decay_shape == "linear" and s3.min_lr_ratio == 0.0

    lc = to_length_curriculum(wsd, base_batch_size=16, grad_accum=1, total_steps=1000)
    assert [s.seq_len for s in lc.stages] == [8192, 32768, 65536]
    assert [s.steps for s in lc.stages] == [780, 120, 100]
    assert lc.stages[-1].until_frac == pytest.approx(1.0)


@pytest.mark.parametrize("bad_stages, match", [
    (
        [
            {"name": "s1", "fraction": 0.50, "seq_len": 4096, "rope_base": 10000.0},
            {"name": "s2", "fraction": 0.30, "seq_len": 8192, "rope_base": 1000000.0},
        ],
        "sum to 1.0",
    ),
    (
        [
            {"name": "s1", "fraction": 0.50, "seq_len": 0, "rope_base": 10000.0},
            {"name": "s2", "fraction": 0.50, "seq_len": 8192, "rope_base": 10000.0},
        ],
        "seq_len must be an int >= 1",
    ),
    (
        [
            {"name": "s1", "fraction": 0.50, "seq_len": 8192, "rope_base": 10000.0},
            {"name": "s2", "fraction": 0.50, "seq_len": 4096, "rope_base": 10000.0},
        ],
        "seq_len=4096 must be monotonically non-decreasing",
    ),
    (
        [
            {"name": "s1", "fraction": 0.50, "seq_len": 8192, "rope_base": 1000000.0},
            {"name": "s2", "fraction": 0.50, "seq_len": 32768, "rope_base": 10000.0},
        ],
        "rope_base=10000.0 must be monotonically non-decreasing",
    ),
    (
        [
            {"name": "s1", "fraction": 0.50, "seq_len": 8192, "lr_phase": "decay", "decay_shape": "linear", "min_lr_ratio": 0.0},
            {"name": "s2", "fraction": 0.50, "seq_len": 16384, "lr_phase": "stable"},
        ],
        "cannot follow a 'decay' stage",
    ),
    (
        [{"name": "s1", "fraction": True, "seq_len": 8192}],
        "fraction must be numeric",
    ),
    (
        [{"name": "s1", "fraction": 1.0, "seq_len": 8192, "rope_base": True}],
        "rope_base must be numeric",
    ),
    (
        [{"name": "s1", "fraction": 1.0, "seq_len": 8192, "batch_size": True}],
        "batch_size must be an int >= 1",
    ),
])
def test_wsd_curriculum_validation_rejects_bad_configs(bad_stages, match):
    from src.train.curriculum import parse_wsd_curriculum

    with pytest.raises(ValueError, match=match):
        parse_wsd_curriculum({"stages": bad_stages})


def test_mamba_config_rejects_invalid_rope_base():
    from src.model.blocks import MambaConfig

    with pytest.raises(ValueError, match="rope_base"):
        MambaConfig(d_model=64, n_layers=2, head_dim=16, rope_base=0.0).validate()
    with pytest.raises(ValueError, match="rope_base"):
        MambaConfig(d_model=64, n_layers=2, head_dim=16, rope_base=-100.0).validate()


def test_rope_base_changes_frequencies_and_backend_parity():
    import numpy as np

    have_torch = False
    have_mlx = False
    try:
        import torch
        from src.model.cuda_backend import _rope_cos_sin as cuda_rope
        have_torch = True
    except ImportError:
        pass
    try:
        import mlx.core as mx
        from src.model.mlx_backend import _rope_cos_sin as mlx_rope
        have_mlx = True
    except ImportError:
        pass

    if not have_torch and not have_mlx:
        pytest.skip("neither torch nor mlx installed in this environment")

    pos_np = np.arange(16, dtype=np.int32)
    head_dim = 32
    results = {}

    if have_torch:
        c10k, s10k = cuda_rope(torch.from_numpy(pos_np), head_dim, base=10000.0)
        c1m, s1m = cuda_rope(torch.from_numpy(pos_np), head_dim, base=1000000.0)
        assert not np.allclose(c10k.numpy(), c1m.numpy(), atol=1e-4)
        results["cuda"] = (c1m.numpy(), s1m.numpy())

    if have_mlx:
        c10k, s10k = mlx_rope(mx.array(pos_np), head_dim, base=10000.0)
        c1m, s1m = mlx_rope(mx.array(pos_np), head_dim, base=1000000.0)
        assert not np.allclose(np.asarray(c10k), np.asarray(c1m), atol=1e-4)
        results["mlx"] = (np.asarray(c1m), np.asarray(s1m))

    if "cuda" in results and "mlx" in results:
        np.testing.assert_allclose(results["cuda"][0], results["mlx"][0], rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(results["cuda"][1], results["mlx"][1], rtol=1e-4, atol=1e-5)


def test_wsd_stage_spec_rejects_bool_batch_size():
    from src.train.curriculum import WSDStageSpec

    with pytest.raises(ValueError, match="batch_size must be an int >= 1"):
        WSDStageSpec(name="s1", fraction=1.0, seq_len=8192, batch_size=True)


def test_model_level_rope_base_parity(tmp_path):
    """Model-level rope_base parity: 1e6 vs 1e4 logits differ, forward==step & prefill==decode hold, and cuda==mlx agrees."""
    import dataclasses
    import numpy as np

    have_torch = False
    have_mlx = False
    try:
        import torch
        from src.model.cuda_backend import CUDAMambaModel
        have_torch = True
    except ImportError:
        pass
    try:
        import mlx.core  # noqa: F401
        from src.model.mlx_backend import MLXMambaModel
        have_mlx = True
    except ImportError:
        pass

    if not have_torch and not have_mlx:
        pytest.skip("neither torch nor mlx installed in this environment")

    from src.conformance.backend_parity import check_backend_parity
    from src.conformance.forward_step_parity import check_forward_step_parity
    from src.conformance.prefill_decode_parity import check_prefill_decode_parity
    from src.model.blocks import MambaConfig

    cfg_10k = MambaConfig(
        d_model=64,
        n_layers=2,
        d_state=16,
        expand=2,
        d_conv=4,
        head_dim=32,
        vocab_size=128,
        seq_len=32,
        attn_every=2,
        n_attn_heads=2,
        n_kv_heads=2,
        rope_base=10000.0,
    )
    cfg_1m = dataclasses.replace(cfg_10k, rope_base=1_000_000.0)
    cfg_10k.validate()
    cfg_1m.validate()

    tokens = np.random.default_rng(7).integers(0, cfg_10k.vocab_size, size=(1, 12)).astype(np.int32)
    weights_path = str(tmp_path / "hybrid_rope_weights.safetensors")

    if have_torch:
        torch.manual_seed(0)
        seed_model = CUDAMambaModel(cfg_10k)
        seed_model.save(weights_path)
    else:
        seed_model = MLXMambaModel(cfg_10k)
        seed_model.save(weights_path)

    models_1m = {}
    if have_torch:
        to_np_torch = lambda x: x.detach().cpu().numpy()
        m_10k = CUDAMambaModel(cfg_10k)
        m_10k.load(weights_path)
        m_1m = CUDAMambaModel(cfg_1m)
        m_1m.load(weights_path)
        with torch.no_grad():
            logits_10k = to_np_torch(m_10k.forward(tokens))
            logits_1m = to_np_torch(m_1m.forward(tokens))
            assert not np.allclose(logits_10k, logits_1m, atol=1e-4)
            fs = check_forward_step_parity(m_1m, tokens, to_numpy=to_np_torch, rtol=1e-4, atol=1e-5)
            assert fs["ok"], fs
            pd = check_prefill_decode_parity(m_1m, tokens, to_numpy=to_np_torch, rtol=1e-4, atol=1e-5)
            assert pd["ok"], pd
        models_1m["cuda"] = (m_1m, to_np_torch)

    if have_mlx:
        to_np_mlx = lambda x: np.array(x)
        m_10k = MLXMambaModel(cfg_10k)
        m_10k.load(weights_path)
        m_1m = MLXMambaModel(cfg_1m)
        m_1m.load(weights_path)
        logits_10k = to_np_mlx(m_10k.forward(tokens))
        logits_1m = to_np_mlx(m_1m.forward(tokens))
        assert not np.allclose(logits_10k, logits_1m, atol=1e-4)
        fs = check_forward_step_parity(m_1m, tokens, to_numpy=to_np_mlx, rtol=1e-4, atol=1e-5)
        assert fs["ok"], fs
        pd = check_prefill_decode_parity(m_1m, tokens, to_numpy=to_np_mlx, rtol=1e-4, atol=1e-5)
        assert pd["ok"], pd
        models_1m["mlx"] = (m_1m, to_np_mlx)

    if "cuda" in models_1m and "mlx" in models_1m:
        with torch.no_grad():
            parity = check_backend_parity(
                models_1m["mlx"][0],
                models_1m["cuda"][0],
                tokens,
                to_numpy_a=models_1m["mlx"][1],
                to_numpy_b=models_1m["cuda"][1],
                rtol=1e-4,
                atol=1e-5,
            )
        assert parity["ok"], parity


def test_gorgon_010_yaml_loads_and_expands_seq_len_warmup() -> None:
    """config/gorgon-0.1.0.yaml locks 0.1.0 flags, 30B WSD budgets, and 2k->4k->8k Stage 1 warmup."""
    from pathlib import Path
    from src.model.blocks import MambaConfig, load_config
    from src.train.curriculum import parse_wsd_curriculum, to_length_curriculum

    cfg_path = Path(__file__).resolve().parents[1] / "config" / "gorgon-0.1.0.yaml"
    cfg = load_config(cfg_path)
    assert cfg.block_mode == "paired"
    assert cfg.recurrent_mixer == "mamba2"
    assert cfg.use_block_attn_res is True
    assert cfg.use_engram is True
    assert cfg.fused_cross_entropy is True
    assert cfg.torch_compile_regional is True
    assert cfg.moe_latent_dim is None
    assert cfg.mtp_depth == 0

    # Defaults on plain MambaConfig remain False
    plain = MambaConfig(d_model=64, n_layers=2, head_dim=16)
    plain.validate()
    assert plain.fused_cross_entropy is False
    assert plain.torch_compile_regional is False

    wsd = parse_wsd_curriculum(cfg.wsd_curriculum)
    assert wsd.total_tokens == 30_000_000_000
    assert wsd.pre_decay_snapshot_tag == "0.1.0-stable-27B"
    assert wsd.pre_decay_snapshot_tokens() == 27_000_000_000
    assert wsd.stages[0].seq_len_warmup == (2048, 4096, 8192)

    spec = wsd.to_curriculum_spec()
    cur = to_length_curriculum(
        wsd,
        base_seq_len=8192,
        base_batch_size=4,
        grad_accum=8,
        total_tokens=30_000_000_000,
    )
    seq_lens = [s.seq_len for s in cur.stages]
    assert seq_lens == [2048, 4096, 8192, 32768, 65536]
    assert cur.stages[-1].until_frac == pytest.approx(1.0)
    assert spec.endswith(":65536")

    # Validation rejects non-monotonic seq_len_warmup or mismatched final seq_len
    with pytest.raises(ValueError, match="strictly increasing"):
        parse_wsd_curriculum([{"name": "s", "fraction": 1.0, "seq_len": 8192, "seq_len_warmup": [4096, 2048, 8192]}])
    with pytest.raises(ValueError, match="must end at stage seq_len"):
        parse_wsd_curriculum([{"name": "s", "fraction": 1.0, "seq_len": 8192, "seq_len_warmup": [2048, 4096]}])


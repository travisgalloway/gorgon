"""MoEBalancer policy — portable (no backend); Loss-Free-Balancing (#213) number machine."""

from src.model.blocks import MambaConfig
from src.train.moe_balance import (
    MoEBalancer,
    annealed_balance_rate,
    attach_balancer,
    balancer_for_config,
    sequence_aux_loss,
)


def _cfg(**over):
    base = dict(d_model=64, n_layers=4, head_dim=16, d_state=16, vocab_size=256,
                seq_len=32, precision="fp32")
    base.update(over)
    return MambaConfig(**base)


# --------------------------------------------------------------------------- #
# utilization_variance
# --------------------------------------------------------------------------- #
def test_utilization_variance_zero_for_perfectly_uniform_load():
    loads = [[10.0, 10.0, 10.0, 10.0]]
    assert MoEBalancer.utilization_variance(loads) == [0.0]


def test_utilization_variance_positive_for_collapsed_load():
    loads = [[40.0, 0.0, 0.0, 0.0]]
    var = MoEBalancer.utilization_variance(loads)[0]
    assert var > 0.0


def test_utilization_variance_zero_total_reports_zero_not_nan():
    loads = [[0.0, 0.0, 0.0, 0.0]]
    assert MoEBalancer.utilization_variance(loads) == [0.0]


def test_utilization_variance_per_layer():
    loads = [[10.0, 10.0], [40.0, 0.0]]
    var_uniform, var_collapsed = MoEBalancer.utilization_variance(loads)
    assert var_uniform == 0.0
    assert var_collapsed > var_uniform


def test_utilization_variance_invariant_to_uniform_scale():
    """The property that makes the `grad_checkpoint` double-count harmless (#213 D5):
    the metric reads load FRACTIONS, so scaling every count by 2 changes nothing."""
    loads = [[4.0, 13.0, 12.0, 3.0]]
    doubled = [[2 * x for x in loads[0]]]
    assert MoEBalancer.utilization_variance(loads) == MoEBalancer.utilization_variance(doubled)


# --------------------------------------------------------------------------- #
# update() — bias moves toward starved experts, away from overloaded ones
# --------------------------------------------------------------------------- #
def test_skewed_load_moves_bias_toward_starved_experts():
    b = MoEBalancer(n_layers=1, n_experts=2, rate=0.1)
    b.update([[10.0, 0.0]])          # expert 0 overloaded, expert 1 starved
    bias0, bias1 = b.biases()[0]
    assert bias1 > 0.0                # starved expert gains bias
    assert bias0 < 0.0                # overloaded expert loses bias
    assert bias1 == -bias0            # symmetric two-expert case, rate=0.1 either side


def test_update_is_a_noop_on_perfectly_balanced_load():
    b = MoEBalancer(n_layers=1, n_experts=3, rate=0.1)
    b.update([[5.0, 5.0, 5.0]])       # every expert exactly at the mean -> sign(0) == 0
    assert b.biases() == [[0.0, 0.0, 0.0]]


def test_update_covers_every_layer_independently():
    b = MoEBalancer(n_layers=2, n_experts=2, rate=0.1)
    b.update([[10.0, 0.0], [0.0, 10.0]])   # layer 0 and layer 1 skewed opposite ways
    (l0_0, l0_1), (l1_0, l1_1) = b.biases()
    assert l0_1 > 0.0 and l0_0 < 0.0
    assert l1_0 > 0.0 and l1_1 < 0.0


def test_update_is_invariant_to_uniform_scale_on_loads():
    """The other half of #213 D5: `update` reads only `sign(mean - load_i)`, so a
    doubled count vector (grad_checkpoint's recompute) produces the identical bias."""
    a = MoEBalancer(n_layers=1, n_experts=4, rate=0.1)
    b = MoEBalancer(n_layers=1, n_experts=4, rate=0.1)
    loads = [[4.0, 13.0, 12.0, 3.0]]
    a.update(loads)
    b.update([[2 * x for x in loads[0]]])
    assert a.biases() == b.biases()


def test_update_ignores_empty_layer_loads():
    b = MoEBalancer(n_layers=2, n_experts=2, rate=0.1)
    b.update([[], [10.0, 0.0]])
    assert b.biases()[0] == [0.0, 0.0]
    assert b.biases()[1][0] < 0.0


def test_update_raises_on_a_shape_mismatch():
    """A short/long `loads` means the model and the policy disagree about the MoE
    layout; `zip`-truncating it would silently stop steering some layer."""
    import pytest
    b = MoEBalancer(n_layers=2, n_experts=3, rate=0.1)
    with pytest.raises(ValueError, match="loads has 1 layers"):
        b.update([[1.0, 2.0, 3.0]])
    with pytest.raises(ValueError, match=r"loads\[1\] has 2 entries"):
        b.update([[1.0, 2.0, 3.0], [1.0, 2.0]])
    assert b.biases() == [[0.0] * 3, [0.0] * 3]        # nothing partially applied


def test_load_state_dict_raises_on_a_wrong_shaped_bias():
    """A PRESENT but wrong-shaped bias is a mismatched checkpoint, not a no-op."""
    import pytest
    b = MoEBalancer(n_layers=2, n_experts=3, rate=0.1)
    with pytest.raises(ValueError, match="bias has 1 layers"):
        b.load_state_dict({"bias": [[0.1, 0.2, 0.3]]})
    with pytest.raises(ValueError, match=r"bias\[0\] has 4 entries"):
        b.load_state_dict({"bias": [[0.1, 0.2, 0.3, 0.4], [0.0, 0.0, 0.0]]})


def test_load_state_dict_fills_an_empty_row_with_zeros():
    """An inactive router reads back as `[]`; adopting it must still leave a usable
    `[n_layers][n_experts]` bias rather than a ragged one."""
    b = MoEBalancer(n_layers=2, n_experts=3, rate=0.1)
    b.load_state_dict({"bias": [[0.1, 0.2, 0.3], []]})
    assert b.biases() == [[0.1, 0.2, 0.3], [0.0, 0.0, 0.0]]


def test_repeated_update_reduces_utilization_variance():
    """A toy closed-loop sanity check of the intended dynamics: if routing load shifts
    toward whichever expert currently holds the larger bias (the effect the router's
    biased-selection path is meant to produce), repeated `update()` calls converge the
    load distribution toward uniform — the de-collapse the real MLX router exercises."""
    n_experts = 4
    balancer = MoEBalancer(n_layers=1, n_experts=n_experts, rate=0.1)
    loads = [[100.0, 0.0, 0.0, 0.0]]   # fully collapsed onto expert 0
    first_var = MoEBalancer.utilization_variance(loads)[0]

    for _ in range(200):
        balancer.update(loads)
        bias = balancer.biases()[0]
        total = sum(loads[0])
        # Toy feedback: route mass proportional to (1 + bias), clipped nonnegative.
        weights = [max(0.0, 1.0 + bias[i]) for i in range(n_experts)]
        s = sum(weights) or 1.0
        loads = [[total * w / s for w in weights]]

    final_var = MoEBalancer.utilization_variance(loads)[0]
    assert final_var < first_var
    assert final_var < 0.01           # converges close to uniform


# --------------------------------------------------------------------------- #
# state_dict round trip / resume-safety
# --------------------------------------------------------------------------- #
def test_state_dict_round_trip():
    b = MoEBalancer(n_layers=2, n_experts=3, rate=0.1)
    b.update([[10.0, 0.0, 0.0], [0.0, 0.0, 10.0]])
    snap = b.state_dict()

    restored = MoEBalancer(n_layers=2, n_experts=3, rate=0.1)
    restored.load_state_dict(snap)
    assert restored.biases() == b.biases()
    # And it keeps evolving identically from there.
    b.update([[5.0, 5.0, 0.0], [0.0, 5.0, 5.0]])
    restored.update([[5.0, 5.0, 0.0], [0.0, 5.0, 5.0]])
    assert restored.biases() == b.biases()


def test_load_state_dict_seeds_from_a_model_read_back():
    """The D3 resume path: the bias rides in the portable weights, so the driver seeds
    the policy with `{"bias": model.moe_biases()}` rather than a checkpoint bundle."""
    b = MoEBalancer(n_layers=2, n_experts=3, rate=0.1)
    from_model = [[0.1, -0.2, 0.3], [-0.4, 0.5, 0.0]]
    b.load_state_dict({"bias": from_model})
    assert b.biases() == from_model
    b.biases()[0][0] = 99.0                       # biases() hands back copies
    assert b.biases() == from_model


def test_load_empty_state_is_noop():
    b = MoEBalancer(n_layers=1, n_experts=2, rate=0.1)
    b.update([[10.0, 0.0]])
    before = b.biases()
    b.load_state_dict({})
    assert b.biases() == before
    b.load_state_dict(None)            # resume with no balancer bundle
    assert b.biases() == before
    b.load_state_dict({"bias": None})  # bundle present, key nulled
    assert b.biases() == before
    b.load_state_dict({"bias": []})    # a dense/never-balanced model read back
    assert b.biases() == before


# --------------------------------------------------------------------------- #
# balancer_for_config — the single source of truth for config->balancer wiring
# --------------------------------------------------------------------------- #
def test_balancer_for_config_none_for_dense_config():
    cfg = _cfg()                       # moe_every is None
    assert balancer_for_config(cfg) is None


def test_balancer_for_config_none_when_balance_rate_unset():
    # MoE is on, but moe_balance_rate is the None default -> balancing OFF.
    cfg = _cfg(moe_every=2, n_experts=4, top_k=2)
    assert cfg.moe_balance_rate is None
    assert balancer_for_config(cfg) is None


def test_balancer_for_config_sized_balancer_when_rate_set():
    cfg = _cfg(moe_every=2, n_experts=4, top_k=2, moe_balance_rate=1e-3)
    b = balancer_for_config(cfg)
    assert isinstance(b, MoEBalancer)
    assert b.n_layers == cfg.n_moe_layers == 2
    assert b.n_experts == cfg.n_experts == 4
    assert b.rate == 1e-3
    assert b.biases() == [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]


def test_toy_moe_config_ships_with_balancing_off():
    """config/toy-moe.yaml must keep balancing OFF so every pre-#213 MoE test stays
    byte-identical."""
    from src.model.blocks import load_config
    cfg = load_config("config/toy-moe.yaml")
    assert cfg.moe_balance_rate is None
    assert balancer_for_config(cfg) is None


def test_validate_rejects_non_positive_balance_rate():
    import pytest
    for bad in (0.0, -1e-3):
        with pytest.raises(ValueError, match="moe_balance_rate"):
            _cfg(moe_every=2, n_experts=4, top_k=2, moe_balance_rate=bad).validate()
    _cfg(moe_every=2, n_experts=4, top_k=2, moe_balance_rate=1e-3).validate()   # no raise


# --------------------------------------------------------------------------- #
# attach_balancer — driver wiring, duck-typed so it needs no backend
# --------------------------------------------------------------------------- #
class _FakeModel:
    """The three-method slice of the backend model `attach_balancer` touches."""

    def __init__(self, biases):
        self._biases = biases
        self.pushed = None
        self.counting = False

    def moe_biases(self):
        return [list(b) for b in self._biases]

    def set_moe_biases(self, biases):
        self.pushed = [list(b) for b in biases]

    def set_moe_load_counting(self, flag):
        self.counting = bool(flag)


def test_attach_balancer_is_a_noop_when_balancing_off():
    m = _FakeModel([[], []])
    attach_balancer(None, m)
    assert m.pushed is None and m.counting is False


def test_attach_balancer_pushes_zero_bias_and_enables_counting_on_a_fresh_model():
    m = _FakeModel([[], []])                       # no bias in the weights yet
    b = MoEBalancer(n_layers=2, n_experts=3, rate=0.1)
    attach_balancer(b, m)
    assert b.biases() == [[0.0] * 3, [0.0] * 3]    # empty read-back left the init alone
    assert m.pushed == [[0.0] * 3, [0.0] * 3]      # pushed before the first step
    assert m.counting is True


def test_attach_balancer_adopts_the_bias_that_came_with_the_weights():
    loaded = [[0.1, -0.2, 0.3], [-0.4, 0.5, 0.0]]
    m = _FakeModel(loaded)
    b = MoEBalancer(n_layers=2, n_experts=3, rate=0.1)
    attach_balancer(b, m)
    assert b.biases() == loaded                    # policy seeded FROM the model (D3)
    assert m.pushed == loaded
    assert m.counting is True


def test_attach_balancer_ignores_a_partially_biased_read_back():
    """A model where only some MoE blocks carry a bias is not a usable seed (shape
    mismatch); keep the zero init rather than truncating the policy."""
    m = _FakeModel([[0.1, -0.2, 0.3], []])
    b = MoEBalancer(n_layers=2, n_experts=3, rate=0.1)
    attach_balancer(b, m)
    assert b.biases() == [[0.0] * 3, [0.0] * 3]


# --------------------------------------------------------------------------- #
# Global-batch accumulation + quantile / PID modes (#458)
# --------------------------------------------------------------------------- #
def test_global_batch_accumulation_preserves_microbatch_domain_specialization():
    """Two domain-skewed micro-batches (e.g. code vs prose) whose combined global batch
    is balanced must leave biases unchanged when accumulated across the global batch."""
    for mode in ("sign", "quantile", "pid", "id"):
        b = MoEBalancer(n_layers=1, n_experts=4, rate=0.1, mode=mode)
        b.accumulate([[20.0, 20.0, 0.0, 0.0]])   # micro-batch 1: domain A
        b.accumulate([[0.0, 0.0, 20.0, 20.0]])   # micro-batch 2: domain B
        assert b.biases() == [[0.0, 0.0, 0.0, 0.0]]  # no premature micro-batch update
        b.flush_and_update()
        assert b.biases() == [[0.0, 0.0, 0.0, 0.0]]


def test_global_batch_flush_invokes_load_reduce_before_update():
    """Distributed `load_reduce` sums across ranks before the balancer updates."""
    for mode in ("quantile", "id"):
        b = MoEBalancer(n_layers=1, n_experts=2, rate=0.1, mode=mode)
        b.accumulate([[10.0, 0.0]])
        # Peer rank had the complementary domain shard [[0.0, 10.0]] -> global sum [10, 10]
        b.flush_and_update(load_reduce=lambda local: [[local[0][0] + 0.0, local[0][1] + 10.0]])
        assert b.biases() == [[0.0, 0.0]]


def test_config_validates_moe_balance_mode_and_wires_balancer():
    import pytest

    for mode in ("sign", "quantile", "pid", "id"):
        cfg = _cfg(moe_every=2, n_experts=4, top_k=2, moe_balance_rate=0.01, moe_balance_mode=mode)
        cfg.validate()
        b = balancer_for_config(cfg)
        assert b is not None and b.mode == mode

    bad = _cfg(moe_every=2, n_experts=4, top_k=2, moe_balance_rate=0.01, moe_balance_mode="bogus")
    with pytest.raises(ValueError, match="unknown moe_balance_mode.*bogus"):
        bad.validate()


def test_config_validates_anneal_frac_and_seq_aux_alpha():
    import pytest

    for frac in (0.0, 0.04, 1.0):
        cfg = _cfg(
            moe_every=2, n_experts=4, top_k=2,
            moe_balance_rate=0.01, moe_balance_mode="id",
            moe_balance_anneal_frac=frac,
        )
        cfg.validate()
        b = balancer_for_config(cfg)
        assert b is not None and b.anneal_frac == frac

    for bad_frac in (-0.01, 1.01, True, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="moe_balance_anneal_frac"):
            _cfg(moe_balance_anneal_frac=bad_frac).validate()

    for alpha in (0.0, 1e-4, 0.5):
        _cfg(moe_seq_aux_loss_alpha=alpha).validate()

    for bad_alpha in (-1e-4, True, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="moe_seq_aux_loss_alpha"):
            _cfg(moe_seq_aux_loss_alpha=bad_alpha).validate()


def test_quantile_and_pid_balance_skewed_domain_routing_without_chatter():
    """Both `quantile` and `pid` modes drive collapsed global utilization toward balance
    over multi-step skewed-domain streams and remain scale-invariant."""
    for mode in ("quantile", "pid"):
        n_experts = 8
        b = MoEBalancer(n_layers=1, n_experts=n_experts, rate=0.2, mode=mode)
        # Scale invariance check
        b_scaled = MoEBalancer(n_layers=1, n_experts=n_experts, rate=0.2, mode=mode)
        b.update([[40.0, 20.0, 10.0, 10.0, 0.0, 0.0, 0.0, 0.0]])
        b_scaled.update([[80.0, 40.0, 20.0, 20.0, 0.0, 0.0, 0.0, 0.0]])
        assert b.biases() == b_scaled.biases()

        # Closed-loop de-collapse on 8 experts
        b2 = MoEBalancer(n_layers=1, n_experts=n_experts, rate=0.25, mode=mode)
        loads = [[100.0] + [0.0] * (n_experts - 1)]
        init_var = MoEBalancer.utilization_variance(loads)[0]
        for _ in range(150):
            b2.update(loads)
            bias = b2.biases()[0]
            weights = [max(0.0, 1.0 + bias[i]) for i in range(n_experts)]
            s = sum(weights) or 1.0
            loads = [[100.0 * w / s for w in weights]]
        final_var = MoEBalancer.utilization_variance(loads)[0]
        assert final_var < init_var
        assert final_var < 0.005, f"{mode} final_var={final_var}"


def test_pid_state_dict_round_trip():
    b = MoEBalancer(n_layers=1, n_experts=4, rate=0.1, mode="pid", ki=0.2, kd=0.05)
    b.update([[20.0, 10.0, 5.0, 5.0]])
    b.update([[15.0, 12.0, 8.0, 5.0]])
    snap = b.state_dict()
    assert "integral" in snap and "prev_error" in snap

    restored = MoEBalancer(n_layers=1, n_experts=4, rate=0.1, mode="pid", ki=0.2, kd=0.05)
    restored.load_state_dict(snap)
    b.update([[10.0, 10.0, 10.0, 10.0]])
    restored.update([[10.0, 10.0, 10.0, 10.0]])
    assert restored.biases() == b.biases()

    # Loading a bias-only snapshot resets PID integral/prev_error to zero
    restored.load_state_dict({"bias": [[0.0, 0.0, 0.0, 0.0]]})
    assert restored._integral == [[0.0, 0.0, 0.0, 0.0]]
    assert restored._prev_error == [[0.0, 0.0, 0.0, 0.0]]


# --------------------------------------------------------------------------- #
# ID Balancing (#491, arXiv:2609.39137)
# --------------------------------------------------------------------------- #
def test_id_balancing_skewed_domain_converges_without_oscillation():
    """Skewed-domain closed-loop traffic converges to bounded low MaxVio/MinVio and
    bias updates settle cleanly without sign-flipping equilibrium chatter."""
    n_experts = 8
    b = MoEBalancer(n_layers=1, n_experts=n_experts, rate=0.2, mode="id", kd=0.05)
    # Initial domain-skewed preference: experts 0-1 strongly favored, 4-7 starved.
    base_logits = [2.0, 1.5, 0.4, 0.2, -0.5, -0.8, -1.0, -1.2]
    deltas = []
    loads = [[100.0] + [0.0] * (n_experts - 1)]
    for _ in range(250):
        prev_bias = b.biases()[0]
        b.update(loads)
        bias = b.biases()[0]
        deltas.append(max(abs(a - c) for a, c in zip(bias, prev_bias)))
        # Smooth closed-loop routing response to base_logits + bias
        import math
        scores = [base_logits[i] + bias[i] for i in range(n_experts)]
        m = max(scores)
        exps = [math.exp(s - m) for s in scores]
        s_exp = sum(exps)
        loads = [[100.0 * e / s_exp for e in exps]]

    max_vios, min_vios = MoEBalancer.load_violations(loads)
    assert max_vios[0] < 0.05, f"MaxVio too high: {max_vios[0]}"
    assert min_vios[0] < 0.05, f"MinVio too high: {min_vios[0]}"
    # Equilibrium chatter vanished (final bias updates shrink well below rate)
    assert deltas[-1] < 1e-3, f"ID balancing still chattering: last delta={deltas[-1]}"


def test_id_balancing_zero_crossing_suppresses_derivative_kick():
    """When normalized load error crosses zero between consecutive steps, the conditional
    derivative term contributes zero (identical to kd=0.0), whereas same-sign errors do
    apply the derivative term and clamp against brake overshoot."""
    import pytest

    b_id = MoEBalancer(n_layers=1, n_experts=2, rate=0.1, mode="id", kd=0.5)
    b_no_d = MoEBalancer(n_layers=1, n_experts=2, rate=0.1, mode="id", kd=0.0)

    # Step 1 (initial): no prev_error yet -> both match (no spurious derivative kick).
    b_id.update([[15.0, 5.0]])     # mean=10, err=[-0.5, +0.5]
    b_no_d.update([[15.0, 5.0]])
    assert b_id.biases()[0] == pytest.approx(b_no_d.biases()[0])

    # Step 2 (zero-crossing): loads flip sign -> err=[+0.4, -0.4], derivative suppressed!
    before_id = b_id.biases()[0]
    b_id.update([[6.0, 14.0]])
    b_no_d.update([[6.0, 14.0]])
    delta_id = [a - c for a, c in zip(b_id.biases()[0], before_id)]
    assert delta_id == pytest.approx([0.1 * 0.4, 0.1 * -0.4])
    assert b_id.biases()[0] == pytest.approx(b_no_d.biases()[0])

    # Step 3 (same-sign worsening): err=[+0.8, -0.8], deriv=[+0.4, -0.4] -> raw=0.8+0.5*0.4=1.0
    before_id = b_id.biases()[0]
    b_id.update([[2.0, 18.0]])
    delta_same = [a - c for a, c in zip(b_id.biases()[0], before_id)]
    assert delta_same == pytest.approx([0.1 * 1.0, 0.1 * -1.0])

    # Step 4 (same-sign rapid drop with large kd): brake overshoot clamped to 0.0, never reverses sign.
    b_brake = MoEBalancer(n_layers=1, n_experts=2, rate=0.1, mode="id", kd=5.0)
    b_brake.update([[2.0, 18.0]])   # err=[+0.8, -0.8]
    before_brake = b_brake.biases()[0]
    b_brake.update([[9.0, 11.0]])   # err=[+0.1, -0.1], deriv=[-0.7, +0.7], raw=0.1-3.5<0 -> clamped 0.0
    assert b_brake.biases()[0] == pytest.approx(before_brake)


def test_id_balancing_uniform_scale_invariance():
    """Scaling every expert count by a positive constant (e.g. grad_checkpoint 2x)
    produces the exact same ID Balancing bias trajectory."""
    import pytest

    a = MoEBalancer(n_layers=2, n_experts=4, rate=0.1, mode="id", kd=0.2)
    b = MoEBalancer(n_layers=2, n_experts=4, rate=0.1, mode="id", kd=0.2)
    for loads in (
        [[40.0, 20.0, 10.0, 10.0], [5.0, 5.0, 30.0, 40.0]],
        [[30.0, 25.0, 15.0, 10.0], [10.0, 10.0, 25.0, 35.0]],
        [[10.0, 30.0, 25.0, 15.0], [25.0, 25.0, 15.0, 15.0]],
    ):
        a.update(loads)
        b.update([[3.5 * c for c in row] for row in loads])
    for row_a, row_b in zip(a.biases(), b.biases()):
        assert row_a == pytest.approx(row_b)


def test_id_balancing_state_dict_round_trip_and_bias_only_resume():
    import pytest

    b = MoEBalancer(n_layers=2, n_experts=4, rate=0.1, mode="id", kd=0.2)
    b.update([[20.0, 10.0, 5.0, 5.0], [5.0, 5.0, 15.0, 15.0]])
    b.update([[18.0, 11.0, 6.0, 5.0], [6.0, 6.0, 14.0, 14.0]])
    snap = b.state_dict()
    assert "prev_error" in snap and "has_prev" in snap
    assert snap["has_prev"] == [True, True]

    restored = MoEBalancer(n_layers=2, n_experts=4, rate=0.1, mode="id", kd=0.2)
    restored.load_state_dict(snap)
    next_loads = [[16.0, 12.0, 7.0, 5.0], [8.0, 8.0, 12.0, 12.0]]
    b.update(next_loads)
    restored.update(next_loads)
    for row_r, row_b in zip(restored.biases(), b.biases()):
        assert row_r == pytest.approx(row_b)

    # Restoring a bias-only snapshot resets derivative history cleanly without error
    restored.load_state_dict({"bias": [[0.1, -0.1, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]})
    assert restored._prev_error == [[0.0] * 4, [0.0] * 4]
    assert restored._has_prev == [False, False]


# --------------------------------------------------------------------------- #
# Late-stage gamma -> 0.0 bias-rate annealing (#491)
# --------------------------------------------------------------------------- #
def test_annealed_balance_rate_schedule():
    import pytest

    # Disabled (anneal_frac == 0.0): constant base_rate everywhere
    for prog in (0.0, 0.5, 0.96, 0.99, 1.0, 1.2):
        assert annealed_balance_rate(0.01, prog, 0.0) == pytest.approx(0.01)

    # Enabled (anneal_frac == 0.04): constant before 0.96, linear decay to 0.0 at 1.0
    assert annealed_balance_rate(0.01, 0.0, 0.04) == pytest.approx(0.01)
    assert annealed_balance_rate(0.01, 0.96, 0.04) == pytest.approx(0.01)
    assert annealed_balance_rate(0.01, 0.98, 0.04) == pytest.approx(0.005)
    assert annealed_balance_rate(0.01, 0.99, 0.04) == pytest.approx(0.0025)
    assert annealed_balance_rate(0.01, 1.0, 0.04) == pytest.approx(0.0)
    assert annealed_balance_rate(0.01, 1.05, 0.04) == pytest.approx(0.0)

    for bad in (-0.1, 1.5, True, float("nan")):
        with pytest.raises(ValueError, match="anneal_frac"):
            annealed_balance_rate(0.01, 0.5, bad)

    for bad_prog in (float("nan"), float("inf"), float("-inf"), True, False):
        with pytest.raises(ValueError, match="progress"):
            annealed_balance_rate(0.01, bad_prog, 0.04)
        with pytest.raises(ValueError, match="progress"):
            annealed_balance_rate(0.01, bad_prog, 0.0)


def test_balancer_set_progress_anneals_and_freezes_at_zero():
    import pytest

    b = MoEBalancer(n_layers=1, n_experts=2, rate=0.1, mode="id", anneal_frac=0.04)
    assert b.set_progress(0.5) == pytest.approx(0.1)
    b.update([[15.0, 5.0]])
    assert b.biases()[0] != [0.0, 0.0]

    assert b.set_progress(0.98) == pytest.approx(0.05)
    assert b.set_progress(1.0) == pytest.approx(0.0)
    frozen_bias = b.biases()
    b.update([[20.0, 0.0]])
    assert b.biases() == frozen_bias


def test_train_loop_wires_balancer_anneal_progress():
    """src/train/loop.py drives `balancer.set_progress(tokens_seen / total_tokens)` each step."""
    import numpy as np
    import pytest
    from src.train.loop import TrainConfig, train

    class _DummyLoader:
        seq_len = 8
        batch_size = 2
        rng = np.random.default_rng(0)

        def __len__(self):
            return 20

        def epoch(self, reseed=None, skip_batches=0):
            arr = np.zeros((2, 8), dtype=np.int32)
            for _ in range(20 - skip_batches):
                yield (arr, arr)

    b = MoEBalancer(n_layers=1, n_experts=2, rate=0.1, mode="id", anneal_frac=0.2)
    seen_rates = []

    def fake_step(model, micro, lr):
        seen_rates.append(b.rate)
        b.update([[15.0, 5.0]])
        return {"loss": 1.0, "grad_norm": 0.1}

    cfg = TrainConfig(total_steps=10, warmup_steps=1, grad_accum=1, log_every=100)
    train(object(), _DummyLoader(), cfg, fake_step, logger=lambda _: None, balancer=b)

    assert len(seen_rates) == 10
    # Steps 0..8 correspond to progress 0.0..0.8 (constant base_rate=0.1);
    # step 9 is progress 0.9 -> midpoint of [0.8, 1.0] anneal window -> 0.05.
    assert seen_rates[:9] == pytest.approx([0.1] * 9)
    assert seen_rates[9] == pytest.approx(0.05)


# --------------------------------------------------------------------------- #
# Portable sequence-wise balance loss (#491, DeepSeek-V3 arXiv:2412.19437)
# --------------------------------------------------------------------------- #
def test_sequence_aux_loss_uniform_equals_alpha():
    import pytest

    # B=1, T=4, E=4, k=2: every expert selected exactly twice -> f_i = (4 / (2*4)) * 2 = 1.0
    probs = [[
        [0.4, 0.3, 0.2, 0.1],
        [0.1, 0.5, 0.2, 0.2],
        [0.25, 0.25, 0.25, 0.25],
        [0.15, 0.15, 0.35, 0.35],
    ]]
    mask = [[
        [1, 1, 0, 0],
        [0, 1, 1, 0],
        [0, 0, 1, 1],
        [1, 0, 0, 1],
    ]]
    assert sequence_aux_loss(probs, mask, alpha=1e-4) == pytest.approx(1e-4, rel=1e-6)
    # 2D (T, E) convenience input matches 3D (1, T, E)
    assert sequence_aux_loss(probs[0], mask[0], alpha=1e-4) == pytest.approx(1e-4, rel=1e-6)


def test_sequence_aux_loss_collapsed_strictly_higher_than_alpha():
    import pytest

    # B=1, T=4, E=4, k=2: all tokens route to experts 0 and 1 with probs [0.45, 0.45, 0.05, 0.05]
    probs = [[[0.45, 0.45, 0.05, 0.05]] * 4]
    mask = [[[1, 1, 0, 0]] * 4]
    # f = [2, 2, 0, 0], P = [0.45, 0.45, 0.05, 0.05] -> sum(f*P) = 1.8 -> loss = 1.8e-4
    loss = sequence_aux_loss(probs, mask, alpha=1e-4)
    assert loss > 1e-4
    assert loss == pytest.approx(1.8e-4, rel=1e-6)


def test_sequence_aux_loss_zero_alpha_returns_zero():
    import pytest

    probs = [[[0.9, 0.1, 0.0, 0.0]] * 4]
    mask = [[[1, 1, 0, 0]] * 4]
    assert sequence_aux_loss(probs, mask, alpha=0.0) == 0.0

    for bad in (-1e-4, True, float("nan")):
        with pytest.raises(ValueError, match="alpha"):
            sequence_aux_loss(probs, mask, alpha=bad)

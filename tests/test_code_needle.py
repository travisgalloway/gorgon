"""Portable tests for the RULER-over-code needle probe (#221, `src/eval/code_needle.py`)."""

import numpy as np
import pytest

from src.eval.code_needle import (
    ANCHOR_COPY_CONTEXT_LENS,
    DEFAULT_DEPTHS,
    LONG_CONTEXT_DRIFT_LENS,
    SUPPORTED_VARIANTS,
    anchor_copy_query_text,
    bucket_name,
    build_needle_instances,
    evaluate_code_needle,
    evaluate_code_needle_state_drift,
    format_hashline_line,
    hashline_hash,
    multivalue_needle_text,
    multivalue_query_text,
    needle_text,
    normalize_line_for_hash,
    query_text,
    var_tracking_query_text,
)
from src.eval.code_suite import StubCausalModel, load_code_files, make_byte_encoder

HAYSTACK = "eval_sets/code_needle/haystack.jsonl"


class _ScriptedModel:
    """Predicts `script[t]` at position `t` — position-only, hence causal. Used to prove the
    scored span is exactly the value's tokens."""

    def __init__(self, script, vocab_size=256, hot=50.0):
        self.script = np.asarray(script, dtype=np.int64)
        self.vocab_size = vocab_size
        self.hot = hot

    def forward(self, inputs):
        inputs = np.asarray(inputs)
        b, length = inputs.shape
        out = np.full((b, length, self.vocab_size), -self.hot, dtype=np.float32)
        for t in range(min(length, self.script.size)):
            out[:, t, int(self.script[t]) % self.vocab_size] = self.hot
        return out


def _fillers():
    return load_code_files(HAYSTACK)


def _build(seed=0, **kw):
    kw.setdefault("context_lens", (512,))
    kw.setdefault("depths", (0.0, 0.5, 1.0))
    return build_needle_instances(_fillers(), make_byte_encoder(),
                                  np.random.default_rng(seed), **kw)


# --------------------------------------------------------------------------------------- #
# Grid construction
# --------------------------------------------------------------------------------------- #

def test_every_instance_is_exactly_context_len_tokens():
    """The token budget is exact — the haystack's last filler is truncated to hit it — so a
    depth comparison across cells is not confounded by different context lengths."""
    for inst in _build(context_lens=(512, 1024), depths=DEFAULT_DEPTHS):
        assert inst.tokens.size == inst.context_len


def test_the_needle_and_the_query_are_both_present():
    encode = make_byte_encoder()
    for inst in _build():
        text = bytes(int(t) for t in inst.tokens).decode("utf-8", "replace")
        assert needle_text(inst.key, inst.value).strip() in text
        assert query_text(inst.key).strip() in text
        # The scored span is the value's own tokens, at the very end of the row.
        assert list(inst.tokens[inst.span_start:]) == list(encode(inst.value))
        assert inst.span_len == len(list(encode(inst.value)))


def test_depth_moves_the_needle_monotonically():
    by_depth = {inst.depth: inst for inst in _build(context_lens=(1024,),
                                                    depths=(0.0, 0.5, 1.0))}
    # `distance` is measured from the end of the needle to the scored span, so a deeper
    # needle is a SHORTER distance. That ordering is the whole point of the grid.
    assert by_depth[0.0].distance > by_depth[0.5].distance > by_depth[1.0].distance


def test_grid_covers_every_requested_cell():
    ctxs, depths = (512, 1024), (0.0, 0.5)
    got = {i.bucket for i in _build(context_lens=ctxs, depths=depths)}
    assert got == {bucket_name(c, d) for c in ctxs for d in depths}


def test_multikey_plants_more_needles_without_changing_the_budget():
    single = _build(context_lens=(1024,), depths=(0.5,), variants=("single",))[0]
    multi = _build(context_lens=(1024,), depths=(0.5,), variants=("multikey",),
                   n_needles=4)[0]
    assert single.n_needles == 1 and multi.n_needles == 4
    assert single.tokens.size == multi.tokens.size == 1024
    text = bytes(int(t) for t in multi.tokens).decode("utf-8", "replace")
    assert text.count("GORGON_NEEDLE_") >= 4 + 1     # 4 planted + the query's reference


def test_a_context_too_small_for_the_needle_yields_no_instance():
    """An unreachable cell produces NO instance — it is reported as an empty bucket, never
    as a zero score."""
    assert _build(context_lens=(16,), depths=(0.5,)) == []


def test_same_seed_reproduces_the_grid_exactly():
    a, b = _build(seed=11), _build(seed=11)
    assert [i.id for i in a] == [i.id for i in b]
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x.tokens, y.tokens)
        assert (x.key, x.value, x.distance, x.span_start) == (y.key, y.value, y.distance,
                                                              y.span_start)


def test_different_seeds_draw_different_needles():
    assert {i.value for i in _build(seed=1)} != {i.value for i in _build(seed=2)}


def test_unknown_variant_is_rejected():
    with pytest.raises(ValueError, match="unknown needle variant"):
        _build(variants=("bogus_variant",))


def test_n_needles_must_be_positive():
    with pytest.raises(ValueError):
        _build(variants=("multikey",), n_needles=0)


# --------------------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------------------- #

def test_mask_covers_exactly_the_value_span():
    inst = _build(context_lens=(512,), depths=(0.5,))[0]
    model = _ScriptedModel(inst.tokens[1:])          # perfect next-token oracle, positionally
    res = evaluate_code_needle(model, [inst], batch_size=1, context_lens=(512,), depths=(0.5,))
    rec = res["records"][0]
    assert rec["n_scored_tokens"] == inst.span_len
    assert rec["ce_nats"] < 1e-6
    assert rec["exact_match"] == 1.0 and rec["token_accuracy"] == 1.0


def test_a_span_shifted_by_one_would_be_caught():
    inst = _build(context_lens=(512,), depths=(0.5,))[0]
    model = _ScriptedModel(inst.tokens[2:])          # off by one
    res = evaluate_code_needle(model, [inst], batch_size=1, context_lens=(512,), depths=(0.5,))
    assert res["records"][0]["ce_nats"] > 1.0
    assert res["records"][0]["exact_match"] == 0.0


def test_records_use_the_shared_schema_and_report_every_grid_cell():
    from src.eval.code_suite import RECORD_FIELDS

    ctxs, depths = (512,), (0.0, 0.5, 1.0)
    instances = _build(context_lens=ctxs, depths=depths)
    res = evaluate_code_needle(StubCausalModel(vocab_size=256, seed=0), instances,
                               batch_size=2, context_lens=ctxs, depths=depths)
    for rec in res["records"]:
        assert tuple(sorted(rec)) == tuple(sorted(RECORD_FIELDS))
        assert rec["suite"] == "code_needle"
    assert list(res["by_bucket"]) == [bucket_name(c, d) for c in ctxs for d in depths]


def test_an_unreachable_cell_is_reported_as_none_not_dropped():
    """A cell with no instances must stay visible in the table — a missing cell and a
    measured-zero cell must not look alike."""
    instances = _build(context_lens=(512,), depths=(0.5,))
    res = evaluate_code_needle(StubCausalModel(vocab_size=256, seed=0), instances,
                               batch_size=1, context_lens=(512, 99999), depths=(0.5,))
    assert res["by_bucket"][bucket_name(512, 0.5)] is not None
    assert res["by_bucket"][bucket_name(99999, 0.5)] is None


def test_batching_does_not_change_a_score():
    instances = _build(context_lens=(512, 1024), depths=(0.0, 1.0))
    model = StubCausalModel(vocab_size=256, seed=4)
    one = evaluate_code_needle(model, instances, batch_size=1, context_lens=(512, 1024),
                               depths=(0.0, 1.0))["records"]
    many = evaluate_code_needle(model, instances, batch_size=8, context_lens=(512, 1024),
                                depths=(0.0, 1.0))["records"]
    for a, b in zip(one, many):
        assert a["ce_nats"] == pytest.approx(b["ce_nats"], rel=1e-12)


# --------------------------------------------------------------------------------------- #
# Long-context state-drift gate (#462)
# --------------------------------------------------------------------------------------- #
class _FakeRecurrentConfig:
    n_layers = 2
    block_mode = "sequential"
    use_engram = False

    def is_attention_layer(self, i: int) -> bool:
        return i == 1

    def is_moe_layer(self, i: int) -> bool:
        return False


class _StubStatefulModel(StubCausalModel):
    def __init__(self, state_matrix: np.ndarray, *, vocab_size: int = 256, seed: int = 0):
        super().__init__(vocab_size=vocab_size, seed=seed)
        self.config = _FakeRecurrentConfig()
        self._state_matrix = np.asarray(state_matrix, dtype=np.float32)

    def prefill(self, inputs, last_only: bool = True):
        logits = self.forward(inputs)
        # Layer 0 = Mamba (conv_s, S_s), Layer 1 = Attention (k, v)
        conv_s = np.zeros((1, 4, 8), dtype=np.float32)
        kv_s = (np.zeros((1, 2, 1, 4), dtype=np.float32), np.zeros((1, 2, 1, 4), dtype=np.float32))
        state = [(conv_s, self._state_matrix.copy()), kv_s]
        return logits[:, -1:] if last_only else logits, state


def test_long_context_drift_ladder_builds_32k_to_128k_instances():
    assert LONG_CONTEXT_DRIFT_LENS == (32768, 65536, 131072)
    instances = _build(context_lens=LONG_CONTEXT_DRIFT_LENS, depths=(0.5,))
    assert [inst.context_len for inst in instances] == [32768, 65536, 131072]
    assert [inst.tokens.size for inst in instances] == [32768, 65536, 131072]


def test_state_drift_gate_passes_within_ceiling_and_fails_on_excess_nan_or_empty():
    instances = _build(context_lens=(512,), depths=(0.5,))
    base_state = np.ones((1, 2, 4, 4), dtype=np.float32)

    fp_m = _StubStatefulModel(base_state, seed=0)
    q_close = _StubStatefulModel(base_state * 1.05, seed=0)
    q_far = _StubStatefulModel(base_state * 2.0, seed=0)
    q_nan = _StubStatefulModel(np.full_like(base_state, float("nan")), seed=0)

    res_ok = evaluate_code_needle_state_drift(
        fp_m, q_close, instances, max_rel_state_drift=0.25,
        context_lens=(512,), depths=(0.5,),
    )
    assert res_ok["ok"] is True
    assert res_ok["max_rel_state_drift"] == pytest.approx(0.05, rel=1e-4)
    assert "layer_0" in res_ok["per_layer_max_drift"]
    assert "layer_1" not in res_ok["per_layer_max_drift"]  # attention layer skipped

    res_far = evaluate_code_needle_state_drift(
        fp_m, q_far, instances, max_rel_state_drift=0.25,
        context_lens=(512,), depths=(0.5,),
    )
    assert res_far["ok"] is False
    assert res_far["max_rel_state_drift"] == pytest.approx(1.0, rel=1e-4)

    res_nan = evaluate_code_needle_state_drift(
        fp_m, q_nan, instances, max_rel_state_drift=0.25,
        context_lens=(512,), depths=(0.5,),
    )
    assert res_nan["ok"] is False
    assert "non-finite" in res_nan["error"]

    # Anti-vacuous on empty instances
    res_empty = evaluate_code_needle_state_drift(
        fp_m, q_close, [], max_rel_state_drift=0.25,
        context_lens=(512,), depths=(0.5,),
    )
    assert res_empty["ok"] is False
    assert "empty" in res_empty["error"]


@pytest.mark.parametrize("bad_ce_delta", [float("nan"), float("inf"), -0.1, True, False, "0.5"])
def test_state_drift_gate_rejects_invalid_max_ce_delta(bad_ce_delta):
    instances = _build(context_lens=(512,), depths=(0.5,))
    base_state = np.ones((1, 2, 4, 4), dtype=np.float32)
    fp_m = _StubStatefulModel(base_state, seed=0)
    q_m = _StubStatefulModel(base_state, seed=0)

    res = evaluate_code_needle_state_drift(
        fp_m, q_m, instances, max_rel_state_drift=0.25, max_ce_delta=bad_ce_delta,
        context_lens=(512,), depths=(0.5,),
    )
    assert res["ok"] is False
    assert "max_ce_delta" in res["error"]


def test_state_drift_gate_reports_both_ce_and_drift_errors():
    instances = _build(context_lens=(512,), depths=(0.5,))
    base_state = np.ones((1, 2, 4, 4), dtype=np.float32)

    # Perfect oracle logits for fp_m vs random logits for q_m ensures q_ce - fp_ce > 0.01
    class _OracleStatefulModel(_ScriptedModel):
        def __init__(self, script, state_matrix):
            super().__init__(script)
            self.config = _FakeRecurrentConfig()
            self._state_matrix = np.asarray(state_matrix, dtype=np.float32)

        def prefill(self, inputs, last_only: bool = True):
            logits = self.forward(inputs)
            conv_s = np.zeros((1, 4, 8), dtype=np.float32)
            kv_s = (np.zeros((1, 2, 1, 4), dtype=np.float32), np.zeros((1, 2, 1, 4), dtype=np.float32))
            return logits[:, -1:] if last_only else logits, [(conv_s, self._state_matrix.copy()), kv_s]

    fp_m = _OracleStatefulModel(instances[0].tokens[1:], base_state)
    q_m = _StubStatefulModel(base_state * 3.0, seed=1)

    res = evaluate_code_needle_state_drift(
        fp_m, q_m, instances, max_rel_state_drift=0.25, max_ce_delta=0.01,
        context_lens=(512,), depths=(0.5,),
    )
    assert res["ok"] is False
    assert "max_ce_delta" in res["error"]
    assert "max_rel_state_drift" in res["error"]


# --------------------------------------------------------------------------------------- #
# Hashline helper parity & #599 variants (multivalue, var_tracking, anchor_copy)
# --------------------------------------------------------------------------------------- #

def test_hashline_helpers_match_gorgon_tools_read_rs_vectors():
    """Pure-stdlib Hashline helpers match `harness/crates/gorgon-tools/src/read.rs` byte-for-byte."""
    # Empty and whitespace-only lines hash SHA-256("") -> "e3b0..."
    assert normalize_line_for_hash("   \t\r", is_first_line=False) == ""
    assert hashline_hash("", is_first_line=False) == "e3b0"
    assert hashline_hash("   \t\r", is_first_line=False) == "e3b0"
    assert hashline_hash("", is_first_line=False, hash_len=2) == "e3"
    assert hashline_hash("", is_first_line=False, hash_len=3) == "e3b"

    # Blank line formatting parity with `read.rs::blank_lines_receive_first_class_content_anchors`
    assert format_hashline_line(2, "") == ("e3b0", "2:e3b0| ")
    assert format_hashline_line(3, "   \t") == ("e3b0", "3:e3b0|    \t")

    # BOM + CRLF + trailing whitespace invariance on line 1 (`read.rs::hashes_are_invariant_*`)
    h_lf = hashline_hash("fn main() {", is_first_line=True)
    h_bom = hashline_hash("\ufefffn main() {   \t\r", is_first_line=True)
    assert h_lf == h_bom
    assert len(h_lf) == 4 and h_lf == h_lf.lower()

    # Leading BOM is stripped on line 1 display text, but NOT stripped on line 2
    h1, fmt1 = format_hashline_line(1, "\ufefffn main() {   \t\r")
    assert h1 == h_lf
    assert fmt1 == f"1:{h_lf}| fn main() {{   \t"
    assert hashline_hash("\ufefffn main() {", is_first_line=False) != h_lf

    for bad_len in (0, 1, 5, -1, True, "4"):
        with pytest.raises(ValueError, match="hash_len"):
            hashline_hash("abc", hash_len=bad_len)
    with pytest.raises(ValueError, match="line_number"):
        format_hashline_line(0, "abc")


def test_multivalue_plants_distinct_values_in_order_and_scores_exact_span():
    encode = make_byte_encoder()
    assert "multivalue" in SUPPORTED_VARIANTS

    instances = _build(
        seed=17,
        context_lens=(1024,),
        depths=(0.0, 0.5, 1.0),
        variants=("multivalue",),
        n_needles=4,
    )
    assert len(instances) == 3
    by_depth = {inst.depth: inst for inst in instances}
    assert by_depth[0.0].distance > by_depth[0.5].distance > by_depth[1.0].distance

    for inst in instances:
        assert inst.tokens.size == 1024
        assert inst.variant == "multivalue"
        assert inst.n_needles == 4
        values = inst.value.split(", ")
        assert len(values) == 4 and len(set(values)) == 4
        text = bytes(int(t) for t in inst.tokens).decode("utf-8", "replace")
        # All 4 push statements appear in exact planted order before the query.
        positions = [text.index(multivalue_needle_text(inst.key, v).strip()) for v in values]
        assert positions == sorted(positions)
        assert multivalue_query_text(inst.key).strip() in text
        assert list(inst.tokens[inst.span_start:]) == list(encode(inst.value))

    # Deterministic seed reproduction
    again = _build(
        seed=17, context_lens=(1024,), depths=(0.0, 0.5, 1.0), variants=("multivalue",), n_needles=4
    )
    for a, b in zip(instances, again):
        np.testing.assert_array_equal(a.tokens, b.tokens)
        assert a.value == b.value

    # Oracle exact-span scoring + off-by-one anti-vacuity
    inst = by_depth[0.5]
    res_ok = evaluate_code_needle(
        _ScriptedModel(inst.tokens[1:]), [inst], batch_size=1, context_lens=(1024,), depths=(0.5,)
    )
    assert res_ok["records"][0]["exact_match"] == 1.0
    assert res_ok["records"][0]["ce_nats"] < 1e-6

    res_bad = evaluate_code_needle(
        _ScriptedModel(inst.tokens[2:]), [inst], batch_size=1, context_lens=(1024,), depths=(0.5,)
    )
    assert res_bad["records"][0]["exact_match"] == 0.0

    # Validation & anti-vacuous unreachable cell
    with pytest.raises(ValueError, match="n_needles must be >= 2"):
        _build(variants=("multivalue",), n_needles=1)
    assert _build(context_lens=(16,), depths=(0.5,), variants=("multivalue",), n_needles=3) == []


def test_var_tracking_chains_causal_aliases_and_scores_root_value():
    import re

    encode = make_byte_encoder()
    assert "var_tracking" in SUPPORTED_VARIANTS

    instances = _build(
        seed=23,
        context_lens=(1024,),
        depths=(0.0, 0.5, 1.0),
        variants=("var_tracking",),
        n_needles=4,
    )
    assert len(instances) == 3
    by_depth = {inst.depth: inst for inst in instances}
    assert by_depth[0.0].distance > by_depth[0.5].distance > by_depth[1.0].distance

    for inst in instances:
        assert inst.tokens.size == 1024
        assert inst.variant == "var_tracking"
        assert inst.n_needles == 4
        text = bytes(int(t) for t in inst.tokens).decode("utf-8", "replace")
        # Reconstruct causal chain from root value to terminal alias `inst.key`.
        root_m = re.search(rf'const (gorgonVar_[A-Z0-9]+) = "{re.escape(inst.value)}";', text)
        assert root_m is not None
        prev_var = root_m.group(1)
        prev_pos = root_m.end()
        hops = 0
        for hop_m in re.finditer(r"const (gorgonVar_[A-Z0-9]+) = (gorgonVar_[A-Z0-9]+);", text):
            assert hop_m.group(2) == prev_var
            assert hop_m.start() >= prev_pos
            prev_var = hop_m.group(1)
            prev_pos = hop_m.end()
            hops += 1
        assert hops == 3
        assert prev_var == inst.key
        assert var_tracking_query_text(inst.key).strip() in text
        assert list(inst.tokens[inst.span_start:]) == list(encode(inst.value))

    # Oracle exact-span scoring + off-by-one anti-vacuity
    inst = by_depth[0.5]
    res_ok = evaluate_code_needle(
        _ScriptedModel(inst.tokens[1:]), [inst], batch_size=1, context_lens=(1024,), depths=(0.5,)
    )
    assert res_ok["records"][0]["exact_match"] == 1.0
    assert res_ok["records"][0]["ce_nats"] < 1e-6

    res_bad = evaluate_code_needle(
        _ScriptedModel(inst.tokens[2:]), [inst], batch_size=1, context_lens=(1024,), depths=(0.5,)
    )
    assert res_bad["records"][0]["exact_match"] == 0.0

    with pytest.raises(ValueError, match="n_needles must be >= 2"):
        _build(variants=("var_tracking",), n_needles=1)
    assert _build(context_lens=(16,), depths=(0.5,), variants=("var_tracking",), n_needles=3) == []


def test_anchor_copy_builds_hashline_haystack_and_scores_exact_anchor():
    encode = make_byte_encoder()
    assert ANCHOR_COPY_CONTEXT_LENS == (8192, 16384, 32768, 65536)
    assert "anchor_copy" in SUPPORTED_VARIANTS

    # Verify full 8K-64K ladder builds exact token lengths
    ladder = _build(
        seed=31,
        context_lens=ANCHOR_COPY_CONTEXT_LENS,
        depths=(0.5,),
        variants=("anchor_copy",),
    )
    assert [inst.context_len for inst in ladder] == [8192, 16384, 32768, 65536]
    assert [inst.tokens.size for inst in ladder] == [8192, 16384, 32768, 65536]

    # Verify Hashline anchor format, depth ordering, and hash_len in 2..=4
    for hlen in (2, 3, 4):
        instances = _build(
            seed=37,
            context_lens=(1024,),
            depths=(0.0, 0.5, 1.0),
            variants=("anchor_copy",),
            hash_len=hlen,
        )
        by_depth = {inst.depth: inst for inst in instances}
        assert by_depth[0.0].distance > by_depth[0.5].distance > by_depth[1.0].distance
        for inst in instances:
            assert inst.tokens.size == 1024
            line_str, digest = inst.value.split(":")
            line_num = int(line_str)
            assert line_num >= 1 and len(digest) == hlen and digest == digest.lower()
            text = bytes(int(t) for t in inst.tokens).decode("utf-8", "replace")
            expected_prefix = f"{line_num}:{digest}| export const GORGON_ANCHOR_{inst.key} = "
            assert expected_prefix in text
            # Re-verify hash directly against the planted line text
            planted_line = next(
                ln for ln in text.splitlines() if ln.startswith(expected_prefix)
            )
            raw_body = planted_line.split("| ", 1)[1]
            assert hashline_hash(raw_body, is_first_line=(line_num == 1), hash_len=hlen) == digest
            assert anchor_copy_query_text(inst.key).strip() in text
            assert list(inst.tokens[inst.span_start:]) == list(encode(inst.value))

    # Oracle exact-span scoring + off-by-one anti-vacuity + unreachable cell as None
    inst = _build(seed=41, context_lens=(1024,), depths=(0.5,), variants=("anchor_copy",))[0]
    res_ok = evaluate_code_needle(
        _ScriptedModel(inst.tokens[1:]),
        [inst],
        batch_size=1,
        context_lens=(1024, 16),
        depths=(0.5,),
    )
    assert res_ok["records"][0]["exact_match"] == 1.0
    assert res_ok["records"][0]["ce_nats"] < 1e-6
    assert res_ok["by_bucket"][bucket_name(16, 0.5)] is None

    res_bad = evaluate_code_needle(
        _ScriptedModel(inst.tokens[2:]), [inst], batch_size=1, context_lens=(1024,), depths=(0.5,)
    )
    assert res_bad["records"][0]["exact_match"] == 0.0

    assert _build(context_lens=(16,), depths=(0.5,), variants=("anchor_copy",)) == []
    for bad_len in (1, 5):
        with pytest.raises(ValueError, match="hash_len"):
            _build(variants=("anchor_copy",), hash_len=bad_len)

    # Suffix-fill cycle guard raises ValueError when filler lines encode to zero tokens
    def _zero_filler_encode(s: str):
        if "GORGON_ANCHOR_" in s or ":" in s and "|" not in s:
            return encode(s)
        return []

    with pytest.raises(ValueError, match="zero tokens"):
        build_needle_instances(
            [{"path": "a.ts", "text": "const x = 1;\n"}],
            _zero_filler_encode,
            np.random.default_rng(0),
            context_lens=(256,),
            depths=(0.0,),
            variants=("anchor_copy",),
        )



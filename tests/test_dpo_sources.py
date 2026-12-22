"""Clean-license DPO preference sources (#77).

Hermetic — no network, no model. The OASST1 ranking pairs, SHP mapping, and on-policy
pair construction are the contract; verified end to end through `build_dpo_records`.
"""

import pytest

from src.data.dpo_sources import (SOURCE_LICENSES, build_oasst1_prefs, iter_clean_dpo,
                                  pairs_from_scored, shp_to_pref)
from src.data.dpo_data import build_dpo_records
from src.data.tokenize import ByteTokenizer


def test_oasst1_prefs_rank_best_vs_worst():
    rows = [
        {"message_id": "p", "parent_id": None, "role": "prompter", "text": "Q?", "lang": "en"},
        {"message_id": "a", "parent_id": "p", "role": "assistant", "text": "best", "rank": 0, "lang": "en"},
        {"message_id": "b", "parent_id": "p", "role": "assistant", "text": "mid", "rank": 1, "lang": "en"},
        {"message_id": "c", "parent_id": "p", "role": "assistant", "text": "worst", "rank": 2, "lang": "en"},
    ]
    recs = list(build_oasst1_prefs(rows))
    assert len(recs) == 1
    r = recs[0]
    assert r["prompt"] == "Q?"
    assert r["chosen"][0]["content"] == "best" and r["rejected"][0]["content"] == "worst"
    assert r["source"] == "oasst1" and r["license"] == "apache-2.0"


def test_oasst1_prefs_needs_two_ranked_children():
    rows = [
        {"message_id": "p", "parent_id": None, "role": "prompter", "text": "Q?", "lang": "en"},
        {"message_id": "a", "parent_id": "p", "role": "assistant", "text": "only", "rank": 0, "lang": "en"},
    ]
    assert list(build_oasst1_prefs(rows)) == []


def test_shp_to_pref_uses_label():
    a = {"history": "ctx", "human_ref_A": "A", "human_ref_B": "B", "labels": 1}
    b = {"history": "ctx", "human_ref_A": "A", "human_ref_B": "B", "labels": 0}
    ra, rb = shp_to_pref(a), shp_to_pref(b)
    assert ra["chosen"][0]["content"] == "A" and ra["rejected"][0]["content"] == "B"
    assert rb["chosen"][0]["content"] == "B" and rb["rejected"][0]["content"] == "A"
    assert shp_to_pref({"history": "", "human_ref_A": "A", "human_ref_B": "B"}) is None
    # non-binary / missing labels are rejected, not silently treated as "prefer B"
    assert shp_to_pref({"history": "c", "human_ref_A": "A", "human_ref_B": "B"}) is None
    assert shp_to_pref({"history": "c", "human_ref_A": "A", "human_ref_B": "B", "labels": 2}) is None


def test_pairs_from_scored_best_vs_worst():
    pref = pairs_from_scored("prompt", [("low", 0.1), ("high", 0.9), ("mid", 0.5)])
    assert pref["chosen"][0]["content"] == "high" and pref["rejected"][0]["content"] == "low"
    assert pref["source"] == "onpolicy" and pref["license"] == "cc0"
    # need >= 2 distinct-scored non-empty candidates
    assert pairs_from_scored("p", [("only", 0.5)]) is None
    assert pairs_from_scored("p", [("a", 0.5), ("b", 0.5)]) is None
    assert pairs_from_scored("p", [("", 0.1), ("x", 0.9)]) is None
    assert pairs_from_scored("  ", [("a", 0.1), ("b", 0.9)]) is None   # empty prompt
    assert pairs_from_scored("p", [("same", 0.1), ("same", 0.9)]) is None   # identical text


def test_prefs_feed_build_dpo_records():
    rows = [
        {"message_id": "p", "parent_id": None, "role": "prompter", "text": "Hello?", "lang": "en"},
        {"message_id": "a", "parent_id": "p", "role": "assistant", "text": "Good answer here", "rank": 0, "lang": "en"},
        {"message_id": "b", "parent_id": "p", "role": "assistant", "text": "Bad answer", "rank": 1, "lang": "en"},
    ]
    prefs = list(build_oasst1_prefs(rows))
    prefs.append(pairs_from_scored("Q?", [("worse one", 0.2), ("better one", 0.8)]))
    tok = ByteTokenizer()
    stats: dict = {}
    out = list(build_dpo_records(prefs, tok, stats=stats))
    assert out and stats["kept"] == len(out)
    r = out[0]
    assert {"chosen_input_ids", "chosen_mask", "rejected_input_ids", "rejected_mask"} <= set(r)


def test_source_licenses_present():
    assert set(SOURCE_LICENSES) >= {"oasst1", "shp", "onpolicy"}


def test_iter_clean_dpo_rejects_hard_excluded_datasets():
    for blocked in (
        "allenai/llama-3.1-tulu-3-8b-preference-mixture",
        "HuggingFaceH4/ultrachat_200k",
        "SWE-bench/SWE-smith-trajectories",
        "Anthropic/hh-rlhf",
    ):
        with pytest.raises(ValueError, match="hard-excluded"):
            list(iter_clean_dpo([blocked]))


def test_oasst2_and_helpsteer2_dpo_loaders():
    from src.data.dpo_sources import load_helpsteer2_prefs, load_oasst2_prefs

    o2_rows = [
        {"message_id": "p", "parent_id": None, "role": "prompter", "text": "Why Rust?", "lang": "en"},
        {"message_id": "a", "parent_id": "p", "role": "assistant", "text": "Memory safety without GC.", "rank": 0, "lang": "en"},
        {"message_id": "b", "parent_id": "p", "role": "assistant", "text": "It is fast.", "rank": 1, "lang": "en"},
    ]
    o2 = list(load_oasst2_prefs(rows=o2_rows))
    assert len(o2) == 1
    assert o2[0]["source"] == "oasst2" and o2[0]["license"] == "apache-2.0"
    assert o2[0]["chosen"][0]["content"] == "Memory safety without GC."

    hs_rows = [
        {"prompt": "Write binary search", "response": "Good binary search", "helpfulness": 4, "correctness": 4},
        {"prompt": "Write binary search", "response": "Buggy binary search", "helpfulness": 1, "correctness": 0},
        {"prompt": "Tied prompt", "response": "Ans A", "helpfulness": 3, "correctness": 3},
        {"prompt": "Tied prompt", "response": "Ans B", "helpfulness": 3, "correctness": 3},
    ]
    hs = list(load_helpsteer2_prefs(rows=hs_rows))
    assert len(hs) == 1
    assert hs[0]["source"] == "helpsteer2" and hs[0]["license"] == "cc-by-4.0"
    assert hs[0]["chosen"][0]["content"] == "Good binary search"
    assert hs[0]["rejected"][0]["content"] == "Buggy binary search"

    # Adversarial HelpSteer2 rows: NaN, inf, non-numeric, bool, single-response, identical-response ties
    adv_rows = [
        {"prompt": "NaN prompt", "response": "Resp A", "helpfulness": float("nan"), "correctness": 4},
        {"prompt": "NaN prompt", "response": "Resp B", "helpfulness": 3, "correctness": 3},
        {"prompt": "Inf prompt", "response": "Resp A", "helpfulness": float("inf"), "correctness": 1},
        {"prompt": "Inf prompt", "response": "Resp B", "helpfulness": 2, "correctness": 2},
        {"prompt": "Bad str", "response": "Resp A", "helpfulness": "not-a-number", "correctness": 2},
        {"prompt": "Bad str", "response": "Resp B", "helpfulness": True, "correctness": 1},
        {"prompt": "Single only", "response": "Only one", "helpfulness": 4, "correctness": 4},
        {"prompt": "Identical text", "response": "Same text", "helpfulness": 4, "correctness": 4},
        {"prompt": "Identical text", "response": "Same text", "helpfulness": 1, "correctness": 1},
        {"prompt": "Valid with bad sibling", "response": "Best", "helpfulness": 4, "correctness": 4},
        {"prompt": "Valid with bad sibling", "response": "Worst", "helpfulness": 1, "correctness": 0},
        {"prompt": "Valid with bad sibling", "response": "Corrupt", "helpfulness": float("nan"), "correctness": 0},
    ]
    adv = list(load_helpsteer2_prefs(rows=adv_rows))
    assert len(adv) == 1
    assert adv[0]["prompt"] == "Valid with bad sibling"
    assert adv[0]["chosen"][0]["content"] == "Best"
    assert adv[0]["rejected"][0]["content"] == "Worst"

    # End-to-end flow: oasst2 + helpsteer2 -> build_dpo_records
    tok = ByteTokenizer()
    built = list(build_dpo_records(o2 + hs + adv, tok))
    assert len(built) == 3
    assert all(sum(r["chosen_mask"]) > 0 and sum(r["rejected_mask"]) > 0 for r in built)


def test_dpo_sources_main_defaults_tokenizer_to_m12(monkeypatch, tmp_path):
    from src.data import dpo_sources

    seen = {}

    def fake_load_tokenizer(tokenizer, model_id, byte_fallback):
        seen["tokenizer"] = tokenizer
        seen["model_id"] = model_id
        seen["byte_fallback"] = byte_fallback
        return ByteTokenizer()

    def fake_iter_clean_dpo(sources, max_per_source=None):
        yield pairs_from_scored("Q?", [("bad answer", 0.1), ("good answer", 0.9)])

    monkeypatch.setattr(dpo_sources, "_load_tokenizer", fake_load_tokenizer)
    monkeypatch.setattr(dpo_sources, "iter_clean_dpo", fake_iter_clean_dpo)
    out_path = tmp_path / "dpo.jsonl"
    dpo_sources.main(["--sources", "oasst1", "--out", str(out_path)])
    assert seen == {"tokenizer": "m12", "model_id": None, "byte_fallback": False}
    assert out_path.exists() and out_path.stat().st_size > 0

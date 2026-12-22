"""Clean-license SFT sources (#76).

Hermetic — no network. The OASST1 tree reconstruction and the format/license tagging are
the contract; verified end to end through `build_sft_records`.
"""

import sys
import types
import pytest

from src.data.sft_sources import (HANDAUTHORED, SMOLTALK2_CONFIG, SMOLTALK2_QWEN3_SPLITS,
                                  SOURCE_LICENSES, build_oasst1_threads,
                                  flan_to_messages, handauthored_records, iter_clean_sft)
from src.data.sft_data import build_sft_records
from src.data.tokenize import ByteTokenizer


def _oasst_rows():
    # prompter -> assistant -> prompter -> assistant, plus a second assistant leaf.
    return [
        {"message_id": "a", "parent_id": None, "role": "prompter", "text": "Hi", "lang": "en"},
        {"message_id": "b", "parent_id": "a", "role": "assistant", "text": "Hello!", "lang": "en"},
        {"message_id": "c", "parent_id": "b", "role": "prompter", "text": "Bye", "lang": "en"},
        {"message_id": "d", "parent_id": "c", "role": "assistant", "text": "Goodbye!", "lang": "en"},
        {"message_id": "e", "parent_id": "a", "role": "assistant", "text": "Hey there", "lang": "en"},
    ]


def test_oasst1_reconstructs_multiturn_threads():
    recs = list(build_oasst1_threads(_oasst_rows(), lang="en"))
    # 3 assistant nodes (b, d, e) -> 3 examples; each ends in assistant, starts with user.
    assert len(recs) == 3
    for r in recs:
        assert r["source"] == "oasst1" and r["license"] == "apache-2.0"
        assert r["messages"][0]["role"] == "user"
        assert r["messages"][-1]["role"] == "assistant"
        roles = [m["role"] for m in r["messages"]]
        assert all(roles[i] != roles[i + 1] for i in range(len(roles) - 1))   # alternates
    # the deepest thread (b->...->d) is the 4-message one
    longest = max(recs, key=lambda r: len(r["messages"]))
    assert [m["content"] for m in longest["messages"]] == ["Hi", "Hello!", "Bye", "Goodbye!"]


def test_oasst1_language_filter():
    rows = _oasst_rows() + [
        {"message_id": "x", "parent_id": None, "role": "prompter", "text": "Hola", "lang": "es"},
        {"message_id": "y", "parent_id": "x", "role": "assistant", "text": "Buenas", "lang": "es"},
    ]
    en = list(build_oasst1_threads(rows, lang="en"))
    assert all(all("Hola" != m["content"] for m in r["messages"]) for r in en)
    assert len(en) == 3                                   # spanish thread excluded


def test_flan_to_messages():
    assert flan_to_messages({"inputs": "", "targets": "x"}) is None
    rec = flan_to_messages({"inputs": "Translate hi", "targets": "bonjour"})
    assert rec["source"] == "flan" and rec["license"] == "apache-2.0"
    assert rec["messages"] == [{"role": "user", "content": "Translate hi"},
                               {"role": "assistant", "content": "bonjour"}]


def test_handauthored_set_is_clean_and_multiturn():
    recs = list(handauthored_records())
    assert len(recs) == len(HANDAUTHORED)
    assert all(r["license"] == "cc0" for r in recs)
    assert any(len(r["messages"]) > 2 for r in recs)      # at least one multi-turn example


def test_sources_feed_build_sft_records():
    rows = list(iter_clean_sft(["handauthored"]))
    rows += list(build_oasst1_threads(_oasst_rows()))
    tok = ByteTokenizer()
    stats: dict = {}
    out = list(build_sft_records(rows, tok, stats=stats))
    assert out and stats["kept"] == len(out)
    r0 = out[0]
    assert set(r0) == {"input_ids", "target_ids", "loss_mask"}
    assert len(r0["input_ids"]) == len(r0["target_ids"]) == len(r0["loss_mask"])
    assert any(r["loss_mask"] for r in out)               # response tokens supervised


def test_source_licenses_cover_loaders_and_exclude_ultrachat():
    assert set(SOURCE_LICENSES) >= {"oasst1", "flan", "dolly", "handauthored"}
    assert "ultrachat" not in SOURCE_LICENSES
    for blocked in ("ultrachat", "HuggingFaceH4/ultrachat_200k"):
        with pytest.raises(ValueError, match="commercial_distilled"):
            list(iter_clean_sft([blocked]))


def test_nemotron_v2_and_smoltalk2_sft_config_passed_to_load_dataset(monkeypatch):
    from src.data.sft_sources import load_nemotron_post_training, load_smoltalk2_qwen

    calls = []

    def fake_load_dataset(*args, **kwargs):
        calls.append((args, kwargs))
        if args[0] == "nvidia/Nemotron-Post-Training-Dataset-v2":
            return [{"license": "cc-by-4.0",
                     "messages": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}]}]
        return [{"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]}]

    fake_mod = types.SimpleNamespace(load_dataset=fake_load_dataset)
    monkeypatch.setitem(sys.modules, "datasets", fake_mod)

    nemo = list(load_nemotron_post_training(max_examples=1))
    assert len(nemo) == 1 and nemo[0]["license"] == "cc-by-4.0"
    assert calls[0][0] == ("nvidia/Nemotron-Post-Training-Dataset-v2",)
    assert calls[0][1]["streaming"] is True

    smol = list(load_smoltalk2_qwen(max_examples=1))
    assert len(smol) == 1 and smol[0]["source"] == "smoltalk2_qwen"
    assert calls[1][0] == ("HuggingFaceTB/smoltalk2", SMOLTALK2_CONFIG)
    assert calls[1][1]["split"] in SMOLTALK2_QWEN3_SPLITS
    assert calls[1][1]["streaming"] is True

    with pytest.raises(ValueError, match="not an approved Qwen split"):
        list(load_smoltalk2_qwen(split="llama3_70b_sft"))


def test_sft_sources_main_defaults_tokenizer_to_m12(monkeypatch, tmp_path):
    from src.data import sft_sources

    seen = {}

    def fake_load_tokenizer(tokenizer, model_id, byte_fallback):
        seen["tokenizer"] = tokenizer
        seen["model_id"] = model_id
        seen["byte_fallback"] = byte_fallback
        return ByteTokenizer()

    monkeypatch.setattr(sft_sources, "_load_tokenizer", fake_load_tokenizer)
    out_path = tmp_path / "sft.jsonl"
    sft_sources.main(["--sources", "handauthored", "--out", str(out_path)])
    assert seen == {"tokenizer": "m12", "model_id": None, "byte_fallback": False}
    assert out_path.exists() and out_path.stat().st_size > 0


def test_architecture_records_are_clean_and_cover_system_design():
    from src.data.sft_sources import architecture_records, ARCHITECTURE_RECORDS
    recs = list(architecture_records())
    assert len(recs) == len(ARCHITECTURE_RECORDS)
    for r in recs:
        assert r["source"] == "architecture" and r["license"] == "cc0"
        assert len(r["messages"]) == 2
        assert r["messages"][0]["role"] == "user"
        assert r["messages"][1]["role"] == "assistant"
        assert len(r["messages"][1]["content"]) > 100


def test_2026_clean_sft_loaders_enforce_qwen_and_cc_by_4_filters():
    from src.data.sft_sources import (
        load_dolci_instruct_sft,
        load_nemotron_post_training,
        load_opencodeinstruct,
        load_smoltalk2_qwen,
    )

    oci = list(load_opencodeinstruct(rows=[
        {"input": "Write reverse(xs) in TS", "output": "export const reverse = <T>(xs: T[]) => [...xs].reverse();"},
    ]))
    assert len(oci) == 1 and oci[0]["source"] == "opencodeinstruct" and oci[0]["license"] == "cc-by-4.0"

    smol = list(load_smoltalk2_qwen(rows=[
        {"split": "qwen3_32b_sft", "messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]},
        {"source": "smol-magpie-ultra", "model": "Qwen3-32B", "messages": [{"role": "user", "content": "Yo"}, {"role": "assistant", "content": "Hey"}]},
        {"split": "qwen3_sft", "model": "claude-3.5-sonnet", "messages": [{"role": "user", "content": "No"}, {"role": "assistant", "content": "Blocked"}]},
        {"split": "llama3_70b_sft", "messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Nope"}]},
    ]))
    assert len(smol) == 2 and [r["messages"][1]["content"] for r in smol] == ["Hello", "Hey"]

    import pytest
    from src.data.sft_sources import iter_clean_sft
    with pytest.raises(ValueError, match="hard-excluded"):
        list(iter_clean_sft(["allenai/tulu-3-sft-mixture"]))

    nemo = list(load_nemotron_post_training(rows=[
        {"license": "cc-by-4.0", "messages": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}]},
        {"license": "cc-by-nc-4.0", "messages": [{"role": "user", "content": "Q2"}, {"role": "assistant", "content": "A2"}]},
    ]))
    assert len(nemo) == 1 and nemo[0]["license"] == "cc-by-4.0"

    dolci = list(load_dolci_instruct_sft(rows=[
        {"messages": [{"role": "user", "content": "Explain RAII"}, {"role": "assistant", "content": "Resource Acquisition Is Initialization."}]},
    ]))
    assert len(dolci) == 1 and dolci[0]["source"] == "dolci_instruct_sft" and dolci[0]["license"] == "odc-by"


def test_oasst2_aya_and_taco_sft_loaders():
    from src.data.sft_sources import load_aya_dataset, load_oasst2, load_taco_sft

    o2 = list(load_oasst2(rows=_oasst_rows(), lang="en"))
    assert len(o2) == 3
    assert all(r["source"] == "oasst2" and r["license"] == "apache-2.0" for r in o2)

    aya = list(load_aya_dataset(rows=[
        {"inputs": "Explain immutability.", "targets": "Data cannot be mutated after creation.", "language": "English"},
        {"inputs": "Explique l'immutabilité.", "targets": "Les données ne changent pas.", "language": "French"},
        {"inputs": "", "targets": "ignored", "language": "English"},
    ], lang="English"))
    assert len(aya) == 1
    assert aya[0]["source"] == "aya_dataset" and aya[0]["license"] == "apache-2.0"
    assert aya[0]["messages"][0]["content"] == "Explain immutability."

    taco = list(load_taco_sft(rows=[
        {"question": "Sum two integers", "solutions": '["print(sum(map(int, input().split())))"]'},
        {"question": "No solution row", "solutions": "[]"},
        {"question": "Malformed JSON array", "solutions": '["def solve(): return 1'},
        {"question": "Malformed JSON object", "solutions": '{"code": "x"'},
        {"question": "Non-list JSON dict", "solutions": '{"code": "x"}'},
        {"question": "Non-list JSON int", "solutions": "123"},
        {"question": "Non-list JSON null", "solutions": "null"},
        {"question": "Non-str solutions", "solutions": 42},
        {"question": "Plain python code", "solutions": "def f(x):\n    return x + 1"},
    ]))
    assert len(taco) == 2
    assert all(r["source"] == "taco_sft" and r["license"] == "apache-2.0" for r in taco)
    assert "```python" in taco[0]["messages"][1]["content"]
    assert "def f(x):" in taco[1]["messages"][1]["content"]

    # End-to-end flow: oasst2, aya_dataset, taco_sft -> build_sft_records
    tok = ByteTokenizer()
    built = list(build_sft_records(o2 + aya + taco, tok))
    assert len(built) == len(o2) + len(aya) + len(taco)
    assert all(sum(r["loss_mask"]) > 0 for r in built)


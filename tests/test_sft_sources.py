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


def test_nl2sh_alfa_registry_leakage_guard_and_mit_provenance():
    import pytest
    from src.data.corpus_registry import (
        HELD_OUT_EVAL_SPLITS,
        NL2SH_ALFA_TRAIN_SPEC,
        STAGE4_APPROVED_SFT_SPECS,
        assert_dataset_allowed,
        assert_dataset_split_allowed,
    )
    from src.data.sft_sources import SOURCE_LICENSES, load_nl2sh_alfa

    assert NL2SH_ALFA_TRAIN_SPEC in STAGE4_APPROVED_SFT_SPECS
    assert NL2SH_ALFA_TRAIN_SPEC.dataset == "westenfelder/NL2SH-ALFA"
    assert NL2SH_ALFA_TRAIN_SPEC.license == "mit"
    assert NL2SH_ALFA_TRAIN_SPEC.split == "train"
    assert SOURCE_LICENSES["nl2sh_alfa"] == "mit"
    assert "test" in HELD_OUT_EVAL_SPLITS["westenfelder/nl2sh-alfa"]

    # Train split is permitted.
    assert_dataset_split_allowed("westenfelder/NL2SH-ALFA", "train")

    # Test split (including slice syntax and direct identifiers) is hard-excluded.
    for blocked_id in (
        "westenfelder/NL2SH-ALFA:test",
        "nl2sh-alfa:test",
        "nl2sh_alfa_test",
    ):
        with pytest.raises(ValueError, match="eval_only"):
            assert_dataset_allowed(blocked_id)

    for blocked_split in ("test", "TEST", "test[:100]", "train+test"):
        with pytest.raises(ValueError, match="eval_only"):
            assert_dataset_split_allowed("westenfelder/NL2SH-ALFA", blocked_split)
        with pytest.raises(ValueError, match="eval_only"):
            list(load_nl2sh_alfa(split=blocked_split, rows=[]))

    # Any non-train split is rejected by loader.
    with pytest.raises(ValueError, match="split='train'"):
        list(load_nl2sh_alfa(split="validation", rows=[]))

    # validate_blend_specs must also reject held-out test splits on SourceSpec.
    from src.data.corpus_registry import SourceSpec, validate_blend_specs

    validate_blend_specs([NL2SH_ALFA_TRAIN_SPEC])
    with pytest.raises(ValueError, match="eval_only"):
        validate_blend_specs([
            SourceSpec("bad-nl2sh", "westenfelder/NL2SH-ALFA", "mit", "sft_cli", "sft", 1.0, split="test")
        ])
    with pytest.raises(ValueError, match="eval_only"):
        validate_blend_specs([
            SourceSpec("bad-nl2sh-multi", "westenfelder/NL2SH-ALFA", "mit", "sft_cli", "sft", 1.0, splits=("train", "test"))
        ])


def test_nl2sh_alfa_syntax_safety_filter_and_chatml_tool_formatting(monkeypatch):
    import shutil
    from src.data import chat_template
    from src.data.dual_mode_sft import (
        DUAL_MODE_SOURCES,
        MODE_DIRECT_CHAT,
        compose_dual_mode_sources,
        validate_dual_mode_record,
    )
    from src.data.sft_sources import (
        is_destructive_shell_command,
        load_nl2sh_alfa,
        validate_bash_syntax,
    )
    import scripts.mvp_sft as mvp_sft_cli

    # Destructive host commands must be rejected.
    for bad_cmd in (
        "rm -rf /",
        "rm -fr /*",
        "rm --no-preserve-root -rf /",
        ":(){ :|:& };:",
        "dd if=/dev/zero of=/dev/sda bs=1M",
        "echo x > /dev/nvme0n1",
        "mkfs.ext4 /dev/sdb1",
        "chmod -R 777 /",
        "shutdown -h now",
    ):
        assert is_destructive_shell_command(bad_cmd), f"expected destructive: {bad_cmd}"

    # Safe commands pass.
    for ok_cmd in (
        "find . -name '*.py' -maxdepth 3",
        "grep -rn 'TODO' src/",
        "rm -rf build/dist",
        "tar -czf archive.tar.gz ./logs",
    ):
        assert not is_destructive_shell_command(ok_cmd), f"false positive: {ok_cmd}"
        assert validate_bash_syntax(ok_cmd)

    # Syntax errors fail bash -n (and offline fallback when bash is absent).
    assert not validate_bash_syntax("echo 'unclosed quote")
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    assert validate_bash_syntax("find . -name '*.ts'")
    assert not validate_bash_syntax("echo 'unclosed quote")
    monkeypatch.undo()

    sample_rows = [
        {"nl": "List all Python files", "bash": "find . -name '*.py'"},
        {"nl": "Count lines in README", "bash": "wc -l README.md"},
        {"nl": "Show git status", "bash": "git status --short"},
        {"nl": "Disk usage of current dir", "bash": "du -sh ."},
        {"nl": "Empty command", "bash": "   "},
        {"nl": "", "bash": "ls"},
        {"nl": "Malformed syntax", "bash": "if true; then echo hi"},
        {"nl": "Destructive rm", "bash": "rm -rf /"},
        {"nl": "Fork bomb", "bash": ":(){ :|:& };:"},
        {"nl": "Raw disk write", "bash": "dd if=/dev/zero of=/dev/sda"},
    ]

    recs = list(load_nl2sh_alfa(split="train", rows=sample_rows, tool_call_ratio=0.5))
    assert len(recs) == 4
    assert all(r["source"] == "nl2sh_alfa" and r["license"] == "mit" for r in recs)

    tool_recs = [r for r in recs if "<tool_call>" in r["messages"][-1]["content"]]
    direct_recs = [r for r in recs if "```bash\n" in r["messages"][-1]["content"]]
    assert len(tool_recs) == 2
    assert len(direct_recs) == 2

    # Every emitted record renders cleanly through chat_template and validates as dual_mode direct_chat.
    tok = ByteTokenizer()
    for r in recs:
        rendered = chat_template.render(r["messages"])
        assert "<|im_start|>assistant\n" in rendered
        validate_dual_mode_record({
            "mode": MODE_DIRECT_CHAT,
            "messages": r["messages"],
            "source": r["source"],
            "license": r["license"],
        })
    built = list(build_sft_records(recs, tok))
    assert len(built) == 4
    assert all(sum(b["loss_mask"]) > 0 for b in built)

    # Stage 4.1 wiring in dual_mode_sft and scripts/mvp_sft.py.
    assert "nl2sh_alfa" in DUAL_MODE_SOURCES
    assert "nl2sh_alfa" in mvp_sft_cli.STAGE4_SFT_BLEND_SOURCES
    monkeypatch.setattr(
        "src.data.sft_sources.iter_clean_sft",
        lambda srcs, max_per_source=None: iter(recs) if srcs == ["nl2sh_alfa"] else iter(()),
    )
    composed = list(compose_dual_mode_sources(["nl2sh_alfa"], max_per_source=2))
    assert len(composed) == 2
    assert all(c["source"] == "nl2sh_alfa" and c["mode"] == MODE_DIRECT_CHAT for c in composed)


def test_nl2sh_alfa_adversarial_leakage_destructive_syntax_and_ratios(tmp_path, monkeypatch):
    import json
    import pytest
    from src.data.corpus_registry import (
        assert_dataset_allowed,
        assert_dataset_split_allowed,
    )
    from src.data.sft_sources import (
        is_destructive_shell_command,
        iter_clean_sft,
        load_nl2sh_alfa,
        validate_bash_syntax,
    )
    import scripts.mvp_sft as mvp_sft_cli

    # 1. Leakage guard bypass attempts (quotes, percent slices, composite splits, slashes, short names).
    for blocked_id in (
        "westenfelder/NL2SH-ALFA:test",
        "westenfelder/NL2SH-ALFA/test",
        "westenfelder/NL2SH-ALFA:test[:10%]",
        "westenfelder/NL2SH-ALFA:train+test",
        'westenfelder/NL2SH-ALFA:"test"',
        "nl2sh_alfa:test",
        "nl2sh_alfa/test",
        "nl2sh-alfa/test",
    ):
        with pytest.raises(ValueError, match="eval_only"):
            assert_dataset_allowed(blocked_id)
        with pytest.raises(ValueError, match="eval_only"):
            list(iter_clean_sft([blocked_id]))

    for ds in ("westenfelder/NL2SH-ALFA", "nl2sh-alfa", "nl2sh_alfa"):
        for blocked_split in ('"test"', "'test'", "test[:10%]", "train+test", "test[0:10]"):
            with pytest.raises(ValueError, match="eval_only"):
                assert_dataset_split_allowed(ds, blocked_split)

    with pytest.raises(ValueError, match="must be a string"):
        assert_dataset_split_allowed("westenfelder/NL2SH-ALFA", 123)  # type: ignore[arg-type]

    # 2. Destructive shell command bypasses (separated flags, sudo, system dirs, mv, fork bombs, multiline).
    for bad_cmd in (
        "rm -rf /etc",
        "rm -rf /",
        "sudo rm -rf /",
        "rm -r -f /",
        "rm -f -r /",
        "rm -rf / --no-preserve-root",
        "(rm -rf /)",
        'rm -rf "${HOME}"',
        "mv / /dev/null",
        "mv /etc /dev/null",
        "cat /dev/zero > /dev/sda",
        'dd if=/dev/zero of="/dev/sda" bs=1M',
        "mkfs -t ext4 /dev/sdb",
        ":(){ :|:& };:",
        ".(){ .|.& };.",
        "function bomb { bomb | bomb & }; bomb",
        "f() { f & f & }; f",
        "echo harmless\nrm -rf /",
        "ls -la\nmkfs -t ext4 /dev/sdb",
        "chmod --recursive 777 /",
    ):
        assert is_destructive_shell_command(bad_cmd), f"bypassed destructive guard: {bad_cmd!r}"

    # Verify non-destructive commands are not false-positived.
    for safe_cmd in (
        "rm -rf /tmp/build_cache",
        "rm -rf /var/tmp/my_app_cache",
        "mv /tmp/old.log /dev/null",
        "find . -type f -name '*.py'",
    ):
        assert not is_destructive_shell_command(safe_cmd), f"false positive: {safe_cmd!r}"

    # 3. `bash -n` safety: syntax-checked command substitution MUST NEVER execute.
    sentinel = tmp_path / "should_not_exist"
    assert validate_bash_syntax(f"echo $(touch {sentinel})")
    assert validate_bash_syntax(f"touch {sentinel}")
    assert not sentinel.exists(), "bash -n must never execute commands"

    # 4. `tool_call_ratio` edge cases & malformed/non-string row handling.
    valid_rows = [
        {"nl": "List files", "bash": "ls -la"},
        {"nl": "Show date", "bash": "date"},
        {"nl": "Print cwd", "bash": "pwd"},
        {"nl": "Show uptime", "bash": "uptime"},
    ]
    r0 = list(load_nl2sh_alfa(split="train", rows=valid_rows, tool_call_ratio=0.0))
    assert len(r0) == 4
    assert all("<tool_call>" not in r["messages"][-1]["content"] for r in r0)

    r1 = list(load_nl2sh_alfa(split="train", rows=valid_rows, tool_call_ratio=1.0))
    assert len(r1) == 4
    assert all("<tool_call>" in r["messages"][-1]["content"] for r in r1)

    assert len(list(load_nl2sh_alfa(split="train", rows=valid_rows, tool_call_ratio=0.5, max_examples=1))) == 1
    assert list(load_nl2sh_alfa(split="train", rows=valid_rows, tool_call_ratio=0.5, max_examples=0)) == []

    for bad_ratio in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match="tool_call_ratio"):
            list(load_nl2sh_alfa(split="train", rows=valid_rows, tool_call_ratio=bad_ratio))

    malformed_rows = [
        {"nl": 123, "bash": "ls"},
        {"nl": "list files", "bash": None},
        "not-a-dict",
        None,
        {"nl": ["a"], "bash": "ls"},
        {"nl": "valid after garbage", "bash": "pwd"},
    ]
    cleaned = list(load_nl2sh_alfa(split="train", rows=malformed_rows, tool_call_ratio=0.5))
    assert len(cleaned) == 1
    assert cleaned[0]["messages"][1]["content"] == "valid after garbage"

    # 5. E2E `scripts/mvp_sft.py build-data --sources nl2sh_alfa` -> tokenized JSONL + manifest.
    mocked_recs = list(load_nl2sh_alfa(split="train", rows=valid_rows, tool_call_ratio=0.5))
    monkeypatch.setattr(
        "src.data.sft_sources.iter_clean_sft",
        lambda srcs, max_per_source=None: iter(mocked_recs) if srcs == ["nl2sh_alfa"] else iter(()),
    )
    out_root = tmp_path / "shared"
    rc = mvp_sft_cli.main([
        "build-data",
        "--sources",
        "nl2sh_alfa",
        "--byte-fallback",
        "--out-root",
        str(out_root),
        "--seq-len",
        "1024",
        "--max-seq-len",
        "1024",
    ])
    assert rc == 0
    manifest_files = list(out_root.rglob("dual_mode-manifest.json"))
    jsonl_files = list(out_root.rglob("dual_mode.jsonl"))
    assert len(manifest_files) == 1
    assert len(jsonl_files) == 1
    manifest = json.loads(manifest_files[0].read_text(encoding="utf-8"))
    assert manifest["n_records"] == 4
    assert manifest["mode_counts"]["direct_chat"] == 4
    lines = [json.loads(line) for line in jsonl_files[0].read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 4
    assert all(sum(rec["loss_mask"]) > 0 for rec in lines)




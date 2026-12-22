"""Hermetic unit and memory:// E2E tests for SFT & DPO delta-569 materialization and verification (#571)."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest

from src.data import posttrain_delta, r2_sync, sft_corpus
from src.data.chat_template import IM_END
from src.data.corpus_registry import HARD_EXCLUDED_DATASETS
from src.data.dedup import DEFAULT_CANARY_STRINGS
from src.data.dpo_sources import load_helpsteer2_prefs, load_oasst2_prefs
from src.data.sft_sources import load_aya_dataset, load_oasst2, load_taco_sft
from src.data.tokenize import M12_SPECIAL_TOKENS, M12_VOCAB_SIZE, _gpt2_bytes_to_unicode


def _make_m12_49152_tokenizer_json() -> dict:
    b2u = _gpt2_bytes_to_unicode()
    vocab: dict[str, int] = {}
    added_tokens: list[dict] = []
    for idx, tok in enumerate(M12_SPECIAL_TOKENS):
        vocab[tok] = idx
        added_tokens.append(
            {
                "id": idx,
                "content": tok,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
        )
    next_id = len(M12_SPECIAL_TOKENS)
    for b in range(256):
        ch = b2u[b]
        if ch not in vocab:
            vocab[ch] = next_id
            next_id += 1
    while next_id < M12_VOCAB_SIZE:
        vocab[f"tok_{next_id}"] = next_id
        next_id += 1
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
            "use_regex": True,
        },
        "post_processor": None,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "trim_offsets": True,
            "use_regex": True,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "vocab": vocab,
            "merges": [],
        },
    }


@pytest.fixture(scope="module")
def memory_m12_tokenizer_uri() -> str:
    fsspec = pytest.importorskip("fsspec")
    ns = f"delta569-tok-{uuid.uuid4().hex[:8]}"
    tok_uri = f"memory://{ns}/tokenizer/tokenizer.json"
    fs, path = fsspec.core.url_to_fs(tok_uri)
    fs.makedirs(path.rsplit("/", 1)[0], exist_ok=True)
    with fs.open(path, "w", encoding="utf-8") as f:
        json.dump(_make_m12_49152_tokenizer_json(), f)
    return f"memory://{ns}/tokenizer/"


def _sft_fixture_rows() -> list[dict]:
    canary = DEFAULT_CANARY_STRINGS[0]
    oasst2_raw = [
        {"message_id": "p1", "parent_id": None, "text": "Explain binary search.", "role": "prompter", "lang": "en"},
        {"message_id": "a1", "parent_id": "p1", "text": "Halve the sorted range each step.", "role": "assistant", "lang": "en"},
        {"message_id": "p2", "parent_id": None, "text": f"Leaked {canary} prompt", "role": "prompter", "lang": "en"},
        {"message_id": "a2", "parent_id": "p2", "text": "Should be dropped.", "role": "assistant", "lang": "en"},
    ]
    aya_raw = [
        {"inputs": "Summarize HTTP idempotency.", "targets": "GET and PUT are idempotent.", "language": "English"},
    ]
    taco_raw = [
        {"question": "Return the sum of two ints.", "solutions": json.dumps(["def add(a, b):\n    return a + b"])},
    ]
    return [
        *load_oasst2(rows=oasst2_raw),
        *load_aya_dataset(rows=aya_raw),
        *load_taco_sft(rows=taco_raw),
    ]


def _dpo_fixture_rows() -> list[dict]:
    canary = DEFAULT_CANARY_STRINGS[1]
    oasst2_raw = [
        {"message_id": "dp1", "parent_id": None, "text": "How do I reverse a list in Python?", "role": "prompter", "lang": "en"},
        {"message_id": "da1", "parent_id": "dp1", "text": "Use list[::-1] or list.reverse().", "role": "assistant", "rank": 0, "lang": "en"},
        {"message_id": "da2", "parent_id": "dp1", "text": "Just sort it.", "role": "assistant", "rank": 1, "lang": "en"},
        {"message_id": "dp2", "parent_id": None, "text": "What is a canary?", "role": "prompter", "lang": "en"},
        {"message_id": "da3", "parent_id": "dp2", "text": f"Contains {canary} inside chosen.", "role": "assistant", "rank": 0, "lang": "en"},
        {"message_id": "da4", "parent_id": "dp2", "text": "A small bird.", "role": "assistant", "rank": 1, "lang": "en"},
    ]
    helpsteer2_raw = [
        {"prompt": "Define ACID in databases.", "response": "Atomicity, Consistency, Isolation, Durability.", "helpfulness": 4, "correctness": 4},
        {"prompt": "Define ACID in databases.", "response": "It is a kind of chemical.", "helpfulness": 1, "correctness": 0},
    ]
    return [
        *load_oasst2_prefs(rows=oasst2_raw),
        *load_helpsteer2_prefs(rows=helpsteer2_raw),
    ]


def test_sft_delta_569_e2e_memory_publication_and_verification(
    memory_m12_tokenizer_uri: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    ns = f"delta569-sft-{uuid.uuid4().hex[:8]}"
    sft_uri = f"memory://{ns}/data/sft/delta-569"

    uploaded_order: list[str] = []
    real_upload_dir = r2_sync.upload_dir

    def _spy_upload_dir(local_dir, dst_uri):
        written = real_upload_dir(local_dir, dst_uri)
        uploaded_order.extend(written)
        return written

    monkeypatch.setattr(r2_sync, "upload_dir", _spy_upload_dir)

    manifest = posttrain_delta.materialize_sft_delta(
        sft_uri,
        sources=("oasst2", "aya_dataset", "taco_sft"),
        rows=_sft_fixture_rows(),
        tokenizer="m12",
        tokenizer_uri=memory_m12_tokenizer_uri,
        seq_len=512,
        max_seq_len=512,
    )

    assert manifest["kind"] == "sft"
    assert manifest["delta_id"] == "delta-569"
    assert manifest["template"] == "qwen-chatml"
    assert manifest["chat_eos"] == IM_END
    assert manifest["vocab_size"] == M12_VOCAB_SIZE == 49152
    assert manifest["token_dtype"] == "uint16"
    assert manifest["enforce_canaries"] is True
    assert manifest["zero_canary_overlap"] is True
    assert manifest["n_decontam_dropped"] == 1
    assert manifest["n_records"] == 3
    assert manifest["sources"] == {"oasst2": 1, "aya_dataset": 1, "taco_sft": 1}
    assert manifest["licenses"] == {
        "oasst2": "apache-2.0",
        "aya_dataset": "apache-2.0",
        "taco_sft": "apache-2.0",
    }
    assert "cleaned/records.jsonl" in manifest["files"]
    assert "tokenized/instruct.jsonl" in manifest["files"]

    # Atomic publication order: all .jsonl payloads strictly precede every manifest.json,
    # and root manifest.json is strictly last.
    jsonl_indices = [i for i, p in enumerate(uploaded_order) if p.endswith(".jsonl")]
    manifest_indices = [i for i, p in enumerate(uploaded_order) if p.endswith("manifest.json")]
    assert jsonl_indices and manifest_indices
    assert max(jsonl_indices) < min(manifest_indices)
    assert uploaded_order[-1].endswith("/delta-569/manifest.json")

    # Smoke verification over the published memory:// URI.
    summary = posttrain_delta.verify_sft_delta_uri(
        sft_uri, expected_vocab_size=M12_VOCAB_SIZE, batch_size=2
    )
    assert summary["kind"] == "sft"
    assert summary["n_records"] == 3
    assert summary["n_batches_checked"] == 2
    assert summary["vocab_size"] == 49152
    assert summary["chat_eos"] == IM_END

    # Downloaded tokenized/ subdir drops straight into resolve_sft_corpus.
    dl_dir = tmp_path / "dl_sft"
    r2_sync.download_dir(sft_uri, dl_dir)
    corpus = sft_corpus.resolve_sft_corpus(dl_dir / "tokenized", forms=["instruct"])
    assert corpus.forms == ["instruct"]
    assert len(corpus.train_records) + len(corpus.val_records) == 3


def test_dpo_delta_569_e2e_memory_publication_and_verification(
    memory_m12_tokenizer_uri: str,
    monkeypatch: pytest.MonkeyPatch,
):
    ns = f"delta569-dpo-{uuid.uuid4().hex[:8]}"
    dpo_uri = f"memory://{ns}/data/dpo/delta-569"

    uploaded_order: list[str] = []
    real_upload_dir = r2_sync.upload_dir

    def _spy_upload_dir(local_dir, dst_uri):
        written = real_upload_dir(local_dir, dst_uri)
        uploaded_order.extend(written)
        return written

    monkeypatch.setattr(r2_sync, "upload_dir", _spy_upload_dir)

    manifest = posttrain_delta.materialize_dpo_delta(
        dpo_uri,
        sources=("oasst2", "helpsteer2"),
        rows=_dpo_fixture_rows(),
        tokenizer="m12",
        tokenizer_uri=memory_m12_tokenizer_uri,
        seq_len=512,
        max_seq_len=512,
    )

    assert manifest["kind"] == "dpo"
    assert manifest["delta_id"] == "delta-569"
    assert manifest["template"] == "qwen-chatml"
    assert manifest["chat_eos"] == IM_END
    assert manifest["vocab_size"] == M12_VOCAB_SIZE == 49152
    assert manifest["token_dtype"] == "uint16"
    assert manifest["enforce_canaries"] is True
    assert manifest["zero_canary_overlap"] is True
    assert manifest["n_decontam_dropped"] == 1
    assert manifest["n_records"] == 2
    assert manifest["sources"] == {"oasst2": 1, "helpsteer2": 1}
    assert manifest["licenses"] == {"oasst2": "apache-2.0", "helpsteer2": "cc-by-4.0"}
    assert "cleaned/records.jsonl" in manifest["files"]
    assert "tokenized/dpo.jsonl" in manifest["files"]

    # Atomic publication order: all .jsonl payloads before manifest.json, root manifest.json last.
    jsonl_indices = [i for i, p in enumerate(uploaded_order) if p.endswith(".jsonl")]
    manifest_indices = [i for i, p in enumerate(uploaded_order) if p.endswith("manifest.json")]
    assert jsonl_indices and manifest_indices
    assert max(jsonl_indices) < min(manifest_indices)
    assert uploaded_order[-1].endswith("/delta-569/manifest.json")

    summary = posttrain_delta.verify_dpo_delta_uri(
        dpo_uri, expected_vocab_size=M12_VOCAB_SIZE, batch_size=2
    )
    assert summary["kind"] == "dpo"
    assert summary["n_records"] == 2
    assert summary["n_batches_checked"] == 1
    assert summary["vocab_size"] == 49152
    assert summary["chat_eos"] == IM_END


@pytest.mark.parametrize("excluded", ["Anthropic/hh-rlhf", *sorted(HARD_EXCLUDED_DATASETS)])
def test_hard_excluded_datasets_blocked_before_io(excluded: str, tmp_path: Path):
    sft_out = tmp_path / "sft_blocked"
    dpo_out = tmp_path / "dpo_blocked"

    with pytest.raises(ValueError, match="hard-excluded"):
        posttrain_delta.materialize_sft_delta(
            sft_out, sources=[excluded], rows=[], byte_fallback=True
        )
    assert not sft_out.exists()

    with pytest.raises(ValueError, match="hard-excluded"):
        posttrain_delta.materialize_dpo_delta(
            dpo_out, sources=[excluded], rows=[], byte_fallback=True
        )
    assert not dpo_out.exists()


def test_verify_detects_corruption_drift_canary_and_oob_ids(tmp_path: Path):
    sft_dir = tmp_path / "sft"
    posttrain_delta.materialize_sft_delta(
        sft_dir,
        sources=("oasst2", "aya_dataset", "taco_sft"),
        rows=_sft_fixture_rows(),
        byte_fallback=True,
        seq_len=512,
        max_seq_len=512,
    )
    assert posttrain_delta.verify_sft_delta_uri(sft_dir, expected_vocab_size=256)["n_records"] == 3

    # 1. Bad SHA-256 / payload corruption
    tok_path = sft_dir / "tokenized" / "instruct.jsonl"
    orig_tok = tok_path.read_text(encoding="utf-8")
    tok_path.write_text(orig_tok + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="byte size mismatch|SHA-256 mismatch"):
        posttrain_delta.verify_sft_delta_uri(sft_dir, expected_vocab_size=256)
    tok_path.write_text(orig_tok, encoding="utf-8")

    # 2. Wrong chat_eos in manifest
    mf_path = sft_dir / "manifest.json"
    orig_mf = json.loads(mf_path.read_text(encoding="utf-8"))
    bad_eos = dict(orig_mf, chat_eos="<|endoftext|>")
    mf_path.write_text(json.dumps(bad_eos), encoding="utf-8")
    with pytest.raises(ValueError, match="chat_eos mismatch"):
        posttrain_delta.verify_sft_delta_uri(sft_dir, expected_vocab_size=256)
    mf_path.write_text(json.dumps(orig_mf), encoding="utf-8")

    # 3. Canary leak in cleaned/records.jsonl (even with updated SHA-256)
    cleaned_path = sft_dir / "cleaned" / "records.jsonl"
    orig_cleaned = cleaned_path.read_text(encoding="utf-8")
    leaked_row = {
        "messages": [
            {"role": "user", "content": f"hello {DEFAULT_CANARY_STRINGS[0]}"},
            {"role": "assistant", "content": "world"},
        ],
        "source": "oasst2",
        "license": "apache-2.0",
    }
    cleaned_path.write_text(orig_cleaned + json.dumps(leaked_row) + "\n", encoding="utf-8")
    updated_mf = json.loads(mf_path.read_text(encoding="utf-8"))
    updated_mf["files"]["cleaned/records.jsonl"] = {
        "bytes": cleaned_path.stat().st_size,
        "sha256": r2_sync.sha256_file(cleaned_path),
    }
    mf_path.write_text(json.dumps(updated_mf), encoding="utf-8")
    with pytest.raises(ValueError, match="canary overlap detected"):
        posttrain_delta.verify_sft_delta_uri(sft_dir, expected_vocab_size=256)
    cleaned_path.write_text(orig_cleaned, encoding="utf-8")
    mf_path.write_text(json.dumps(orig_mf), encoding="utf-8")

    # 4. Out-of-range token ID (>= vocab_size) in DPO payload (with updated SHA-256)
    dpo_dir = tmp_path / "dpo"
    posttrain_delta.materialize_dpo_delta(
        dpo_dir,
        sources=("oasst2", "helpsteer2"),
        rows=_dpo_fixture_rows(),
        byte_fallback=True,
        seq_len=512,
        max_seq_len=512,
    )
    dpo_tok = dpo_dir / "tokenized" / "dpo.jsonl"
    recs = [json.loads(line) for line in dpo_tok.read_text(encoding="utf-8").splitlines() if line.strip()]
    recs[0]["chosen_input_ids"][0] = 256  # >= ByteTokenizer vocab_size 256
    dpo_tok.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    dpo_mf_path = dpo_dir / "manifest.json"
    dpo_mf = json.loads(dpo_mf_path.read_text(encoding="utf-8"))
    dpo_mf["files"]["tokenized/dpo.jsonl"] = {
        "bytes": dpo_tok.stat().st_size,
        "sha256": r2_sync.sha256_file(dpo_tok),
    }
    dpo_mf_path.write_text(json.dumps(dpo_mf), encoding="utf-8")
    with pytest.raises(ValueError, match=">= vocab_size"):
        posttrain_delta.verify_dpo_delta_uri(dpo_dir, expected_vocab_size=256)


def test_posttrain_delta_cli_verify_and_verify_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    sft_dir = tmp_path / "cli_sft"
    dpo_dir = tmp_path / "cli_dpo"

    monkeypatch.setattr(
        posttrain_delta.sft_sources,
        "iter_clean_sft",
        lambda sources, max_per_source=None: iter(_sft_fixture_rows()),
    )
    monkeypatch.setattr(
        posttrain_delta.dpo_sources,
        "iter_clean_dpo",
        lambda sources, max_per_source=None: iter(_dpo_fixture_rows()),
    )

    posttrain_delta.main(
        [
            "--sft-sources", "oasst2", "aya_dataset", "taco_sft",
            "--dpo-sources", "oasst2", "helpsteer2",
            "--sft-out", str(sft_dir),
            "--dpo-out", str(dpo_dir),
            "--byte-fallback",
            "--verify",
        ]
    )
    assert (sft_dir / "manifest.json").is_file()
    assert (dpo_dir / "manifest.json").is_file()

    # --verify-only re-validates existing artifacts without re-materializing.
    posttrain_delta.main(
        [
            "--sft-out", str(sft_dir),
            "--dpo-out", str(dpo_dir),
            "--byte-fallback",
            "--verify-only",
        ]
    )


@pytest.mark.parametrize(
    "excluded",
    ["  ANTHROPIC/HH-RLHF  ", "Anthropic/hh_rlhf", "hh_rlhf", "  HH-RLHF  "],
)
def test_hard_excluded_aliases_blocked_before_tokenizer_or_io(
    excluded: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    def _boom(*args, **kwargs):
        raise AssertionError("tokenizer / I/O must not be invoked for hard-excluded datasets")

    monkeypatch.setattr(posttrain_delta.instruct_sft, "_load_tokenizer", _boom)

    with pytest.raises(ValueError, match="hard-excluded"):
        posttrain_delta.materialize_sft_delta(
            tmp_path / "sft_alias", sources=[excluded], rows=[]
        )
    with pytest.raises(ValueError, match="hard-excluded"):
        posttrain_delta.materialize_dpo_delta(
            tmp_path / "dpo_alias", sources=[excluded], rows=[]
        )


def test_canary_decontamination_covers_assistant_prompt_and_rejected_turns(tmp_path: Path):
    c0 = DEFAULT_CANARY_STRINGS[0]
    sft_rows = [
        {
            "messages": [
                {"role": "user", "content": "Clean prompt"},
                {"role": "assistant", "content": f"Assistant leaks {c0}"},
            ],
            "source": "oasst2",
            "license": "apache-2.0",
        },
        {
            "messages": [
                {"role": "user", "content": "Clean prompt 2"},
                {"role": "assistant", "content": "Clean reply 2"},
            ],
            "source": "oasst2",
            "license": "apache-2.0",
        },
    ]
    sft_mf = posttrain_delta.materialize_sft_delta(
        tmp_path / "sft_asst_canary",
        sources=("oasst2",),
        rows=sft_rows,
        byte_fallback=True,
        seq_len=256,
        max_seq_len=256,
    )
    assert sft_mf["n_decontam_dropped"] == 1
    assert sft_mf["n_records"] == 1

    dpo_rows = [
        {"prompt": f"Prompt leaks {c0}", "chosen": "ok", "rejected": "bad", "source": "oasst2"},
        {"prompt": "Clean prompt", "chosen": "ok", "rejected": f"Rejected leaks {c0}", "source": "helpsteer2"},
        {"prompt": "Clean prompt 2", "chosen": "good answer", "rejected": "worse answer", "source": "helpsteer2"},
    ]
    dpo_mf = posttrain_delta.materialize_dpo_delta(
        tmp_path / "dpo_sides_canary",
        sources=("oasst2", "helpsteer2"),
        rows=dpo_rows,
        byte_fallback=True,
        seq_len=256,
        max_seq_len=256,
    )
    assert dpo_mf["n_decontam_dropped"] == 2
    assert dpo_mf["n_records"] == 1


def test_verify_catches_per_record_zero_mask_corrupt_tok_manifest_and_count_drift(tmp_path: Path):
    # 1. SFT: record 1 in a batch_size=2 batch has all-zero loss_mask while record 0 is valid.
    sft_dir = tmp_path / "sft_zero_mask"
    posttrain_delta.materialize_sft_delta(
        sft_dir,
        sources=("oasst2", "aya_dataset", "taco_sft"),
        rows=_sft_fixture_rows(),
        byte_fallback=True,
        seq_len=512,
        max_seq_len=512,
    )
    sft_tok = sft_dir / "tokenized" / "instruct.jsonl"
    recs = [json.loads(ln) for ln in sft_tok.read_text(encoding="utf-8").splitlines() if ln.strip()]
    recs[1]["loss_mask"] = [0] * len(recs[1]["loss_mask"])
    sft_tok.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    mf_path = sft_dir / "manifest.json"
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    mf["files"]["tokenized/instruct.jsonl"] = {
        "bytes": sft_tok.stat().st_size,
        "sha256": r2_sync.sha256_file(sft_tok),
    }
    mf_path.write_text(json.dumps(mf), encoding="utf-8")
    with pytest.raises(ValueError, match="zero active loss_mask"):
        posttrain_delta.verify_sft_delta_uri(sft_dir, expected_vocab_size=256, batch_size=2)

    # 2. DPO: record 1 in a batch_size=2 batch has all-zero rejected_mask while record 0 is valid.
    dpo_dir = tmp_path / "dpo_zero_mask"
    posttrain_delta.materialize_dpo_delta(
        dpo_dir,
        sources=("oasst2", "helpsteer2"),
        rows=_dpo_fixture_rows(),
        byte_fallback=True,
        seq_len=512,
        max_seq_len=512,
    )
    dpo_tok = dpo_dir / "tokenized" / "dpo.jsonl"
    drecs = [json.loads(ln) for ln in dpo_tok.read_text(encoding="utf-8").splitlines() if ln.strip()]
    drecs[1]["rejected_mask"] = [0] * len(drecs[1]["rejected_mask"])
    dpo_tok.write_text("\n".join(json.dumps(r) for r in drecs) + "\n", encoding="utf-8")
    dpo_mf_path = dpo_dir / "manifest.json"
    dpo_mf = json.loads(dpo_mf_path.read_text(encoding="utf-8"))
    dpo_mf["files"]["tokenized/dpo.jsonl"] = {
        "bytes": dpo_tok.stat().st_size,
        "sha256": r2_sync.sha256_file(dpo_tok),
    }
    dpo_mf_path.write_text(json.dumps(dpo_mf), encoding="utf-8")
    with pytest.raises(ValueError, match="zero active response mask"):
        posttrain_delta.verify_dpo_delta_uri(dpo_dir, expected_vocab_size=256, batch_size=2)

    # 3. Corrupted tokenized/manifest.json caught as descriptive ValueError
    (dpo_dir / "tokenized" / "manifest.json").write_text("{corrupt", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed tokenized/manifest.json"):
        posttrain_delta.verify_dpo_delta_uri(dpo_dir, expected_vocab_size=256, batch_size=2)


def test_verify_requires_tokenized_manifest_and_invariant_match(tmp_path: Path):
    sft_dir = tmp_path / "sft_tok_mf"
    posttrain_delta.materialize_sft_delta(
        sft_dir,
        sources=("oasst2", "aya_dataset", "taco_sft"),
        rows=_sft_fixture_rows(),
        byte_fallback=True,
        seq_len=512,
        max_seq_len=512,
    )
    tok_mf = sft_dir / "tokenized" / "manifest.json"
    orig = tok_mf.read_text(encoding="utf-8")

    # Drifting invariant between tokenized/manifest.json and root manifest.json must fail.
    drifted = json.loads(orig)
    drifted["n_records"] = drifted["n_records"] + 1
    tok_mf.write_text(json.dumps(drifted), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match root manifest.json"):
        posttrain_delta.verify_sft_delta_uri(sft_dir, expected_vocab_size=256, batch_size=2)

    # Deleting tokenized/manifest.json must fail fast for SFT.
    tok_mf.unlink()
    with pytest.raises(ValueError, match="missing tokenized/manifest.json"):
        posttrain_delta.verify_sft_delta_uri(sft_dir, expected_vocab_size=256, batch_size=2)

    # Deleting tokenized/manifest.json must also fail fast for DPO.
    dpo_dir = tmp_path / "dpo_tok_mf"
    posttrain_delta.materialize_dpo_delta(
        dpo_dir,
        sources=("oasst2", "helpsteer2"),
        rows=_dpo_fixture_rows(),
        byte_fallback=True,
        seq_len=512,
        max_seq_len=512,
    )
    (dpo_dir / "tokenized" / "manifest.json").unlink()
    with pytest.raises(ValueError, match="missing tokenized/manifest.json"):
        posttrain_delta.verify_dpo_delta_uri(dpo_dir, expected_vocab_size=256, batch_size=2)


def test_local_staging_is_atomic_on_mid_run_failure_and_publishes_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 1. Mid-run failure on a fresh local destination leaves no partial tree behind.
    fresh_sft = tmp_path / "fresh_sft"

    def _failing_rows():
        yield _sft_fixture_rows()[0]
        raise RuntimeError("boom mid-stream")

    with pytest.raises(RuntimeError, match="boom mid-stream"):
        posttrain_delta.materialize_sft_delta(
            fresh_sft,
            sources=("oasst2",),
            rows=_failing_rows(),
            byte_fallback=True,
            seq_len=512,
            max_seq_len=512,
        )
    assert not fresh_sft.exists()

    # 2. Mid-run failure on an existing local destination preserves the prior valid tree intact.
    existing_dpo = tmp_path / "existing_dpo"
    posttrain_delta.materialize_dpo_delta(
        existing_dpo,
        sources=("oasst2", "helpsteer2"),
        rows=_dpo_fixture_rows(),
        byte_fallback=True,
        seq_len=512,
        max_seq_len=512,
    )
    prior_manifest = (existing_dpo / "manifest.json").read_text(encoding="utf-8")
    prior_payload = (existing_dpo / "tokenized" / "dpo.jsonl").read_text(encoding="utf-8")

    def _failing_dpo_rows():
        yield _dpo_fixture_rows()[0]
        raise RuntimeError("dpo boom mid-stream")

    with pytest.raises(RuntimeError, match="dpo boom mid-stream"):
        posttrain_delta.materialize_dpo_delta(
            existing_dpo,
            sources=("oasst2", "helpsteer2"),
            rows=_failing_dpo_rows(),
            byte_fallback=True,
            seq_len=512,
            max_seq_len=512,
        )
    assert (existing_dpo / "manifest.json").read_text(encoding="utf-8") == prior_manifest
    assert (existing_dpo / "tokenized" / "dpo.jsonl").read_text(encoding="utf-8") == prior_payload
    assert posttrain_delta.verify_dpo_delta_uri(existing_dpo, expected_vocab_size=256)["n_records"] == 2

    # 3. Local publication promotes payloads first, tokenized/manifest.json next, root manifest.json last.
    promoted: list[str] = []
    real_replace = posttrain_delta.os.replace

    def _spy_replace(src, dst):
        promoted.append(str(dst))
        return real_replace(src, dst)

    monkeypatch.setattr(posttrain_delta.os, "replace", _spy_replace)
    ordered_sft = tmp_path / "ordered_sft"
    posttrain_delta.materialize_sft_delta(
        ordered_sft,
        sources=("oasst2", "aya_dataset", "taco_sft"),
        rows=_sft_fixture_rows(),
        byte_fallback=True,
        seq_len=512,
        max_seq_len=512,
    )
    jsonl_idx = [i for i, p in enumerate(promoted) if p.endswith(".jsonl")]
    tok_mf_idx = [i for i, p in enumerate(promoted) if p.endswith("tokenized/manifest.json")]
    root_mf_idx = [
        i for i, p in enumerate(promoted)
        if p == str(ordered_sft / "manifest.json")
    ]
    assert jsonl_idx and tok_mf_idx and root_mf_idx
    assert max(jsonl_idx) < tok_mf_idx[0] < root_mf_idx[0]
    assert promoted[-1] == str(ordered_sft / "manifest.json")


def test_refuses_to_publish_empty_sft_and_dpo_corpus_to_memory():
    fsspec = pytest.importorskip("fsspec")
    canary = DEFAULT_CANARY_STRINGS[0]
    ns = f"delta569-empty-{uuid.uuid4().hex[:8]}"

    # SFT: one canary-dropped row + one row whose prompt exceeds max_seq_len -> n_records == 0
    sft_uri = f"memory://{ns}/data/sft/delta-569"
    sft_rows = [
        {
            "messages": [
                {"role": "user", "content": f"Leaked {canary}"},
                {"role": "assistant", "content": "ok"},
            ],
            "source": "oasst2",
            "license": "apache-2.0",
        },
        {
            "messages": [
                {"role": "user", "content": "x" * 200},
                {"role": "assistant", "content": "reply"},
            ],
            "source": "oasst2",
            "license": "apache-2.0",
        },
    ]
    with pytest.raises(ValueError) as sft_exc:
        posttrain_delta.materialize_sft_delta(
            sft_uri,
            sources=("oasst2",),
            rows=sft_rows,
            byte_fallback=True,
            seq_len=32,
            max_seq_len=32,
        )
    sft_msg = str(sft_exc.value)
    assert "n_skipped=1" in sft_msg
    assert "n_decontam_dropped=1" in sft_msg
    assert sft_uri in sft_msg
    fs, sft_manifest_path = fsspec.core.url_to_fs(f"{sft_uri}/manifest.json")
    assert not fs.exists(sft_manifest_path)

    # DPO: one canary-dropped row + one row whose prompt exceeds max_seq_len -> n_records == 0
    dpo_uri = f"memory://{ns}/data/dpo/delta-569"
    dpo_rows = [
        {
            "prompt": f"Leaked {canary}",
            "chosen": "good",
            "rejected": "bad",
            "source": "oasst2",
            "license": "apache-2.0",
        },
        {
            "prompt": "x" * 200,
            "chosen": "good",
            "rejected": "bad",
            "source": "helpsteer2",
            "license": "cc-by-4.0",
        },
    ]
    with pytest.raises(ValueError) as dpo_exc:
        posttrain_delta.materialize_dpo_delta(
            dpo_uri,
            sources=("oasst2", "helpsteer2"),
            rows=dpo_rows,
            byte_fallback=True,
            seq_len=32,
            max_seq_len=32,
        )
    dpo_msg = str(dpo_exc.value)
    assert "n_skipped=1" in dpo_msg
    assert "n_decontam_dropped=1" in dpo_msg
    assert dpo_uri in dpo_msg
    fs, dpo_manifest_path = fsspec.core.url_to_fs(f"{dpo_uri}/manifest.json")
    assert not fs.exists(dpo_manifest_path)


def test_injected_rows_enforce_source_registry_and_authoritative_licenses(tmp_path: Path):
    valid_sft_row = {
        "messages": [
            {"role": "user", "content": "Explain closures."},
            {"role": "assistant", "content": "A closure captures its lexical scope."},
        ],
        "source": "oasst2",
        "license": "apache-2.0",
    }
    valid_dpo_row = {
        "prompt": "Explain closures.",
        "chosen": "A closure captures its lexical scope.",
        "rejected": "A closure closes a file.",
        "source": "oasst2",
        "license": "apache-2.0",
    }

    # 1. Unknown/typo source rejected even when `rows` is supplied
    with pytest.raises(ValueError, match="unknown SFT source 'typo'"):
        posttrain_delta.materialize_sft_delta(
            tmp_path / "sft_typo", sources=("typo",), rows=[valid_sft_row], byte_fallback=True
        )
    with pytest.raises(ValueError, match="unknown DPO source 'typo'"):
        posttrain_delta.materialize_dpo_delta(
            tmp_path / "dpo_typo", sources=("typo",), rows=[valid_dpo_row], byte_fallback=True
        )

    # 2. Empty sources rejected even when `rows` is supplied
    with pytest.raises(ValueError, match="at least one SFT source"):
        posttrain_delta.materialize_sft_delta(
            tmp_path / "sft_empty_src", sources=(), rows=[valid_sft_row], byte_fallback=True
        )
    with pytest.raises(ValueError, match="at least one DPO source"):
        posttrain_delta.materialize_dpo_delta(
            tmp_path / "dpo_empty_src", sources=(), rows=[valid_dpo_row], byte_fallback=True
        )

    # 3. Injected row with unrequested or missing source rejected
    with pytest.raises(ValueError, match="is not in requested sources"):
        posttrain_delta.materialize_sft_delta(
            tmp_path / "sft_unreq",
            sources=("oasst2",),
            rows=[dict(valid_sft_row, source="aya_dataset")],
            byte_fallback=True,
        )
    with pytest.raises(ValueError, match="missing required 'source'"):
        posttrain_delta.materialize_sft_delta(
            tmp_path / "sft_nosrc",
            sources=("oasst2",),
            rows=[{k: v for k, v in valid_sft_row.items() if k != "source"}],
            byte_fallback=True,
        )
    with pytest.raises(ValueError, match="is not in requested sources"):
        posttrain_delta.materialize_dpo_delta(
            tmp_path / "dpo_unreq",
            sources=("oasst2",),
            rows=[dict(valid_dpo_row, source="helpsteer2", license="cc-by-4.0")],
            byte_fallback=True,
        )

    # 4. Injected row with mismatched / forged / non-clean license rejected
    for bad_lic in ("gpl-3.0", "mit", "", "unknown"):
        with pytest.raises(ValueError, match="license"):
            posttrain_delta.materialize_sft_delta(
                tmp_path / f"sft_badlic_{bad_lic or 'empty'}",
                sources=("oasst2",),
                rows=[dict(valid_sft_row, license=bad_lic)],
                byte_fallback=True,
            )
        with pytest.raises(ValueError, match="license"):
            posttrain_delta.materialize_dpo_delta(
                tmp_path / f"dpo_badlic_{bad_lic or 'empty'}",
                sources=("oasst2",),
                rows=[dict(valid_dpo_row, license=bad_lic)],
                byte_fallback=True,
            )

    # 5. Omitting row license derives authoritative license from SOURCE_LICENSES
    sft_derived = posttrain_delta.materialize_sft_delta(
        tmp_path / "sft_derived_lic",
        sources=("oasst2",),
        rows=[{k: v for k, v in valid_sft_row.items() if k != "license"}],
        byte_fallback=True,
        seq_len=256,
        max_seq_len=256,
    )
    assert sft_derived["licenses"] == {"oasst2": "apache-2.0"}

    dpo_derived = posttrain_delta.materialize_dpo_delta(
        tmp_path / "dpo_derived_lic",
        sources=("oasst2",),
        rows=[{k: v for k, v in valid_dpo_row.items() if k != "license"}],
        byte_fallback=True,
        seq_len=256,
        max_seq_len=256,
    )
    assert dpo_derived["licenses"] == {"oasst2": "apache-2.0"}

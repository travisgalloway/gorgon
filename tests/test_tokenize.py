"""Hermetic tests for M12 tokenizer loading over local and fsspec/memory:// URIs (#571)."""

from __future__ import annotations

import json
import uuid

import pytest

from src.data.tokenize import (
    M12_SPECIAL_TOKENS,
    M12_VOCAB_SIZE,
    _gpt2_bytes_to_unicode,
    load_m12_tokenizer,
)


def _make_hf_m12_tokenizer_json(vocab_size: int = M12_VOCAB_SIZE) -> dict:
    """Build a valid minimal HuggingFace ByteLevel BPE tokenizer.json with exact `vocab_size`."""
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
    while next_id < vocab_size:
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


def _put_memory_json(uri: str, payload: dict) -> None:
    fsspec = pytest.importorskip("fsspec")
    fs, path = fsspec.core.url_to_fs(uri)
    parent = path.rsplit("/", 1)[0]
    if parent:
        fs.makedirs(parent, exist_ok=True)
    with fs.open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f)


def test_load_m12_tokenizer_remote_dir_and_direct_uri():
    ns = f"m12-tok-{uuid.uuid4().hex[:8]}"
    dir_uri = f"memory://{ns}/tokenizer/"
    file_uri = f"memory://{ns}/tokenizer/tokenizer.json"
    _put_memory_json(file_uri, _make_hf_m12_tokenizer_json(M12_VOCAB_SIZE))
    _put_memory_json(
        f"memory://{ns}/tokenizer/tokenizer_config.json",
        {"eos_token": "<|im_end|>"},
    )

    tok_dir = load_m12_tokenizer(dir_uri)
    assert tok_dir.vocab_size == M12_VOCAB_SIZE == 49152
    assert len(tok_dir) == 49152
    assert tok_dir.name_or_path == dir_uri
    assert tok_dir.vocab_path is None
    assert tok_dir.eos_token_id == tok_dir.special_tokens["<|im_end|>"]

    sample = "<|im_start|>user\nhello<|im_end|>\n"
    ids = tok_dir.encode(sample)
    assert ids and max(ids) < M12_VOCAB_SIZE
    assert tok_dir.decode(ids) == sample

    tok_file = load_m12_tokenizer(file_uri)
    assert tok_file.vocab_size == M12_VOCAB_SIZE
    assert tok_file.encode(sample) == ids


def test_load_m12_tokenizer_remote_pure_python_fallback(monkeypatch):
    """Pure-Python ByteLevel BPE fallback still encodes/decodes after temp dir cleanup."""
    import builtins

    ns = f"m12-tok-py-{uuid.uuid4().hex[:8]}"
    dir_uri = f"memory://{ns}/tokenizer"
    _put_memory_json(f"{dir_uri}/tokenizer.json", _make_hf_m12_tokenizer_json(512))

    real_import = builtins.__import__

    def _block_tokenizers(name, *args, **kwargs):
        if name == "tokenizers" or name.startswith("tokenizers."):
            raise ImportError("blocked for fallback test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_tokenizers)

    tok = load_m12_tokenizer(dir_uri)
    assert tok._hf_tok is None
    assert tok.vocab_size == 512
    assert tok.vocab_path is None
    sample = "<|im_start|>assistant\nok<|im_end|>"
    ids = tok.encode(sample)
    assert ids and max(ids) < 512
    assert tok.decode(ids) == sample


def test_load_m12_tokenizer_rejects_oversized_vocab():
    ns = f"m12-tok-big-{uuid.uuid4().hex[:8]}"
    uri = f"memory://{ns}/tokenizer/tokenizer.json"
    _put_memory_json(uri, _make_hf_m12_tokenizer_json(M12_VOCAB_SIZE + 1))

    with pytest.raises(ValueError, match="exceeds uint16 M12 ceiling"):
        load_m12_tokenizer(uri)


def test_load_m12_tokenizer_missing_remote_raises():
    ns = f"m12-tok-missing-{uuid.uuid4().hex[:8]}"
    with pytest.raises(FileNotFoundError, match="M12 tokenizer file not found"):
        load_m12_tokenizer(f"memory://{ns}/nonexistent/")


def test_load_m12_tokenizer_remote_corrupt_non_utf8_and_tempdir_cleanup(monkeypatch):
    import tempfile
    from pathlib import Path

    fsspec = pytest.importorskip("fsspec")
    created_dirs: list[Path] = []
    real_tmpdir = tempfile.TemporaryDirectory

    class _SpyTmpDir(real_tmpdir):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created_dirs.append(Path(self.name))

    monkeypatch.setattr(tempfile, "TemporaryDirectory", _SpyTmpDir)

    ns = f"m12-tok-bad-{uuid.uuid4().hex[:8]}"
    # 1. Non-UTF8 bytes
    bad_utf8_uri = f"memory://{ns}/bad_utf8/tokenizer.json"
    fs, path = fsspec.core.url_to_fs(bad_utf8_uri)
    fs.makedirs(path.rsplit("/", 1)[0], exist_ok=True)
    with fs.open(path, "wb") as f:
        f.write(b"\xff\xfe\xfd{invalid")
    with pytest.raises(ValueError, match="invalid HF tokenizer"):
        load_m12_tokenizer(bad_utf8_uri)
    assert created_dirs and not created_dirs[-1].exists()

    # 2. Truncated / corrupt JSON
    corrupt_uri = f"memory://{ns}/corrupt/tokenizer.json"
    fs, path = fsspec.core.url_to_fs(corrupt_uri)
    fs.makedirs(path.rsplit("/", 1)[0], exist_ok=True)
    with fs.open(path, "w", encoding="utf-8") as f:
        f.write('{"version": "1.0", "model": ')
    with pytest.raises(ValueError, match="invalid HF tokenizer"):
        load_m12_tokenizer(corrupt_uri)
    assert not created_dirs[-1].exists()

    # 3. Sparse added_token id >= 49152 rejected even when total vocab count < 49152
    sparse_uri = f"memory://{ns}/sparse/tokenizer.json"
    sparse_payload = _make_hf_m12_tokenizer_json(512)
    sparse_payload["added_tokens"].append(
        {
            "id": M12_VOCAB_SIZE + 10,
            "content": "<|oob_token|>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
    )
    _put_memory_json(sparse_uri, sparse_payload)
    with pytest.raises(ValueError, match="exceeds uint16 M12 ceiling"):
        load_m12_tokenizer(sparse_uri)
    assert not created_dirs[-1].exists()

    # 4. Success path also cleans up temporary directory
    ok_uri = f"memory://{ns}/ok/tokenizer.json"
    _put_memory_json(ok_uri, _make_hf_m12_tokenizer_json(512))
    tok = load_m12_tokenizer(ok_uri)
    assert tok.vocab_size == 512
    assert not created_dirs[-1].exists()


@pytest.mark.parametrize(
    "payload",
    [
        {"version": "1.0"},
        {"version": "1.0", "model": "not-a-dict"},
        {"version": "1.0", "model": {}},
        {"version": "1.0", "model": {"vocab": {}}},
        {"version": "1.0", "model": {"vocab": {"a": "bad-id"}}},
        {"version": "1.0", "model": {"vocab": {"a": True}}},
        {},
    ],
)
def test_load_m12_tokenizer_fallback_rejects_malformed_schema_without_vocab(
    payload: dict, monkeypatch: pytest.MonkeyPatch
):
    """Without `tokenizers`, malformed HF/flat JSON lacking a valid vocab must fail fast."""
    import builtins

    real_import = builtins.__import__

    def _block_tokenizers(name, *args, **kwargs):
        if name == "tokenizers" or name.startswith("tokenizers."):
            raise ImportError("blocked for fallback schema test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_tokenizers)

    ns = f"m12-tok-malformed-{uuid.uuid4().hex[:8]}"
    uri = f"memory://{ns}/tokenizer.json"
    _put_memory_json(uri, payload)
    with pytest.raises(ValueError, match="invalid HF tokenizer"):
        load_m12_tokenizer(uri)

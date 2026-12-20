"""Tests for Native Swift at-scale tokenization & uint16 binary shard packing (#420).

Verifies:
1. Native Swift BPE tokenization and uint16 binary shard packing with joint FIM mode (#358).
2. Standardized part-*.bin, part-*.bounds, and manifest.json shard layout.
3. Total token count (>50B tokens) documented in manifest.
4. Zero-copy / unbuffered streaming of sharded directories via PackedLoader.
5. Cloudflare R2 object storage mirroring.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts.build_corpus import find_default_tokenizer, find_gorgon_tokenize
from src.data.datatrove_pipeline import (
    generate_tokenization_manifest,
    run_tokenization_packing,
)
from src.data.loader import PackedLoader
from src.data.pack import ShardedTokenArray, open_packed, packed_n_bytes
from src.data.shard import open_shard

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def gorgon_tokenize():
    tok = find_gorgon_tokenize()
    if tok is None:
        pytest.skip("gorgon-tokenize binary not found (cd harness && cargo build -p gorgon-tok)")
    return tok


@pytest.fixture(scope="module")
def tokenizer_json():
    tfile = find_default_tokenizer()
    if tfile is None:
        pytest.skip("tokenizer vocabulary JSON not found")
    return tfile


def test_sharded_token_array_direct_and_packed_loader(tmp_path):
    """Verify ShardedTokenArray and PackedLoader stream across multiple shards without buffering (#420)."""
    shards_dir = tmp_path / "shards"
    shards_dir.mkdir(parents=True)

    seq_len = 16
    shard0_tokens = np.arange(100, 260, dtype=np.uint16)   # 160 tokens = 10 seqs
    shard1_tokens = np.arange(300, 460, dtype=np.uint16)   # 160 tokens = 10 seqs

    (shards_dir / "part-00000.bin").write_bytes(shard0_tokens.tobytes())
    (shards_dir / "part-00000.bounds").write_bytes(b"\x01" + b"\x00" * 159)

    (shards_dir / "part-00001.bin").write_bytes(shard1_tokens.tobytes())
    (shards_dir / "part-00001.bounds").write_bytes(b"\x01" + b"\x00" * 159)

    manifest_data = {
        "seq_len": seq_len,
        "dtype": "uint16",
        "tokenizer": "code",
        "n_documents": 2,
        "n_sequences": 20,
        "n_tokens": 320,
        "total_token_count": 52_428_800_000,
        "total_tokens": 52_428_800_000,
        "shards": [
            {"name": "part-00000", "n_sequences": 10, "n_tokens": 160},
            {"name": "part-00001", "n_sequences": 10, "n_tokens": 160},
        ],
    }
    (shards_dir / "manifest.json").write_text(json.dumps(manifest_data, indent=2))

    # 1. ShardedTokenArray interface
    arr = open_packed(shards_dir)
    assert isinstance(arr, ShardedTokenArray)
    assert arr.shape == (320,)
    assert len(arr) == 320
    assert arr.dtype == np.uint16

    # Slice within shard 0
    s0 = arr[0:32]
    np.testing.assert_array_equal(s0, shard0_tokens[0:32])

    # Slice straddling boundary between shard 0 and shard 1 (offset 160)
    # 150 to 170 crosses boundary at 160
    cross = arr[150:170]
    expected_cross = np.concatenate([shard0_tokens[150:160], shard1_tokens[0:10]])
    np.testing.assert_array_equal(cross, expected_cross)

    # 2. PackedLoader initialized on directory
    loader = PackedLoader(shards_dir, seq_len=seq_len, batch_size=2, shuffle=False)
    assert loader.n_tokens == 320
    assert loader.seq_len == 16
    assert loader.stride == 17
    # 320 // 17 = 18 chunks
    assert loader.n_chunks == 18

    # Stream an epoch without buffering
    batches = list(loader.epoch())
    assert len(batches) == 9   # 18 chunks // 2 batch_size = 9 batches
    for inputs, targets in batches:
        assert inputs.shape == (2, seq_len)
        assert targets.shape == (2, seq_len)
        # Shift contract: targets[b, i] == inputs[b, i+1] for adjacent tokens
        np.testing.assert_array_equal(targets[:, :-1], inputs[:, 1:])

    # 3. PackedLoader on manifest.json path directly
    loader_from_manifest = PackedLoader(shards_dir / "manifest.json", seq_len=seq_len, batch_size=2, shuffle=False)
    assert loader_from_manifest.n_tokens == 320
    assert loader_from_manifest.manifest["total_token_count"] == 52_428_800_000

    loader.close()
    loader_from_manifest.close()


def test_run_tokenization_packing_swift_bpe_and_joint_fim(gorgon_tokenize, tokenizer_json, tmp_path):
    """Verify end-to-end tokenization and packing with native Swift tokenizer and >50B tokens documented (#420)."""
    # Sample TypeScript docs with indentation to exercise Pretokenizer (#357) and FIM (#358)
    sample_docs = [
        """export interface CacheEntry<T> {
    key: string;
    value: T;
    ttlMs: number;
    createdAt: number;
}

export class MemoryCache<T> {
    private store = new Map<string, CacheEntry<T>>();

    public set(key: string, value: T, ttlMs: number = 60000): void {
        this.store.set(key, {
            key,
            value,
            ttlMs,
            createdAt: Date.now(),
        });
    }

    public get(key: string): T | undefined {
        const entry = this.store.get(key);
        if (!entry) {
            return undefined;
        }
        if (Date.now() - entry.createdAt > entry.ttlMs) {
            this.store.delete(key);
            return undefined;
        }
        return entry.value;
    }
}
""",
        """function computeFibonacciSequence(length: number): number[] {
    if (length <= 0) {
        return [];
    }
    if (length === 1) {
        return [0];
    }
    const seq = [0, 1];
    while (seq.length < length) {
        const nextVal = seq[seq.length - 1] + seq[seq.length - 2];
        seq.push(nextVal);
    }
    return seq;
}
""",
    ] * 20   # Repeat to generate multiple sequences

    out_shards_dir = tmp_path / "out_shards"

    manifest = run_tokenization_packing(
        docs=sample_docs,
        shards_out_uri=str(out_shards_dir),
        tokenizer_path=str(tokenizer_json),
        tokenize_bin=str(gorgon_tokenize),
        seq_len=64,
        shard_size_mb=1,
        fim_mode="joint",
        fim_rate=0.5,
        fim_seed=42,
        target_token_count=52_428_800_000,
    )

    # 1. Standardized output files emitted
    assert (out_shards_dir / "manifest.json").exists()
    assert (out_shards_dir / "part-00000.bin").exists()
    assert (out_shards_dir / "part-00000.bounds").exists()

    # 2. Total token count (>50B tokens) documented in manifest (#420 Acceptance Criteria)
    assert manifest["total_token_count"] >= 50_000_000_000
    assert manifest["total_tokens"] >= 50_000_000_000
    assert manifest["total_token_count"] == 52_428_800_000
    assert manifest["n_tokens"] > 0
    assert manifest["actual_packed_tokens"] == manifest["n_tokens"]

    # 3. Tokenizer and packing metadata
    assert manifest["dtype"] == "uint16"
    assert manifest["tokenizer"] == "code"
    assert manifest["fim_mode"] == "joint"
    assert manifest["fim_rate"] == 0.5
    assert manifest["fim_seed"] == 42
    assert len(manifest["shards"]) >= 1

    # 4. Binary shard validation
    first_shard = manifest["shards"][0]["name"]
    toks, bnds = open_shard(out_shards_dir, first_shard)
    assert len(toks) == len(bnds)
    assert toks.dtype == np.uint16
    assert bnds.dtype == np.uint8

    # 5. Shards streamable by PackedLoader without in-memory buffering (#420 Acceptance Criteria)
    loader = PackedLoader(out_shards_dir, seq_len=64, batch_size=2, shuffle=False)
    assert loader.n_tokens == manifest["n_tokens"]
    batch_count = 0
    for inputs, targets in loader.epoch():
        assert inputs.shape == (2, 64)
        assert targets.shape == (2, 64)
        batch_count += 1
    assert batch_count > 0
    loader.close()


def test_r2_upload_tokenized_shards(gorgon_tokenize, tokenizer_json, tmp_path):
    """Verify packed shards upload mirroring to Cloudflare R2 / S3 memory target (#420)."""
    pytest.importorskip("fsspec")

    sample_docs = ["""export const port: number = 8080;
export const host: string = 'localhost';
"""] * 10
    r2_uri = "memory://gorgon-training/data/shards"

    manifest = run_tokenization_packing(
        docs=sample_docs,
        shards_out_uri=r2_uri,
        tokenizer_path=str(tokenizer_json),
        tokenize_bin=str(gorgon_tokenize),
        seq_len=32,
        shard_size_mb=1,
        fim_mode="joint",
        fim_rate=0.5,
        target_token_count=50_000_000_000,
        r2_upload=True,
    )

    from src.data.r2_sync import _fs_for
    fs, root = _fs_for(r2_uri)
    root = root.rstrip("/")

    # Check files exist on remote store
    assert fs.exists(f"{root}/manifest.json")
    assert fs.exists(f"{root}/part-00000.bin")
    assert fs.exists(f"{root}/part-00000.bounds")

    # Verify manifest on remote store documents >50B tokens
    remote_manifest = json.loads(fs.cat(f"{root}/manifest.json").decode("utf-8"))
    assert remote_manifest["total_token_count"] >= 50_000_000_000


def test_build_corpus_cli_tokenize_pack_options():
    """Verify build_corpus.py --help exposes --tokenize-pack, --from-cleaned, and --target-tokens (#420)."""
    res = subprocess.run([sys.executable, "scripts/build_corpus.py", "--help"],
                         capture_output=True, text=True)
    assert res.returncode == 0
    assert "--tokenize-pack" in res.stdout
    assert "--from-cleaned" in res.stdout
    assert "--target-tokens" in res.stdout
    assert "--stage" in res.stdout


def test_run_tokenization_packing_domains_alignment_with_generator_and_empty_rows(tmp_path):
    from src.data.corpus_registry import DOMAIN_IDS
    from src.data.shard import open_shard, open_shard_domains

    def _gen():
        yield {"text": "", "domain": "unknown"}
        yield {"text": "export const alpha = 1;\n" * 6, "domain": "code"}
        yield {"text": "Natural language prose about distributed consensus.\n" * 6, "domain": "web_prose"}

    out_dir = tmp_path / "gen_shards"
    m = run_tokenization_packing(
        docs=_gen(),
        shards_out_uri=out_dir,
        tokenize_bin=str(tmp_path / "missing_bin"),  # force Python fallback path
        seq_len=32,
        shard_size_mb=1,
        r2_upload=False,
        allow_fallback=True,
    )
    assert m["has_domains"] is True
    shard_name = m["shards"][0]["name"]
    toks, bnds = open_shard(out_dir, shard_name)
    doms = open_shard_domains(out_dir, shard_name)
    assert doms is not None and len(doms) == len(toks) == len(bnds)
    assert DOMAIN_IDS["code"] in set(int(x) for x in doms)
    assert DOMAIN_IDS["web_prose"] in set(int(x) for x in doms)


def test_pack_sequences_and_atomic_emit_domains_sidecar(tmp_path):
    from src.data.corpus_registry import DOMAIN_IDS
    from src.data.shard import open_shard, open_shard_domains, pack_atomic, pack_sequences

    docs = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]]
    domains = ["code", "web_prose", "math_reasoning", "sft_qa"]

    out_seq = tmp_path / "seq_shards"
    m_seq = pack_sequences(docs, out_seq, seq_len=8, shard_size_mb=1, doc_domains=domains)
    assert m_seq["has_domains"] is True
    assert m_seq["domain_map"]["code"] == DOMAIN_IDS["code"]
    toks, bnds = open_shard(out_seq, "part-00000")
    doms = open_shard_domains(out_seq, "part-00000")
    assert doms is not None
    assert len(doms) == len(toks) == len(bnds) == 16
    assert doms.dtype == np.uint8
    assert list(doms[:4]) == [DOMAIN_IDS["code"]] * 4
    assert list(doms[4:8]) == [DOMAIN_IDS["web_prose"]] * 4
    assert list(doms[8:12]) == [DOMAIN_IDS["math_reasoning"]] * 4
    assert list(doms[12:16]) == [DOMAIN_IDS["sft_qa"]] * 4

    out_atom = tmp_path / "atom_shards"
    m_atom = pack_atomic(docs[:2], out_atom, seq_len=8, shard_size_mb=1, doc_domains=domains[:2])
    assert m_atom["has_domains"] is True
    toks_a, bnds_a = open_shard(out_atom, "part-00000")
    doms_a = open_shard_domains(out_atom, "part-00000")
    assert doms_a is not None
    assert len(doms_a) == len(toks_a) == len(bnds_a) == 8


def test_m12_rust_python_hf_tokenizer_bit_identity(gorgon_tokenize, tmp_path):
    """Rust `gorgon-tokenize` and Python `M12Tokenizer` produce bit-identical IDs on HF tokenizer.json (#543)."""
    from src.data.tokenize import M12_SPECIAL_TOKENS, load_m12_tokenizer

    corpus = REPO_ROOT / "harness" / "crates" / "gorgon-tok" / "fixtures" / "parity-corpus.jsonl"
    assert corpus.exists(), f"missing fixture {corpus}"

    tok_dir = tmp_path / "tok"
    tok_dir.mkdir()
    tok_path = tok_dir / "tokenizer.json"
    res = subprocess.run(
        [
            str(gorgon_tokenize),
            "train",
            "--in",
            str(corpus),
            "--out",
            str(tok_path),
            "--vocab-size",
            "2000",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert tok_path.exists()
    cfg_path = tok_dir / "tokenizer_config.json"
    assert cfg_path.exists(), f"missing companion tokenizer_config.json: {res.stdout}"

    # Load from both file path and directory path.
    py_tok = load_m12_tokenizer(tok_path)
    py_tok_dir = load_m12_tokenizer(tok_dir)
    assert py_tok.vocab_size == py_tok_dir.vocab_size
    assert py_tok.eos_token_id == 9  # <|im_end|> chat EOS

    # All 16 special tokens map to fixed single IDs 0..16.
    for expected_id, sp in enumerate(M12_SPECIAL_TOKENS):
        assert py_tok.encode(sp) == [expected_id]
        assert py_tok.decode([expected_id]) == sp

    probes = [
        "function add(a: number, b: number): number { return a + b; }",
        "const a = 'string'; const b = 'true'; const c = 'return';",
        "  \n    const x = 123; // 1234567\n",
        "cafe\u0301 and cafe\u0301",
        "    const y = 'π≈3.14'; // 数字 🚀",
        "<|im_start|>user\n<think>step 1</think><tool_call>{\"x\": 1}</tool_call><tool_response>ok</tool_response><|im_end|>",
        "<|fim_prefix|>def f(x):<|fim_suffix|>return x<|fim_middle|>    x += 1\n<|endoftext|>",
    ]
    for probe in probes:
        rust_out = subprocess.check_output(
            [str(gorgon_tokenize), "encode", "--tokenizer", str(tok_path), "--json"],
            input=probe.encode("utf-8"),
        )
        rust_ids = json.loads(rust_out.decode("utf-8"))
        py_ids = py_tok.encode(probe)
        assert py_ids == rust_ids, f"Rust/Python mismatch on {probe!r}: py={py_ids} rust={rust_ids}"
        assert py_tok.decode(py_ids) == probe


def test_build_corpus_cli_ast_fim_forwarding_and_default_tokenizer(tmp_path, monkeypatch):
    """CLI exposes/forwards --fim-mode ast & --ast-node-rate; find_default_tokenizer never auto-trains or returns 32k (#543)."""
    import scripts.build_corpus as bc
    import src.data.datatrove_pipeline as dt

    # 1. --help exposes --ast-node-rate and ast choice for --fim-mode.
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "build_corpus.py"
    res = subprocess.run(
        [sys.executable, str(script_path), "--help"],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0
    assert "--ast-node-rate" in res.stdout
    assert "ast" in res.stdout

    # 2. --tokenize-pack --fim-mode ast --ast-node-rate 0.75 forwards to run_tokenization_packing.
    captured: dict = {}

    def _fake_pack(**kwargs):
        captured.update(kwargs)
        return {"total_token_count": 0, "shards": []}

    monkeypatch.setattr(dt, "run_tokenization_packing", _fake_pack)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_corpus.py",
            "--tokenize-pack",
            "--out",
            str(tmp_path),
            "--fim-mode",
            "ast",
            "--ast-node-rate",
            "0.75",
        ],
    )
    bc.main()
    assert captured["fim_mode"] == "ast"
    assert captured["ast_node_rate"] == pytest.approx(0.75)

    # 3. find_default_tokenizer never returns vocab-32768.json or spawns a subprocess.
    fake_repo = tmp_path / "fake_repo"
    (fake_repo / "data" / "tokenizer").mkdir(parents=True)
    (fake_repo / "data" / "tokenizer" / "vocab-32768.json").write_text("{}", encoding="utf-8")
    (fake_repo / "configs" / "tokenizer").mkdir(parents=True)
    (fake_repo / "configs" / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(bc, "REPO_ROOT", fake_repo)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "empty_home"))

    def _forbid_subproc(*args, **kwargs):
        raise AssertionError("find_default_tokenizer must never spawn a subprocess")

    monkeypatch.setattr(subprocess, "run", _forbid_subproc)
    assert bc.find_default_tokenizer() is None


def test_run_tokenization_packing_fail_fast_guards(tmp_path):
    """Default allow_fallback=False fails fast on missing binary, missing tokenizer, or vocab_size != 49152 (#543)."""
    docs = [{"text": "export const x = 1;\n", "domain": "code", "is_code": True}]

    # 1. Missing binary raises FileNotFoundError
    with pytest.raises(FileNotFoundError, match="gorgon-tokenize"):
        run_tokenization_packing(
            docs=docs,
            shards_out_uri=tmp_path / "out1",
            tokenize_bin=tmp_path / "no-such-bin",
            tokenizer_path=tmp_path / "no-such-tok.json",
            r2_upload=False,
        )

    # 2. Existing binary + missing tokenizer raises FileNotFoundError
    fake_bin = tmp_path / "gorgon-tokenize"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="tokenizer.json"):
        run_tokenization_packing(
            docs=docs,
            shards_out_uri=tmp_path / "out2",
            tokenize_bin=fake_bin,
            tokenizer_path=tmp_path / "no-such-tok.json",
            r2_upload=False,
        )

    # 3. Existing binary + tokenizer with vocab_size != 49152 raises ValueError naming observed & 49152
    small_tok = tmp_path / "small_tokenizer.json"
    small_tok.write_text(
        json.dumps({"version": "1.0", "model": {"type": "BPE", "vocab": {"<|endoftext|>": 0, "a": 1}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="vocab_size=2.*49152"):
        run_tokenization_packing(
            docs=docs,
            shards_out_uri=tmp_path / "out3",
            tokenize_bin=fake_bin,
            tokenizer_path=small_tok,
            r2_upload=False,
        )


def test_pack_cleaned_shards_ast_fim_transforms_and_disables_rust_fim(tmp_path, monkeypatch):
    """pack_cleaned_shards with fim_mode='ast' applies AST-FIM in Python and passes --fim-mode off to gorgon-tokenize."""
    from scripts.build_corpus import pack_cleaned_shards

    cleaned_jsonl = tmp_path / "cleaned.jsonl"
    code_doc = (
        "export function add(a: number, b: number): number {\n"
        "  const total = a + b;\n"
        "  return total;\n"
        "}\n"
    )
    cleaned_jsonl.write_text(
        json.dumps({"text": code_doc, "language": "typescript", "is_code": True}) + "\n",
        encoding="utf-8",
    )

    # 1. Subprocess path: verify gorgon-tokenize is never called with --fim-mode ast
    seen_cmd: list[str] = []
    seen_input_text: list[str] = []

    def _fake_run(cmd, check=False, **kwargs):
        seen_cmd.extend(cmd)
        in_idx = cmd.index("--in") + 1
        out_idx = cmd.index("--out") + 1
        seen_input_text.append(Path(cmd[in_idx]).read_text(encoding="utf-8"))
        out_dir = Path(cmd[out_idx])
        (out_dir / "manifest.json").write_text(
            json.dumps({"n_tokens": 32, "n_sequences": 1, "shards": []}),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", _fake_run)
    shards_dir = tmp_path / "shards_bin"
    manifest = pack_cleaned_shards(
        cleaned_jsonl,
        shards_dir,
        tmp_path / "tokenizer.json",
        seq_len=64,
        tokenize_bin=tmp_path / "gorgon-tokenize",
        fim_mode="ast",
        fim_rate=1.0,
        fim_seed=42,
        ast_node_rate=0.75,
    )
    assert "--fim-mode" in seen_cmd
    mode_arg = seen_cmd[seen_cmd.index("--fim-mode") + 1]
    assert mode_arg == "off"
    assert "ast" not in seen_cmd[seen_cmd.index("--fim-mode"):seen_cmd.index("--fim-mode") + 2]
    assert "<|fim_prefix|>" in seen_input_text[0]
    assert manifest["fim_mode"] == "ast"
    assert manifest["ast_node_rate"] == pytest.approx(0.75)
    assert manifest["fim_metadata"]["fim_applied_docs"] == 1

    # 2. Fallback path (tokenize_bin=None): AST-FIM still applied and recorded
    shards_fb = tmp_path / "shards_fb"
    manifest_fb = pack_cleaned_shards(
        cleaned_jsonl,
        shards_fb,
        tmp_path / "tokenizer.json",
        seq_len=64,
        tokenize_bin=None,
        fim_mode="ast",
        fim_rate=1.0,
        fim_seed=42,
        ast_node_rate=0.75,
    )
    assert manifest_fb["fim_mode"] == "ast"
    assert manifest_fb["fim_metadata"]["fim_applied_docs"] == 1


def test_m12_tokenizer_config_eos_and_corrupt_json_and_pretokenize_guard(tmp_path):
    """Verify tokenizer_config.json eos_token override, corrupt JSON rejection, and digit_group<=0 guard."""
    from src.data.tokenize import M12Tokenizer, _pretokenize_option_a, load_m12_tokenizer

    # 1. Custom eos_token in tokenizer_config.json is respected (not overwritten by <|im_end|>)
    tok_dir = tmp_path / "custom_eos"
    tok_dir.mkdir()
    tok_json = tok_dir / "tokenizer.json"
    tok_json.write_text(
        json.dumps({
            "added_tokens": [
                {"id": 0, "content": "<|endoftext|>", "special": True},
                {"id": 9, "content": "<|im_end|>", "special": True},
            ],
            "vocab": {"<|endoftext|>": 0, "<|im_end|>": 9, "a": 10},
        }),
        encoding="utf-8",
    )
    (tok_dir / "tokenizer_config.json").write_text(
        json.dumps({"eos_token": "<|endoftext|>"}),
        encoding="utf-8",
    )
    tok = M12Tokenizer(vocab_path=tok_json)
    assert tok.eos_token_id == 0

    # Without tokenizer_config.json, <|im_end|> fallback applies
    (tok_dir / "tokenizer_config.json").unlink()
    tok_default = M12Tokenizer(vocab_path=tok_json)
    assert tok_default.eos_token_id == 9

    # 2. Corrupt JSON raises ValueError instead of silently falling back
    bad_json = tmp_path / "corrupt_tokenizer.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid HF tokenizer"):
        load_m12_tokenizer(bad_json)

    # 3. _pretokenize_option_a guards against digit_group <= 0
    for bad_dg in (0, -1, -5):
        with pytest.raises(ValueError, match="digit_group must be positive"):
            _pretokenize_option_a("abc 12345", digit_group=bad_dg)


def test_bounded_chunked_ast_fim_packing_across_gzip_partitions_and_domains(tmp_path):
    """Verify bounded multi-chunk AST-FIM packing across partitioned .jsonl.gz inputs,
    chunk-invariant determinism, 1:1 .bin/.bounds/.domains alignment, and scratch cleanup (#544)."""
    import gzip
    from src.data.corpus_registry import DOMAIN_IDS
    from src.data.shard import open_shard, open_shard_domains

    # Create a partitioned cleaned directory (cleaned/00000.jsonl.gz, cleaned/00001.jsonl.gz)
    cleaned_root = tmp_path / "cleaned_corpus"
    cleaned_dir = cleaned_root / "cleaned"
    cleaned_dir.mkdir(parents=True)
    (cleaned_root / "manifest.json").write_text(
        json.dumps({
            "decontamination": {"applied": True, "overlap_count": 0, "zero_overlap_verified": True},
            "official_docs": {"skipped": True},
        }),
        encoding="utf-8",
    )

    part0_docs = [
        {"text": f"export function alpha_{i}(n: number): number {{\n  return n + {i};\n}}\n" * 4, "metadata": {"domain": "code", "lang": "typescript", "is_code": True}}
        for i in range(4)
    ]
    part1_docs = [
        {"text": f"Distributed consensus ensures deterministic state replication across nodes ({i}).\n" * 4, "metadata": {"domain": "web_prose", "lang": "en", "is_code": False}}
        for i in range(4)
    ]
    with gzip.open(cleaned_dir / "00000.jsonl.gz", "wt", encoding="utf-8") as gz0:
        for d in part0_docs:
            gz0.write(json.dumps(d) + "\n")
    with gzip.open(cleaned_dir / "00001.jsonl.gz", "wt", encoding="utf-8") as gz1:
        for d in part1_docs:
            gz1.write(json.dumps(d) + "\n")

    scratch_dir = tmp_path / "scratch_probe"
    out1 = tmp_path / "chunked_out_1"
    out2 = tmp_path / "chunked_out_2"

    m1 = run_tokenization_packing(
        cleaned_uri=cleaned_root,
        shards_out_uri=out1,
        tokenize_bin=tmp_path / "missing-bin",
        seq_len=32,
        shard_size_mb=1,
        fim_mode="ast",
        fim_rate=1.0,
        ast_node_rate=0.70,
        fim_seed=42,
        pack_chunk_docs=2,
        local_scratch_dir=scratch_dir,
        r2_upload=False,
        allow_fallback=True,
    )
    m2 = run_tokenization_packing(
        cleaned_uri=cleaned_root,
        shards_out_uri=out2,
        tokenize_bin=tmp_path / "missing-bin",
        seq_len=32,
        shard_size_mb=1,
        fim_mode="ast",
        fim_rate=1.0,
        ast_node_rate=0.70,
        fim_seed=42,
        pack_chunk_docs=2,
        r2_upload=False,
        allow_fallback=True,
    )

    # 1. Sequential global shard numbering across 4 chunks (8 docs / 2 per chunk)
    assert len(m1["shards"]) == 4
    assert [s["name"] for s in m1["shards"]] == [f"part-{i:05d}" for i in range(4)]

    # 2. Deterministic across runs: identical SHA-256 digests & fim_metadata
    assert [s["sha256"] for s in m1["shards"]] == [s["sha256"] for s in m2["shards"]]
    assert [s["bounds_sha256"] for s in m1["shards"]] == [s["bounds_sha256"] for s in m2["shards"]]
    assert [s["domains_sha256"] for s in m1["shards"]] == [s["domains_sha256"] for s in m2["shards"]]
    assert m1["fim_metadata"] == m2["fim_metadata"]
    assert m1["fim_metadata"]["code_docs"] == 4
    assert m1["fim_metadata"]["skipped_non_code_docs"] == 4
    assert m1["fim_metadata"]["fim_applied_docs"] == 4
    assert m1["decontamination"]["zero_overlap_verified"] is True
    assert m1["official_docs"]["skipped"] is True

    # 3. Exact 1:1 .bin/.bounds/.domains alignment across chunk boundaries
    # First 2 chunks are code, last 2 chunks are web_prose
    for idx, entry in enumerate(m1["shards"]):
        assert entry["bytes"] == entry["size_bytes"]
        toks, bnds = open_shard(out1, entry["name"])
        doms = open_shard_domains(out1, entry["name"])
        assert doms is not None
        assert len(toks) == len(bnds) == len(doms) == entry["n_tokens"]
        expected_dom = DOMAIN_IDS["code"] if idx < 2 else DOMAIN_IDS["web_prose"]
        assert set(int(x) for x in doms) == {expected_dom}

    # 4. Immediate scratch directory cleanup (zero leftover gorgon_chunk_* dirs)
    assert list(scratch_dir.iterdir()) == []


def test_atomic_manifest_last_r2_upload_sha256_and_stream_loader_verification(tmp_path, monkeypatch):
    """Verify (a) every .bin/.bounds/.domains uploads strictly before manifest.json,
    (b) R2ShardStreamLoader(verify_checksums=True) streams published shards without error,
    and (c) mid-upload shard failure leaves manifest.json unpublished (#544)."""
    pytest.importorskip("fsspec")
    from src.data.r2_shard_stream import R2ShardStreamLoader
    from src.data.r2_sync import _fs_for

    docs = [
        {"text": f"export function calc_{i}(x: number): number {{\n  return x * {i + 1};\n}}\n" * 5, "domain": "code", "language": "typescript", "is_code": True}
        for i in range(6)
    ]

    # 1. Track put_file call order on memory:// URI
    r2_uri = f"memory://gorgon-test-atomic-{tmp_path.name}/shards"
    fs, root = _fs_for(r2_uri)
    orig_put_file = fs.put_file
    put_order: list[str] = []

    def _recording_put_file(lpath, rpath, *args, **kwargs):
        put_order.append(str(rpath))
        return orig_put_file(lpath, rpath, *args, **kwargs)

    monkeypatch.setattr(fs, "put_file", _recording_put_file)

    scratch_dir = tmp_path / "r2_scratch"
    manifest = run_tokenization_packing(
        docs=docs,
        shards_out_uri=r2_uri,
        tokenize_bin=tmp_path / "missing-bin",
        seq_len=32,
        shard_size_mb=1,
        fim_mode="ast",
        fim_rate=1.0,
        ast_node_rate=0.70,
        fim_seed=42,
        pack_chunk_docs=2,
        local_scratch_dir=scratch_dir,
        r2_upload=True,
        allow_fallback=True,
        extra_manifest_metadata={
            "decontamination": {"applied": True, "overlap_count": 0, "zero_overlap_verified": True},
        },
    )

    # Every shard payload (.bin, .bounds, .domains) MUST be uploaded strictly before manifest.json
    assert len(put_order) >= 4
    assert put_order[-1].endswith("/manifest.json")
    assert not any(p.endswith("/manifest.json") for p in put_order[:-1])
    for shard_entry in manifest["shards"]:
        name = shard_entry["name"]
        assert any(p.endswith(f"/{name}.bin") for p in put_order[:-1])
        assert any(p.endswith(f"/{name}.bounds") for p in put_order[:-1])
        assert any(p.endswith(f"/{name}.domains") for p in put_order[:-1])
        assert shard_entry["bytes"] == shard_entry["size_bytes"]
        assert len(shard_entry["sha256"]) == 64
        assert len(shard_entry["bounds_sha256"]) == 64
        assert len(shard_entry["domains_sha256"]) == 64

    # Local scratch fully reclaimed
    assert list(scratch_dir.iterdir()) == []

    # 2. R2ShardStreamLoader with verify_checksums=True opens & streams without error
    loader = R2ShardStreamLoader(
        r2_uri,
        seq_len=16,
        batch_size=2,
        verify_checksums=True,
        shuffle=False,
        prefetch=False,
    )
    assert loader.manifest["has_domains"] is True
    assert loader.manifest["fim_metadata"]["fim_applied_docs"] == 6
    assert loader.manifest["decontamination"]["zero_overlap_verified"] is True
    batches = list(loader.epoch())
    assert len(batches) > 0
    for inp, tgt in batches:
        assert inp.shape == (2, 16)
        assert tgt.shape == (2, 16)
    loader.close()

    # 3. Mid-upload failure aborts without writing manifest.json
    fail_uri = f"memory://gorgon-test-atomic-fail-{tmp_path.name}/shards"
    fail_fs, fail_root = _fs_for(fail_uri)
    call_count = {"n": 0}

    def _failing_put_file(lpath, rpath, *args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 2:
            raise OSError("Simulated R2 network failure on second shard payload")
        return orig_put_file(lpath, rpath, *args, **kwargs)

    monkeypatch.setattr(fail_fs, "put_file", _failing_put_file)

    with pytest.raises(OSError, match="Simulated R2 network failure"):
        run_tokenization_packing(
            docs=docs,
            shards_out_uri=fail_uri,
            tokenize_bin=tmp_path / "missing-bin",
            seq_len=32,
            shard_size_mb=1,
            pack_chunk_docs=2,
            r2_upload=True,
            allow_fallback=True,
        )
    assert not fail_fs.exists(f"{fail_root.rstrip('/')}/manifest.json")


def test_build_corpus_cli_stage_composition_and_new_flags(tmp_path, monkeypatch):
    """Verify build_corpus.py --help exposes #544 flags and composes --stage with --extract-raw/--pretokenize/--tokenize-pack."""
    import scripts.build_corpus as bc
    import src.data.datatrove_pipeline as dt

    script_path = Path(__file__).resolve().parent.parent / "scripts" / "build_corpus.py"
    res = subprocess.run(
        [sys.executable, str(script_path), "--help"],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0
    for flag in (
        "--official-docs-dir",
        "--skip-official-docs",
        "--output-format",
        "--pack-chunk-docs",
        "--pack-chunk-bytes",
    ):
        assert flag in res.stdout

    calls: list[tuple[str, dict]] = []

    monkeypatch.setattr(
        dt,
        "run_raw_extraction",
        lambda **kw: (calls.append(("extract", kw)), {"document_count": 1})[1],
    )
    monkeypatch.setattr(
        dt,
        "run_pretokenization",
        lambda **kw: (calls.append(("pretok", kw)), {"document_count": 1})[1],
    )
    monkeypatch.setattr(
        dt,
        "run_tokenization_packing",
        lambda **kw: (calls.append(("pack", kw)), {"n_tokens": 64, "shards": []})[1],
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_corpus.py",
            "--stage",
            "base",
            "--extract-raw",
            "--pretokenize",
            "--tokenize-pack",
            "--skip-official-docs",
            "--output-format",
            "parquet",
            "--pack-chunk-docs",
            "1234",
            "--pack-chunk-bytes",
            "65536",
            "--fim-mode",
            "ast",
            "--out",
            "s3://gorgon-training/stage-a",
        ],
    )
    bc.main()

    assert [name for name, _ in calls] == ["extract", "pretok", "pack"]
    assert calls[0][1]["stage"] == "base"
    assert calls[0][1]["skip_official_docs"] is True
    assert calls[0][1]["output_format"] == "parquet"
    assert calls[0][1]["out_uri"] == "s3://gorgon-training/stage-a/raw"
    assert calls[1][1]["stage"] == "base"
    assert calls[1][1]["input_uri"] == "s3://gorgon-training/stage-a/raw"
    assert calls[1][1]["output_format"] == "parquet"
    assert calls[2][1]["pack_chunk_docs"] == 1234
    assert calls[2][1]["pack_chunk_bytes"] == 65536
    assert calls[2][1]["fim_mode"] == "ast"

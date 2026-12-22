"""End-to-end data pipeline test on synthetic ids (runs anywhere, numpy only).

Exercises pack -> split -> loader and asserts the two invariants that matter most:
  * the loader yields contiguous (input, target) windows (target = input shifted +1)
  * the validation shard does not overlap the training stream
"""

import subprocess
import sys

import numpy as np

from src.data.download import _normalize_doc
from src.data.pack import pack_ids, open_packed, packed_n_bytes, set_packed_n_bytes
from src.data.split import split_packed
from src.data.loader import PackedLoader
from src.data.tokenize import ByteTokenizer, tokenize_texts, _capped


def test_pack_roundtrip(tmp_path):
    ids = np.arange(1000, dtype=np.uint16)
    out = tmp_path / "packed.bin"
    n = pack_ids(ids, out)
    assert n == 1000
    back = open_packed(out)
    assert np.array_equal(np.asarray(back), ids)


def test_split_is_disjoint(tmp_path):
    ids = np.arange(2000, dtype=np.uint16)
    packed = tmp_path / "packed.bin"
    pack_ids(ids, packed)
    train_p, val_p = split_packed(packed, tmp_path / "split", val_tokens=200)
    train = np.asarray(open_packed(train_p))
    val = np.asarray(open_packed(val_p))
    # contiguous tail split -> disjoint and complete
    assert train.size == 1800 and val.size == 200
    assert set(train.tolist()).isdisjoint(val.tolist())
    assert np.array_equal(np.concatenate([train, val]), ids)


def test_normalize_doc_collapses_internal_newlines():
    # Internal newlines/tabs/runs must collapse so each doc stays a single line --
    # tokenize.py appends EOS per line, so a multi-line doc would inject stray EOS.
    out = _normalize_doc("  a\nb\t c\r\n\nd  ")
    assert out == "a b c d"
    assert "\n" not in out


def test_tokenize_streams_to_bin(tmp_path):
    # The .bin path streams straight through pack_ids: it writes the packed file AND
    # its meta sidecar, so split/open_packed can consume it without a separate pack.
    tok = ByteTokenizer()
    texts = ["abc", "de"]  # byte ids; ByteTokenizer has no eos -> no separators
    out = tmp_path / "packed.bin"
    n = pack_ids(_capped(tokenize_texts(texts, tok), None), out)
    expected = list(b"abc") + list(b"de")
    assert n == len(expected)
    assert (tmp_path / "packed.meta.json").exists()
    assert np.array_equal(np.asarray(open_packed(out)), np.asarray(expected, np.uint16))


def test_tokenize_counts_bytes(tmp_path):
    # stats["n_bytes"] accumulates the UTF-8 byte length of each doc as it is consumed.
    # It's only fully populated once the (lazy) generator has been drained by pack_ids,
    # so n_bytes is patched into the sidecar afterward via set_packed_n_bytes (#192) --
    # passing stats["n_bytes"] as a pack_ids(..., n_bytes=) kwarg would capture 0, since
    # Python evaluates call arguments before pack_ids's body runs the generator.
    tok = ByteTokenizer()
    texts = ["abc", "de"]
    out = tmp_path / "packed.bin"
    stats = {"n_bytes": 0}
    n = pack_ids(_capped(tokenize_texts(texts, tok, stats=stats), None), out)
    set_packed_n_bytes(out, stats["n_bytes"])
    assert stats["n_bytes"] == 5
    assert n == 5
    assert packed_n_bytes(out) == 5


def test_split_propagates_n_bytes(tmp_path):
    ids = np.arange(2000, dtype=np.uint16)
    packed = tmp_path / "packed.bin"
    pack_ids(ids, packed, n_bytes=4000)
    train_p, val_p = split_packed(packed, tmp_path / "split", val_tokens=200)
    assert packed_n_bytes(val_p) == round(4000 * 200 / 2000) == 400
    assert packed_n_bytes(train_p) == 3600

    # Legacy packed file (no n_bytes) -> both split metas carry no n_bytes either.
    legacy = tmp_path / "legacy.bin"
    pack_ids(ids, legacy)
    train_p2, val_p2 = split_packed(legacy, tmp_path / "split_legacy", val_tokens=200)
    assert packed_n_bytes(train_p2) is None
    assert packed_n_bytes(val_p2) is None


def test_capped_truncates_stream():
    assert list(_capped(iter(range(100)), 5)) == [0, 1, 2, 3, 4]
    assert list(_capped(iter(range(3)), 10)) == [0, 1, 2]  # cap above length
    assert list(_capped(iter(range(10)), None)) == list(range(10))  # pass-through


def test_nonpositive_max_tokens_rejected(tmp_path):
    # A value <= 0 would silently yield 0 tokens (enumerate starts at 0); the CLI must
    # reject it at parse time rather than produce a surprising "successful" empty run.
    inp = tmp_path / "in.txt"
    inp.write_text("abc\n")
    cmd = [sys.executable, "-m", "src.data.tokenize", "--in", str(inp),
           "--out", str(tmp_path / "o.bin"), "--byte-fallback", "--max-tokens", "-1"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode != 0
    assert "must be positive" in res.stderr


def test_loader_contiguous_windows(tmp_path):
    ids = np.arange(1, 1001, dtype=np.uint16)  # avoid 0 so shift is obvious
    packed = tmp_path / "packed.bin"
    pack_ids(ids, packed)
    loader = PackedLoader(packed, seq_len=9, batch_size=4, shuffle=False, seed=0)
    inputs, targets = next(iter(loader.epoch()))
    assert inputs.shape == (4, 9) and targets.shape == (4, 9)
    # target is input shifted by one token within each contiguous window
    assert np.array_equal(targets[:, :-1], inputs[:, 1:])
    # first window is the very start of the stream
    assert np.array_equal(inputs[0], ids[0:9])
    assert np.array_equal(targets[0], ids[1:10])


def test_packed_loader_undersized_shard_diagnostic(tmp_path):
    import pytest
    packed = tmp_path / "short.bin"
    pack_ids(np.arange(10, dtype=np.uint16), packed)
    with pytest.raises(ValueError) as excinfo:
        PackedLoader(packed, seq_len=64, batch_size=2)
    err = str(excinfo.value)
    assert "too small for one chunk: 10 tokens < stride 65" in err
    assert "(seq_len=64 + 1)" in err


def test_stage_a_and_stage_b_blends_and_domains_sidecars(tmp_path):
    """Verify 2026 Stage A (Base) & Stage B (WSD Anneal) weighted blends + .domains sidecars (#469)."""
    from src.data.corpus_registry import DOMAIN_IDS
    from src.data.datatrove_pipeline import build_stage_blend_records, build_stage_shards
    from src.data.dedup import Decontaminator
    from src.data.shard import open_shard, open_shard_domains

    base_fixtures = {
        "stack-edu": [
            {"text": "export function add(a: number, b: number): number {\n  return a + b;\n}\n" * 4, "lang": "typescript", "license": "mit"},
        ] * 4,
        "fineweb-v1.4": [
            {"text": "Modern distributed systems rely on deterministic consensus protocols and durable storage engines to maintain strong consistency across regions. " * 4, "lang": "en", "license": "odc-by"},
        ] * 4,
        "finemath": [
            {"text": "Theorem: For every prime number p greater than two, p squared minus one is divisible by twenty four. Proof by modular arithmetic over integers. " * 4, "lang": "en", "license": "odc-by"},
        ] * 4,
        "official-docs": [
            {"text": "TypeScript interfaces describe object shapes and support structural subtyping across modules and declaration files in large repositories. " * 4, "lang": "en", "license": "mit"},
        ] * 4,
    }

    anneal_fixtures = {
        "stack-edu-anneal": [
            {"text": "def binary_search(arr: list[int], target: int) -> int:\n    lo, hi = 0, len(arr) - 1\n    return lo\n" * 4, "lang": "python", "license": "mit"},
        ] * 4,
        "fineweb-edu-anneal": [
            {"text": "Compiler optimization passes transform abstract syntax trees into static single assignment intermediate representations for register allocation. " * 4, "lang": "en", "license": "odc-by"},
        ] * 4,
        "openr1-math-220k": [
            {"problem": "Compute the sum of the first ten positive integers and verify with Gauss formula.", "solution": "Using n(n+1)/2 with n=10 gives 55 as the exact sum of the first ten positive integers. " * 3, "lang": "en", "license": "apache-2.0"},
        ] * 4,
        "opencodeinstruct": [
            {"messages": [{"role": "user", "content": "Write a TypeScript clamp helper."}, {"role": "assistant", "content": "export const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v)); " * 3}], "lang": "en", "license": "cc-by-4.0"},
        ] * 4,
    }

    base_recs = list(build_stage_blend_records("base", rows_by_source=base_fixtures, seed=7))
    assert len(base_recs) == 16
    assert {r.meta["domain"] for r in base_recs} == {"code", "web_prose", "math_reasoning", "official_docs"}

    decon = Decontaminator.from_texts(["forbidden benchmark prompt text that should never appear in any training shard"])
    m_base = build_stage_shards("base", tmp_path / "base_shards", rows_by_source=base_fixtures, decontaminator=decon, seq_len=64)
    m_anneal = build_stage_shards("anneal", tmp_path / "anneal_shards", rows_by_source=anneal_fixtures, decontaminator=decon, seq_len=64)

    for stage_name, m, sdir in (("base", m_base, tmp_path / "base_shards"), ("anneal", m_anneal, tmp_path / "anneal_shards")):
        assert m["stage"] == stage_name
        assert m["has_domains"] is True
        assert m["dropped_decontam"] == 0
        assert m["n_tokens"] > 0
        shard_name = m["shards"][0]["name"]
        toks, bnds = open_shard(sdir, shard_name)
        doms = open_shard_domains(sdir, shard_name)
        assert doms is not None
        assert len(doms) == len(toks) == len(bnds)
        assert doms.dtype == np.uint8
        assert set(int(x) for x in doms).issubset(set(DOMAIN_IDS.values()))


def test_2026_rlvr_sources_and_docker_only_swe_task_extraction():
    import pytest
    from src.data.rlvr_sources import (
        iter_rlvr_sources,
        load_dapo_math_17k,
        load_deepcoder_preview,
        load_deepscaler_preview,
        load_swe_rebench_tasks,
        load_swe_smith_tasks,
        load_verifiable_coding_problems,
    )

    dc = list(load_deepcoder_preview(rows=[{"id": "dc1", "prompt": "Sort a list", "tests": "assert sort([2,1])==[1,2]"}]))
    assert len(dc) == 1 and dc[0]["source"] == "deepcoder" and dc[0]["license"] == "mit"

    vcp = list(load_verifiable_coding_problems(rows=[{"id": "v1", "prompt": "Find GCD", "verification_info": {"fn": "gcd"}}]))
    assert len(vcp) == 1 and vcp[0]["source"] == "verifiable_coding" and vcp[0]["license"] == "apache-2.0"

    dapo = list(load_dapo_math_17k(rows=[{"id": "m1", "prompt": "2+2?", "reward_model": {"ground_truth": "4"}}]))
    assert len(dapo) == 1 and dapo[0]["answer"] == "4" and dapo[0]["domain"] == "math"

    ds = list(load_deepscaler_preview(rows=[{"id": "m2", "problem": "3*5?", "answer": "15"}]))
    assert len(ds) == 1 and ds[0]["answer"] == "15"

    # Docker-only SWE task environments must strip trajectories by default and reject in strict mode.
    raw_swe = {
        "instance_id": "swe-1",
        "problem_statement": "Fix null pointer in parser",
        "repo": "acme/parser",
        "base_commit": "abc123",
        "image_name": "swebench/acme-parser:latest",
        "test_patch": "diff --git a/test.py b/test.py",
        "FAIL_TO_PASS": ["test_null"],
        "trajectory": [{"role": "assistant", "content": "Claude rollout"}],
        "model_patch": "forbidden patch",
    }
    smith = list(load_swe_smith_tasks(rows=[raw_swe]))
    assert len(smith) == 1 and smith[0]["docker_only"] is True
    assert "trajectory" not in smith[0] and "model_patch" not in smith[0]

    rebench = list(load_swe_rebench_tasks(rows=[raw_swe]))
    assert len(rebench) == 1 and "trajectory" not in rebench[0]

    with pytest.raises(ValueError, match="forbidden trajectory fields"):
        list(load_swe_smith_tasks(rows=[raw_swe], strict_reject_trajectories=True))

    # Hard-excluded trajectory & commercial-distilled datasets must be rejected immediately.
    with pytest.raises(ValueError, match="hard-excluded"):
        list(iter_rlvr_sources(["SWE-bench/SWE-smith-trajectories"]))
    with pytest.raises(ValueError, match="hard-excluded"):
        list(iter_rlvr_sources(["SWE-Gym/SWE-Gym-trajectories"]))
    with pytest.raises(ValueError, match="hard-excluded"):
        list(iter_rlvr_sources(["R2E-Gym/R2E-Gym-V1"]))
    with pytest.raises(ValueError, match="eval_only"):
        list(iter_rlvr_sources(["ByteDance-Seed/Multi-SWE-bench"]))
    with pytest.raises(ValueError, match="commercial_distilled"):
        list(iter_rlvr_sources(["HuggingFaceH4/ultrachat_200k"]))


def test_expanded_multilingual_swe_commit0_and_ultraterminal_rlvr_loaders():
    import pytest
    from src.data.rlvr_sources import (
        load_commit0_tasks,
        load_multi_swe_rl_tasks,
        load_swe_gym_tasks,
        load_swe_rebench_v2_tasks,
        load_swe_smith_tasks,
        load_ultraterminal_tasks,
    )

    # SWE-rebench-V2: SPDX filter + multilingual TS/Rust tags.
    rb2 = list(load_swe_rebench_v2_tasks(rows=[
        {"instance_id": "ts-1", "problem_statement": "Fix generic inference", "language": "TypeScript", "license": "MIT"},
        {"instance_id": "rs-1", "problem_statement": "Fix lifetime bound", "language": "Rust", "repo_license": "Apache-2.0"},
        {"instance_id": "gpl-1", "problem_statement": "Copyleft drop", "language": "Python", "license": "GPL-3.0"},
        {"instance_id": "nol-1", "problem_statement": "Unlicensed drop", "language": "Go"},
    ]))
    assert [(r["id"], r["language"], r["repo_license"]) for r in rb2] == [
        ("ts-1", "typescript", "mit"),
        ("rs-1", "rust", "apache-2.0"),
    ]

    # Multi-SWE-RL: SPDX filter + Multi-SWE-bench eval decontamination.
    msrl = list(load_multi_swe_rl_tasks(rows=[
        {"instance_id": "ms-1", "problem_statement": "Fix router", "language": "TypeScript", "license": "MIT", "split": "rl"},
        {"instance_id": "ms-eval", "problem_statement": "Leaked eval", "language": "Rust", "license": "MIT", "benchmark": "multi-swe-bench"},
        {"instance_id": "ms-gpl", "problem_statement": "GPL drop", "language": "Go", "license": "GPL-3.0"},
    ]))
    assert len(msrl) == 1 and msrl[0]["id"] == "ms-1" and msrl[0]["license"] == "cc0-1.0"

    # SWE-Gym: Docker-only allowed, strictly rejects embedded trajectories by default.
    gym_ok = list(load_swe_gym_tasks(rows=[
        {"instance_id": "g1", "problem_statement": "Fix edge case", "repo": "org/py", "FAIL_TO_PASS": ["test_a"]},
    ]))
    assert len(gym_ok) == 1 and gym_ok[0]["source"] == "swe_gym_env" and gym_ok[0]["docker_only"] is True
    with pytest.raises(ValueError, match="forbidden trajectory fields"):
        list(load_swe_gym_tasks(rows=[
            {"instance_id": "g2", "problem_statement": "Bad", "trajectory": [{"role": "assistant", "content": "x"}]},
        ]))

    # SWE-smith multilingual + procedural_only filter drops LLM-synthesized bug rows (including lm_modify/lm_rewrite).
    smith_ts = list(load_swe_smith_tasks(lang="typescript", rows=[
        {"instance_id": "s1", "problem_statement": "AST bug", "bug_type": "ast_mutation"},
        {"instance_id": "s2", "problem_statement": "LLM bug", "bug_type": "llm_rewrite"},
        {"instance_id": "s3", "problem_statement": "LM modify", "strategy": "lm_modify"},
        {"instance_id": "org__repo.lm_rewrite.0", "problem_statement": "LM rewrite in id"},
    ]))
    assert len(smith_ts) == 1 and smith_ts[0]["id"] == "s1" and smith_ts[0]["language"] == "typescript"
    assert list(load_swe_smith_tasks(max_examples=0, rows=[{"instance_id": "s1", "problem_statement": "x"}])) == []

    # Commit0 greenfield MIT environments.
    c0 = list(load_commit0_tasks(rows=[{"repo": "minitorch", "spec": "Implement autograd engine"}]))
    assert len(c0) == 1 and c0[0]["source"] == "commit0" and c0[0]["license"] == "mit"

    # UltraTerminal permissive + non-synthetic filter (including string/int truthy encodings and max_examples=0).
    ut = list(load_ultraterminal_tasks(rows=[
        {"task_id": "u1", "instruction": "Repair nginx config", "license": "MIT", "is_synthetic": False},
        {"task_id": "u2", "instruction": "Synthetic bool", "license": "MIT", "is_synthetic": True},
        {"task_id": "u2b", "instruction": "Synthetic str", "license": "MIT", "is_synthetic": "true"},
        {"task_id": "u2c", "instruction": "Synthetic int", "license": "MIT", "is_synthetic": 1},
        {"task_id": "u3", "instruction": "Copyleft task", "license": "GPL-3.0", "is_synthetic": False},
    ]))
    assert len(ut) == 1 and ut[0]["id"] == "u1" and ut[0]["domain"] == "terminal" and ut[0]["license"] == "mit"
    assert list(load_ultraterminal_tasks(max_examples=0, rows=[{"task_id": "u1", "instruction": "x", "license": "MIT"}])) == []


def test_iter_source_records_commitpackft_and_github_issues_without_datatrove():
    """Verify CommitPackFT diff formatting and permissive SPDX filtering run without datatrove."""
    from src.data.corpus_registry import BASE_PRETRAIN_BLEND, WSD_ANNEAL_BLEND
    from src.data.datatrove_pipeline import iter_source_records

    cp_spec = next(s for s in WSD_ANNEAL_BLEND if s.name == "commitpackft")
    cp_recs = list(iter_source_records(cp_spec, rows=[
        {
            "subject": "Fix clamp boundary",
            "old_file": "a.ts",
            "new_file": "a.ts",
            "old_contents": "export const f = (x: number) => x < 0 ? 0 : x;",
            "new_contents": "export const f = (x: number) => x <= 0 ? 0 : x;",
            "lang": "TypeScript",
            "license": "MIT",
        },
        {
            "subject": "Add docstring with divider",
            "old_file": "",
            "new_file": "doc.py",
            "old_contents": "",
            "new_contents": 'def greet():\n    """\n    Section\n---\n    Details\n    """\n    return "hi"\n',
            "lang": "Python",
            "license": "MIT",
        },
        {"subject": "GPL", "old_contents": "a", "new_contents": "b", "lang": "Python", "license": "GPL-3.0"},
    ]))
    assert len(cp_recs) == 2 and cp_recs[0].lang == "typescript" and "# Commit: Fix clamp boundary" in cp_recs[0].text
    import ast
    from src.data.datatrove_pipeline import _syntax_check_text_for_record
    from src.data.filters import filter_record
    unwrapped = _syntax_check_text_for_record(cp_recs[1])
    assert unwrapped.startswith("def greet():") and "\n---\n" in unwrapped
    ast.parse(unwrapped)

    # Scrubbing an email in a CommitPackFT subject must update commitpack_new_offset cleanly.
    cp_email_recs = list(iter_source_records(cp_spec, rows=[
        {
            "subject": "Fix parser\nSigned-off-by: dev@example.com",
            "old_file": "p.py",
            "new_file": "p.py",
            "old_contents": "def parse(s):\n    return s\n",
            "new_contents": 'def parse(s: str) -> str:\n    """\n    ---\n    """\n    return s.strip()\n',
            "lang": "Python",
            "license": "MIT",
        },
    ]))
    scrubbed_rec = filter_record(cp_email_recs[0], scrub=True)
    assert scrubbed_rec is not None
    scrubbed_unwrapped = _syntax_check_text_for_record(scrubbed_rec)
    assert scrubbed_unwrapped.startswith("def parse(s: str) -> str:")
    ast.parse(scrubbed_unwrapped)

    gh_spec = next(s for s in BASE_PRETRAIN_BLEND if s.name == "stack-github-issues")
    gh_recs = list(iter_source_records(gh_spec, rows=[
        {"events": [{"action": "opened", "text": "Bug report body"}], "license": "Apache-2.0"},
        {"content": "Copyleft issue", "license": "AGPL-3.0"},
    ]))
    assert len(gh_recs) == 1 and gh_recs[0].license == "apache-2.0" and "Bug report body" in gh_recs[0].text


def test_e2e_sample_base_and_anneal_with_real_decontam_blocklist(tmp_path):
    """End-to-end sample slice: Base + WSD Anneal shards with .domains and zero decontam overlap (#469)."""
    from pathlib import Path
    from src.data.datatrove_pipeline import build_stage_shards
    from src.data.dedup import Decontaminator
    from src.data.shard import open_shard, open_shard_domains

    blocklist_path = Path(__file__).resolve().parents[1] / "eval_sets/decontam/blocklist.txt"
    block_lines = [ln.strip() for ln in blocklist_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(block_lines) > 400
    decon = Decontaminator.from_texts(block_lines)

    planted_contam = block_lines[0]
    base_rows = {
        "stack-edu": [
            {"text": "export function clampValue(v: number, lo: number, hi: number): number {\n  return Math.min(hi, Math.max(lo, v));\n}\n" * 4, "lang": "typescript", "license": "mit"},
        ] * 3,
        "fineweb-v1.4": [
            {"text": "Deterministic sharded storage engines separate durable cleaned corpora from tokenizer-specific packed binary views for rapid iteration. " * 4, "lang": "en", "license": "odc-by"},
            {"text": planted_contam + " extra padding words for length checks " * 4, "lang": "en", "license": "odc-by"},
        ],
    }
    anneal_rows = {
        "stack-edu-anneal": [
            {"text": "def fib(n: int) -> int:\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n" * 4, "lang": "python", "license": "mit"},
        ] * 3,
        "openr1-math-220k": [
            {"problem": "Compute the product of the first four primes.", "solution": "2 * 3 * 5 * 7 = 210 by direct integer multiplication. " * 4, "lang": "en", "license": "apache-2.0"},
        ] * 2,
    }

    m_base = build_stage_shards("base", tmp_path / "base", rows_by_source=base_rows, decontaminator=decon, seq_len=64)
    m_anneal = build_stage_shards("anneal", tmp_path / "anneal", rows_by_source=anneal_rows, decontaminator=decon, seq_len=64)

    assert m_base["dropped_decontam"] == 1
    assert m_anneal["dropped_decontam"] == 0
    for m, sdir in ((m_base, tmp_path / "base"), (m_anneal, tmp_path / "anneal")):
        assert m["has_domains"] is True
        assert m["n_tokens"] > 0
        s = m["shards"][0]["name"]
        toks, bnds = open_shard(sdir, s)
        doms = open_shard_domains(sdir, s)
        assert doms is not None and len(doms) == len(toks) == len(bnds)


def test_iter_source_records_all_lang_code_and_skillmd_permissive():
    """Verify iter_source_records ingests arbitrary code langs and enforces permissive license filters (#494)."""
    from src.data.corpus_registry import BASE_PRETRAIN_BLEND, WSD_ANNEAL_BLEND
    from src.data.datatrove_pipeline import iter_source_records

    base_by_name = {s.name: s for s in BASE_PRETRAIN_BLEND}
    anneal_by_name = {s.name: s for s in WSD_ANNEAL_BLEND}

    # Stack v3: all languages preserved, non-permissive/missing dropped.
    v3_rows = [
        {"content": "pub fn main() void {}\n", "lang": "Zig", "detected_licenses": ["MIT"]},
        {"content": "defmodule A do end\n", "lang": "Elixir", "detected_licenses": ["Apache-2.0"]},
        {"content": "main = putStrLn \"hi\"\n", "lang": "Haskell", "detected_licenses": ["GPL-3.0"]},
        {"content": "const x: number = 1;\n", "lang": "TypeScript"},
    ]
    v3_recs = list(iter_source_records(base_by_name["stack-v3-train"], rows=v3_rows))
    assert [r.lang for r in v3_recs] == ["zig", "elixir"]
    assert [r.license for r in v3_recs] == ["mit", "apache-2.0"]
    assert all(r.meta["is_code"] is True for r in v3_recs)

    # stack-edu & common-pile/stackv2_edu_filtered: arbitrary languages allowed; detected_licenses filtered when present.
    edu_rows = [
        {"text": "let x = 1 in x + 1\n", "lang": "OCaml", "detected_licenses": ["BSD-2-Clause"]},
        {"text": "fn gpl() {}\n", "lang": "Rust", "detected_licenses": ["AGPL-3.0"]},
        {"text": "def ok(): return 1\n", "lang": "Python"},
    ]
    edu_recs = list(iter_source_records(base_by_name["stack-edu"], rows=edu_rows))
    assert [r.lang for r in edu_recs] == ["ocaml", "python"]
    assert [r.license for r in edu_recs] == ["bsd-2-clause", "odc-by"]

    cp_recs = list(iter_source_records(base_by_name["common-pile-stackv2-edu"], rows=edu_rows))
    assert [r.lang for r in cp_recs] == ["ocaml", "python"]

    # SkillMD-138K in Stage B: strictly requires permissive repo_license.
    skill_rows = [
        {"content": "# MCP Skill\nUse stdio transport.\n", "repo_license": "MIT"},
        {"content": "# Agent Skill\nValidate schemas.\n", "repo_license": "Apache-2.0"},
        {"content": "# Copyleft Skill\n", "repo_license": "GPL-3.0"},
        {"content": "# Unlicensed Skill\n"},
    ]
    skill_recs = list(iter_source_records(anneal_by_name["skillmd-138k"], rows=skill_rows))
    assert len(skill_recs) == 2
    assert [r.license for r in skill_recs] == ["mit", "apache-2.0"]
    assert all(r.source == "skillmd-138k" and r.meta["domain"] == "code_docs" for r in skill_recs)


def test_2026_web_search_rlvr_sources(monkeypatch):
    """Verify ASearcher, Search-R1, and WebWalkerQA RLVR loaders, tool declarations, and exclusions (#494)."""
    import pytest
    import types
    from src.data.rlvr_sources import (
        SOURCE_LICENSES,
        WEB_SEARCH_RLVR_TOOLS,
        _LOADERS,
        iter_rlvr_sources,
        load_asearcher,
        load_search_r1,
        load_webwalker_qa,
    )

    for key in ("asearcher", "search_r1", "webwalker_qa"):
        assert SOURCE_LICENSES[key] == "apache-2.0"
        assert key in _LOADERS

    a_recs = list(load_asearcher(rows=[
        {"id": "as-1", "question": "What RFC defines HTTP/3?", "answer": "RFC 9114"},
        {"id": "as-bad", "question": "Missing answer"},
    ]))
    assert len(a_recs) == 1
    assert a_recs[0]["id"] == "as-1"
    assert a_recs[0]["answer"] == "RFC 9114"
    assert a_recs[0]["domain"] == "web_search"
    assert a_recs[0]["tools"] == list(WEB_SEARCH_RLVR_TOOLS)
    assert set(a_recs[0]["tools"]) == {"web_search", "fetch_web_page", "scrape_url"}
    assert a_recs[0]["source"] == "asearcher" and a_recs[0]["license"] == "apache-2.0"

    sr_recs = list(load_search_r1(rows=[
        {"qid": "sr-1", "prompt": "Who authored the Rust borrow checker RFC?", "golden_answers": ["Niko Matsakis"]},
        {"qid": "sr-zero", "question": "What is the exit code on POSIX success?", "answer": 0},
        {
            "qid": "sr-chat",
            "prompt": [
                {"role": "system", "content": "Answer concisely."},
                {"role": "user", "content": "Who created the Zig programming language?"},
            ],
            "golden_answers": [0, "Andrew Kelley"],
        },
    ]))
    assert len(sr_recs) == 3
    assert sr_recs[0]["id"] == "sr-1" and sr_recs[0]["answer"] == "Niko Matsakis"
    assert sr_recs[0]["domain"] == "web_search" and sr_recs[0]["source"] == "search_r1"
    assert sr_recs[1]["id"] == "sr-zero" and sr_recs[1]["answer"] == "0" and sr_recs[1]["answers"] == ["0"]
    assert sr_recs[2]["id"] == "sr-chat"
    assert sr_recs[2]["prompt"] == "Who created the Zig programming language?"
    assert sr_recs[2]["answer"] == "0" and sr_recs[2]["answers"] == ["0", "Andrew Kelley"]

    ww_recs = list(load_webwalker_qa(rows=[
        {
            "id": "ww-1",
            "query": "Find the latest MCP protocol version from the specification.",
            "ground_truth": "2025-11-25",
            "root_url": "https://modelcontextprotocol.io",
        },
    ]))
    assert len(ww_recs) == 1
    assert ww_recs[0]["id"] == "ww-1" and ww_recs[0]["answer"] == "2025-11-25"
    assert ww_recs[0]["root_url"] == "https://modelcontextprotocol.io"
    assert ww_recs[0]["domain"] == "web_search" and ww_recs[0]["source"] == "webwalker_qa"

    # Aggregator dispatch via mocked HF datasets
    fake_rows = {
        "inclusionAI/ASearcher-train-data": [{"id": "a1", "question": "Q1", "answer": "A1"}],
        "RLinf/Search-R1-Data": [{"id": "s1", "question": "Q2", "answer": "A2"}],
        "callanwu/WebWalkerQA": [{"id": "w1", "question": "Q3", "answer": "A3"}],
    }
    monkeypatch.setitem(
        sys.modules,
        "datasets",
        types.SimpleNamespace(load_dataset=lambda ds, split="train", streaming=True: fake_rows[ds]),
    )
    agg = list(iter_rlvr_sources(["asearcher", "search_r1", "webwalker_qa"], max_per_source=1))
    assert [r["source"] for r in agg] == ["asearcher", "search_r1", "webwalker_qa"]

    # Hard-exclusion enforcement on loaders & aggregator
    with pytest.raises(ValueError, match="eval_only"):
        list(load_asearcher(dataset="ScaleAI/MCP-Atlas", rows=[]))
    with pytest.raises(ValueError, match="eval_only"):
        list(iter_rlvr_sources(["benchflow/skillsbench"]))
    with pytest.raises(ValueError, match="license_restricted"):
        list(iter_rlvr_sources(["Salesforce/APIGen-MT-5k"]))


def test_stack_v3_repo_files_unpacking_and_stack_edu_swh_resolution(monkeypatch):
    """Verify repo-level `files` unpacking on stack-v3-train and SWH blob resolution on stack-edu."""
    from src.data.corpus_registry import BASE_PRETRAIN_BLEND
    from src.data import datatrove_pipeline as dt

    base_by_name = {s.name: s for s in BASE_PRETRAIN_BLEND}
    v3_spec = base_by_name["stack-v3-train"]

    repo_rows = [
        {
            "repo_path": "acme/widget",
            "github_metadata": {"repo_name": "acme/widget"},
            "num_files": 6,
            "files": [
                {
                    "content": "fn main() { println!(\"ok\"); }\n",
                    "file_path": "src/main.rs",
                    "language": "Rust",
                    "is_vendor": False,
                    "license_type": "permissive",
                    "detected_licenses": ["MIT"],
                },
                {
                    "content": "export const x = 1;\n",
                    "file_path": "vendor/lib.ts",
                    "language": "TypeScript",
                    "is_vendor": True,
                    "license_type": "permissive",
                    "detected_licenses": ["MIT"],
                },
                {
                    "content": "def gpl_only(): pass\n",
                    "file_path": "src/gpl.py",
                    "language": "Python",
                    "is_vendor": False,
                    "license_type": "permissive",
                    "detected_licenses": ["GPL-3.0"],
                },
                {
                    "content": "package main\nfunc main() {}\n",
                    "file_path": "cmd/app.go",
                    "language": "Go",
                    "is_vendor": False,
                    "license_type": "permissive",
                    "detected_licenses": [],
                },
                {
                    "content": "   \n",
                    "file_path": "empty.py",
                    "language": "Python",
                    "is_vendor": False,
                    "license_type": "permissive",
                    "detected_licenses": ["MIT"],
                },
                {
                    "content": "int secret() { return 0; }\n",
                    "file_path": "src/unlicensed.c",
                    "language": "C",
                    "is_vendor": False,
                    "license_type": "non-permissive",
                    "detected_licenses": [],
                },
            ],
        }
    ]
    v3_recs = list(dt.iter_source_records(v3_spec, rows=repo_rows))
    assert len(v3_recs) == 2
    assert [(r.lang, r.license, r.meta["repo"], r.meta["path"]) for r in v3_recs] == [
        ("rust", "mit", "acme/widget", "src/main.rs"),
        ("go", "odc-by", "acme/widget", "cmd/app.go"),
    ]
    # Limit is enforced within unpacked repo files.
    assert len(list(dt.iter_source_records(v3_spec, rows=repo_rows, limit=1))) == 1

    # Stack-Edu SWH blob resolution (skips failed/empty downloads cleanly).
    blob_map = {
        ("blob-ok", "utf-8"): "def add(a, b):\n    return a + b\n",
        ("blob-empty", "utf-8"): "   ",
    }

    def _fake_download(blob_id: str, src_encoding: str = "utf-8", **_kw) -> str:
        if blob_id == "blob-fail":
            raise OSError("404 not found")
        return blob_map[(blob_id, src_encoding)]

    monkeypatch.setattr(dt, "_download_swh_blob", _fake_download)
    edu_spec = base_by_name["stack-edu"]
    edu_rows = [
        {"blob_id": "blob-ok", "src_encoding": "utf-8", "language": "Python", "repo_name": "org/py"},
        {"blob_id": "blob-fail", "src_encoding": "utf-8", "language": "Python"},
        {"blob_id": "blob-empty", "src_encoding": "utf-8", "language": "Python"},
    ]
    edu_recs = list(dt.iter_source_records(edu_spec, rows=edu_rows))
    assert len(edu_recs) == 1
    assert edu_recs[0].text.startswith("def add")
    assert edu_recs[0].lang == "python"
    assert edu_recs[0].meta["blob_id"] == "blob-ok"
    assert edu_recs[0].meta["repo"] == "org/py"


def test_iter_source_records_data_files_multiconfig_and_row_extraction(monkeypatch):
    """Verify data_files, multi-config/split loading, and 2026 QA/reasoning row text extraction."""
    import sys
    import types
    from src.data.corpus_registry import BASE_PRETRAIN_BLEND, STACK_EDU_LANGUAGES, SourceSpec
    from src.data import datatrove_pipeline as dt

    # Row extraction across MuSR, OpenR1-Math, OpenThoughts3, OpenCodeInstruct, Dolci-Instruct-SFT.
    musr_text = dt._extract_text_from_row({
        "narrative": "Detective Alice inspected the locked room.",
        "question": "Who took the key?",
        "answer_choice": "Bob",
    })
    assert "Detective Alice" in musr_text and "Who took the key?" in musr_text and "Bob" in musr_text

    r1_text = dt._extract_text_from_row({"problem": "Solve 2x = 6", "solution": "x = 3"})
    assert r1_text == "Solve 2x = 6\n\nx = 3"

    ot3_text = dt._extract_text_from_row({
        "conversations": [{"from": "human", "value": "Prove P"}, {"from": "gpt", "value": "QED"}]
    })
    assert "<|im_start|>human\nProve P<|im_end|>" in ot3_text
    assert "<|im_start|>gpt\nQED<|im_end|>" in ot3_text

    oci_text = dt._extract_text_from_row({"input": "Write a sort function", "output": "def sort(xs): return sorted(xs)"})
    assert oci_text == "Write a sort function\n\ndef sort(xs): return sorted(xs)"

    dolci_text = dt._extract_text_from_row({
        "messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]
    })
    assert "<|im_start|>user\nHi<|im_end|>" in dolci_text and "<|im_start|>assistant\nHello<|im_end|>" in dolci_text

    # Mocked load_dataset verifies data_files + multi-config + multi-split dispatch.
    calls = []

    def _fake_load_dataset(dataset, config=None, *, split="train", streaming=True, data_files=None):
        calls.append((dataset, config, split, streaming, data_files))
        return [{"text": f"doc from {dataset}:{config}:{split}"}]

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=_fake_load_dataset))

    base_by_name = {s.name: s for s in BASE_PRETRAIN_BLEND}
    mega_recs = list(dt.iter_source_records(base_by_name["megamath"]))
    assert len(mega_recs) == 1
    assert calls[-1] == ("LLM360/MegaMath", None, "train", True, "megamath-web-pro/*.parquet")

    calls.clear()
    musr_recs = list(dt.iter_source_records(base_by_name["musr"]))
    assert len(musr_recs) == 3
    assert [c[2] for c in calls] == ["murder_mysteries", "object_placements", "team_allocation"]

    # stack-edu with subset=None iterates all 15 STACK_EDU_LANGUAGES and infers lang from config name.
    calls.clear()
    bare_stack_edu = SourceSpec("stack-edu", "HuggingFaceTB/stack-edu", "odc-by", "code", "filtered_repo_code", 1.0, is_code=True)
    edu_recs = list(dt.iter_source_records(bare_stack_edu))
    assert len(edu_recs) == len(STACK_EDU_LANGUAGES)
    assert [c[1] for c in calls] == list(STACK_EDU_LANGUAGES)
    assert edu_recs[0].lang == "python"
    assert edu_recs[3].lang == "rust"


def test_build_stage_blend_records_strict_default_and_explicit_skip(monkeypatch, caplog):
    """Verify strict=True (default) fails immediately on any broken source; strict=False skips."""
    import logging
    import sys
    import types
    import pytest
    from src.data import datatrove_pipeline as dt

    def _partial_load_dataset(dataset, config=None, *, split="train", streaming=True, data_files=None):
        if dataset == "yale-nlp/FOLIO":
            raise PermissionError("401 gated dataset")
        if dataset == "common-pile/comma_v0.1_training_dataset":
            def _broken_stream():
                raise EOFError("broken gzip stream")
                yield  # pragma: no cover
            return _broken_stream()
        return [{"text": f"valid document from {dataset}", "detected_licenses": ["MIT"]}]

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=_partial_load_dataset))

    # Default strict=True MUST NOT silently skip failing sources.
    with pytest.raises(RuntimeError, match=r"Live HF source .* failed in stage 'base'"):
        list(dt.build_stage_blend_records("base", skip_official_docs=True, limit=100, seed=42))

    # Explicit strict=False allows skipping individual unavailable live sources.
    with caplog.at_level(logging.WARNING):
        recs = list(
            dt.build_stage_blend_records(
                "base", skip_official_docs=True, limit=10, seed=42, strict=False
            )
        )
    assert len(recs) == 10
    assert all(r.source != "folio" for r in recs)

    # If ALL live HF sources fail even with strict=False, raise RuntimeError immediately.
    def _always_fail(dataset, config=None, *, split="train", streaming=True, data_files=None):
        raise RuntimeError(f"404 unavailable: {dataset}")

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=_always_fail))
    with pytest.raises(RuntimeError, match="All .* live HF sources failed"):
        list(
            dt.build_stage_blend_records(
                "base", skip_official_docs=True, limit=5, seed=42, strict=False
            )
        )

    # Misconfigured official-docs still fails fast with ValueError.
    with pytest.raises(ValueError, match="--official-docs-dir"):
        list(dt.build_stage_blend_records("base"))


def test_iter_source_records_retries_transient_open_and_resumes_mid_stream_expiry(monkeypatch):
    """Verify exponential backoff retry on transient open errors and .skip() resume on mid-stream 403."""
    import sys
    import types
    import pytest
    from src.data.corpus_registry import SourceSpec
    from src.data import datatrove_pipeline as dt

    spec = SourceSpec("stack-v3-train", "HuggingFaceCode/stack-v3-train", "odc-by", "code", "filtered_repo_code", 1.0, is_code=True)
    all_rows = [
        {"text": f"const x{i} = {i};\n", "lang": "typescript", "detected_licenses": ["MIT"]}
        for i in range(6)
    ]

    class _FakeIterableDataset:
        def __init__(self, rows, *, fail_at=None, error=None):
            self._rows = list(rows)
            self._fail_at = fail_at
            self._error = error
            self.skip_calls = []

        def skip(self, n):
            self.skip_calls.append(n)
            return _FakeIterableDataset(self._rows[n:], fail_at=self._fail_at, error=self._error)

        def __iter__(self):
            for idx, r in enumerate(self._rows):
                if self._fail_at is not None and idx == self._fail_at:
                    raise self._error
                yield r

    open_attempts = 0
    skip_history = []
    sleeps = []
    monkeypatch.setattr(dt.time, "sleep", lambda s: sleeps.append(s))

    def _flaky_load_dataset(dataset, config=None, *, split="train", streaming=True, data_files=None):
        nonlocal open_attempts
        open_attempts += 1
        if open_attempts == 1:
            raise RuntimeError("429 Too Many Requests")
        if open_attempts == 2:
            raise ConnectionError("connection reset by peer")
        if open_attempts == 3:
            # Yield 2 rows, then simulate 1-hour HF CloudFront presigned URL 403 expiry
            ds = _FakeIterableDataset(all_rows, fail_at=2, error=RuntimeError("403 Forbidden: AccessDenied"))
        elif open_attempts == 4:
            # Resume after 2 rows, yield 2 more, then simulate transient 503
            ds = _FakeIterableDataset(all_rows, fail_at=2, error=RuntimeError("503 Service Unavailable"))
        else:
            ds = _FakeIterableDataset(all_rows)
        orig_skip = ds.skip

        def _tracked_skip(n):
            skip_history.append(n)
            return orig_skip(n)

        ds.skip = _tracked_skip
        return ds

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=_flaky_load_dataset))
    recs = list(dt.iter_source_records(spec, max_stream_refreshes=5, retry_base_delay=0.1, retry_max_delay=2.0))
    assert [r.text for r in recs] == [r["text"] for r in all_rows]
    assert open_attempts == 5
    assert skip_history == [2, 4]
    assert len(sleeps) == 4
    assert all(s > 0 for s in sleeps)

    # Initial 403/401 before any rows yielded must fail immediately without retrying.
    fail_calls = 0

    def _initial_403(*args, **kwargs):
        nonlocal fail_calls
        fail_calls += 1
        raise PermissionError("403 Forbidden: gated repository")

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=_initial_403))
    with pytest.raises(PermissionError, match="403 Forbidden"):
        list(dt.iter_source_records(spec, max_stream_refreshes=5, retry_base_delay=0.0))
    assert fail_calls == 1


def test_iter_source_records_gzip_hf_chain_fallback(monkeypatch):
    """Verify FileNotFoundError(gzip://...::hf://...) falls back to HfFileSystem + gzip streaming."""
    import gzip
    import io
    import json
    import sys
    import types
    from src.data.corpus_registry import SourceSpec
    from src.data import datatrove_pipeline as dt

    spec = SourceSpec(
        "common-pile-comma",
        "common-pile/comma_v0.1_training_dataset",
        "odc-by",
        "web_prose",
        "recent_web_prose",
        0.02,
    )

    def _broken_gzip_load(*args, **kwargs):
        raise FileNotFoundError(
            "gzip://chunk.00.jsonl.gz::hf://datasets/common-pile/comma_v0.1_training_dataset@main/a.jsonl.gz"
        )

    payload = (
        json.dumps({"text": "First comma document"}) + "\n"
        + json.dumps({"text": "Second comma document"}) + "\n"
    ).encode("utf-8")
    gz_bytes = gzip.compress(payload)

    class _FakeHfApi:
        def list_repo_files(self, dataset, repo_type="dataset"):
            assert dataset == "common-pile/comma_v0.1_training_dataset"
            return ["README.md", "arxiv/chunk.00.jsonl.gz"]

    class _FakeHfFs:
        def open(self, path, mode="rb"):
            assert path == "datasets/common-pile/comma_v0.1_training_dataset/arxiv/chunk.00.jsonl.gz"
            return io.BytesIO(gz_bytes)

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=_broken_gzip_load))
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        types.SimpleNamespace(HfApi=_FakeHfApi, HfFileSystem=_FakeHfFs),
    )

    recs = list(dt.iter_source_records(spec, retry_base_delay=0.0))
    assert [r.text for r in recs] == ["First comma document", "Second comma document"]
    assert all(r.source == "common-pile-comma" for r in recs)


def test_rlvr_adversarial_swe_smith_injection_and_multi_swe_decontam():
    import pytest
    from src.data.rlvr_sources import (
        load_multi_swe_rl_tasks,
        load_swe_rebench_v2_tasks,
        load_swe_smith_tasks,
        load_ultraterminal_tasks,
    )

    # Trajectory suffix MUST be caught by assert_dataset_allowed
    with pytest.raises(ValueError, match="hard-excluded"):
        list(load_swe_smith_tasks(lang="trajectories", rows=[]))

    # Path / dataset injection & trajectory-like suffixes must be rejected
    for bad_lang in ("../R2E-Gym", "py/trajectories", "trajectory", "py bad"):
        with pytest.raises(ValueError):
            list(load_swe_smith_tasks(lang=bad_lang, rows=[]))

    # Multi-SWE-RL must decontaminate underscore and space variants of Multi-SWE-bench
    msrl = list(load_multi_swe_rl_tasks(rows=[
        {"instance_id": "ok-1", "problem_statement": "Fix bug", "license": "MIT AND Apache-2.0", "split": "rl"},
        {"instance_id": "leak-1", "problem_statement": "Leaked", "license": "MIT", "benchmark": "multi_swe_bench"},
        {"instance_id": "leak-2", "problem_statement": "Leaked", "license": "MIT", "source": "Multi SWE Bench"},
        {"instance_id": "bad-lic", "problem_statement": "Dual GPL", "license": "MIT OR GPL-3.0"},
        {"instance_id": "dict-lic", "problem_statement": "Dict lic", "license": {"mit": "bad"}},
    ]))
    assert [r["id"] for r in msrl] == ["ok-1"]
    assert msrl[0]["repo_license"] == "mit and apache-2.0"

    # SWE-rebench-V2 and UltraTerminal reject compound copyleft / non-string licenses
    rb2 = list(load_swe_rebench_v2_tasks(rows=[
        {"instance_id": "ok", "problem_statement": "Fix", "license": ["MIT", "Apache-2.0"]},
        {"instance_id": "mix", "problem_statement": "Drop", "license": ["MIT", "GPL-3.0"]},
        {"instance_id": "num", "problem_statement": "Drop", "license": 42},
    ]))
    assert [r["id"] for r in rb2] == ["ok"]

    ut = list(load_ultraterminal_tasks(rows=[
        {"task_id": "ok", "instruction": "Fix", "license": "MIT OR Apache-2.0", "is_synthetic": False},
        {"task_id": "bad", "instruction": "Drop", "license": "MIT OR GPL-3.0", "is_synthetic": False},
    ]))
    assert [r["id"] for r in ut] == ["ok"]


def test_e2e_build_stage_shards_with_commitpackft_and_stack_github_issues(tmp_path):
    """Verify commitpackft (Python diff + compound SPDX) and stack-github-issues survive build_stage_shards."""
    from src.data.datatrove_pipeline import build_stage_shards
    from src.data.tokenize import ByteTokenizer

    tok = ByteTokenizer()
    base_manifest = build_stage_shards(
        "base",
        tmp_path / "base_shards",
        rows_by_source={
            "stack-github-issues": [
                {
                    "events": [
                        {
                            "action": "opened",
                            "author": "alice",
                            "text": (
                                "Investigating a subtle parser regression when handling nested generic "
                                "type parameters across multiple TypeScript modules in strict mode. " * 4
                            ),
                        }
                    ],
                    "license": "MIT AND Apache-2.0",
                },
                {"content": "Copyleft issue that must be dropped " * 10, "license": "MIT OR GPL-3.0"},
            ]
        },
        skip_official_docs=True,
        seq_len=32,
        tokenizer=tok,
        r2_upload=False,
    )
    assert base_manifest["n_tokens"] > 0
    assert base_manifest["has_domains"] is True
    assert base_manifest["filter_stats"]["kept"] == 1

    anneal_manifest = build_stage_shards(
        "anneal",
        tmp_path / "anneal_shards",
        rows_by_source={
            "commitpackft": [
                {
                    "subject": "Fix addition helper (edge case",
                    "old_file": "calc.py",
                    "new_file": "calc.py",
                    "old_contents": "def add(a: int, b: int) -> int:\n    return a - b\n",
                    "new_contents": "def add(a: int, b: int) -> int:\n    return a + b\n",
                    "lang": "Python",
                    "license": "MIT AND Apache-2.0",
                },
                {
                    "subject": "Broken syntax drop",
                    "old_file": "bad.py",
                    "new_file": "bad.py",
                    "old_contents": "def ok():\n    return 1\n",
                    "new_contents": "def broken(:\n    return 1\n",
                    "lang": "Python",
                    "license": "MIT",
                },
                {
                    "subject": "GPL drop",
                    "old_contents": "def a(): return 1\n",
                    "new_contents": "def a(): return 2\n",
                    "lang": "Python",
                    "license": "GPL-3.0",
                },
            ]
        },
        skip_official_docs=True,
        seq_len=32,
        tokenizer=tok,
        r2_upload=False,
    )
    assert anneal_manifest["n_tokens"] > 0
    assert anneal_manifest["has_domains"] is True
    assert anneal_manifest["filter_stats"]["kept"] == 2  # valid + broken syntax passed filter_record; GPL dropped earlier
    assert anneal_manifest["dropped_syntax"] == 1        # broken new_contents dropped, valid Python diff kept!


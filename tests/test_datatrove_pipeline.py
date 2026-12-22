"""Scale corpus pipeline on datatrove (#80): the pod/cluster port of the local `src/data/` stages.

Runs the real datatrove `LocalPipelineExecutor` over a handful of synthetic docs (no network), so
the custom filter/scrub blocks and the MinHash dedup wiring are exercised end to end. datatrove is
absent in the main py3.14 env, so this whole module skips there and runs in the py3.11 `.venv-dt`:

    .venv-dt/bin/python -m pytest tests/test_datatrove_pipeline.py -q
"""

import glob
import gzip
import json
from pathlib import Path

import pytest

pytest.importorskip("datatrove")

from src.data import datatrove_pipeline as dt

# Long, clean English paragraphs that clear the quality floor (>=200 chars, >=10 words).
GOOD = ("The selective state space model processes long sequences with linear memory, which makes "
        "very long context windows affordable on modest hardware during both training and serving. "
        "Because the recurrence is linear in sequence length, the model scales to documents that a "
        "quadratic attention transformer of the same size could never hold in memory at once.")
# Constructed at runtime so the full AWS-key pattern is never a literal in the repo (avoids
# tripping secret scanners) while still matching the scrubber's `\bAKIA[0-9A-Z]{16}\b`.
FAKE_AWS_KEY = "AKIA" + "1234567890ABCDEF"
SECRET = ("Configure the deployment with your credentials before the very first run of the worker. "
          f"For example, set the access key id {FAKE_AWS_KEY} in the environment, export the "
          "matching region and bucket name, and then start the worker process so it can connect to "
          "object storage and begin streaming the cleaned training shards from the remote prefix.")


def _reader(tmp_path, docs):
    from datatrove.pipeline.readers import JsonlReader
    d = tmp_path / "input"
    d.mkdir()
    with open(d / "data.jsonl", "w", encoding="utf-8") as f:
        for doc in docs:
            f.write(json.dumps(doc) + "\n")
    return JsonlReader(str(d))


def _read_out(out_dir):
    docs = []
    for fp in sorted(glob.glob(f"{out_dir}/**/*.jsonl.gz", recursive=True)):
        with gzip.open(fp, "rt", encoding="utf-8") as f:
            docs.extend(json.loads(line) for line in f)
    return docs


def test_clean_pipeline_filters_and_scrubs(tmp_path):
    docs = [
        {"text": GOOD, "id": "good", "metadata": {"source": "fineweb-edu", "license": "odc-by"}},
        {"text": "$$$ ### %%% @@@ &&& *** !!! ??? ~~~ ^^^ ||| \\\\\\ /// === +++ --- " * 6,
         "id": "junk", "metadata": {"source": "fineweb-edu", "license": "odc-by"}},
        {"text": "def add(a, b):\n    return a + b\n" * 4, "id": "gpl",
         "metadata": {"source": "the-stack", "lang": "python", "license": "gpl-3.0"}},
        {"text": "def add(a, b):\n    return a + b\n" * 4, "id": "mit",
         "metadata": {"source": "the-stack", "lang": "python", "license": "mit"}},
        {"text": SECRET, "id": "secret", "metadata": {"source": "fineweb-edu", "license": "odc-by"}},
    ]
    out = tmp_path / "out"
    pipe = dt.clean_pipeline(_reader(tmp_path, docs), out,
                             quality=True, license_filter=True, scrub=True)
    dt.make_executor(pipe, tmp_path / "logs", kind="local", tasks=1, workers=1).run()

    kept = {d["id"]: d for d in _read_out(f"{out}/cleaned")}
    # Quality drops the symbol-soup TEXT; the license gate drops the GPL CODE.
    assert "junk" not in kept and "gpl" not in kept
    # Clean text, permissive code, and the (scrubbed) secret doc are kept.
    assert set(kept) == {"good", "mit", "secret"}
    # The planted AWS key is redacted to the placeholder.
    assert FAKE_AWS_KEY not in kept["secret"]["text"]
    assert "[AWS_KEY]" in kept["secret"]["text"]
    assert kept["secret"]["metadata"].get("secrets_scrubbed", 0) >= 1


def test_minhash_dedup_removes_duplicate(tmp_path):
    # Two byte-identical docs + one distinct -> dedup keeps 2. Skips cleanly if the word tokenizer
    # needs assets unavailable offline.
    cleaned = tmp_path / "cleaned"
    cleaned.mkdir()
    docs = [
        {"text": GOOD, "id": "a", "metadata": {"source": "fineweb-edu"}},
        {"text": GOOD, "id": "b", "metadata": {"source": "fineweb-edu"}},
        {"text": SECRET, "id": "c", "metadata": {"source": "fineweb-edu"}},
    ]
    with open(cleaned / "data.jsonl", "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d) + "\n")

    try:
        dt.run_minhash_dedup(str(cleaned), str(tmp_path / "dd"), kind="local", tasks=1, workers=1)
    except LookupError as e:                       # e.g. nltk asset missing in an offline env
        pytest.skip(f"word-tokenizer asset unavailable offline: {e}")

    out = _read_out(f"{tmp_path}/dd/deduplicated")
    ids = {d["id"] for d in out}
    assert len(out) == 2 and "c" in ids           # one of the identical pair removed, distinct kept

def test_run_corpus_pipeline_sample_end_to_end(tmp_path):
    """End-to-end integration test: clean -> decontam -> scrub -> pack -> split (#252)."""
    from scripts.build_corpus import run_corpus_pipeline
    from src.data.loader import PackedLoader
    from src.data.shard import open_shard, read_manifest

    # Read a real contaminated prompt from humaneval_ts fixture
    humaneval_path = Path(__file__).resolve().parents[1] / "eval_sets/humaneval_ts/humaneval_ts.jsonl"
    with open(humaneval_path, encoding="utf-8") as f:
        contam_prompt = json.loads(f.readline())["prompt"]

    sample_file = tmp_path / "sample.jsonl"
    docs = [
        {"text": GOOD, "id": "good_en", "metadata": {"lang": "en", "license": "odc-by"}},
        {"text": "export function computeHypotenuseLength(legAlpha: number, legBeta: number): number { return Math.hypot(legAlpha, legBeta); }\n" * 10,
         "id": "good_ts", "metadata": {"lang": "typescript", "license": "mit", "is_code": True}},
        {"text": contam_prompt, "id": "contam",
         "metadata": {"lang": "typescript", "license": "mit", "is_code": True}},
        {"text": "$$$ ### %%% @@@ &&& *** !!! " * 10, "id": "junk",
         "metadata": {"lang": "en", "license": "odc-by"}},
        {"text": SECRET, "id": "secret_en", "metadata": {"lang": "en", "license": "odc-by"}},
    ]
    with open(sample_file, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d) + "\n")

    out_dir = tmp_path / "clean_out"
    shards_dir = tmp_path / "shards_out"

    res = run_corpus_pipeline(
        source="jsonl",
        from_jsonl=sample_file,
        out_dir=out_dir,
        quality=True,
        license_filter=True,
        scrub=True,
        decontam=True,
        pack=True,
        shards_out=shards_dir,
        seq_len=64,
        val_tokens=128,
        allow_fallback=True,
    )

    # 1. Verification of filter and decontam results
    assert res["filter_rate"]["n_source"] == 5
    assert res["filter_rate"]["n_cleaned"] == 3   # junk and contam dropped
    assert res["decontamination"]["applied"] is True

    # 2. Verification of language mix in manifest
    assert "language_mix" in res
    assert "en" in res["language_mix"]
    assert "typescript" in res["language_mix"]

    # 3. Verification of packed shards layout and reading via PackedLoader
    manifest = read_manifest(shards_dir)
    assert manifest["dtype"] == "uint16"
    assert manifest["seq_len"] == 64
    assert manifest["n_tokens"] >= 64
    assert len(manifest["shards"]) >= 1

    toks, bnds = open_shard(shards_dir, manifest["shards"][0]["name"])
    assert toks.dtype == "uint16"
    assert bnds.dtype == "uint8"

    loader = PackedLoader(shards_dir / f"{manifest['shards'][0]['name']}.bin",
                          seq_len=64, batch_size=1, shuffle=False)
    batch_in, batch_tgt = next(iter(loader.epoch()))
    assert batch_in.shape == (1, 64) and batch_tgt.shape == (1, 64)

    # 4. Verification of validation split
    assert "split" in res
    tr_loader = PackedLoader(Path(res["split"]["train_bin"]), seq_len=64, batch_size=1, shuffle=False)
    va_loader = PackedLoader(Path(res["split"]["val_bin"]), seq_len=64, batch_size=1, shuffle=False)
    assert len(tr_loader) >= 1
    assert len(va_loader) >= 1


def test_run_corpus_pipeline_pack_fails_fast_by_default(tmp_path):
    """run_corpus_pipeline(..., pack=True) fails fast when allow_fallback=False (default)."""
    from scripts.build_corpus import run_corpus_pipeline

    sample_file = tmp_path / "sample.jsonl"
    sample_file.write_text(
        json.dumps({"text": GOOD, "id": "good_en", "metadata": {"lang": "en", "license": "odc-by"}}) + "\n",
        encoding="utf-8",
    )

    # 1. Missing gorgon-tokenize binary -> FileNotFoundError
    with pytest.raises(FileNotFoundError, match="gorgon-tokenize"):
        run_corpus_pipeline(
            source="jsonl",
            from_jsonl=sample_file,
            out_dir=tmp_path / "out_no_bin",
            quality=False,
            license_filter=False,
            scrub=False,
            prettier=False,
            decontam=False,
            pack=True,
            tokenize_bin=tmp_path / "missing-gorgon-tokenize",
            tokenizer=tmp_path / "missing-tokenizer.json",
            seq_len=64,
        )

    fake_bin = tmp_path / "gorgon-tokenize"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    # 2. Missing tokenizer.json -> FileNotFoundError
    with pytest.raises(FileNotFoundError, match="Tokenizer JSON"):
        run_corpus_pipeline(
            source="jsonl",
            from_jsonl=sample_file,
            out_dir=tmp_path / "out_no_tok",
            quality=False,
            license_filter=False,
            scrub=False,
            prettier=False,
            decontam=False,
            pack=True,
            tokenize_bin=fake_bin,
            tokenizer=tmp_path / "missing-tokenizer.json",
            seq_len=64,
        )

    # 3. Wrong vocab size (!= 49152) -> ValueError
    wrong_tok = tmp_path / "vocab-32768.json"
    wrong_tok.write_text(
        json.dumps({"version": "1.0", "model": {"type": "BPE", "vocab": {f"t{i}": i for i in range(32768)}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="49152"):
        run_corpus_pipeline(
            source="jsonl",
            from_jsonl=sample_file,
            out_dir=tmp_path / "out_wrong_vocab",
            quality=False,
            license_filter=False,
            scrub=False,
            prettier=False,
            decontam=False,
            pack=True,
            tokenize_bin=fake_bin,
            tokenizer=wrong_tok,
            seq_len=64,
        )


def test_stack_v2_reader_enforces_license_and_tags_metadata():
    """Verify stack_v2_reader gates on permissive licenses and tags TypeScript metadata (#418)."""
    rows = [
        {"blob_id": "b1", "detected_licenses": ["MIT"], "text": "const x: number = 1;", "repo_name": "repo1", "path": "src/x.ts"},
        {"blob_id": "b2", "detected_licenses": ["GPL-3.0"], "text": "const y: number = 2;", "repo_name": "repo2", "path": "src/y.ts"},
        {"blob_id": "b3", "detected_licenses": ["Apache-2.0"], "text": "const z: number = 3;", "repo_name": "repo3", "path": "src/z.ts", "is_vendor": True},
        {"blob_id": "b4", "detected_licenses": ["BSD-3-Clause"], "text": "const w: number = 4;", "repo_name": "repo4", "path": "src/w.ts"},
    ]
    reader = dt.stack_v2_reader(rows=rows, lang="typescript")
    docs = list(reader.run())

    # b2 (GPL-3.0) and b3 (vendor) dropped; b1 (MIT) and b4 (BSD-3-Clause) kept
    assert len(docs) == 2
    assert docs[0].id == "stack_v2/b1"
    assert docs[0].metadata["source"] == "stack-v2"
    assert docs[0].metadata["lang"] == "typescript"
    assert docs[0].metadata["license"] == "mit"
    assert docs[0].metadata["is_code"] is True

    assert docs[1].id == "stack_v2/b4"
    assert docs[1].metadata["license"] == "bsd-3-clause"


def test_essential_web_reader_tags_metadata():
    """Verify essential_web_reader yields prose documents with en/odc-by metadata (#418)."""
    rows = [
        {"id": "ew1", "text": "This is a clean informative web article about astronomy.", "url": "https://example.com/astro"},
        {"id": "ew2", "text": "", "url": "https://example.com/empty"},
        {"id": "ew3", "text": "Another detailed essay on modern distributed systems.", "url": "https://example.com/dist"},
    ]
    reader = dt.essential_web_reader(rows=rows)
    docs = list(reader.run())

    # ew2 is empty, skipped
    assert len(docs) == 2
    assert docs[0].id == "essential_web/ew1"
    assert docs[0].metadata["source"] == "essential-web"
    assert docs[0].metadata["lang"] == "en"
    assert docs[0].metadata["license"] == "odc-by"
    assert docs[0].metadata["is_code"] is False
    assert docs[0].metadata["url"] == "https://example.com/astro"


def test_run_raw_extraction_end_to_end(tmp_path):
    """Verify run_raw_extraction outputs uncompressed .jsonl and manifest.json with source breakdown (#418)."""
    stack_rows = [
        {"blob_id": "ts_01", "detected_licenses": ["MIT"], "text": "export interface Config { timeout: number; }\n", "repo_name": "config-mod", "path": "index.ts"},
        {"blob_id": "ts_02", "detected_licenses": ["Apache-2.0"], "text": "export function run(): void { console.log('ok'); }\n", "repo_name": "run-mod", "path": "run.ts"},
    ]
    ew_rows = [
        {"id": "doc_01", "text": "Fundamental principles of reactive state management in modern web architecture.\n", "url": "https://blog.example.com/reactive"},
    ]

    out_dir = tmp_path / "raw_out"
    manifest = dt.run_raw_extraction(
        out_uri=str(out_dir),
        stack_v2_rows=stack_rows,
        essential_web_rows=ew_rows,
        logging_dir=str(tmp_path / "logs"),
    )

    # Verify manifest fields
    assert manifest["document_count"] == 3
    assert manifest["total_volume_bytes"] > 0
    assert manifest["compression"] == "none"
    assert "stack-v2" in manifest["source_breakdown"]
    assert "essential-web" in manifest["source_breakdown"]

    assert manifest["source_breakdown"]["stack-v2"]["document_count"] == 2
    assert manifest["source_breakdown"]["stack-v2"]["primary_language"] == "typescript"

    assert manifest["source_breakdown"]["essential-web"]["document_count"] == 1
    assert manifest["source_breakdown"]["essential-web"]["primary_language"] == "en"

    # Verify uncompressed JSONL files exist directly under out_dir
    manifest_file = out_dir / "manifest.json"
    assert manifest_file.exists()
    disk_manifest = json.loads(manifest_file.read_text())
    assert disk_manifest["document_count"] == 3

    shard_files = list(out_dir.glob("*.jsonl"))
    assert len(shard_files) == 2  # stack_v2_00000.jsonl and essential_web_00000.jsonl
    for sf in shard_files:
        assert not str(sf).endswith(".gz")


def test_r2_folder_configuration(monkeypatch):
    """Verify _folder helper configures R2 credentials, region_name auto, and custom endpoint (#418)."""
    monkeypatch.delenv("R2_ENDPOINT_URL_S3", raising=False)
    monkeypatch.delenv("R2_ENDPOINT", raising=False)
    monkeypatch.delenv("R2_DEFAULT_REGION", raising=False)
    monkeypatch.delenv("R2_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("R2_SECRET_ACCESS_KEY", raising=False)
    monkeypatch.setenv("AWS_ENDPOINT_URL_S3", "https://test.r2.cloudflarestorage.com")
    monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)

    spec = dt._folder("s3://gorgon-training/data/raw")
    assert isinstance(spec, tuple)
    assert spec[0] == "s3://gorgon-training/data/raw"
    assert spec[1]["client_kwargs"]["endpoint_url"] == "https://test.r2.cloudflarestorage.com"
    assert spec[1]["client_kwargs"]["region_name"] == "auto"

    # R2_* vars take priority over AWS_* vars when both are set.
    monkeypatch.setenv("R2_ACCESS_KEY_ID", "r2-key")
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "r2-secret")
    monkeypatch.setenv("R2_ENDPOINT_URL_S3", "https://r2-primary.r2.cloudflarestorage.com")
    monkeypatch.setenv("R2_DEFAULT_REGION", "auto")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "aws-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws-secret")
    monkeypatch.setenv("AWS_ENDPOINT_URL_S3", "https://s3.amazonaws.com")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")

    spec2 = dt._folder("s3://gorgon-training/data/raw")
    assert spec2[1]["key"] == "r2-key"
    assert spec2[1]["secret"] == "r2-secret"
    assert spec2[1]["client_kwargs"]["endpoint_url"] == "https://r2-primary.r2.cloudflarestorage.com"
    assert spec2[1]["client_kwargs"]["region_name"] == "auto"


def test_clean_pipeline_with_prettier_formats_code(tmp_path):
    """Verify that PrettierFormatter standardizes syntax and tags metadata (#419)."""
    from src.lsp.prettier import resolve_prettier
    prettier_argv = resolve_prettier()
    if prettier_argv is None:
        pytest.skip("Prettier not installed on host")

    docs = [
        {"text": "const   x : number = 1 ;", "id": "code1", "metadata": {"lang": "typescript", "license": "mit", "is_code": True}},
        {"text": GOOD, "id": "text1", "metadata": {"lang": "en", "license": "odc-by", "is_code": False}},
    ]
    out = tmp_path / "prettier_out"
    pipe = dt.clean_pipeline(_reader(tmp_path, docs), out, prettier=True, prettier_argv=prettier_argv)
    dt.make_executor(pipe, tmp_path / "logs", kind="local", tasks=1, workers=1).run()

    kept = {d["id"]: d for d in _read_out(f"{out}/cleaned")}
    assert "code1" in kept and "text1" in kept
    assert kept["code1"]["text"] == "const x: number = 1;\n"
    assert kept["code1"]["metadata"].get("prettier_formatted") is True
    assert kept["text1"]["text"] == GOOD


def test_run_pretokenization_end_to_end(tmp_path):
    """Verify pre-tokenization filtering, PII scrubbing, AST decontamination,
    MinHash deduplication, Prettier formatting, and manifest generation (#419)."""
    humaneval_path = Path(__file__).resolve().parents[1] / "eval_sets/humaneval_ts/humaneval_ts.jsonl"
    with open(humaneval_path, encoding="utf-8") as f:
        humaneval_prompt = json.loads(f.readline())["prompt"]

    ts_error_path = Path(__file__).resolve().parents[1] / "eval_sets/ts_error_injection/eval.jsonl"
    with open(ts_error_path, encoding="utf-8") as f:
        ts_error_prompt = json.loads(f.readline())["prompt"]

    raw_docs = [
        # 1. Clean TypeScript doc needing Prettier formatting
        {
            "id": "ts_clean_01",
            "text": "export   interface   MatrixTransform2D  { scaleX : number ; scaleY : number ; skewAngleRad : number ; }\nexport   function  computeAffineDeterminant( transform : MatrixTransform2D ) : number { const factor = transform.scaleX * transform.scaleY ; return factor ; }\n" * 3,
            "metadata": {"lang": "typescript", "license": "mit", "is_code": True, "repo": "matrix-geom", "source": "stack-v2"},
        },
        # 2. Contaminated with humaneval_ts
        {
            "id": "contam_humaneval",
            "text": humaneval_prompt,
            "metadata": {"lang": "typescript", "license": "mit", "is_code": True, "repo": "benchmark-copy", "source": "stack-v2"},
        },
        # 3. Contaminated with ts_error_injection
        {
            "id": "contam_ts_error",
            "text": ts_error_prompt,
            "metadata": {"lang": "typescript", "license": "mit", "is_code": True, "repo": "ts-errors-copy", "source": "stack-v2"},
        },
        # 4. Secret / PII bearing doc
        {
            "id": "secret_doc",
            "text": SECRET,
            "metadata": {"lang": "en", "license": "odc-by", "is_code": False, "source": "essential-web"},
        },
        # 5. Duplicate files across two repos: repo_dup1 and repo_dup2
        {
            "id": "dup_file_1",
            "text": "export interface UserProfile {\n    id: string;\n    name: string;\n    email: string;\n}\n" * 4,
            "metadata": {"lang": "typescript", "license": "mit", "is_code": True, "repo": "repo_dup1", "source": "stack-v2"},
        },
        {
            "id": "dup_file_2",
            "text": "export interface UserProfile {\n    id: string;\n    name: string;\n    email: string;\n}\n" * 4,
            "metadata": {"lang": "typescript", "license": "mit", "is_code": True, "repo": "repo_dup2", "source": "stack-v2"},
        },
        # 6. GPL code dropped by license filter
        {
            "id": "gpl_code",
            "text": "export function gplUtil() { return 42; }\n" * 4,
            "metadata": {"lang": "typescript", "license": "gpl-3.0", "is_code": True, "repo": "gpl-repo", "source": "stack-v2"},
        },
        # 7. Junk text dropped by quality filter
        {
            "id": "junk_text",
            "text": "!@#$%^&*()_+ " * 20,
            "metadata": {"lang": "en", "license": "odc-by", "is_code": False, "source": "essential-web"},
        },
    ]

    out_dir = tmp_path / "pretoken_out"
    manifest = dt.run_pretokenization(
        raw_docs=raw_docs,
        out_uri=str(out_dir),
        decontam=True,
        dedup=True,
        prettier=True,
        scrub=True,
        quality=True,
        license_filter=True,
        logging_dir=str(tmp_path / "pretoken_logs"),
    )

    # 1. Output files exist
    cleaned_file = out_dir / "cleaned.jsonl"
    manifest_file = out_dir / "manifest.json"
    assert cleaned_file.exists()
    assert manifest_file.exists()

    # 2. Manifest metrics
    assert manifest["document_count"] > 0
    assert manifest["total_volume_bytes"] > 0
    assert manifest["clean_rate"]["n_source"] == len(raw_docs)
    assert manifest["clean_rate"]["n_cleaned"] == manifest["document_count"]
    assert manifest["clean_rate"]["drop_rate"] > 0

    # 3. Acceptance criterion: Zero decontamination overlap
    assert manifest["decontamination"]["applied"] is True
    assert manifest["decontamination"]["zero_overlap_verified"] is True
    assert manifest["decontamination"]["overlap_count"] == 0
    assert "eval_sets/humaneval_ts" in manifest["decontamination"]["eval_sets"]
    assert "eval_sets/ts_error_injection" in manifest["decontamination"]["eval_sets"]

    # 4. Acceptance criterion: Documented clean-rate and deduplication statistics in manifest
    assert manifest["deduplication"]["applied"] is True
    assert manifest["deduplication"]["dropped_duplicates"] >= 1
    assert manifest["deduplication"]["duplicate_repos_removed"] >= 1
    assert "drop_rate" in manifest["deduplication"]
    assert "repos_before_dedup" in manifest["deduplication"]
    assert "repos_after_dedup" in manifest["deduplication"]

    # 5. PII scrubbing verified
    assert manifest["pii_scrubbing"]["applied"] is True
    assert manifest["pii_scrubbing"]["secrets_scrubbed"] >= 1

    # 6. Verify contents of cleaned.jsonl
    cleaned_lines = [json.loads(line) for line in cleaned_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    cleaned_ids = {doc.get("id") for doc in cleaned_lines}

    # Contaminated docs dropped
    assert "contam_humaneval" not in cleaned_ids
    assert "contam_ts_error" not in cleaned_ids
    # GPL and junk dropped
    assert "gpl_code" not in cleaned_ids
    assert "junk_text" not in cleaned_ids
    # Deduplication eliminated one of the duplicates
    assert not ("dup_file_1" in cleaned_ids and "dup_file_2" in cleaned_ids)

    # Secret doc scrubbed
    secret_record = next(doc for doc in cleaned_lines if doc.get("id") == "secret_doc")
    assert FAKE_AWS_KEY not in secret_record["text"]
    assert "[AWS_KEY]" in secret_record["text"]

    # Prettier formatted code
    ts_clean_record = next(doc for doc in cleaned_lines if doc.get("id") == "ts_clean_01")
    from src.lsp.prettier import resolve_prettier
    if resolve_prettier() is not None:
        assert "export interface MatrixTransform2D {" in ts_clean_record["text"]
    else:
        assert "MatrixTransform2D" in ts_clean_record["text"]


def test_stage_a_and_stage_b_blends_and_domains_sidecars(tmp_path):
    """Verify 2026 Stage A (Base) & Stage B (WSD Anneal) weighted blends + .domains sidecars (#469)."""
    import numpy as np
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


def test_datatrove_pipeline_forwards_is_code_to_domain_id_for(tmp_path):
    """Verify arbitrary code languages (e.g. 'zig' with is_code=True) map to DOMAIN_IDS['code']."""
    import numpy as np
    from src.data.corpus_registry import DOMAIN_IDS
    from src.data.datatrove_pipeline import build_stage_shards
    from src.data.shard import open_shard_domains

    zig_fixtures = {
        "stack-v3-train": [
            {
                "content": (
                    "const std = @import(\"std\");\n"
                    "pub fn add(a: i32, b: i32) i32 {\n"
                    "    return a + b;\n"
                    "}\n"
                ) * 4,
                "lang": "zig",
                "detected_licenses": ["MIT"],
            },
        ] * 4,
    }
    out_dir = tmp_path / "zig_shards"
    m = build_stage_shards(
        "base",
        out_dir,
        rows_by_source=zig_fixtures,
        seq_len=64,
        code_syntax_filter=False,
    )
    assert m["has_domains"] is True
    assert m["n_tokens"] > 0
    doms = open_shard_domains(out_dir, m["shards"][0]["name"])
    assert doms is not None
    assert set(int(x) for x in doms) == {DOMAIN_IDS["code"]}

    # Also verify doc with no 'domain' and lang='zig' + is_code=True via run_tokenization_packing
    from src.data.datatrove_pipeline import run_tokenization_packing

    packed_dir = tmp_path / "packed_zig"
    run_tokenization_packing(
        docs=[
            {"text": "pub fn main() void { const x: u32 = 42; _ = x; }\n" * 4, "lang": "zig", "is_code": True}
            for _ in range(4)
        ],
        shards_out_uri=packed_dir,
        seq_len=64,
        tokenize_bin=tmp_path / "nonexistent-tok-bin",
        r2_upload=False,
        allow_fallback=True,
    )
    doms2 = open_shard_domains(packed_dir, "part-00000")
    assert doms2 is not None
    assert set(int(x) for x in doms2) == {DOMAIN_IDS["code"]}


def test_run_tokenization_packing_ast_fim_determinism_and_manifest(tmp_path):
    """AST-FIM packing produces byte-identical shards across seeded runs and records FIM provenance (#490)."""
    from src.data.datatrove_pipeline import run_tokenization_packing

    docs = [
        {
            "text": (
                "export function greet(name: string): string {\n"
                "  const msg = `Hello, ${name}!`;\n"
                "  return msg;\n"
                "}\n"
            ),
            "domain": "code",
            "language": "typescript",
            "is_code": True,
        },
        {
            "text": (
                "This paragraph is plain prose documentation and must never be masked by AST-FIM.\n"
                "It provides context for the code repository.\n"
            ),
            "domain": "prose",
            "is_code": False,
        },
        {
            "text": (
                "def fib(n: int) -> int:\n"
                "    if n <= 1:\n"
                "        return n\n"
                "    return fib(n - 1) + fib(n - 2)\n"
            ),
            "domain": "code",
            "language": "python",
            "is_code": True,
        },
    ]

    out1 = tmp_path / "ast_run_1"
    out2 = tmp_path / "ast_run_2"
    m1 = run_tokenization_packing(
        docs=docs,
        shards_out_uri=out1,
        seq_len=64,
        fim_mode="ast",
        fim_rate=1.0,
        ast_node_rate=0.70,
        fim_seed=42,
        tokenize_bin=tmp_path / "nonexistent-tok-bin",
        r2_upload=False,
        allow_fallback=True,
    )
    m2 = run_tokenization_packing(
        docs=docs,
        shards_out_uri=out2,
        seq_len=64,
        fim_mode="ast",
        fim_rate=1.0,
        ast_node_rate=0.70,
        fim_seed=42,
        tokenize_bin=tmp_path / "nonexistent-tok-bin",
        r2_upload=False,
        allow_fallback=True,
    )

    assert m1["fim_mode"] == "ast"
    assert m1["fim_rate"] == pytest.approx(1.0)
    assert m1["ast_node_rate"] == pytest.approx(0.70)
    assert m1["fim_seed"] == 42
    assert m1["fim_metadata"]["skipped_non_code_docs"] == 1
    assert m1["fim_metadata"]["fim_applied_docs"] == 2
    assert len(m1["shards"]) >= 1
    assert [s["sha256"] for s in m1["shards"]] == [s["sha256"] for s in m2["shards"]]
    assert [s["bounds_sha256"] for s in m1["shards"]] == [s["bounds_sha256"] for s in m2["shards"]]
    assert (out1 / "part-00000.domains").read_bytes() == (out2 / "part-00000.domains").read_bytes()


def test_run_tokenization_packing_ast_fim_passes_fim_off_to_gorgon_tokenize(tmp_path, monkeypatch):
    """When gorgon-tokenize is invoked under fim_mode='ast', --fim-mode off is passed so FIM is never doubled (#490)."""
    import subprocess
    from src.data.datatrove_pipeline import run_tokenization_packing
    from src.data.shard import pack_sequences
    from src.data.tokenize import ByteTokenizer

    fake_bin = tmp_path / "gorgon-tokenize"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_tok = tmp_path / "tokenizer.json"
    fake_tok.write_text(
        json.dumps({"version": "1.0", "model": {"type": "BPE", "vocab": {f"t{i}": i for i in range(49152)}}}),
        encoding="utf-8",
    )

    captured_cmd = []

    def _fake_run(cmd, capture_output=True, text=True):
        captured_cmd.extend(cmd)
        out_dir = Path(cmd[cmd.index("--out") + 1])
        in_file = Path(cmd[cmd.index("--in") + 1])
        lines = [json.loads(line)["text"] for line in in_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        tok = ByteTokenizer()
        pack_sequences([tok.encode(t) for t in lines], out_dir, seq_len=32, tokenizer="code")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    out_dir = tmp_path / "swift_ast_out"
    manifest = run_tokenization_packing(
        docs=[
            {"text": "def f(x: int) -> int:\n    return x + 1\n" * 3, "domain": "code", "language": "python"},
        ],
        shards_out_uri=out_dir,
        seq_len=32,
        fim_mode="ast",
        fim_rate=1.0,
        ast_node_rate=0.70,
        fim_seed=7,
        tokenize_bin=fake_bin,
        tokenizer_path=fake_tok,
        r2_upload=False,
    )

    assert captured_cmd[captured_cmd.index("--fim-mode") + 1] == "off"
    assert captured_cmd[captured_cmd.index("--fim-rate") + 1] == "0.0"
    assert manifest["fim_mode"] == "ast"
    assert manifest["ast_node_rate"] == pytest.approx(0.70)
    # Temporary AST-FIM input JSONL must never leak into staging_dir / shards_out_uri.
    assert not (out_dir / "ast_fim_input.jsonl").exists()


def test_run_tokenization_packing_ast_fim_language_only_code_doc(tmp_path):
    """Code docs with `language` but no `domain`/`is_code` are transformed by AST-FIM and tagged as code."""
    from src.data.corpus_registry import DOMAIN_IDS
    from src.data.datatrove_pipeline import run_tokenization_packing
    from src.data.shard import open_shard_domains

    out_dir = tmp_path / "lang_only_ast"
    docs = [
        {"text": "def f():\n    return 1\n", "language": "python"},
        {"text": "def g(x: int) -> int:\n    return x + 1\n", "language": "python"},
    ]
    manifest = run_tokenization_packing(
        docs=docs,
        shards_out_uri=out_dir,
        seq_len=32,
        fim_mode="ast",
        fim_rate=1.0,
        ast_node_rate=0.70,
        fim_seed=42,
        tokenize_bin=tmp_path / "nonexistent-tok-bin",
        r2_upload=False,
        allow_fallback=True,
    )
    assert manifest["fim_metadata"]["code_docs"] == 2
    assert manifest["fim_metadata"]["skipped_non_code_docs"] == 0
    assert manifest["fim_metadata"]["fim_applied_docs"] == 2
    doms = open_shard_domains(out_dir, manifest["shards"][0]["name"])
    assert doms is not None
    assert set(int(x) for x in doms) == {DOMAIN_IDS["code"]}


def test_official_docs_snapshot_ingestion_licenses_and_skip_renormalization(tmp_path):
    """Verify upstream/official-docs snapshot ingestion, --skip-official-docs renormalization, and fail-fast (#544)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from src.data.corpus_registry import BASE_PRETRAIN_BLEND, UPSTREAM_OFFICIAL_DOCS_LICENSES

    docs_dir = tmp_path / "official_docs_snapshots"
    (docs_dir / "mcp-spec").mkdir(parents=True)
    (docs_dir / "rust-book").mkdir(parents=True)

    # 1. Markdown file under mcp-spec/
    (docs_dir / "mcp-spec" / "protocol.md").write_text(
        "# Model Context Protocol\nJSON-RPC 2.0 transport and tool schema specification for agents.\n" * 4,
        encoding="utf-8",
    )
    # 2. Plain text file under rust-book/
    (docs_dir / "rust-book" / "ownership.txt").write_text(
        "Ownership is Rust's most unique feature and enables memory safety without garbage collection.\n" * 4,
        encoding="utf-8",
    )
    # 3. Gzipped JSONL with explicit doc_source metadata
    with gzip.open(docs_dir / "agent-skills-spec.jsonl.gz", "wt", encoding="utf-8") as gz:
        gz.write(
            json.dumps({
                "text": "Agent Skills specify portable SKILL.md bundles with YAML frontmatter and tool contracts.\n" * 4,
                "doc_source": "agent-skills-spec",
            }) + "\n"
        )
    # 4. Parquet file under firecrawl-docs
    tbl = pa.table({
        "text": ["Firecrawl API transforms websites into clean markdown and structured JSON payloads.\n" * 4],
        "doc_source": ["firecrawl-docs"],
    })
    pq.write_table(tbl, docs_dir / "firecrawl-docs.parquet")

    recs = list(dt.iter_official_docs_records(docs_dir))
    assert len(recs) == 4
    by_src = {r.meta["doc_source"]: r for r in recs}
    assert set(by_src) == {"mcp-spec", "rust-book", "agent-skills-spec", "firecrawl-docs"}
    for src_name, rec in by_src.items():
        assert rec.meta["domain"] == "official_docs"
        assert rec.meta["is_code"] is False
        assert rec.license == UPSTREAM_OFFICIAL_DOCS_LICENSES[src_name]

    # 5. iter_source_records with official_docs_uri streams snapshots; without it fails fast
    official_spec = next(s for s in BASE_PRETRAIN_BLEND if s.dataset == "upstream/official-docs")
    streamed = list(dt.iter_source_records(official_spec, official_docs_uri=docs_dir))
    assert len(streamed) == 4
    with pytest.raises(ValueError, match="official-docs"):
        list(dt.iter_source_records(official_spec))

    # 6. resolve_stage_blend fail-fast when neither official_docs_uri nor skip_official_docs
    with pytest.raises(ValueError, match="--official-docs-dir.*--skip-official-docs"):
        dt.resolve_stage_blend("base")
    with pytest.raises(ValueError, match="Cannot specify both"):
        dt.resolve_stage_blend("base", official_docs_uri=docs_dir, skip_official_docs=True)

    # 7. skip_official_docs=True drops upstream/official-docs and renormalizes weights to 1.0
    active_specs, prov = dt.resolve_stage_blend("base", skip_official_docs=True)
    assert all(s.dataset != "upstream/official-docs" for s in active_specs)
    assert sum(s.weight for s in active_specs) == pytest.approx(1.0, abs=1e-6)
    assert prov["official_docs"]["skipped"] is True
    assert "official-docs" in prov["official_docs"]["dropped_sources"]
    assert sum(prov["official_docs"]["renormalized_weights"].values()) == pytest.approx(1.0, abs=1e-6)

    # Stage B (anneal) drops the official-docs-anneal weight and renormalizes remaining weight to 1.0
    anneal_specs, anneal_prov = dt.resolve_stage_blend("anneal", skip_official_docs=True)
    assert all(s.dataset != "upstream/official-docs" for s in anneal_specs)
    assert sum(s.weight for s in anneal_specs) == pytest.approx(1.0, abs=1e-6)
    assert "official-docs-anneal" in anneal_prov["official_docs"]["dropped_sources"]
    orig_stack_w = anneal_prov["official_docs"]["original_weights"]["stack-edu-anneal"]
    dropped_w = anneal_prov["official_docs"]["original_weights"]["official-docs-anneal"]
    renorm_stack_w = anneal_prov["official_docs"]["renormalized_weights"]["stack-edu-anneal"]
    assert renorm_stack_w == pytest.approx(orig_stack_w / (1.0 - dropped_w), rel=1e-6)


def test_iter_source_records_commitpackft_and_github_issues_permissive_filter():
    """Verify CommitPackFT diff formatting and permissive SPDX filtering on commitpackft & stack-github-issues."""
    from src.data.corpus_registry import BASE_PRETRAIN_BLEND, WSD_ANNEAL_BLEND

    cp_spec = next(s for s in WSD_ANNEAL_BLEND if s.name == "commitpackft")
    cp_rows = [
        {
            "subject": "Fix off-by-one in clamp",
            "old_file": "src/math.ts",
            "new_file": "src/math.ts",
            "old_contents": "export const clamp = (x: number) => x < 0 ? 0 : x;",
            "new_contents": "export const clamp = (x: number) => x <= 0 ? 0 : x;",
            "lang": "TypeScript",
            "license": "MIT",
        },
        {
            "subject": "GPL commit must drop",
            "old_file": "a.py",
            "new_file": "a.py",
            "old_contents": "x = 1",
            "new_contents": "x = 2",
            "lang": "Python",
            "license": "GPL-3.0",
        },
        {
            "subject": "Missing license must drop",
            "old_file": "b.rs",
            "new_file": "b.rs",
            "old_contents": "fn f() {}",
            "new_contents": "fn f() -> i32 { 1 }",
            "lang": "Rust",
        },
    ]
    cp_recs = list(dt.iter_source_records(cp_spec, rows=cp_rows))
    assert len(cp_recs) == 1
    assert cp_recs[0].lang == "typescript"
    assert cp_recs[0].license == "mit"
    assert cp_recs[0].meta["is_code"] is True
    assert "# Commit: Fix off-by-one in clamp" in cp_recs[0].text
    assert "---" in cp_recs[0].text
    assert "x <= 0" in cp_recs[0].text

    gh_spec = next(s for s in BASE_PRETRAIN_BLEND if s.name == "stack-github-issues")
    gh_rows = [
        {
            "events": [
                {"action": "opened", "author": "alice", "text": "Crash when parsing empty config"},
                {"action": "comment", "author": "bob", "text": "Fixed by checking length before indexing."},
            ],
            "license": "Apache-2.0",
            "repo": "org/tool",
        },
        {
            "content": "Copyleft issue must drop",
            "license": "AGPL-3.0",
        },
        {
            "content": "Unknown license must drop",
            "license": "NOASSERTION",
        },
    ]
    gh_recs = list(dt.iter_source_records(gh_spec, rows=gh_rows))
    assert len(gh_recs) == 1
    assert gh_recs[0].license == "apache-2.0"
    assert gh_recs[0].meta["domain"] == "code_docs"
    assert "Crash when parsing empty config" in gh_recs[0].text
    assert "Fixed by checking length" in gh_recs[0].text


def test_stage_extract_raw_and_pretokenization_with_canaries_and_provenance(tmp_path):
    """Verify --stage base/anneal composition with run_raw_extraction and run_pretokenization (#544)."""
    from src.data.dedup import DEFAULT_CANARY_STRINGS

    canary_marker = DEFAULT_CANARY_STRINGS[0]
    base_fixtures = {
        "stack-edu": [
            {
                "text": "export function computeSum(values: number[]): number {\n  return values.reduce((a, b) => a + b, 0);\n}\n" * 4,
                "lang": "typescript",
                "license": "mit",
            },
            {
                "text": f"export function leakedCanary(): string {{ return '{canary_marker}'; }}\n" * 3,
                "lang": "typescript",
                "license": "mit",
            },
        ],
        "fineweb-v1.4": [
            {
                "text": "Distributed consensus protocols ensure deterministic state replication across independent nodes even under network partitions. " * 4,
                "lang": "en",
                "license": "odc-by",
            },
        ],
    }

    # 1. Stage raw extraction (partitioned jsonl.gz + skip_official_docs provenance)
    raw_dir = tmp_path / "stage_base_raw"
    raw_manifest = dt.run_raw_extraction(
        out_uri=str(raw_dir),
        stage="base",
        rows_by_source=base_fixtures,
        skip_official_docs=True,
        output_format="jsonl.gz",
        tasks=2,
        workers=1,
        logging_dir=str(tmp_path / "raw_logs"),
    )
    assert raw_manifest["stage"] == "base"
    assert raw_manifest["document_count"] == 3
    assert raw_manifest["format"] == "jsonl.gz"
    assert raw_manifest["official_docs"]["skipped"] is True
    assert sum(raw_manifest["blend_weights"].values()) == pytest.approx(1.0, abs=1e-6)
    assert len(list(raw_dir.glob("*.jsonl.gz"))) >= 1

    # 2. Stage pretokenization from raw partitions (default-on #498 canary decontamination, no full cleaned.jsonl)
    pretok_dir = tmp_path / "stage_base_pretok"
    pretok_manifest = dt.run_pretokenization(
        input_uri=str(raw_dir),
        out_uri=str(pretok_dir),
        stage="base",
        decontam=False,  # default-on enforce_canaries=True must still strip #498 canary docs
        dedup=False,
        prettier=False,
        scrub=True,
        quality=True,
        license_filter=True,
        output_format="jsonl.gz",
        logging_dir=str(tmp_path / "pretok_logs"),
    )
    assert pretok_manifest["stage"] == "base"
    assert pretok_manifest["decontamination"]["applied"] is True
    assert pretok_manifest["decontamination"]["zero_overlap_verified"] is True
    assert pretok_manifest["decontamination"]["overlap_count"] == 0
    # Canary doc dropped; 2 clean docs survive
    assert pretok_manifest["document_count"] == 2
    assert pretok_manifest["official_docs"]["skipped"] is True
    assert pretok_manifest["cleaned_jsonl"] is None
    assert not (pretok_dir / "cleaned.jsonl").exists()
    assert len(list((pretok_dir / "cleaned").glob("*.jsonl.gz"))) >= 1

    # 3. Stage anneal pretokenization directly to Parquet partitions
    anneal_fixtures = {
        "stack-edu-anneal": [
            {
                "text": "def merge_sorted(a: list[int], b: list[int]) -> list[int]:\n    return sorted(a + b)\n" * 4,
                "lang": "python",
                "license": "mit",
            },
        ],
        "fineweb-edu-anneal": [
            {
                "text": "Modern compilers lower high-level syntax trees into static single assignment form before performing register allocation and instruction scheduling. " * 4,
                "lang": "en",
                "license": "odc-by",
            },
        ],
    }
    anneal_pretok_dir = tmp_path / "stage_anneal_parquet"
    anneal_manifest = dt.run_pretokenization(
        out_uri=str(anneal_pretok_dir),
        stage="anneal",
        rows_by_source=anneal_fixtures,
        skip_official_docs=True,
        decontam=False,
        dedup=False,
        prettier=False,
        output_format="parquet",
        logging_dir=str(tmp_path / "anneal_logs"),
    )
    assert anneal_manifest["stage"] == "anneal"
    assert anneal_manifest["output_format"] == "parquet"
    assert anneal_manifest["document_count"] == 2
    assert anneal_manifest["decontamination"]["zero_overlap_verified"] is True
    assert len(list((anneal_pretok_dir / "cleaned").glob("*.parquet"))) >= 1


def test_build_stage_shards_bounded_chunks_and_skip_official_docs_manifest(tmp_path):
    """Verify build_stage_shards streams in bounded chunks with canary decontam and skip provenance (#544)."""
    from src.data.dedup import DEFAULT_CANARY_STRINGS
    from src.data.shard import open_shard, open_shard_domains

    fixtures = {
        "stack-edu": [
            {"text": f"export function fn_{i}(x: number): number {{ return x + {i}; }}\n" * 5, "lang": "typescript", "license": "mit"}
            for i in range(6)
        ] + [
            {"text": f"export const bad = '{DEFAULT_CANARY_STRINGS[0]}';\n" * 5, "lang": "typescript", "license": "mit"}
        ],
        "fineweb-v1.4": [
            {"text": f"Structured logging and distributed tracing make production microservices observable across regions ({i}). " * 4, "lang": "en", "license": "odc-by"}
            for i in range(4)
        ],
    }

    out_dir = tmp_path / "stage_chunked_shards"
    m = dt.build_stage_shards(
        "base",
        out_dir,
        rows_by_source=fixtures,
        skip_official_docs=True,
        seq_len=32,
        pack_chunk_docs=3,
    )
    assert m["stage"] == "base"
    assert m["has_domains"] is True
    assert m["dropped_decontam"] == 1
    assert m["decontamination"]["zero_overlap_verified"] is True
    assert m["official_docs"]["skipped"] is True
    assert sum(m["blend_weights"].values()) == pytest.approx(1.0, abs=1e-6)
    assert len(m["shards"]) >= 2
    for idx, entry in enumerate(m["shards"]):
        assert entry["name"] == f"part-{idx:05d}"
        assert entry["bytes"] == entry["size_bytes"]
        assert len(entry["sha256"]) == 64
        assert len(entry["bounds_sha256"]) == 64
        assert len(entry["domains_sha256"]) == 64
        toks, bnds = open_shard(out_dir, entry["name"])
        doms = open_shard_domains(out_dir, entry["name"])
        assert doms is not None and len(doms) == len(toks) == len(bnds) == entry["n_tokens"]


def test_cli_stage_pretokenize_defaults_hygiene_and_parquet_schema_stability(tmp_path):
    """CLI --stage base --pretokenize enables license/quality/scrub/decontam by default and writes
    schema-stable Parquet partitions even when metadata keys vary across documents (#544)."""
    import subprocess
    import sys
    from src.data.dedup import DEFAULT_CANARY_STRINGS

    raw_dir = tmp_path / "raw_in"
    raw_dir.mkdir()
    valid_ts = "export function greet(name: string): string {\n  return `Hello, ${name}!`;\n}\n" * 6
    gpl_ts = "export function gplFunc(x: number): number {\n  return x + 1;\n}\n" * 6
    secret_ts = 'export function getKey(): string {\n  const AWS_KEY = "AKIA1234567890123456";\n  return AWS_KEY;\n}\n' * 4
    canary_doc = f"Benchmark canary leak: {DEFAULT_CANARY_STRINGS[0]}\n" + valid_ts

    (raw_dir / "part-00000.jsonl").write_text(
        "\n".join([
            json.dumps({"text": valid_ts, "id": "d1", "metadata": {"lang": "typescript", "license": "mit", "is_code": True, "source": "stack-v3"}}),
            json.dumps({"text": gpl_ts, "id": "d2", "metadata": {"lang": "typescript", "license": "gpl-3.0", "is_code": True, "source": "stack-v3"}}),
            json.dumps({"text": secret_ts, "id": "d3", "metadata": {"lang": "typescript", "license": "mit", "is_code": True, "source": "stack-v3"}}),
            json.dumps({"text": canary_doc, "id": "d4", "metadata": {"lang": "typescript", "license": "mit", "is_code": True, "source": "stack-v3"}}),
        ]) + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "pretok_out"
    res = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve().parent.parent / "scripts" / "build_corpus.py"),
            "--stage", "base",
            "--pretokenize",
            "--from-raw", str(raw_dir),
            "--out", str(out_dir),
            "--no-prettier",
            "--no-dedup",
            "--output-format", "parquet",
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"CLI failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["pii_scrubbing"]["applied"] is True
    assert manifest["pii_scrubbing"]["docs_scrubbed"] == 1
    assert manifest["pii_scrubbing"]["secrets_scrubbed"] == 4
    assert manifest["decontamination"]["zero_overlap_verified"] is True
    assert manifest["document_count"] == 2

    from src.data.r2_sync import _fs_for
    fs, pq_files, _ = dt._discover_cleaned_partitions(out_dir)
    rows = list(dt._iter_partition_records(fs, pq_files))
    ids = {r["id"] for r in rows}
    assert ids == {"d1", "d3"}
    assert all("AKIA1234567890123456" not in r["text"] for r in rows)
    assert any("[AWS_KEY]" in r["text"] for r in rows)
    # Deserialized metadata dict preserved through Parquet round-trip
    d3_row = [r for r in rows if r["id"] == "d3"][0]
    assert isinstance(d3_row["metadata"], dict)
    assert d3_row["metadata"].get("secrets_scrubbed") == 4


def test_jsonl_reader_preserves_s3_folder_tuple(monkeypatch):
    """jsonl_reader(_folder('s3://...')) must preserve the (uri, fs_opts) tuple and set glob_pattern (#544)."""
    monkeypatch.setenv("R2_ENDPOINT", "https://example.r2.cloudflarestorage.com")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "auto")

    folder_spec = dt._folder("s3://gorgon-training/data/raw")
    assert isinstance(folder_spec, tuple)

    reader = dt.jsonl_reader(folder_spec)
    assert reader.glob_pattern == "*.jsonl*"
    assert reader.data_folder.path == "gorgon-training/data/raw"
    assert reader.data_folder.fs.client_kwargs.get("endpoint_url") == "https://example.r2.cloudflarestorage.com"

    file_spec = dt._folder("s3://gorgon-training/data/raw/part-00000.jsonl.gz")
    file_reader = dt.jsonl_reader(file_spec)
    assert file_reader.glob_pattern is None


def test_raw_extraction_parquet_to_pretokenization_with_manifest_present(tmp_path):
    """E2E: run_raw_extraction(output_format='parquet') writes manifest.json alongside .parquet files,
    and run_pretokenization(input_uri=raw_dir, output_format='parquet') reads only *.parquet cleanly."""
    fixtures = {
        "stack-edu": [
            {
                "text": "export function clamp(v: number, lo: number, hi: number): number {\n  return Math.max(lo, Math.min(hi, v));\n}\n" * 4,
                "lang": "typescript",
                "license": "mit",
            },
        ],
        "fineweb-v1.4": [
            {
                "text": "Deterministic sharded data pipelines keep ingestion, cleaning, and tokenization decoupled so each stage can be audited and resumed independently. " * 4,
                "lang": "en",
                "license": "odc-by",
            },
        ],
    }

    raw_dir = tmp_path / "raw_parquet"
    raw_manifest = dt.run_raw_extraction(
        out_uri=str(raw_dir),
        stage="base",
        rows_by_source=fixtures,
        skip_official_docs=True,
        output_format="parquet",
        logging_dir=str(tmp_path / "raw_pq_logs"),
    )
    assert raw_manifest["document_count"] == 2
    assert (raw_dir / "manifest.json").exists()
    assert len(list(raw_dir.glob("*.parquet"))) >= 1

    pretok_dir = tmp_path / "pretok_parquet"
    pretok_manifest = dt.run_pretokenization(
        input_uri=str(raw_dir),
        out_uri=str(pretok_dir),
        stage="base",
        skip_official_docs=True,
        decontam=False,
        dedup=False,
        prettier=False,
        output_format="parquet",
        logging_dir=str(tmp_path / "pretok_pq_logs"),
    )
    assert pretok_manifest["document_count"] == 2
    assert pretok_manifest["output_format"] == "parquet"
    assert len(list((pretok_dir / "cleaned").glob("*.parquet"))) >= 1


def test_stage_blend_reader_upstream_sharding_disjoint_and_zero_duplicates(tmp_path):
    """stage_blend_reader pushes rank/world_size sharding upstream across shardable datasets,
    official-docs files, and in-memory iterables with zero duplicates across ranks."""
    docs_dir = tmp_path / "official_docs"
    docs_dir.mkdir()
    for i in range(4):
        (docs_dir / f"python-doc-{i}.md").write_text(
            f"# Python Guide {i}\nOfficial reference documentation chapter {i} covering typing and async I/O.\n" * 3,
            encoding="utf-8",
        )

    class _ShardableRows:
        def __init__(self, items):
            self._items = list(items)
            self.shard_calls = []

        def shard(self, *, num_shards: int, index: int):
            self.shard_calls.append((num_shards, index))
            return _ShardableRows(self._items[index::num_shards])

        def __iter__(self):
            return iter(self._items)

    shardable_code = _ShardableRows([
        {"text": f"export function f{i}(x: number): number {{ return x + {i}; }}\n" * 3, "lang": "typescript", "license": "mit"}
        for i in range(6)
    ])
    plain_text = [
        {"text": f"Paragraph {i}: Distributed data loaders shard upstream sources so parallel workers avoid redundant network reads. " * 3, "lang": "en", "license": "odc-by"}
        for i in range(6)
    ]
    rows_by_source = {
        "stack-edu": shardable_code,
        "fineweb-v1.4": plain_text,
    }

    reader = dt.stage_blend_reader(
        "base",
        rows_by_source=rows_by_source,
        official_docs_uri=docs_dir,
        seed=42,
    )
    single_texts = [d.text for d in reader.run(rank=0, world_size=1)]
    assert len(single_texts) == 16  # 6 code + 6 text + 4 official_docs

    r0_docs = list(reader.run(rank=0, world_size=2))
    r1_docs = list(reader.run(rank=1, world_size=2))
    assert len(shardable_code.shard_calls) == 2
    assert (2, 0) in shardable_code.shard_calls and (2, 1) in shardable_code.shard_calls

    r0_texts = [d.text for d in r0_docs]
    r1_texts = [d.text for d in r1_docs]
    assert len(r0_texts) > 0 and len(r1_texts) > 0
    assert set(r0_texts).isdisjoint(set(r1_texts))
    assert set(r0_texts) | set(r1_texts) == set(single_texts)
    assert len(r0_texts) + len(r1_texts) == len(single_texts)


def test_shard_prefix_collision_free_determinism_and_rejection(tmp_path):
    """run_tokenization_packing supports collision-free shard_prefix + source_tag, is deterministic,
    and rejects invalid prefixes with path separators (#570)."""
    docs = [
        {
            "text": f"def compute_{i}(x: int) -> int:\n    return x * {i + 1} + {i}\n" * 6,
            "domain": "code",
            "language": "python",
            "is_code": True,
        }
        for i in range(6)
    ]

    for bad_prefix in (
        "",
        "   ",
        "a/b-",
        r"a\b-",
        "../evil-",
        "foo..bar-",
        "part ",
        " part-",
        "part\n-",
        "part;rm",
        "part$(id)",
        "part$HOME",
        ".hidden-",
    ):
        with pytest.raises(ValueError, match="shard_prefix"):
            dt.run_tokenization_packing(
                docs=docs,
                shards_out_uri=tmp_path / "should_not_exist",
                seq_len=32,
                shard_size_mb=1,
                shard_prefix=bad_prefix,
                fim_mode="ast",
                fim_rate=0.5,
                fim_seed=42,
                allow_fallback=True,
                target_token_count=0,
            )

    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    m1 = dt.run_tokenization_packing(
        docs=docs,
        shards_out_uri=out1,
        seq_len=32,
        shard_size_mb=1,
        shard_prefix="delta-569-stage1-part-",
        source_tag="stack-github-issues,finepdfs-edu",
        fim_mode="ast",
        fim_rate=0.5,
        ast_node_rate=0.70,
        fim_seed=42,
        pack_chunk_docs=3,
        allow_fallback=True,
        target_token_count=0,
    )
    m2 = dt.run_tokenization_packing(
        docs=docs,
        shards_out_uri=out2,
        seq_len=32,
        shard_size_mb=1,
        shard_prefix="delta-569-stage1-part-",
        source_tag="stack-github-issues,finepdfs-edu",
        fim_mode="ast",
        fim_rate=0.5,
        ast_node_rate=0.70,
        fim_seed=42,
        pack_chunk_docs=3,
        allow_fallback=True,
        target_token_count=0,
    )

    assert len(m1["shards"]) >= 1
    assert m1["shards"][0]["name"] == "delta-569-stage1-part-00000"
    assert m1["shards"][0]["source"] == "stack-github-issues,finepdfs-edu"
    assert (out1 / "delta-569-stage1-part-00000.bin").is_file()
    assert (out1 / "delta-569-stage1-part-00000.bounds").is_file()
    assert (out1 / "delta-569-stage1-part-00000.domains").is_file()
    assert [s["sha256"] for s in m1["shards"]] == [s["sha256"] for s in m2["shards"]]
    assert [s["bounds_sha256"] for s in m1["shards"]] == [s["bounds_sha256"] for s in m2["shards"]]
    assert [s["domains_sha256"] for s in m1["shards"]] == [s["domains_sha256"] for s in m2["shards"]]
    assert m1["fim_metadata"] == m2["fim_metadata"]


def test_delta_publish_atomic_fsspec_collision_idempotency_and_multistage(tmp_path):
    """publish_delta_shards_atomic handles memory:// URIs, rejects collisions without mutating target,
    is idempotent on retry, and merges Stage B into both stage2-32k and stage3-64k (#570)."""
    import uuid
    import fsspec

    mem = fsspec.filesystem("memory")
    ns = f"dt_delta_{uuid.uuid4().hex}"
    s2_uri = f"memory://{ns}/stage2-32k"
    s3_uri = f"memory://{ns}/stage3-64k"

    base_docs = [
        {"text": "export function add(a: number, b: number): number { return a + b; }\n" * 8, "domain": "code", "language": "typescript", "is_code": True}
        for _ in range(3)
    ]
    for st_uri in (s2_uri, s3_uri):
        dt.run_tokenization_packing(
            docs=base_docs,
            shards_out_uri=st_uri,
            seq_len=16,
            shard_size_mb=1,
            shard_prefix="part-",
            source_tag="stack-edu-anneal",
            fim_mode="ast",
            fim_rate=0.5,
            allow_fallback=True,
            target_token_count=0,
            extra_manifest_metadata={
                "decontamination": {"applied": True, "overlap_count": 0, "zero_overlap_verified": True},
                "blend_weights": {"stack-edu-anneal": 1.0},
            },
        )

    delta_uri = f"memory://{ns}/delta-b"
    dt.run_tokenization_packing(
        docs=[
            {"text": "# Commit: fix edge case\ndef fix(v: int) -> int:\n    return v + 1\n" * 8, "domain": "code", "language": "python", "is_code": True}
            for _ in range(2)
        ],
        shards_out_uri=delta_uri,
        seq_len=16,
        shard_size_mb=1,
        shard_prefix="delta-569-stageb-part-",
        source_tag="commitpackft",
        fim_mode="ast",
        fim_rate=0.5,
        allow_fallback=True,
        target_token_count=0,
        extra_manifest_metadata={
            "decontamination": {"applied": True, "overlap_count": 0, "zero_overlap_verified": True},
            "blend_weights": {"commitpackft": 1.0},
        },
    )

    m2 = dt.publish_delta_shards_atomic(delta_uri, s2_uri, stage_name="stage2-32k")
    m3 = dt.publish_delta_shards_atomic(delta_uri, s3_uri, stage_name="stage3-64k")
    assert [s["name"] for s in m2["shards"]] == ["part-00000", "delta-569-stageb-part-00000"]
    assert [s["name"] for s in m3["shards"]] == ["part-00000", "delta-569-stageb-part-00000"]
    assert m2["has_domains"] is True
    assert m2["decontamination"]["zero_overlap_verified"] is True
    assert sum(m2["blend_weights"].values()) == pytest.approx(1.0)

    # Idempotent retry
    m2_retry = dt.publish_delta_shards_atomic(delta_uri, s2_uri, stage_name="stage2-32k")
    assert len(m2_retry["shards"]) == 2
    assert m2_retry["n_tokens"] == m2["n_tokens"]

    # Unprefixed collision with different digest must fail before modifying manifest.json
    colliding_uri = f"memory://{ns}/colliding"
    dt.run_tokenization_packing(
        docs=[{"text": "different payload content entirely for collision test " * 20, "domain": "web_prose", "is_code": False}],
        shards_out_uri=colliding_uri,
        seq_len=16,
        shard_size_mb=1,
        shard_prefix="part-",
        allow_fallback=True,
        target_token_count=0,
    )
    before_manifest = mem.cat(f"{ns}/stage2-32k/manifest.json")
    with pytest.raises(ValueError, match="collision"):
        dt.publish_delta_shards_atomic(colliding_uri, s2_uri, stage_name="stage2-32k")
    assert mem.cat(f"{ns}/stage2-32k/manifest.json") == before_manifest


def test_official_docs_stager_and_end_to_end_ingestion(tmp_path):
    """official_docs_stager stages nodejs/nextjs/docker/llvm docs from local mirrors and feeds
    stage_blend_reader via official_docs_uri with exact UPSTREAM_OFFICIAL_DOCS_LICENSES (#570)."""
    from src.data.official_docs_stager import stage_official_docs, validate_only_doc_sources

    mirrors = {}
    doc_specs = {
        "nodejs-docs": ("doc/api/streams.md", "lib/internal/streams.js", "mit"),
        "nextjs-docs": ("docs/app-router.mdx", "packages/next/router.ts", "mit"),
        "docker-docs": ("content/compose/spec.md", "cli/command/up.go", "apache-2.0"),
        "llvm-docs": ("clang/docs/UsersManual.rst", "clang/lib/AST/Decl.cpp", "apache-2.0-with-llvm-exception"),
    }
    for name, (doc_rel, code_rel, _lic) in doc_specs.items():
        repo_dir = tmp_path / "mirrors" / name
        (repo_dir / doc_rel).parent.mkdir(parents=True, exist_ok=True)
        (repo_dir / doc_rel).write_text(
            f"# {name} Reference\nComprehensive documentation for {name} covering streaming, routing, and compilation.\n" * 4,
            encoding="utf-8",
        )
        (repo_dir / code_rel).parent.mkdir(parents=True, exist_ok=True)
        (repo_dir / code_rel).write_text("// source code outside doc subtree\n", encoding="utf-8")
        mirrors[name] = repo_dir

    staged_dir = tmp_path / "staged"
    manifest = stage_official_docs(
        staged_dir,
        only_doc_sources="nodejs-docs,nextjs-docs,docker-docs,llvm-docs",
        local_mirrors=mirrors,
    )
    assert manifest["document_count"] == 4

    reader = dt.stage_blend_reader(
        "base",
        official_docs_uri=staged_dir,
        only_sources=["official-docs"],
    )
    docs = list(reader.run())
    assert len(docs) == 4
    by_src = {d.metadata["doc_source"]: d for d in docs}
    for name, (_doc_rel, _code_rel, expected_lic) in doc_specs.items():
        assert by_src[name].metadata["license"] == expected_lic
        assert by_src[name].metadata["domain"] == "official_docs"

    with pytest.raises(ValueError, match="Unknown --only-doc-sources"):
        validate_only_doc_sources(["nodejs-docs", "bogus-docs-repo"])


def test_e2e_delta_569_memory_corpus_merge_and_verify(tmp_path):
    """End-to-end offline #570 integration: baseline memory:// corpus (stage1/2/3) + staged official docs
    + Stage A delta + Stage B delta (commitpackft with secret preserving commitpack_new_offset)
    -> atomic R2 merge -> verify_merged_stage_shards across all three stages (#570)."""
    import uuid
    import fsspec
    from src.data.official_docs_stager import stage_official_docs
    from src.data.r2_shard_stream import verify_merged_stage_shards

    mem = fsspec.filesystem("memory")
    ns = f"e2e_delta_569_{uuid.uuid4().hex}"
    s1_uri = f"memory://{ns}/stage1-8k"
    s2_uri = f"memory://{ns}/stage2-32k"
    s3_uri = f"memory://{ns}/stage3-64k"
    docs_uri = f"memory://{ns}/official-docs-delta-569"

    # 1. Seed baseline 3-stage memory:// corpus with part-00000 shards
    base_docs = [
        {"text": f"export function baseFn{i}(x: number): number {{\n  return x * {i + 2};\n}}\n" * 10, "domain": "code", "language": "typescript", "is_code": True}
        for i in range(4)
    ]
    baseline_shas: dict[str, str] = {}
    for st_name, st_uri, seq_len in (("stage1-8k", s1_uri, 16), ("stage2-32k", s2_uri, 32), ("stage3-64k", s3_uri, 64)):
        bm = dt.run_tokenization_packing(
            docs=base_docs,
            shards_out_uri=st_uri,
            seq_len=seq_len,
            shard_size_mb=1,
            shard_prefix="part-",
            source_tag="stack-edu",
            fim_mode="ast",
            fim_rate=0.5,
            allow_fallback=True,
            target_token_count=0,
            extra_manifest_metadata={
                "decontamination": {"applied": True, "overlap_count": 0, "zero_overlap_verified": True},
                "blend_weights": {"stack-edu": 1.0},
            },
        )
        baseline_shas[st_name] = bm["shards"][0]["sha256"]

    # 2. Stage the 4 new #569 official-docs repos into memory://
    mirrors = {}
    for name, rel in (
        ("nodejs-docs", "doc/api/http.md"),
        ("nextjs-docs", "docs/server-actions.mdx"),
        ("docker-docs", "content/build/cache.md"),
        ("llvm-docs", "llvm/docs/Passes.rst"),
    ):
        mdir = tmp_path / "mirrors" / name
        (mdir / rel).parent.mkdir(parents=True, exist_ok=True)
        (mdir / rel).write_text(
            f"# {name} Guide\nOfficial {name} engineering guide explaining architecture, caching, and runtime APIs in detail.\n" * 6,
            encoding="utf-8",
        )
        mirrors[name] = mdir
    stage_official_docs(
        docs_uri,
        only_doc_sources="nodejs-docs,nextjs-docs,docker-docs,llvm-docs",
        local_mirrors=mirrors,
    )

    # 3. Stage A delta (stack-github-issues, finepdfs-edu, official-docs) -> pretok -> pack -> stage1-8k
    stage_a_rows = {
        "stack-github-issues": [
            {
                "content": "Issue: Streaming parser drops trailing newline on UTF-8 boundary when buffer size is 4096 bytes. Adding explicit flush resolves the truncation reliably.\n" * 4,
                "license": "mit",
            }
        ],
        "finepdfs-edu": [
            {
                "text": "Linear-time state space recurrences allow sequence models to process long technical documents with constant memory per step while preserving high recall.\n" * 4,
                "license": "odc-by",
            }
        ],
    }
    a_clean_uri = f"memory://{ns}/cleaned/base-delta-569"
    a_clean_m = dt.run_pretokenization(
        out_uri=a_clean_uri,
        stage="base",
        rows_by_source=stage_a_rows,
        official_docs_uri=docs_uri,
        only_sources=["stack-github-issues", "finepdfs-edu", "official-docs"],
        decontam=False,
        enforce_canaries=True,
        dedup=False,
        prettier=False,
        logging_dir=tmp_path / "logs_a",
    )
    assert a_clean_m["decontamination"]["zero_overlap_verified"] is True

    a_delta_uri = f"memory://{ns}/delta/stage1-8k"
    dt.run_tokenization_packing(
        cleaned_uri=a_clean_uri,
        shards_out_uri=a_delta_uri,
        seq_len=16,
        shard_size_mb=1,
        shard_prefix="delta-569-stage1-part-",
        source_tag="stack-github-issues,finepdfs-edu,official-docs",
        fim_mode="ast",
        fim_rate=0.5,
        allow_fallback=True,
        target_token_count=0,
    )
    m_s1 = dt.publish_delta_shards_atomic(a_delta_uri, s1_uri, stage_name="stage1-8k")
    assert m_s1["shards"][0]["name"] == "part-00000"
    assert m_s1["shards"][0]["sha256"] == baseline_shas["stage1-8k"]
    assert m_s1["shards"][1]["name"] == "delta-569-stage1-part-00000"
    assert m_s1["decontamination"]["zero_overlap_verified"] is True

    # 4. Stage B delta (commitpackft with AWS secret in old_contents -> preserved commitpack_new_offset,
    #    plus expanded official-docs-anneal) -> pretok -> pack at 32 & 64 -> merge into stage2-32k & stage3-64k
    stage_b_rows = {
        "commitpackft": [
            {
                "subject": "Remove hardcoded AWS key from config loader",
                "old_file": "src/config.py",
                "new_file": "src/config.py",
                "old_contents": f"KEY = '{FAKE_AWS_KEY}'\ndef load_key():\n    return KEY\n",
                "new_contents": "import os\n\ndef load_key() -> str:\n    return os.environ.get('APP_KEY', '')\n" * 6,
                "lang": "python",
                "license": "mit",
            }
        ],
    }
    b_clean_uri = f"memory://{ns}/cleaned/anneal-delta-569"
    b_clean_m = dt.run_pretokenization(
        out_uri=b_clean_uri,
        stage="anneal",
        rows_by_source=stage_b_rows,
        official_docs_uri=docs_uri,
        only_sources=["commitpackft", "official-docs-anneal"],
        decontam=False,
        enforce_canaries=True,
        dedup=False,
        prettier=False,
        logging_dir=tmp_path / "logs_b",
    )
    assert b_clean_m["decontamination"]["zero_overlap_verified"] is True
    assert b_clean_m["pii_scrubbing"]["secrets_scrubbed"] >= 1
    # Verify scrubbed commitpackft record survived syntax filter (proving commitpack_new_offset preserved)
    b_fs, b_files, _ = dt._discover_cleaned_partitions(b_clean_uri)
    b_cleaned_records = list(dt._iter_partition_records(b_fs, b_files))
    cp_recs = [r for r in b_cleaned_records if (r.get("metadata") or {}).get("source") == "commitpackft"]
    assert len(cp_recs) == 1
    assert FAKE_AWS_KEY not in cp_recs[0]["text"]
    assert "[AWS_KEY]" in cp_recs[0]["text"]
    cp_off = cp_recs[0]["metadata"]["commitpack_new_offset"]
    assert cp_recs[0]["text"][cp_off:].startswith("import os")

    b_delta_s2_uri = f"memory://{ns}/delta/stage2-32k"
    dt.run_tokenization_packing(
        cleaned_uri=b_clean_uri,
        shards_out_uri=b_delta_s2_uri,
        seq_len=32,
        shard_size_mb=1,
        shard_prefix="delta-569-stage2-part-",
        source_tag="commitpackft,official-docs-anneal",
        fim_mode="ast",
        fim_rate=0.5,
        allow_fallback=True,
        target_token_count=0,
    )
    m_s2 = dt.publish_delta_shards_atomic(b_delta_s2_uri, s2_uri, stage_name="stage2-32k")
    assert m_s2["shards"][0]["sha256"] == baseline_shas["stage2-32k"]
    assert m_s2["shards"][1]["name"] == "delta-569-stage2-part-00000"

    b_delta_s3_uri = f"memory://{ns}/delta/stage3-64k"
    dt.run_tokenization_packing(
        cleaned_uri=b_clean_uri,
        shards_out_uri=b_delta_s3_uri,
        seq_len=64,
        shard_size_mb=1,
        shard_prefix="delta-569-stage3-part-",
        source_tag="commitpackft,official-docs-anneal",
        fim_mode="ast",
        fim_rate=0.5,
        allow_fallback=True,
        target_token_count=0,
    )
    m_s3 = dt.publish_delta_shards_atomic(b_delta_s3_uri, s3_uri, stage_name="stage3-64k")
    assert m_s3["shards"][0]["sha256"] == baseline_shas["stage3-64k"]
    assert m_s3["shards"][1]["name"] == "delta-569-stage3-part-00000"

    # 5. Bounded-cache streaming smoke verification across all three merged stages
    for st_uri, seq_len, expected_delta in (
        (s1_uri, 16, "delta-569-stage1-part-00000"),
        (s2_uri, 32, "delta-569-stage2-part-00000"),
        (s3_uri, 64, "delta-569-stage3-part-00000"),
    ):
        summary = verify_merged_stage_shards(
            st_uri,
            seq_len=seq_len,
            batch_size=1,
            max_batches=2,
            max_cache_shards=2,
        )
        assert summary["batches_streamed"] >= 1
        assert summary["has_domains"] is True
        assert summary["zero_overlap_verified"] is True
        assert summary["delta_shards_verified"] == [expected_delta]
        assert "part-00000" in summary["verified_shards"]


def test_run_tokenization_packing_remote_memory_tokenizer_uri(tmp_path, monkeypatch):
    """Remote fsspec `--tokenizer` URIs (e.g. memory://, s3://) are materialized locally and cleaned up."""
    import subprocess
    import uuid
    import fsspec
    from src.data.tokenize import M12_VOCAB_SIZE

    mem = fsspec.filesystem("memory")
    ns = f"remote_tok_{uuid.uuid4().hex}"
    tok_uri = f"memory://{ns}/tok/tokenizer.json"
    tok_payload = json.dumps({"special_tokens": [], "merges": ["a b"] * (M12_VOCAB_SIZE - 256)})
    mem.makedirs(f"{ns}/tok", exist_ok=True)
    with mem.open(f"{ns}/tok/tokenizer.json", "wb") as f:
        f.write(tok_payload.encode("utf-8"))

    fake_bin = tmp_path / "gorgon-tokenize"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)

    captured_tok_paths: list[Path] = []

    def _fake_run(cmd, *args, **kwargs):
        tok_idx = cmd.index("--tokenizer") + 1
        out_idx = cmd.index("--out") + 1
        local_tok = Path(cmd[tok_idx])
        captured_tok_paths.append(local_tok)
        assert not str(local_tok).startswith("memory://")
        assert local_tok.exists()
        assert local_tok.read_text(encoding="utf-8") == tok_payload

        out_dir = Path(cmd[out_idx])
        (out_dir / "part-00000.bin").write_bytes(b"\x01\x00" * 16)
        (out_dir / "part-00000.bounds").write_bytes(b"\x01" + b"\x00" * 15)
        (out_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "dtype": "uint16",
                    "tokenizer": "code",
                    "n_documents": 1,
                    "shards": [{"name": "part-00000", "n_tokens": 16, "n_sequences": 1}],
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    manifest = dt.run_tokenization_packing(
        docs=[{"text": "export const answer = 42;\n", "domain": "code", "is_code": True}],
        shards_out_uri=tmp_path / "out_shards",
        tokenizer_path=tok_uri,
        tokenize_bin=fake_bin,
        seq_len=16,
        shard_size_mb=1,
        fim_mode="off",
        fim_rate=0.0,
        allow_fallback=False,
        target_token_count=0,
    )
    assert manifest["n_tokens"] == 16
    assert len(captured_tok_paths) == 1
    # Materialized temporary tokenizer directory must be cleaned up on exit
    assert not captured_tok_paths[0].exists()
    assert not captured_tok_paths[0].parent.exists()


def test_publish_delta_shards_atomic_rejects_traversal_before_fs_access(tmp_path, monkeypatch):
    """`publish_delta_shards_atomic` rejects `../evil` shard names before any fs.exists/open outside delta_root."""
    # Place bait files outside delta_root so a late check would read them
    (tmp_path / "evil.bin").write_bytes(b"\x01\x00" * 16)
    (tmp_path / "evil.bounds").write_bytes(b"\x00" * 16)
    (tmp_path / "evil.domains").write_bytes(b"\x01" * 16)

    delta_dir = tmp_path / "delta"
    delta_dir.mkdir()
    (delta_dir / "manifest.json").write_text(
        json.dumps(
            {
                "dtype": "uint16",
                "n_tokens": 16,
                "shards": [{"name": "../evil", "n_tokens": 16}],
            }
        ),
        encoding="utf-8",
    )
    target_dir = tmp_path / "target"
    target_dir.mkdir()

    def _forbid_hash(*args, **kwargs):
        raise AssertionError("_hash_and_size_fsspec_file must not be called for traversal shard names")

    monkeypatch.setattr(dt, "_hash_and_size_fsspec_file", _forbid_hash)

    with pytest.raises(ValueError, match="shard_prefix"):
        dt.publish_delta_shards_atomic(delta_dir, target_dir, stage_name="stage1-8k")





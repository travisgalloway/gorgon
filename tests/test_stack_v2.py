"""Offline tests for the Stack v2 / Software Heritage reader (#193 Stage 1).

Everything here is driven with injected fixtures (a fake S3 client, an injected `rows`
iterable) -- no `boto3`, no `datasets`, no network. Mirrors `tests/test_download_sources.py`.
"""

from __future__ import annotations

import gzip
import io

import pytest

from src.data.corpus import Record
from src.data.stack_v2 import _row_to_record, download_contents, iter_stack_v2_ts


class _FakeBody:
    def __init__(self, data: bytes):
        self._buf = io.BytesIO(data)

    def read(self) -> bytes:
        return self._buf.read()


class _FakeS3Client:
    """Serves canned gzip blobs for `blob_id`s registered in `blobs`."""

    def __init__(self, blobs: dict):
        self.blobs = blobs
        self.calls = []

    def get_object(self, Bucket: str, Key: str):
        self.calls.append((Bucket, Key))
        blob_id = Key.split("/")[-1]
        return {"Body": _FakeBody(self.blobs[blob_id])}


def _gzip_blob(text: str) -> bytes:
    return gzip.compress(text.encode("utf-8"))


# --- download_contents (decode path, no boto3/network) -------------------------------
def test_download_contents_decodes_gzip_blob():
    src = "export const x: number = 1;\n"
    client = _FakeS3Client({"abc123": _gzip_blob(src)})
    out = download_contents("abc123", "utf-8", s3_client=client)
    assert out == src
    assert client.calls == [("softwareheritage", "content/abc123")]


def test_download_contents_respects_src_encoding():
    src = "const s = 'café';"
    blob = gzip.compress(src.encode("latin-1"))
    client = _FakeS3Client({"blob2": blob})
    out = download_contents("blob2", "latin-1", s3_client=client)
    assert out == src


def test_download_contents_no_compression():
    src = "const y = 2;"
    client = _FakeS3Client({"raw1": src.encode("utf-8")})
    out = download_contents("raw1", "utf-8", s3_client=client, compression="")
    assert out == src


# --- _row_to_record (metadata row -> common schema) -----------------------------------
def test_row_to_record_maps_fields():
    row = {
        "blob_id": "abc123",
        "path": "src/index.ts",
        "repo_name": "octocat/hello-world",
        "detected_licenses": ["MIT"],
    }
    rec = _row_to_record(row, "export const x = 1;")
    assert isinstance(rec, Record)
    assert rec.text == "export const x = 1;"
    assert rec.source == "stack-v2"
    assert rec.lang == "typescript"
    assert rec.license == "mit"
    assert rec.meta == {"is_code": True, "repo": "octocat/hello-world",
                        "blob_id": "abc123", "path": "src/index.ts"}


def test_row_to_record_handles_missing_license():
    row = {"blob_id": "b2", "path": "a.ts", "repo_name": "r"}
    rec = _row_to_record(row, "x")
    assert rec.license == ""


def test_row_to_record_handles_string_license_field():
    row = {"blob_id": "b3", "path": "a.ts", "repo_name": "r", "license": "Apache-2.0"}
    rec = _row_to_record(row, "x")
    assert rec.license == "apache-2.0"


# --- iter_stack_v2_ts(rows=...) -- injected iterable, no HF/S3 ------------------------
def _rows():
    return [
        {"blob_id": "mit1", "path": "a.ts", "repo_name": "r1",
         "detected_licenses": ["MIT"], "src_encoding": "utf-8"},
        {"blob_id": "gpl1", "path": "b.ts", "repo_name": "r2",
         "detected_licenses": ["GPL-3.0"], "src_encoding": "utf-8"},
        {"blob_id": "apache1", "path": "c.ts", "repo_name": "r3",
         "detected_licenses": ["Apache-2.0"], "src_encoding": "utf-8"},
    ]


def _client_for(rows) -> _FakeS3Client:
    return _FakeS3Client({r["blob_id"]: _gzip_blob(f"// {r['blob_id']}\n") for r in rows})


def test_iter_stack_v2_ts_gates_on_permissive_license():
    rows = _rows()
    client = _client_for(rows)
    out = list(iter_stack_v2_ts(rows=rows, s3_client=client))
    # GPL-3.0 is dropped; MIT and Apache-2.0 are kept.
    assert {r.meta["blob_id"] for r in out} == {"mit1", "apache1"}
    assert all(r.lang == "typescript" and r.source == "stack-v2" for r in out)


def test_iter_stack_v2_ts_respects_limit():
    rows = _rows()
    client = _client_for(rows)
    out = list(iter_stack_v2_ts(rows=rows, s3_client=client, limit=1))
    assert len(out) == 1
    assert out[0].meta["blob_id"] == "mit1"   # first permissive row seen


def test_iter_stack_v2_ts_defaults_src_encoding_to_utf8():
    row = {"blob_id": "noenc", "path": "d.ts", "repo_name": "r4", "detected_licenses": ["MIT"]}
    client = _FakeS3Client({"noenc": _gzip_blob("const z = 1;")})
    out = list(iter_stack_v2_ts(rows=[row], s3_client=client))
    assert len(out) == 1
    assert out[0].text == "const z = 1;"


def test_iter_stack_v2_ts_yields_nothing_for_empty_rows():
    assert list(iter_stack_v2_ts(rows=[], s3_client=_FakeS3Client({}))) == []


def test_iter_stack_v2_ts_rejects_a_non_typescript_config_with_the_default_lang():
    # config overridden but lang left at its "typescript" default would silently
    # mislabel every emitted Record — fail fast instead (#251 review comment).
    with pytest.raises(ValueError):
        list(iter_stack_v2_ts(rows=_rows(), s3_client=_client_for(_rows()), config="Python"))


def test_iter_stack_v2_ts_allows_a_non_typescript_config_when_lang_is_also_given():
    rows = _rows()
    client = _client_for(rows)
    out = list(iter_stack_v2_ts(rows=rows, s3_client=client, config="Python", lang="python"))
    assert all(r.lang == "python" for r in out)


def test_iter_stack_v2_multilang_supports_all_eight_languages():
    from src.data.corpus_registry import STACK_V2_LANGUAGES
    from src.data.stack_v2 import iter_stack_v2_multilang

    expected_langs = {"typescript", "python", "rust", "go", "java", "cpp", "sql", "bash"}
    assert {lang for _, lang in STACK_V2_LANGUAGES} == expected_langs

    rows_by_cfg = {}
    blobs = {}
    for cfg, lang in STACK_V2_LANGUAGES:
        bid = f"blob_{lang}"
        rows_by_cfg[cfg] = [
            {"blob_id": bid, "path": f"a.{lang}", "repo_name": f"r/{lang}",
             "detected_licenses": ["MIT"], "src_encoding": "utf-8"},
        ]
        blobs[bid] = _gzip_blob(f"// {lang} source\n")

    client = _FakeS3Client(blobs)
    records = list(iter_stack_v2_multilang(rows_by_config=rows_by_cfg, s3_client=client))
    assert {r.lang for r in records} == expected_langs
    assert len(records) == 8


def test_datatrove_swh_blob_uses_unified_authenticated_client(monkeypatch):
    from src.data import datatrove_pipeline, stack_v2

    fake_client = _FakeS3Client({"b99": _gzip_blob("export const ok = true;\n")})
    resolver_calls = 0

    def _counting_resolver():
        nonlocal resolver_calls
        resolver_calls += 1
        return fake_client

    monkeypatch.setattr(stack_v2, "resolve_swh_s3", _counting_resolver)
    text1 = datatrove_pipeline._download_swh_blob("b99")
    text2 = datatrove_pipeline._download_swh_blob("b99")
    assert text1 == "export const ok = true;\n"
    assert text2 == "export const ok = true;\n"
    assert resolver_calls == 1, "resolve_swh_s3 client should be cached across rows"
    assert fake_client.calls == [("softwareheritage", "content/b99"), ("softwareheritage", "content/b99")]

    # Without credentials or injected client, must fail explicitly (never silent anon s3fs).
    monkeypatch.setattr(stack_v2, "resolve_swh_s3", lambda: None)
    with pytest.raises(RuntimeError, match="AWS credentials"):
        datatrove_pipeline._download_swh_blob("b99")


def test_resolve_swh_s3_isolates_aws_from_r2_env(monkeypatch):
    import sys
    import types
    from src.data import stack_v2

    monkeypatch.setenv("R2_ACCESS_KEY_ID", "r2-key")
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "r2-secret")
    monkeypatch.setenv("R2_ENDPOINT_URL_S3", "https://r2.r2.cloudflarestorage.com")
    monkeypatch.setenv("R2_DEFAULT_REGION", "auto")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "aws-swh-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws-swh-secret")
    monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)
    monkeypatch.delenv("AWS_ENDPOINT_URL_S3", raising=False)

    calls = []

    def _fake_client(service, **kwargs):
        calls.append((service, kwargs))
        return ("swh-client", kwargs)

    monkeypatch.setitem(sys.modules, "boto3", types.SimpleNamespace(client=_fake_client))
    client = stack_v2.resolve_swh_s3()
    assert client[0] == "swh-client"
    assert calls == [
        (
            "s3",
            {
                "aws_access_key_id": "aws-swh-key",
                "aws_secret_access_key": "aws-swh-secret",
                "region_name": "us-east-1",
                "endpoint_url": "https://s3.amazonaws.com",
            },
        )
    ]


def test_iter_stack_v3_all_langs_filters_permissive_and_preserves_arbitrary_langs():
    from src.data.corpus_registry import DOMAIN_IDS, domain_id_for
    from src.data.stack_v2 import iter_stack_v3_all_langs

    fixture_rows = [
        {"content": "const std = @import(\"std\");\npub fn main() void {}\n", "lang": "Zig", "detected_licenses": ["MIT"], "repo_name": "ziglang/ex", "path": "src/main.zig"},
        {"content": "defmodule Foo do\n  def bar, do: :ok\nend\n", "language": "Elixir", "detected_licenses": ["Apache-2.0"], "repo_name": "elixir/ex", "path": "lib/foo.ex"},
        {"content": "module Main where\nmain :: IO ()\nmain = putStrLn \"hi\"\n", "programming_language": "Haskell", "detected_licenses": ["BSD-3-Clause"], "repo_name": "hs/ex", "path": "Main.hs"},
        {"content": "export const add = (a: number, b: number) => a + b;\n", "lang": "TypeScript", "detected_licenses": ["MIT", "Apache-2.0"], "repo_name": "ts/ex", "path": "index.ts"},
        {"content": "def f(x: int) -> int:\n    return x + 1\n", "lang": "Python", "detected_licenses": ["ISC"], "repo_name": "py/ex", "path": "app.py"},
        # Must be dropped: GPL, AGPL, mixed copyleft, unknown, empty licenses
        {"content": "fn bad_gpl() {}\n", "lang": "Rust", "detected_licenses": ["GPL-3.0"]},
        {"content": "fn bad_mixed() {}\n", "lang": "Rust", "detected_licenses": ["MIT", "GPL-3.0"]},
        {"content": "fn bad_unknown() {}\n", "lang": "OCaml", "detected_licenses": ["unknown"]},
        {"content": "fn bad_empty() {}\n", "lang": "OCaml", "detected_licenses": []},
        {"content": "fn bad_empty_fallback() {}\n", "lang": "OCaml", "detected_licenses": [], "license": "MIT"},
        {"content": "fn bad_conflict() {}\n", "lang": "OCaml", "detected_licenses": ["MIT"], "license": "GPL-3.0"},
        {"content": "fn bad_missing() {}\n", "lang": "OCaml"},
    ]

    recs = list(iter_stack_v3_all_langs(rows=fixture_rows))
    assert [r.lang for r in recs] == ["zig", "elixir", "haskell", "typescript", "python"]
    assert all(r.source == "stack-v3-train" for r in recs)
    assert all(r.meta["is_code"] is True for r in recs)
    assert all(domain_id_for(r.lang, is_code=r.meta["is_code"]) == DOMAIN_IDS["code"] for r in recs)

    # Limit enforcement
    limited = list(iter_stack_v3_all_langs(rows=fixture_rows, limit=2))
    assert len(limited) == 2 and [r.lang for r in limited] == ["zig", "elixir"]


def test_iter_skillmd_permissive_filters_by_repo_license():
    from src.data.stack_v2 import iter_skillmd_permissive

    fixture_rows = [
        {"content": "# TypeScript Strict Mode Skill\nAlways enable strict null checks.\n", "repo_license": "MIT", "repo_name": "org/ts-skill", "path": "SKILL.md"},
        {"content": "# Cargo Workspace Skill\nRun cargo nextest across members.\n", "repository_license": "Apache-2.0", "repo_name": "org/rust-skill", "path": "SKILL.md"},
        {"content": "# GPL Skill\nShould be dropped.\n", "repo_license": "GPL-3.0", "repo_name": "org/gpl-skill"},
        {"content": "# Unknown License Skill\nShould be dropped.\n", "repo_license": "unknown", "repo_name": "org/unk-skill"},
        {"content": "# Unlicensed Skill\nShould be dropped.\n", "repo_name": "org/no-lic-skill"},
    ]

    recs = list(iter_skillmd_permissive(rows=fixture_rows))
    assert len(recs) == 2
    assert [r.license for r in recs] == ["mit", "apache-2.0"]
    assert all(r.source == "skillmd-138k" for r in recs)
    assert all(r.meta["domain"] == "code_docs" and r.meta["slice"] == "anneal_code" for r in recs)
    assert all(r.meta["is_code"] is False for r in recs)

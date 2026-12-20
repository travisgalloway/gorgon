"""Stage 1: stream permissively-licensed TypeScript from Stack v2 / Software Heritage (#193).

The Stack v2 (``bigcode/the-stack-v2-dedup``) HF dataset carries METADATA rows only — no
file content, by design (bigcode cannot redistribute the raw code). Content lives in
**Software Heritage**'s public S3 bucket, keyed by ``blob_id``, and must be fetched +
gzip-decompressed + decoded separately — the recipe on the dataset card
(https://huggingface.co/datasets/bigcode/the-stack-v2). ``resolve_swh_s3()`` +
``download_contents()`` implement that recipe; ``iter_stack_v2_ts`` composes it with the
HF metadata stream (or an injected ``rows`` iterable for offline tests / CI) into the
common ``Record`` schema, gated by the same permissive-license rule the rest of the
corpus pipeline uses (``filters.license_ok``).

ABOVE THE SEAM — no ``mlx``/``torch``. ``boto3`` (the ``stack-v2`` extra) and ``datasets``
(the ``data`` extra) are imported LAZILY inside functions, so importing this module — and
the ``--from-jsonl`` offline path in ``scripts/build_ts_clean_corpus.py`` — never requires
either dependency to be installed (guarded by ``tests/test_import_guard.py``).
"""

from __future__ import annotations

import gzip
import os
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

from .corpus import Record
from .corpus_registry import STACK_V2_LANGUAGES, assert_dataset_allowed
from .filters import is_permissive, license_ok, normalize_license

#: The public Software Heritage content bucket (unauthenticated reads are NOT possible —
#: SWH requires a signed request even for public objects, hence real AWS creds below).
SWH_BUCKET = "softwareheritage"


def resolve_swh_s3():
    """Return a boto3 S3 client for the Software Heritage bucket, or ``None`` if ``boto3``
    isn't installed or no AWS credentials are configured (graceful-skip idiom, mirrors
    ``src.lsp.tsc.resolve_tsc``: callers check for ``None`` and skip Stage 1 cleanly rather
    than crashing on a missing optional dependency / missing creds).

    Explicitly passes ``AWS_*`` credentials, region, and endpoint so Software Heritage S3
    always targets AWS S3 even when Cloudflare ``R2_*`` variables are configured.
    """
    try:
        import boto3
    except ImportError:
        return None
    access_key = os.environ.get("AWS_ACCESS_KEY_ID")
    secret_key = os.environ.get("AWS_SECRET_ACCESS_KEY")
    if not (access_key and secret_key):
        return None
    try:
        return boto3.client(
            "s3",
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            region_name=os.environ.get("AWS_DEFAULT_REGION") or "us-east-1",
            endpoint_url=os.environ.get("AWS_ENDPOINT_URL_S3") or "https://s3.amazonaws.com",
        )
    except Exception:
        return None


def download_contents(blob_id: str, src_encoding: str, *, s3_client,
                       compression: str = ".gz") -> str:
    """Fetch ``s3://softwareheritage/content/{blob_id}``, gzip-decompress the body
    (``compression``), and decode it with ``src_encoding`` — the bigcode Stack v2
    dataset-card recipe. ``s3_client`` is injected (a real ``boto3`` client, or a fake
    object whose ``get_object`` returns ``{"Body": <readable>}``) so the decompress/decode
    path is unit-testable with a synthetic gzip blob and no network access.
    """
    key = f"content/{blob_id}"
    obj = s3_client.get_object(Bucket=SWH_BUCKET, Key=key)
    body = obj["Body"].read()
    if compression == ".gz":
        body = gzip.decompress(body)
    elif compression not in (None, ""):
        raise ValueError(f"unsupported compression: {compression!r}")
    return body.decode(src_encoding)


def _row_to_record(row: Dict[str, Any], content: str, *, lang: str = "typescript") -> Record:
    """Map an HF Stack v2 metadata row + its resolved content to the common corpus schema.

    ``detected_licenses`` on Stack v2 is a list (a file can carry more than one detected
    license); we keep the first entry as the record's license — good enough for the
    permissive-only gate downstream, which only needs to know the file is *unambiguously*
    permissive to keep it.

    ``lang`` is keyword-only with the TypeScript default this module was written for: the
    corpus is multilingual since #198, so a caller passing a non-TypeScript ``config=`` must
    be able to tag the records correctly (#251) — but existing callers stay unchanged."""
    licenses = row.get("detected_licenses") or row.get("license") or []
    if isinstance(licenses, str):
        license_value = licenses
    elif licenses:
        license_value = licenses[0]
    else:
        license_value = ""
    return Record(
        text=content,
        source="stack-v2",
        lang=lang,
        license=normalize_license(license_value),
        meta={
            "is_code": True,
            "repo": row.get("repo_name"),
            "blob_id": row.get("blob_id"),
            "path": row.get("path"),
        },
    )


def iter_stack_v2_ts(*, limit: int = -1, streaming: bool = True, s3_client=None,
                      dataset: str = "bigcode/the-stack-v2-dedup", config: str = "TypeScript",
                      lang: str = "typescript",
                      rows: Optional[Iterable[Dict[str, Any]]] = None) -> Iterator[Record]:
    """Stream permissively-licensed ``Record``s from one Stack v2 language config.

    Despite the ``_ts`` name (its original TypeScript-only scope), ``config`` (the HF
    language config, e.g. ``"Python"``) and ``lang`` (the tag stamped onto emitted
    ``Record``s, see #251's rescope to multilingual Essential-Web + Stack-v2) make this
    multilingual — the defaults (``config="TypeScript"``, ``lang="typescript"``) just
    keep the historical TypeScript behavior for callers that pass neither.

    Resolves each metadata row's file content from Software Heritage via ``s3_client``
    (defaulting to ``resolve_swh_s3()`` when not given) and applies the corpus's
    permissive-license gate (``filters.license_ok``).

    When ``rows`` is given, it is iterated directly instead of streaming from HF — this is
    the **offline-test / CI path**: no ``datasets`` and no HF network access, so a caller
    can exercise the whole content-resolution + license-gate logic against a handful of
    fixture dicts (still needs an ``s3_client`` for content, real or fake). When ``rows``
    is omitted, ``datasets.load_dataset(dataset, config, split="train",
    streaming=streaming)`` supplies the metadata rows and a resolvable ``s3_client`` (real
    creds) is required.

    Raises ``ValueError`` when ``config`` is overridden to a non-TypeScript language but
    ``lang`` is left at its ``"typescript"`` default — that combination would silently
    mislabel every emitted ``Record`` with the wrong language tag.
    """
    if config != "TypeScript" and lang == "typescript":
        raise ValueError(
            f"config={config!r} but lang is still the \"typescript\" default — pass "
            f"lang= explicitly (e.g. lang={config.lower()!r}) so records aren't mislabeled")

    assert_dataset_allowed(dataset)

    if rows is None:
        from datasets import load_dataset

        rows = load_dataset(dataset, config, split="train", streaming=streaming)
        if s3_client is None:
            s3_client = resolve_swh_s3()
        if s3_client is None:
            raise RuntimeError(
                "no Software Heritage S3 client resolvable — set AWS_ACCESS_KEY_ID / "
                "AWS_SECRET_ACCESS_KEY (and install the `stack-v2` extra), or pass "
                "s3_client=/rows= explicitly for offline use")

    n = 0
    for row in rows:
        if limit >= 0 and n >= limit:
            break
        content = download_contents(row["blob_id"], row.get("src_encoding") or "utf-8",
                                     s3_client=s3_client)
        record = _row_to_record(row, content, lang=lang)
        if not license_ok(record):
            continue
        n += 1
        yield record


def iter_stack_v2_multilang(
    *,
    languages: Sequence[Tuple[str, str]] = STACK_V2_LANGUAGES,
    limit_per_lang: int = -1,
    streaming: bool = True,
    s3_client=None,
    dataset: str = "bigcode/the-stack-v2-dedup",
    rows_by_config: Optional[Mapping[str, Iterable[Dict[str, Any]]]] = None,
) -> Iterator[Record]:
    """Stream permissively-licensed ``Record``s across all configured Stack-v2 languages (#469).

    Defaults to the 8-language 2026 coding set: TypeScript (anchor), Python, Rust, Go,
    Java, C++, SQL, and Bash. Uses the same authenticated SWH S3 client path across all
    languages and supports ``rows_by_config`` for offline fixture tests.
    """
    assert_dataset_allowed(dataset)
    if rows_by_config is None and s3_client is None:
        s3_client = resolve_swh_s3()
        if s3_client is None:
            raise RuntimeError(
                "no Software Heritage S3 client resolvable — set AWS_ACCESS_KEY_ID / "
                "AWS_SECRET_ACCESS_KEY (and install the `stack-v2` extra), or pass "
                "s3_client=/rows_by_config= explicitly for offline use"
            )
    for config_name, lang_tag in languages:
        lang_rows = rows_by_config.get(config_name) if rows_by_config is not None else None
        if rows_by_config is not None and lang_rows is None:
            continue
        yield from iter_stack_v2_ts(
            limit=limit_per_lang,
            streaming=streaming,
            s3_client=s3_client,
            dataset=dataset,
            config=config_name,
            lang=lang_tag,
            rows=lang_rows,
        )


def _extract_permissive_license(
    row: Mapping[str, Any],
    *,
    keys: Tuple[str, ...] = ("detected_licenses", "license", "repo_license"),
) -> Optional[str]:
    """Return a normalized permissive license from ``row``, or ``None`` if absent/non-permissive.

    For list-valued fields (e.g. ``detected_licenses``), requires at least one non-empty
    license entry and requires **all** non-empty entries to be permissive (rejecting
    copyleft, unknown, or empty license metadata). An explicit empty list/set on
    ``detected_licenses`` does not fall back to secondary keys, and any conflicting
    non-permissive entry across ``keys`` rejects the row.
    """
    chosen: Optional[str] = None
    for key in keys:
        if key not in row:
            continue
        val = row.get(key)
        if val is None:
            continue
        if isinstance(val, str):
            if not val.strip():
                continue
            norm = normalize_license(val)
            if not is_permissive(norm):
                return None
            if chosen is None:
                chosen = norm
        elif isinstance(val, (list, tuple, set)):
            cleaned = [normalize_license(str(item)) for item in val if str(item or "").strip()]
            if not cleaned:
                if key == "detected_licenses":
                    return None
                continue
            if not all(is_permissive(item) for item in cleaned):
                return None
            if chosen is None:
                chosen = cleaned[0]
        else:
            return None
    return chosen


def iter_stack_v3_all_langs(
    *,
    limit: int = -1,
    streaming: bool = True,
    dataset: str = "HuggingFaceCode/stack-v3-train",
    split: str = "train",
    rows: Optional[Iterable[Dict[str, Any]]] = None,
) -> Iterator[Record]:
    """Stream full-dataset, all-language permissive-filtered code from Stack v3 (#494).

    Unlike legacy Stack v2, there is NO 8-language restriction and no SWH S3 fetch step:
    rows carry inline ``content``/``text`` and ``detected_licenses``. Every arbitrary
    language tag (Zig, Elixir, Haskell, TypeScript, Python, etc.) is preserved verbatim
    (lowercased) with ``meta["is_code"] = True`` and ``meta["domain"] = "code"``.
    Rows with copyleft, unknown, or missing licenses are dropped.
    """
    assert_dataset_allowed(dataset)

    if rows is None:
        from datasets import load_dataset

        rows = load_dataset(dataset, split=split, streaming=streaming)

    n = 0
    for row in rows:
        if limit >= 0 and n >= limit:
            break
        text = row.get("content") or row.get("text") or ""
        if not isinstance(text, str) or not text.strip():
            continue
        lic = _extract_permissive_license(row, keys=("detected_licenses", "license", "repo_license"))
        if lic is None:
            continue
        raw_lang = row.get("lang") or row.get("language") or row.get("programming_language") or "code"
        lang_tag = str(raw_lang).strip().lower() or "code"
        n += 1
        yield Record(
            text=text,
            source="stack-v3-train",
            lang=lang_tag,
            license=lic,
            meta={
                "is_code": True,
                "domain": "code",
                "slice": "filtered_repo_code",
                "dataset": dataset,
                "repo": row.get("repo_name") or row.get("repo"),
                "path": row.get("path"),
                "detected_licenses": row.get("detected_licenses"),
            },
        )


def iter_skillmd_permissive(
    *,
    limit: int = -1,
    streaming: bool = True,
    dataset: str = "FayeZC/SkillMD-138K",
    split: str = "train",
    rows: Optional[Iterable[Dict[str, Any]]] = None,
) -> Iterator[Record]:
    """Stream permissive-repo-licensed SKILL.md documents from ``FayeZC/SkillMD-138K`` (#494).

    Although the dataset compilation is CC-BY-4.0, individual SKILL.md files inherit their
    source repository's license. This loader strictly filters each row by permissive
    repository license (``repo_license`` / ``repository_license`` / ``license`` /
    ``detected_licenses``) and drops copyleft, unknown, or unlicensed rows.
    """
    assert_dataset_allowed(dataset)

    if rows is None:
        from datasets import load_dataset

        rows = load_dataset(dataset, split=split, streaming=streaming)

    n = 0
    for row in rows:
        if limit >= 0 and n >= limit:
            break
        text = row.get("content") or row.get("text") or row.get("markdown") or row.get("body") or ""
        if not isinstance(text, str) or not text.strip():
            continue
        lic = _extract_permissive_license(
            row,
            keys=("repo_license", "repository_license", "license", "detected_licenses"),
        )
        if lic is None:
            continue
        lang_tag = str(row.get("lang") or row.get("language") or "markdown").strip().lower() or "markdown"
        n += 1
        yield Record(
            text=text,
            source="skillmd-138k",
            lang=lang_tag,
            license=lic,
            meta={
                "is_code": False,
                "domain": "code_docs",
                "slice": "anneal_code",
                "dataset": dataset,
                "repo": row.get("repo_name") or row.get("repo"),
                "path": row.get("path") or row.get("file_path"),
            },
        )

"""Portable SFT & DPO delta-569 materializer, atomic R2 publisher, and loader verifier (#571).

Materializes clean-license human-authored post-training corpora added in #569:
  - SFT (`oasst2`, `aya_dataset`, `taco_sft`) -> `s3://gorgon-training/data/sft/delta-569/`
  - DPO (`oasst2`, `helpsteer2`; `Anthropic/hh-rlhf` hard-excluded) -> `s3://gorgon-training/data/dpo/delta-569/`

Each delta tree is published atomically via `r2_sync.upload_dir` (payload files first,
`tokenized/manifest.json`, and root `manifest.json` strictly last):

    <out_uri>/
        cleaned/records.jsonl               # post-#498 canary-decontaminated rows
        tokenized/{instruct|dpo}.jsonl      # Qwen ChatML response-masked uint16-validated rows
        tokenized/manifest.json             # sft_corpus-compatible manifest copy
        manifest.json                       # root commit manifest (uploaded strictly last)

ABOVE THE SEAM — no `mlx`/`torch`/`bitsandbytes`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Iterable, List, Optional, Sequence

import numpy as np

from . import chat_template, dpo_sources, instruct_sft, r2_sync, sft_corpus, sft_sources
from .corpus_registry import assert_dataset_allowed
from .dedup import Decontaminator, default_canary_decontaminator, messages_contaminated
from .dpo_loader import DPOLoader
from .download import _normalize_doc
from .sft_data import _messages_of
from .sft_loader import SFTLoader
from .tokenize import M12_VOCAB_SIZE

DELTA_ID = "delta-569"
CHAT_TEMPLATE_NAME = "qwen-chatml"

DEFAULT_SFT_SOURCES = ("oasst2", "aya_dataset", "taco_sft")
DEFAULT_DPO_SOURCES = ("oasst2", "helpsteer2")
DEFAULT_SFT_OUT_URI = "s3://gorgon-training/data/sft/delta-569"
DEFAULT_DPO_OUT_URI = "s3://gorgon-training/data/dpo/delta-569"
DEFAULT_TOKENIZER_URI = "s3://gorgon-training/tokenizer/tokenizer.json"

_UINT16_CEILING = 65536


def _is_remote_uri(uri: str | Path) -> bool:
    return isinstance(uri, str) and "://" in uri


def _resolve_tokenizer_uri(
    tokenizer: str,
    tokenizer_uri: Optional[str],
    byte_fallback: bool,
) -> Optional[str]:
    if byte_fallback:
        return None
    if tokenizer_uri is not None:
        return tokenizer_uri
    if tokenizer == "m12":
        return DEFAULT_TOKENIZER_URI
    return None


def _extract_dpo_text(field: object) -> str:
    """Extract assistant response text from either a message list or a plain string."""
    if isinstance(field, str):
        return _normalize_doc(field)
    if isinstance(field, (list, tuple)):
        for m in reversed(field):
            if isinstance(m, dict) and m.get("role") == "assistant":
                return _normalize_doc(m.get("content") or "")
    return ""


def _extract_dpo_triple(rec: dict) -> tuple[str, str, str]:
    prompt = _normalize_doc(rec.get("prompt") or "")
    chosen = _extract_dpo_text(rec.get("chosen"))
    rejected = _extract_dpo_text(rec.get("rejected"))
    return prompt, chosen, rejected


def build_chat_dpo_record(
    prompt: str,
    chosen: str,
    rejected: str,
    tokenizer,
    *,
    max_seq_len: Optional[int] = 8192,
    vocab_size: Optional[int] = None,
) -> Optional[dict]:
    """Render a `(prompt, chosen, rejected)` preference triple under Qwen ChatML with response masks."""
    if not prompt or not chosen or not rejected:
        return None
    eff_vocab = vocab_size if vocab_size is not None else instruct_sft._effective_vocab_size(tokenizer)
    c_msgs = [{"role": "user", "content": prompt}, {"role": "assistant", "content": chosen}]
    r_msgs = [{"role": "user", "content": prompt}, {"role": "assistant", "content": rejected}]
    c_rec = instruct_sft._record_from_messages(c_msgs, tokenizer, max_seq_len, eff_vocab)
    r_rec = instruct_sft._record_from_messages(r_msgs, tokenizer, max_seq_len, eff_vocab)
    if c_rec is None or r_rec is None:
        return None
    return {
        "chosen_input_ids": c_rec["input_ids"],
        "chosen_target_ids": c_rec["target_ids"],
        "chosen_mask": c_rec["loss_mask"],
        "rejected_input_ids": r_rec["input_ids"],
        "rejected_target_ids": r_rec["target_ids"],
        "rejected_mask": r_rec["loss_mask"],
    }


def _validate_sources(
    sources: Sequence[str],
    *,
    allowed_loaders: Optional[dict] = None,
    kind: str,
) -> None:
    if allowed_loaders is not None and not sources:
        raise ValueError(f"at least one {kind} source is required")
    for name in sources:
        assert_dataset_allowed(name)
        if allowed_loaders is not None and name not in allowed_loaders:
            raise ValueError(
                f"unknown {kind} source {name!r} (have {sorted(allowed_loaders)})"
            )


def _validate_row_provenance(
    rec: dict,
    *,
    selected_sources: set[str],
    source_licenses: dict[str, str],
    kind: str,
) -> tuple[str, str]:
    raw_src = rec.get("source")
    if not isinstance(raw_src, str) or not raw_src.strip():
        raise ValueError(f"{kind} row missing required 'source' metadata")
    src = raw_src.strip()
    assert_dataset_allowed(src)
    if src not in selected_sources:
        raise ValueError(
            f"{kind} row source {src!r} is not in requested sources {sorted(selected_sources)}"
        )
    registry_lic = source_licenses.get(src)
    if not registry_lic:
        raise ValueError(f"missing authoritative license for {kind} source {src!r}")
    if "license" in rec and rec["license"] is not None:
        raw_lic = rec["license"]
        if not isinstance(raw_lic, str) or not raw_lic.strip():
            raise ValueError(
                f"{kind} row for source {src!r} has invalid license metadata {raw_lic!r}"
            )
        if raw_lic.strip().lower() != registry_lic.lower():
            raise ValueError(
                f"{kind} row license {raw_lic!r} does not match authoritative "
                f"license {registry_lic!r} for source {src!r}"
            )
    return src, registry_lic


def _check_uint16_bounds(ids: Sequence[int], vocab_size: Optional[int], label: str) -> None:
    if not ids:
        return
    lo, hi = min(ids), max(ids)
    if lo < 0:
        raise ValueError(f"{label}: negative token id {lo}")
    if vocab_size is not None and hi >= vocab_size:
        raise ValueError(f"{label}: token id {hi} >= vocab_size {vocab_size}")
    if hi >= _UINT16_CEILING:
        raise ValueError(f"{label}: token id {hi} exceeds uint16 ceiling {_UINT16_CEILING - 1}")


def _publish_staged_tree(stage_dir: Path, out_uri: str | Path) -> List[str]:
    if _is_remote_uri(out_uri):
        return r2_sync.upload_dir(stage_dir, str(out_uri))

    dst_root = Path(out_uri)
    all_files = sorted(
        (p for p in stage_dir.rglob("*") if p.is_file()),
        key=lambda p: p.relative_to(stage_dir).as_posix(),
    )
    payloads: list[Path] = []
    nested_manifests: list[Path] = []
    root_manifests: list[Path] = []
    for p in all_files:
        rel = p.relative_to(stage_dir).as_posix()
        if rel == "manifest.json":
            root_manifests.append(p)
        elif p.name == "manifest.json":
            nested_manifests.append(p)
        else:
            payloads.append(p)

    written: list[str] = []
    for src_path in [*payloads, *nested_manifests, *root_manifests]:
        rel = src_path.relative_to(stage_dir)
        dst_path = dst_root / rel
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{dst_path.name}.",
            suffix=".tmp",
            dir=dst_path.parent,
        )
        tmp_path = Path(tmp_name)
        try:
            os.close(fd)
            shutil.copyfile(src_path, tmp_path)
            os.replace(tmp_path, dst_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        written.append(str(dst_path))
    return written


def materialize_sft_delta(
    out_uri: str | Path,
    *,
    sources: Sequence[str] = DEFAULT_SFT_SOURCES,
    rows: Optional[Iterable[dict]] = None,
    tokenizer: str = "m12",
    tokenizer_uri: Optional[str] = None,
    byte_fallback: bool = False,
    seq_len: int = 8192,
    max_seq_len: int = 8192,
    max_per_source: Optional[int] = None,
    decontaminator: Optional[Decontaminator] = None,
    enforce_canaries: bool = True,
    delta_id: str = DELTA_ID,
) -> dict[str, Any]:
    """Materialize, canary-decontaminate, uint16-tokenize, and atomically publish SFT delta-569."""
    _validate_sources(
        sources,
        allowed_loaders=sft_sources._LOADERS,
        kind="SFT",
    )
    selected_sources = set(sources)

    resolved_uri = _resolve_tokenizer_uri(tokenizer, tokenizer_uri, byte_fallback)
    tok = instruct_sft._load_tokenizer(tokenizer, resolved_uri, byte_fallback)
    vocab_size = instruct_sft._effective_vocab_size(tok)
    if vocab_size is None or vocab_size <= 0:
        raise ValueError(f"invalid tokenizer vocab_size: {vocab_size!r}")
    if tokenizer == "m12" and not byte_fallback and vocab_size > M12_VOCAB_SIZE:
        raise ValueError(
            f"M12 tokenizer vocab_size {vocab_size} exceeds ceiling {M12_VOCAB_SIZE}"
        )
    if vocab_size > _UINT16_CEILING:
        raise ValueError(
            f"SFT delta-569 requires uint16-packable vocab <= {_UINT16_CEILING}, got {vocab_size}"
        )

    active_decon = decontaminator
    if active_decon is None and enforce_canaries:
        active_decon = default_canary_decontaminator()

    row_stream = (
        rows if rows is not None
        else sft_sources.iter_clean_sft(sources, max_per_source=max_per_source)
    )

    with tempfile.TemporaryDirectory(prefix="gorgon-sft-delta-") as tmp_dir:
        stage_dir = Path(tmp_dir)
        cleaned_path = stage_dir / "cleaned" / "records.jsonl"
        tok_dir = stage_dir / "tokenized"
        tokenized_path = tok_dir / "instruct.jsonl"
        cleaned_path.parent.mkdir(parents=True, exist_ok=True)
        tok_dir.mkdir(parents=True, exist_ok=True)

        # Pass 1: stream cleaned rows to disk (bounded memory) with #498 canary decontamination.
        n_decontam_dropped = 0
        with open(cleaned_path, "w", encoding="utf-8", newline="\n") as cf:
            for rec in row_stream:
                src, lic = _validate_row_provenance(
                    rec,
                    selected_sources=selected_sources,
                    source_licenses=sft_sources.SOURCE_LICENSES,
                    kind="SFT",
                )
                messages = _messages_of(rec)
                if not messages or messages[-1]["role"] != "assistant":
                    continue
                if active_decon is not None and messages_contaminated(messages, active_decon):
                    n_decontam_dropped += 1
                    continue
                cleaned_row = {"messages": messages, "source": src, "license": lic}
                cf.write(json.dumps(cleaned_row) + "\n")

        # Pass 2: stream cleaned JSONL -> Qwen ChatML response-masked uint16-validated JSONL.
        n_records = 0
        n_skipped = 0
        n_tokens = 0
        source_counts: dict[str, int] = {}
        licenses: dict[str, str] = {}
        with (
            open(cleaned_path, "r", encoding="utf-8") as cf,
            open(tokenized_path, "w", encoding="utf-8", newline="\n") as tf,
        ):
            for line in cf:
                if not line.strip():
                    continue
                row = json.loads(line)
                out = instruct_sft._record_from_messages(
                    row["messages"], tok, max_seq_len, vocab_size
                )
                if out is None:
                    n_skipped += 1
                    continue
                _check_uint16_bounds(out["input_ids"], vocab_size, "sft.input_ids")
                _check_uint16_bounds(out["target_ids"], vocab_size, "sft.target_ids")
                tf.write(json.dumps(out) + "\n")
                n_records += 1
                n_tokens += len(out["input_ids"])
                src = row["source"]
                source_counts[src] = source_counts.get(src, 0) + 1
                licenses.setdefault(src, row.get("license", "unknown"))

        if n_records == 0:
            raise ValueError(
                f"refusing to publish empty SFT delta corpus (n_records=0, "
                f"n_skipped={n_skipped}, n_decontam_dropped={n_decontam_dropped}) "
                f"to {out_uri}"
            )

        manifest: dict[str, Any] = {
            "kind": "sft",
            "delta_id": delta_id,
            "tokenizer": tokenizer,
            "tokenizer_uri": resolved_uri if not byte_fallback else None,
            "model_id": getattr(tok, "name_or_path", None) if not byte_fallback else None,
            "byte_fallback": byte_fallback,
            "vocab_size": int(vocab_size),
            "token_dtype": "uint16",
            "template": CHAT_TEMPLATE_NAME,
            "chat_eos": chat_template.CHAT_EOS,
            "seq_len": int(seq_len),
            "max_seq_len": int(max_seq_len),
            "enforce_canaries": bool(active_decon is not None),
            "n_decontam_dropped": n_decontam_dropped,
            "zero_canary_overlap": bool(active_decon is not None),
            "n_records": n_records,
            "n_skipped": n_skipped,
            "n_tokens": n_tokens,
            "sources": source_counts,
            "licenses": licenses,
            "files": {
                "cleaned/records.jsonl": {
                    "bytes": cleaned_path.stat().st_size,
                    "sha256": r2_sync.sha256_file(cleaned_path),
                },
                "tokenized/instruct.jsonl": {
                    "bytes": tokenized_path.stat().st_size,
                    "sha256": r2_sync.sha256_file(tokenized_path),
                },
            },
        }
        manifest_text = json.dumps(manifest, indent=2) + "\n"
        (tok_dir / "manifest.json").write_text(manifest_text, encoding="utf-8")
        (stage_dir / "manifest.json").write_text(manifest_text, encoding="utf-8")

        _publish_staged_tree(stage_dir, out_uri)
        return manifest


def materialize_dpo_delta(
    out_uri: str | Path,
    *,
    sources: Sequence[str] = DEFAULT_DPO_SOURCES,
    rows: Optional[Iterable[dict]] = None,
    tokenizer: str = "m12",
    tokenizer_uri: Optional[str] = None,
    byte_fallback: bool = False,
    seq_len: int = 8192,
    max_seq_len: int = 8192,
    max_per_source: Optional[int] = None,
    decontaminator: Optional[Decontaminator] = None,
    enforce_canaries: bool = True,
    delta_id: str = DELTA_ID,
) -> dict[str, Any]:
    """Materialize, canary-decontaminate, uint16-tokenize, and atomically publish DPO delta-569."""
    _validate_sources(
        sources,
        allowed_loaders=dpo_sources._LOADERS,
        kind="DPO",
    )
    selected_sources = set(sources)

    resolved_uri = _resolve_tokenizer_uri(tokenizer, tokenizer_uri, byte_fallback)
    tok = instruct_sft._load_tokenizer(tokenizer, resolved_uri, byte_fallback)
    vocab_size = instruct_sft._effective_vocab_size(tok)
    if vocab_size is None or vocab_size <= 0:
        raise ValueError(f"invalid tokenizer vocab_size: {vocab_size!r}")
    if tokenizer == "m12" and not byte_fallback and vocab_size > M12_VOCAB_SIZE:
        raise ValueError(
            f"M12 tokenizer vocab_size {vocab_size} exceeds ceiling {M12_VOCAB_SIZE}"
        )
    if vocab_size > _UINT16_CEILING:
        raise ValueError(
            f"DPO delta-569 requires uint16-packable vocab <= {_UINT16_CEILING}, got {vocab_size}"
        )

    active_decon = decontaminator
    if active_decon is None and enforce_canaries:
        active_decon = default_canary_decontaminator()

    row_stream = (
        rows if rows is not None
        else dpo_sources.iter_clean_dpo(sources, max_per_source=max_per_source)
    )

    with tempfile.TemporaryDirectory(prefix="gorgon-dpo-delta-") as tmp_dir:
        stage_dir = Path(tmp_dir)
        cleaned_path = stage_dir / "cleaned" / "records.jsonl"
        tok_dir = stage_dir / "tokenized"
        tokenized_path = tok_dir / "dpo.jsonl"
        cleaned_path.parent.mkdir(parents=True, exist_ok=True)
        tok_dir.mkdir(parents=True, exist_ok=True)

        # Pass 1: stream cleaned preference rows with #498 canary decontamination across all sides.
        n_decontam_dropped = 0
        with open(cleaned_path, "w", encoding="utf-8", newline="\n") as cf:
            for rec in row_stream:
                src, lic = _validate_row_provenance(
                    rec,
                    selected_sources=selected_sources,
                    source_licenses=dpo_sources.SOURCE_LICENSES,
                    kind="DPO",
                )
                prompt, chosen, rejected = _extract_dpo_triple(rec)
                if not prompt or not chosen or not rejected:
                    continue
                if active_decon is not None and (
                    active_decon.contaminated(prompt)
                    or active_decon.contaminated(chosen)
                    or active_decon.contaminated(rejected)
                ):
                    n_decontam_dropped += 1
                    continue
                cleaned_row = {
                    "prompt": prompt,
                    "chosen": chosen,
                    "rejected": rejected,
                    "source": src,
                    "license": lic,
                }
                cf.write(json.dumps(cleaned_row) + "\n")

        # Pass 2: stream cleaned JSONL -> Qwen ChatML response-masked uint16-validated DPO JSONL.
        n_records = 0
        n_skipped = 0
        n_tokens_chosen = 0
        n_tokens_rejected = 0
        source_counts: dict[str, int] = {}
        licenses: dict[str, str] = {}
        with (
            open(cleaned_path, "r", encoding="utf-8") as cf,
            open(tokenized_path, "w", encoding="utf-8", newline="\n") as tf,
        ):
            for line in cf:
                if not line.strip():
                    continue
                row = json.loads(line)
                out = build_chat_dpo_record(
                    row["prompt"],
                    row["chosen"],
                    row["rejected"],
                    tok,
                    max_seq_len=max_seq_len,
                    vocab_size=vocab_size,
                )
                if out is None:
                    n_skipped += 1
                    continue
                _check_uint16_bounds(out["chosen_input_ids"], vocab_size, "dpo.chosen_input_ids")
                _check_uint16_bounds(out["chosen_target_ids"], vocab_size, "dpo.chosen_target_ids")
                _check_uint16_bounds(out["rejected_input_ids"], vocab_size, "dpo.rejected_input_ids")
                _check_uint16_bounds(out["rejected_target_ids"], vocab_size, "dpo.rejected_target_ids")
                tf.write(json.dumps(out) + "\n")
                n_records += 1
                n_tokens_chosen += len(out["chosen_input_ids"])
                n_tokens_rejected += len(out["rejected_input_ids"])
                src = row["source"]
                source_counts[src] = source_counts.get(src, 0) + 1
                licenses.setdefault(src, row.get("license", "unknown"))

        if n_records == 0:
            raise ValueError(
                f"refusing to publish empty DPO delta corpus (n_records=0, "
                f"n_skipped={n_skipped}, n_decontam_dropped={n_decontam_dropped}) "
                f"to {out_uri}"
            )

        manifest: dict[str, Any] = {
            "kind": "dpo",
            "delta_id": delta_id,
            "tokenizer": tokenizer,
            "tokenizer_uri": resolved_uri if not byte_fallback else None,
            "model_id": getattr(tok, "name_or_path", None) if not byte_fallback else None,
            "byte_fallback": byte_fallback,
            "vocab_size": int(vocab_size),
            "token_dtype": "uint16",
            "template": CHAT_TEMPLATE_NAME,
            "chat_eos": chat_template.CHAT_EOS,
            "seq_len": int(seq_len),
            "max_seq_len": int(max_seq_len),
            "enforce_canaries": bool(active_decon is not None),
            "n_decontam_dropped": n_decontam_dropped,
            "zero_canary_overlap": bool(active_decon is not None),
            "n_records": n_records,
            "n_skipped": n_skipped,
            "n_tokens_chosen": n_tokens_chosen,
            "n_tokens_rejected": n_tokens_rejected,
            "sources": source_counts,
            "licenses": licenses,
            "files": {
                "cleaned/records.jsonl": {
                    "bytes": cleaned_path.stat().st_size,
                    "sha256": r2_sync.sha256_file(cleaned_path),
                },
                "tokenized/dpo.jsonl": {
                    "bytes": tokenized_path.stat().st_size,
                    "sha256": r2_sync.sha256_file(tokenized_path),
                },
            },
        }
        manifest_text = json.dumps(manifest, indent=2) + "\n"
        (tok_dir / "manifest.json").write_text(manifest_text, encoding="utf-8")
        (stage_dir / "manifest.json").write_text(manifest_text, encoding="utf-8")

        _publish_staged_tree(stage_dir, out_uri)
        return manifest


def _validate_delta_manifest_and_files(
    local_root: Path,
    *,
    expected_kind: str,
    payload_relpath: str,
    expected_vocab_size: Optional[int],
) -> dict[str, Any]:
    mf_path = local_root / "manifest.json"
    if not mf_path.is_file():
        raise ValueError(f"missing manifest.json under {local_root}")
    try:
        manifest = json.loads(mf_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"malformed manifest.json at {mf_path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError(f"manifest.json at {mf_path} must be a JSON object")

    if manifest.get("kind") != expected_kind:
        raise ValueError(
            f"{mf_path}: expected kind={expected_kind!r}, got {manifest.get('kind')!r}"
        )
    sft_corpus.validate_manifest(mf_path, manifest)

    token_dtype = manifest.get("token_dtype")
    if token_dtype != "uint16":
        raise ValueError(f"{mf_path}: expected token_dtype='uint16', got {token_dtype!r}")

    vocab_size = manifest.get("vocab_size")
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size <= 0:
        raise ValueError(f"{mf_path}: invalid vocab_size {vocab_size!r}")
    if vocab_size > _UINT16_CEILING:
        raise ValueError(f"{mf_path}: vocab_size {vocab_size} exceeds uint16 ceiling")
    if expected_vocab_size is not None and vocab_size != expected_vocab_size:
        raise ValueError(
            f"{mf_path}: vocab_size mismatch — expected {expected_vocab_size}, got {vocab_size}"
        )

    if manifest.get("enforce_canaries") is not True or manifest.get("zero_canary_overlap") is not True:
        raise ValueError(
            f"{mf_path}: manifest must record enforce_canaries=True and zero_canary_overlap=True"
        )

    n_records = manifest.get("n_records")
    if isinstance(n_records, bool) or not isinstance(n_records, int) or n_records <= 0:
        raise ValueError(f"{mf_path}: expected n_records > 0, got {n_records!r}")

    sources_map = manifest.get("sources")
    if isinstance(sources_map, dict):
        for src_name in sources_map:
            assert_dataset_allowed(str(src_name))

    tok_manifest_path = local_root / "tokenized" / "manifest.json"
    if not tok_manifest_path.is_file():
        raise ValueError(f"missing tokenized/manifest.json under {local_root}")
    try:
        tok_manifest = json.loads(tok_manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"malformed tokenized/manifest.json at {tok_manifest_path}: {exc}"
        ) from exc
    if not isinstance(tok_manifest, dict):
        raise ValueError(f"tokenized/manifest.json at {tok_manifest_path} must be a JSON object")
    sft_corpus.validate_manifest(tok_manifest_path, tok_manifest)
    invariant_keys = (
        "kind",
        "delta_id",
        "tokenizer",
        "vocab_size",
        "token_dtype",
        "template",
        "chat_eos",
        "n_records",
        "enforce_canaries",
        "zero_canary_overlap",
    )
    mismatched = [k for k in invariant_keys if tok_manifest.get(k) != manifest.get(k)]
    if mismatched:
        raise ValueError(
            f"{tok_manifest_path}: does not match root manifest.json on field(s) {mismatched}"
        )

    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValueError(f"{mf_path}: missing 'files' digest mapping")

    required_files = ("cleaned/records.jsonl", payload_relpath)
    for rel in required_files:
        meta = files.get(rel)
        if not isinstance(meta, dict) or not meta.get("sha256"):
            raise ValueError(f"{mf_path}: missing SHA-256 entry for {rel!r}")
        fpath = local_root / rel
        if not fpath.is_file():
            raise ValueError(f"{mf_path}: missing published file {rel!r}")
        actual_bytes = fpath.stat().st_size
        expected_bytes = meta.get("bytes")
        if expected_bytes is not None and actual_bytes != int(expected_bytes):
            raise ValueError(
                f"{rel}: byte size mismatch — expected {expected_bytes}, got {actual_bytes}"
            )
        actual_sha = r2_sync.sha256_file(fpath)
        if actual_sha != meta["sha256"]:
            raise ValueError(
                f"{rel}: SHA-256 mismatch — expected {meta['sha256']}, got {actual_sha}"
            )
    return manifest


def verify_sft_delta_uri(
    uri: str | Path,
    *,
    expected_vocab_size: Optional[int] = M12_VOCAB_SIZE,
    batch_size: int = 2,
    decontaminator: Optional[Decontaminator] = None,
) -> dict[str, Any]:
    """Smoke-verify a published SFT delta-569 URI via manifest, SHA-256, canaries, and `SFTLoader`."""
    remote = _is_remote_uri(uri)
    tmp_ctx = tempfile.TemporaryDirectory(prefix="gorgon-verify-sft-") if remote else None
    try:
        if tmp_ctx is not None:
            local_root = Path(tmp_ctx.name)
            downloaded = r2_sync.download_dir(str(uri), local_root)
            if not downloaded:
                raise ValueError(f"no files found at SFT delta URI: {uri}")
        else:
            local_root = Path(uri)

        manifest = _validate_delta_manifest_and_files(
            local_root,
            expected_kind="sft",
            payload_relpath="tokenized/instruct.jsonl",
            expected_vocab_size=expected_vocab_size,
        )

        # Verify cleaned records have zero #498 canary overlap.
        active_decon = decontaminator or default_canary_decontaminator()
        cleaned_path = local_root / "cleaned" / "records.jsonl"
        with open(cleaned_path, "r", encoding="utf-8") as cf:
            for lineno, line in enumerate(cf, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"{cleaned_path}:{lineno}: malformed cleaned SFT record: {exc}"
                    ) from exc
                if not isinstance(row, dict):
                    raise ValueError(
                        f"{cleaned_path}:{lineno}: cleaned SFT record must be a JSON object"
                    )
                msgs = row.get("messages") or []
                if messages_contaminated(msgs, active_decon):
                    raise ValueError(
                        f"{cleaned_path}:{lineno}: canary overlap detected in published SFT corpus"
                    )

        # Verify SFTLoader batch streaming (per-record masks and token-ID bounds).
        tok_dir = local_root / "tokenized"
        vocab_size = int(manifest["vocab_size"])
        seq_len = int(manifest.get("seq_len", 8192))
        eff_batch = max(1, min(int(batch_size), int(manifest["n_records"])))
        loader = SFTLoader(
            tok_dir / "instruct.jsonl",
            seq_len=seq_len,
            batch_size=eff_batch,
            shuffle=False,
            drop_last=False,
            vocab_size=vocab_size,
        )
        if len(loader.records) != int(manifest["n_records"]):
            raise ValueError(
                f"{tok_dir / 'instruct.jsonl'}: record count mismatch — "
                f"manifest n_records={manifest['n_records']}, actual={len(loader.records)}"
            )
        n_batches = 0
        for inputs, targets, mask in loader.epoch():
            if inputs.shape != targets.shape or inputs.shape != mask.shape:
                raise ValueError(
                    f"SFTLoader batch shape mismatch: {inputs.shape}, {targets.shape}, {mask.shape}"
                )
            if np.any(mask.sum(axis=1) <= 0.0):
                raise ValueError(
                    "SFTLoader yielded a record with zero active loss_mask tokens"
                )
            if int(inputs.min()) < 0 or int(targets.min()) < 0:
                raise ValueError("SFTLoader yielded negative token IDs")
            if int(inputs.max()) >= vocab_size or int(targets.max()) >= vocab_size:
                raise ValueError(
                    f"SFTLoader yielded token ID >= vocab_size {vocab_size}"
                )
            n_batches += 1
        if n_batches == 0:
            raise ValueError(f"SFTLoader yielded 0 batches from {uri}")

        return {
            "kind": "sft",
            "uri": str(uri),
            "n_records": int(manifest["n_records"]),
            "n_batches_checked": n_batches,
            "vocab_size": vocab_size,
            "token_dtype": manifest["token_dtype"],
            "chat_eos": manifest["chat_eos"],
            "n_decontam_dropped": int(manifest.get("n_decontam_dropped", 0)),
            "verified_files": sorted(manifest["files"].keys()),
            "sources": dict(manifest.get("sources") or {}),
            "licenses": dict(manifest.get("licenses") or {}),
        }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def verify_dpo_delta_uri(
    uri: str | Path,
    *,
    expected_vocab_size: Optional[int] = M12_VOCAB_SIZE,
    batch_size: int = 2,
    decontaminator: Optional[Decontaminator] = None,
) -> dict[str, Any]:
    """Smoke-verify a published DPO delta-569 URI via manifest, SHA-256, canaries, and `DPOLoader`."""
    remote = _is_remote_uri(uri)
    tmp_ctx = tempfile.TemporaryDirectory(prefix="gorgon-verify-dpo-") if remote else None
    try:
        if tmp_ctx is not None:
            local_root = Path(tmp_ctx.name)
            downloaded = r2_sync.download_dir(str(uri), local_root)
            if not downloaded:
                raise ValueError(f"no files found at DPO delta URI: {uri}")
        else:
            local_root = Path(uri)

        manifest = _validate_delta_manifest_and_files(
            local_root,
            expected_kind="dpo",
            payload_relpath="tokenized/dpo.jsonl",
            expected_vocab_size=expected_vocab_size,
        )

        # Verify cleaned records have zero #498 canary overlap across prompt, chosen, rejected.
        active_decon = decontaminator or default_canary_decontaminator()
        cleaned_path = local_root / "cleaned" / "records.jsonl"
        with open(cleaned_path, "r", encoding="utf-8") as cf:
            for lineno, line in enumerate(cf, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"{cleaned_path}:{lineno}: malformed cleaned DPO record: {exc}"
                    ) from exc
                if not isinstance(row, dict):
                    raise ValueError(
                        f"{cleaned_path}:{lineno}: cleaned DPO record must be a JSON object"
                    )
                prompt, chosen, rejected = _extract_dpo_triple(row)
                if (
                    active_decon.contaminated(prompt)
                    or active_decon.contaminated(chosen)
                    or active_decon.contaminated(rejected)
                ):
                    raise ValueError(
                        f"{cleaned_path}:{lineno}: canary overlap detected in published DPO corpus"
                    )

        vocab_size = int(manifest["vocab_size"])
        seq_len = int(manifest.get("seq_len", 8192))
        eff_batch = max(1, min(int(batch_size), int(manifest["n_records"])))
        dpo_tok_path = local_root / "tokenized" / "dpo.jsonl"
        loader = DPOLoader(
            dpo_tok_path,
            seq_len=seq_len,
            batch_size=eff_batch,
            shuffle=False,
            drop_last=False,
            vocab_size=vocab_size,
        )
        if len(loader.records) != int(manifest["n_records"]):
            raise ValueError(
                f"{dpo_tok_path}: record count mismatch — "
                f"manifest n_records={manifest['n_records']}, actual={len(loader.records)}"
            )
        n_batches = 0
        for c_in, c_tgt, c_mask, r_in, r_tgt, r_mask in loader.epoch():
            if c_in.shape != c_tgt.shape or c_in.shape != c_mask.shape:
                raise ValueError(
                    f"DPOLoader chosen batch shape mismatch: {c_in.shape}, {c_tgt.shape}, {c_mask.shape}"
                )
            if r_in.shape != r_tgt.shape or r_in.shape != r_mask.shape:
                raise ValueError(
                    f"DPOLoader rejected batch shape mismatch: {r_in.shape}, {r_tgt.shape}, {r_mask.shape}"
                )
            if np.any(c_mask.sum(axis=1) <= 0.0) or np.any(r_mask.sum(axis=1) <= 0.0):
                raise ValueError(
                    "DPOLoader yielded a record with zero active response mask tokens"
                )
            for arr in (c_in, c_tgt, r_in, r_tgt):
                if int(arr.min()) < 0:
                    raise ValueError("DPOLoader yielded negative token IDs")
                if int(arr.max()) >= vocab_size:
                    raise ValueError(
                        f"DPOLoader yielded token ID >= vocab_size {vocab_size}"
                    )
            n_batches += 1
        if n_batches == 0:
            raise ValueError(f"DPOLoader yielded 0 batches from {uri}")

        return {
            "kind": "dpo",
            "uri": str(uri),
            "n_records": int(manifest["n_records"]),
            "n_batches_checked": n_batches,
            "vocab_size": vocab_size,
            "token_dtype": manifest["token_dtype"],
            "chat_eos": manifest["chat_eos"],
            "n_decontam_dropped": int(manifest.get("n_decontam_dropped", 0)),
            "verified_files": sorted(manifest["files"].keys()),
            "sources": dict(manifest.get("sources") or {}),
            "licenses": dict(manifest.get("licenses") or {}),
        }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--sft-sources",
        nargs="+",
        default=list(DEFAULT_SFT_SOURCES),
        help="clean-license SFT sources (default: oasst2 aya_dataset taco_sft)",
    )
    ap.add_argument(
        "--dpo-sources",
        nargs="+",
        default=list(DEFAULT_DPO_SOURCES),
        help="clean-license DPO sources (default: oasst2 helpsteer2)",
    )
    ap.add_argument("--sft-out", default=DEFAULT_SFT_OUT_URI, help="destination URI/path for SFT delta-569")
    ap.add_argument("--dpo-out", default=DEFAULT_DPO_OUT_URI, help="destination URI/path for DPO delta-569")
    ap.add_argument(
        "--tokenizer",
        choices=("m12", "qwen3", "qwen25", "olmo", "starcoder2"),
        default="m12",
    )
    ap.add_argument(
        "--tokenizer-uri",
        "--model-id",
        dest="tokenizer_uri",
        default=None,
        help="tokenizer URI or local path (default: s3://gorgon-training/tokenizer/tokenizer.json for m12)",
    )
    ap.add_argument("--byte-fallback", action="store_true", help="offline ByteTokenizer for smoke tests")
    ap.add_argument("--seq-len", type=int, default=8192)
    ap.add_argument("--max-seq-len", type=int, default=8192)
    ap.add_argument("--max-per-source", type=int, default=None)
    ap.add_argument("--skip-sft", action="store_true", help="skip SFT materialization/verification")
    ap.add_argument("--skip-dpo", action="store_true", help="skip DPO materialization/verification")
    ap.add_argument("--verify", action="store_true", help="run loader smoke verification after publishing")
    ap.add_argument("--verify-only", action="store_true", help="skip publishing and only verify existing URIs")
    ap.add_argument(
        "--expected-vocab-size",
        type=int,
        default=None,
        help="expected vocab_size for verification (default: 256 for --byte-fallback, 49152 for m12)",
    )
    ap.add_argument("--batch-size", type=int, default=2, help="batch size for loader smoke verification")
    args = ap.parse_args(argv)

    if args.skip_sft and args.skip_dpo:
        ap.error("cannot combine --skip-sft and --skip-dpo")

    expected_vocab = args.expected_vocab_size
    if expected_vocab is None:
        if args.byte_fallback:
            expected_vocab = 256
        elif args.tokenizer == "m12":
            expected_vocab = M12_VOCAB_SIZE

    if not args.verify_only:
        if not args.skip_sft:
            sft_mf = materialize_sft_delta(
                args.sft_out,
                sources=args.sft_sources,
                tokenizer=args.tokenizer,
                tokenizer_uri=args.tokenizer_uri,
                byte_fallback=args.byte_fallback,
                seq_len=args.seq_len,
                max_seq_len=args.max_seq_len,
                max_per_source=args.max_per_source,
            )
            print(
                f"sft delta-569: {sft_mf['n_records']} records "
                f"({sft_mf['n_decontam_dropped']} canary-dropped, "
                f"vocab={sft_mf['vocab_size']}, dtype={sft_mf['token_dtype']}, "
                f"sources={sft_mf['sources']}) -> {args.sft_out}"
            )
        if not args.skip_dpo:
            dpo_mf = materialize_dpo_delta(
                args.dpo_out,
                sources=args.dpo_sources,
                tokenizer=args.tokenizer,
                tokenizer_uri=args.tokenizer_uri,
                byte_fallback=args.byte_fallback,
                seq_len=args.seq_len,
                max_seq_len=args.max_seq_len,
                max_per_source=args.max_per_source,
            )
            print(
                f"dpo delta-569: {dpo_mf['n_records']} records "
                f"({dpo_mf['n_decontam_dropped']} canary-dropped, "
                f"vocab={dpo_mf['vocab_size']}, dtype={dpo_mf['token_dtype']}, "
                f"sources={dpo_mf['sources']}) -> {args.dpo_out}"
            )

    if args.verify or args.verify_only:
        if not args.skip_sft:
            sft_v = verify_sft_delta_uri(
                args.sft_out,
                expected_vocab_size=expected_vocab,
                batch_size=args.batch_size,
            )
            print(
                f"verified sft delta-569: {sft_v['n_records']} records, "
                f"{sft_v['n_batches_checked']} batches, vocab={sft_v['vocab_size']}, "
                f"chat_eos={sft_v['chat_eos']} <- {args.sft_out}"
            )
        if not args.skip_dpo:
            dpo_v = verify_dpo_delta_uri(
                args.dpo_out,
                expected_vocab_size=expected_vocab,
                batch_size=args.batch_size,
            )
            print(
                f"verified dpo delta-569: {dpo_v['n_records']} records, "
                f"{dpo_v['n_batches_checked']} batches, vocab={dpo_v['vocab_size']}, "
                f"chat_eos={dpo_v['chat_eos']} <- {args.dpo_out}"
            )


if __name__ == "__main__":
    main()

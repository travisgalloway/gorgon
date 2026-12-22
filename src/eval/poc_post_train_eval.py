"""Portable POC post-train diagnostic code evaluation orchestrator (#426).

Bridges ``scripts/eval_code_suite.py`` (cross-file symbol recall, long-context needle up
to 32k tokens, FIM prefix/suffix completion, and external multi-file dependency resolution)
into ``src/train/small_moe_run.py``'s Small-MoE acceptance gate with full provenance and
fail-closed gating.

This module stays strictly above the hardware seam (``src/model/interface.py``) and never
imports ``mlx``, ``torch``, or ``bitsandbytes``.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

from src.train.small_moe_run import (
    verify_recall_acceptance,
    verify_small_moe_acceptance,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

VALID_SUITES: Tuple[str, ...] = (
    "recall",
    "needle",
    "fim",
    "domain-bpb",
    "external",
    "tsc",
    "repo_recall",
    "adaptive_reasoning",
    "reasoning",
    "prose_recall",
    "moe_diag",
)
DEFAULT_DIAGNOSTIC_SUITES: Tuple[str, ...] = ("recall", "needle", "fim", "external")
DEFAULT_LOCAL_CONTEXT_LENS: Tuple[int, ...] = (512, 1024)
FULL_32K_CONTEXT_LENS: Tuple[int, ...] = (512, 1024, 4096, 16384, 32768)
DEFAULT_DEPTHS: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
VALID_BACKENDS: Tuple[str, ...] = ("auto", "mlx", "cuda")


def parse_csv_str(raw: str) -> Tuple[str, ...]:
    """Parse a comma-separated string into a tuple of stripped non-empty tokens."""
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def parse_csv_ints(raw: str) -> Tuple[int, ...]:
    """Parse a comma-separated list of integers."""
    items = parse_csv_str(raw)
    return tuple(int(v) for v in items)


def parse_csv_floats(raw: str) -> Tuple[float, ...]:
    """Parse a comma-separated list of floats."""
    items = parse_csv_str(raw)
    return tuple(float(v) for v in items)


@dataclass
class POCPostTrainEvalPlan:
    """Validated execution plan for the POC post-train diagnostic suite (#426)."""

    suites: Tuple[str, ...] = DEFAULT_DIAGNOSTIC_SUITES
    context_lens: Tuple[int, ...] = DEFAULT_LOCAL_CONTEXT_LENS
    depths: Tuple[float, ...] = DEFAULT_DEPTHS
    config_path: Optional[str] = None
    checkpoint_path: Optional[str] = None
    backend: str = "auto"
    stub_model: bool = False
    byte_tokenizer: bool = False
    tokenizer_json: Optional[str] = None
    limit: Optional[int] = None
    batch_size: int = 4
    seed: int = 0
    min_mrr: float = 0.15
    kill_pair: Tuple[str, str] = ("typescript", "math")
    kill_threshold: float = 0.90
    routing_report_path: Optional[str] = None
    suite_results_path: Optional[str] = None
    output_path: Optional[str] = None
    transcript_path: Optional[str] = None

    def validate(self) -> None:
        """Fail fast on invalid suites, context lengths, thresholds, or model/tokenizer config."""
        if not self.suites:
            raise ValueError("suites must be non-empty")
        unknown = [s for s in self.suites if s not in VALID_SUITES]
        if unknown:
            raise ValueError(f"unknown suite(s) {unknown}; valid suites: {list(VALID_SUITES)}")

        if not self.context_lens:
            raise ValueError("context_lens must be non-empty")
        bad_lens = [cl for cl in self.context_lens if not isinstance(cl, int) or isinstance(cl, bool) or cl <= 0]
        if bad_lens:
            raise ValueError(f"context_lens must all be positive integers, got {bad_lens}")

        if not self.depths:
            raise ValueError("depths must be non-empty")
        bad_depths = [
            d for d in self.depths
            if isinstance(d, bool) or not math.isfinite(d) or not (0.0 <= d <= 1.0)
        ]
        if bad_depths:
            raise ValueError(f"depths must be finite numbers in [0.0, 1.0], got {bad_depths}")

        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")
        if self.limit is not None and self.limit <= 0:
            raise ValueError(f"limit must be positive when set, got {self.limit}")
        if self.backend not in VALID_BACKENDS:
            raise ValueError(f"backend must be one of {VALID_BACKENDS}, got {self.backend!r}")
        if not (0.0 <= self.min_mrr <= 1.0):
            raise ValueError(f"min_mrr must be in [0.0, 1.0], got {self.min_mrr}")
        if not (0.0 < self.kill_threshold <= 1.0):
            raise ValueError(f"kill_threshold must be in (0.0, 1.0], got {self.kill_threshold}")

        if self.suite_results_path is None:
            if not self.stub_model and not self.config_path:
                raise ValueError(
                    "non-stub diagnostic run requires config_path (or pass suite_results_path / stub_model=True)"
                )
            if not self.stub_model and not self.checkpoint_path:
                raise ValueError(
                    "non-stub diagnostic run requires checkpoint_path (refusing untrained_init live evaluation)"
                )
            if not self.byte_tokenizer and not self.tokenizer_json:
                raise ValueError(
                    "diagnostic run requires tokenizer_json or byte_tokenizer=True"
                )

    def build_eval_code_suite_cmd(
        self,
        *,
        python_executable: str = sys.executable,
        script_path: str | Path = "scripts/eval_code_suite.py",
        suite_output_path: str | Path,
        transcript_path: Optional[str | Path] = None,
    ) -> List[str]:
        """Build the exact ``scripts/eval_code_suite.py`` subprocess command."""
        self.validate()
        cmd: List[str] = [
            str(python_executable),
            str(script_path),
            "--suites",
            ",".join(self.suites),
            "--context-lens",
            ",".join(str(cl) for cl in self.context_lens),
            "--depths",
            ",".join(str(d) for d in self.depths),
            "--batch-size",
            str(self.batch_size),
            "--seed",
            str(self.seed),
            "--output",
            str(suite_output_path),
        ]
        if self.stub_model:
            cmd.append("--stub-model")
        else:
            cmd.extend(["--config", str(self.config_path), "--backend", self.backend])
            if self.checkpoint_path:
                cmd.extend(["--checkpoint", str(self.checkpoint_path)])

        if self.byte_tokenizer:
            cmd.append("--byte-tokenizer")
        elif self.tokenizer_json:
            cmd.extend(["--tokenizer-json", str(self.tokenizer_json)])

        if self.limit is not None:
            cmd.extend(["--limit", str(self.limit)])

        effective_transcript = transcript_path or self.transcript_path
        if effective_transcript:
            cmd.extend(["--transcript", str(effective_transcript)])

        return cmd


def extract_recall_metrics(suite_results: Dict[str, Any]) -> Dict[str, Any]:
    """Extract normalized cross-file recall metrics from an ``eval_code_suite.py`` output."""
    if not isinstance(suite_results, dict):
        return {
            "mrr": None,
            "rank_top1_rate": None,
            "ce": None,
            "token_accuracy": None,
            "exact_match_rate": None,
            "n_instances": 0,
            "n_tokens": 0,
            "by_bucket": {},
        }

    summaries = suite_results.get("summaries")
    recall_summary = summaries.get("recall") if isinstance(summaries, dict) else None
    if isinstance(recall_summary, dict):
        overall = recall_summary.get("overall") if isinstance(recall_summary.get("overall"), dict) else recall_summary
        by_bucket = recall_summary.get("by_bucket") if isinstance(recall_summary.get("by_bucket"), dict) else {}
    else:
        overall = suite_results.get("overall") if isinstance(suite_results.get("overall"), dict) else suite_results
        by_bucket = {}

    def _pick(*keys: str) -> Any:
        for key in keys:
            if key in overall and overall[key] is not None:
                return overall[key]
        return None

    return {
        "mrr": _pick("mrr"),
        "rank_top1_rate": _pick("rank_top1_rate", "rank_top1", "top1"),
        "ce": _pick("ce", "ce_nats"),
        "token_accuracy": _pick("token_accuracy"),
        "exact_match_rate": _pick("exact_match_rate"),
        "n_instances": overall.get("n_instances", 0),
        "n_tokens": overall.get("n_tokens", 0),
        "by_bucket": by_bucket,
    }


def extract_routing_payload(routing_report: Optional[Dict[str, Any]]) -> Optional[Any]:
    """Normalize a routing specialization report JSON for ``verify_routing_specialization``."""
    if routing_report is None or not isinstance(routing_report, dict):
        return None
    if "by_pair" in routing_report:
        return routing_report
    spec_rep = routing_report.get("specialization_report")
    if isinstance(spec_rep, dict) and "by_pair" in spec_rep:
        return spec_rep
    hists = routing_report.get("histograms")
    if isinstance(hists, dict) and hists:
        return hists
    if routing_report and all(isinstance(v, list) for v in routing_report.values()):
        return routing_report
    return None


def _extract_suite_model_info(suite_results: Dict[str, Any]) -> Dict[str, Any]:
    """Extract normalized model metadata dict from ``eval_code_suite.py`` output."""
    if not isinstance(suite_results, dict):
        return {}
    cfg = suite_results.get("config")
    model_info = cfg.get("model") if isinstance(cfg, dict) else None
    if isinstance(model_info, dict) and model_info:
        return model_info
    top_model = suite_results.get("model")
    if isinstance(top_model, dict):
        return top_model
    return {}


def _check_artifact_provenance_match(
    suite_results: Dict[str, Any],
    routing_report: Optional[Dict[str, Any]],
) -> Optional[str]:
    """Return a BLIND mismatch explanation if recall and routing artifacts describe different models."""
    if not isinstance(routing_report, dict):
        return None

    model_info = _extract_suite_model_info(suite_results)
    suite_cfg_raw = model_info.get("config")
    suite_ckpt_raw = model_info.get("checkpoint")

    model_spec = routing_report.get("model_spec")
    if not isinstance(model_spec, dict):
        model_spec = {}
    routing_cfg_raw = model_spec.get("config_path") or routing_report.get("config")
    routing_ckpt_raw = model_spec.get("checkpoint") or routing_report.get("checkpoint")

    if isinstance(suite_cfg_raw, str) and suite_cfg_raw.strip() and isinstance(routing_cfg_raw, str) and routing_cfg_raw.strip():
        suite_cfg_name = Path(suite_cfg_raw).name
        routing_cfg_name = Path(routing_cfg_raw).name
        if suite_cfg_name != routing_cfg_name:
            return (
                f"BLIND: provenance mismatch between recall config ({suite_cfg_name}) "
                f"and routing report config ({routing_cfg_name})."
            )

    if isinstance(suite_ckpt_raw, str) and suite_ckpt_raw.strip() and isinstance(routing_ckpt_raw, str) and routing_ckpt_raw.strip():
        if suite_ckpt_raw.strip() != routing_ckpt_raw.strip():
            try:
                same_resolved = Path(suite_ckpt_raw).resolve() == Path(routing_ckpt_raw).resolve()
            except OSError:
                same_resolved = False
            if not same_resolved:
                return (
                    f"BLIND: provenance mismatch between recall checkpoint ({suite_ckpt_raw}) "
                    f"and routing report checkpoint ({routing_ckpt_raw})."
                )

    return None


def infer_provenance_kind(
    suite_results: Dict[str, Any],
    *,
    stub_model: bool = False,
) -> str:
    """Classify provenance as ``stub_offline``, ``trained_checkpoint``, or ``untrained_init``."""
    if stub_model:
        return "stub_offline"
    model_info = _extract_suite_model_info(suite_results)
    if model_info:
        kind = str(model_info.get("kind") or "").lower()
        if "stub" in kind:
            return "stub_offline"
        ckpt = model_info.get("checkpoint")
        if isinstance(ckpt, str) and ckpt.strip():
            return "trained_checkpoint"
    return "untrained_init"


def evaluate_poc_post_train_gate(
    suite_results: Dict[str, Any],
    routing_report: Optional[Dict[str, Any]] = None,
    *,
    min_mrr: float = 0.15,
    kill_pair: Tuple[str, str] = ("typescript", "math"),
    kill_threshold: float = 0.90,
    provenance_kind: Optional[str] = None,
) -> Dict[str, Any]:
    """Bridge ``eval_code_suite.py`` output and routing report into the Small-MoE acceptance gate."""
    resolved_provenance = provenance_kind or infer_provenance_kind(suite_results)
    routing_payload = extract_routing_payload(routing_report)
    mismatch_msg = (
        _check_artifact_provenance_match(suite_results, routing_report)
        if routing_payload is not None
        else None
    )

    if routing_payload is not None and mismatch_msg is None:
        acceptance = verify_small_moe_acceptance(
            routing_payload,
            suite_results,
            kill_pair=kill_pair,
            kill_threshold=kill_threshold,
            min_mrr=min_mrr,
            provenance_kind=resolved_provenance,
        )
    else:
        recall_check = verify_recall_acceptance(
            suite_results,
            min_mrr=min_mrr,
            provenance_kind=resolved_provenance,
        )
        pair_key = "|".join(sorted(kill_pair))
        routing_msg = (
            mismatch_msg
            if mismatch_msg is not None
            else "BLIND: no routing specialization report provided (--routing-report)."
        )
        routing_check = {
            "status": "BLIND",
            "passed": False,
            "specializing": None,
            "kill_triggered": None,
            "pair": pair_key,
            "overlap": None,
            "message": routing_msg,
        }
        acceptance = {
            "issue": 222,
            "milestone": "M12 (MHM-P4)",
            "run": "Small-model full run (50–70B tokens)",
            "accepted": False,
            "routing_check": routing_check,
            "recall_check": recall_check,
            "summary": (
                f"ACCEPTANCE {mismatch_msg}"
                if mismatch_msg is not None
                else f"ACCEPTANCE FAILED: routing={routing_check['status']}, recall={recall_check['status']}."
            ),
        }
        if mismatch_msg is not None:
            acceptance["provenance_mismatch"] = mismatch_msg

    acceptance["provenance_kind"] = resolved_provenance
    return acceptance


def _resolve_existing_file(raw_path: str, repo_root: Path = REPO_ROOT) -> Optional[Path]:
    """Resolve a path relative to CWD or repo_root and return it only if it is a regular file."""
    if not raw_path or not raw_path.strip():
        return None
    cand = Path(raw_path)
    if cand.is_file():
        return cand
    if not cand.is_absolute():
        alt = repo_root / cand
        if alt.is_file():
            return alt
    return None


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file in streaming 1 MiB chunks."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


_SAFETENSORS_DTYPE_BYTES: Dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}
_EXPECTED_SMALL_MOE_CONFIG: Dict[str, int] = {
    "d_model": 768,
    "n_layers": 56,
    "moe_every": 3,
    "n_experts": 8,
    "top_k": 2,
    "vocab_size": 49152,
}
_MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024


def _is_valid_sha256_hex(value: Any) -> bool:
    """Return True if value is a 64-character hexadecimal SHA-256 digest string."""
    if not isinstance(value, str):
        return False
    stripped = value.strip()
    return len(stripped) == 64 and all(ch in "0123456789abcdefABCDEF" for ch in stripped)


def _validate_small_moe_config_file(path: Path) -> bool:
    """Validate that a YAML file defines the expected 685M Small-MoE architecture."""
    try:
        parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return False
    if not isinstance(parsed, dict):
        return False
    for key, expected in _EXPECTED_SMALL_MOE_CONFIG.items():
        actual = parsed.get(key)
        if isinstance(actual, bool) or actual != expected:
            return False
    return True


def _validate_safetensors_file(path: Path) -> bool:
    """Validate safetensors binary header, tensor metadata, and byte-range integrity."""
    if path.suffix != ".safetensors":
        return False
    try:
        file_size = path.stat().st_size
        if file_size < 8:
            return False
        with path.open("rb") as fh:
            header_len_raw = fh.read(8)
            if len(header_len_raw) != 8:
                return False
            (header_len,) = struct.unpack("<Q", header_len_raw)
            if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES:
                return False
            if 8 + header_len > file_size:
                return False
            header_bytes = fh.read(header_len)
            if len(header_bytes) != header_len:
                return False
        header = json.loads(header_bytes.decode("utf-8"))
    except (OSError, struct.error, UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return False

    if not isinstance(header, dict):
        return False

    data_len = file_size - 8 - header_len
    n_tensors = 0
    for key, meta in header.items():
        if key == "__metadata__":
            if not isinstance(meta, dict):
                return False
            continue
        if not isinstance(meta, dict):
            return False
        dtype = meta.get("dtype")
        shape = meta.get("shape")
        offsets = meta.get("data_offsets")
        if dtype not in _SAFETENSORS_DTYPE_BYTES:
            return False
        if not isinstance(shape, list) or any(
            isinstance(dim, bool) or not isinstance(dim, int) or dim < 0 for dim in shape
        ):
            return False
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(isinstance(o, bool) or not isinstance(o, int) for o in offsets)
        ):
            return False
        start, end = offsets
        expected_bytes = math.prod(shape) * _SAFETENSORS_DTYPE_BYTES[dtype]
        if start < 0 or end < start or end > data_len or (end - start) != expected_bytes:
            return False
        n_tensors += 1

    return n_tensors > 0


def _verify_full_scale_poc_artifacts(
    model_info: Dict[str, Any],
    *,
    repo_root: Path = REPO_ROOT,
) -> Tuple[bool, Optional[str], Optional[str]]:
    """Verify that a real, valid 685M Small-MoE checkpoint and config exist on disk.

    Returns ``(is_verified_full_scale, config_sha256, checkpoint_sha256)``.
    Validates the Small-MoE YAML config contents, safetensors binary header/tensor
    integrity, and requires an expected ``checkpoint_sha256`` artifact identity in
    ``model_info`` matching the on-disk checkpoint digest before clearing
    ``hardware_pending``.
    """
    cfg_str = str(model_info.get("config") or "").strip()
    ckpt_str = str(model_info.get("checkpoint") or "").strip()
    kind_str = str(model_info.get("kind") or "").lower()

    cfg_path = _resolve_existing_file(cfg_str, repo_root=repo_root)
    ckpt_path = _resolve_existing_file(ckpt_str, repo_root=repo_root)
    cfg_sha = _sha256_file(cfg_path) if cfg_path is not None else None
    ckpt_sha = (
        _sha256_file(ckpt_path)
        if ckpt_path is not None and ckpt_path.stat().st_size > 0
        else None
    )

    if not ckpt_str or "stub" in kind_str:
        return False, cfg_sha, ckpt_sha
    if Path(cfg_str).name != "code-small-moe.yaml":
        return False, cfg_sha, ckpt_sha
    if cfg_path is None or ckpt_path is None or cfg_sha is None or ckpt_sha is None:
        return False, cfg_sha, ckpt_sha
    if not _validate_small_moe_config_file(cfg_path):
        return False, cfg_sha, ckpt_sha
    if not _validate_safetensors_file(ckpt_path):
        return False, cfg_sha, ckpt_sha

    recorded_sha = model_info.get("checkpoint_sha256")
    if not _is_valid_sha256_hex(recorded_sha) or recorded_sha.strip().lower() != ckpt_sha:
        return False, cfg_sha, ckpt_sha

    return True, cfg_sha, ckpt_sha


def _is_full_scale_poc_checkpoint(
    model_info: Dict[str, Any],
    *,
    repo_root: Path = REPO_ROOT,
) -> bool:
    """Return True only when a real trained checkpoint and 685M Small-MoE config exist on disk."""
    verified, _, _ = _verify_full_scale_poc_artifacts(model_info, repo_root=repo_root)
    return verified


def build_poc_post_train_report(
    plan: POCPostTrainEvalPlan,
    suite_results: Dict[str, Any],
    *,
    routing_report: Optional[Dict[str, Any]] = None,
    command: Optional[str] = None,
    provenance_kind: Optional[str] = None,
    notes: Optional[Sequence[str]] = None,
    repo_root: Path = REPO_ROOT,
) -> Dict[str, Any]:
    """Assemble the canonical ``results/poc_post_train_eval.json`` report with full provenance."""
    plan.validate()
    resolved_provenance = provenance_kind or infer_provenance_kind(
        suite_results, stub_model=plan.stub_model
    )
    acceptance = evaluate_poc_post_train_gate(
        suite_results,
        routing_report=routing_report,
        min_mrr=plan.min_mrr,
        kill_pair=plan.kill_pair,
        kill_threshold=plan.kill_threshold,
        provenance_kind=resolved_provenance,
    )

    suite_cfg = suite_results.get("config") if isinstance(suite_results, dict) else {}
    model_info = _extract_suite_model_info(suite_results)
    tok_info = suite_cfg.get("tokenizer") if isinstance(suite_cfg, dict) else {}
    if not isinstance(tok_info, dict):
        tok_info = {}

    full_scale_poc, config_sha256, checkpoint_sha256 = _verify_full_scale_poc_artifacts(
        model_info, repo_root=repo_root
    )
    hardware_pending = not full_scale_poc

    recall_status = acceptance["recall_check"]["status"]
    routing_status = acceptance["routing_check"]["status"]
    if resolved_provenance == "stub_offline" or recall_status == "STUB_ONLY":
        gate_status = "STUB_ONLY"
    elif recall_status in ("UNTRAINED_INIT", "UNVERIFIED_PROVENANCE"):
        gate_status = recall_status
    elif acceptance["accepted"]:
        if hardware_pending:
            acceptance["accepted"] = False
            gate_status = "HARDWARE_PENDING"
            acceptance["summary"] = (
                "ACCEPTANCE HARDWARE_PENDING: recall and routing checks passed, "
                "but 685M Small-MoE checkpoint/config artifacts are not verified on disk."
            )
        else:
            gate_status = "PASSED"
    elif recall_status == "BLIND" or routing_status == "BLIND":
        gate_status = "BLIND"
    else:
        gate_status = "FAILED"

    sources = suite_results.get("sources") if isinstance(suite_results, dict) else {}
    needle_src = sources.get("needle") if isinstance(sources, dict) else {}
    if not isinstance(needle_src, dict):
        needle_src = {}

    provenance = {
        "command": command,
        "checkpoint": model_info.get("checkpoint") or plan.checkpoint_path,
        "checkpoint_sha256": checkpoint_sha256,
        "config": model_info.get("config") or plan.config_path,
        "config_sha256": config_sha256,
        "artifacts_verified_on_disk": full_scale_poc,
        "backend": model_info.get("kind") or ("stub" if plan.stub_model else plan.backend),
        "tokenizer": tok_info if tok_info else (
            {"kind": "byte", "vocab_size": 256}
            if plan.byte_tokenizer
            else {"kind": "swift", "tokenizer_json": plan.tokenizer_json}
        ),
        "seed": suite_cfg.get("seed", plan.seed) if isinstance(suite_cfg, dict) else plan.seed,
        "suites": list(suite_cfg.get("suites")) if (plan.suite_results_path and isinstance(suite_cfg, dict) and suite_cfg.get("suites")) else list(plan.suites),
        "context_lens": list(needle_src.get("context_lens")) if (plan.suite_results_path and needle_src.get("context_lens")) else list(plan.context_lens),
        "depths": list(needle_src.get("depths")) if (plan.suite_results_path and needle_src.get("depths")) else list(plan.depths),
        "limit": suite_cfg.get("limit") if (plan.suite_results_path and isinstance(suite_cfg, dict) and "limit" in suite_cfg) else plan.limit,
        "batch_size": suite_cfg.get("batch_size", plan.batch_size) if (plan.suite_results_path and isinstance(suite_cfg, dict)) else plan.batch_size,
        "routing_report_path": plan.routing_report_path,
        "suite_results_path": plan.suite_results_path,
    }

    report_notes = list(notes) if notes else []
    if hardware_pending:
        report_notes.append(
            "Full 685M post-trained Small-MoE (config/code-small-moe.yaml) sign-off is "
            "hardware_pending: no trained 685M post-trained checkpoint is checked into local disk."
        )

    if hardware_pending:
        signoff_status = "hardware_pending"
    elif acceptance["accepted"]:
        signoff_status = "verified"
    else:
        signoff_status = gate_status.lower()

    return {
        "issue": 426,
        "provenance_kind": resolved_provenance,
        "gate_status": gate_status,
        "accepted": bool(acceptance["accepted"]),
        "hardware_pending": hardware_pending,
        "poc_685m_signoff_status": signoff_status,
        "provenance": provenance,
        "recall_metrics": extract_recall_metrics(suite_results),
        "summaries": suite_results.get("summaries", {}) if isinstance(suite_results, dict) else {},
        "suites_skipped": suite_results.get("suites_skipped", {}) if isinstance(suite_results, dict) else {},
        "n_records": suite_results.get("n_records", 0) if isinstance(suite_results, dict) else 0,
        "acceptance": acceptance,
        "notes": report_notes,
    }

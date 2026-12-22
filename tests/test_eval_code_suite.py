"""End-to-end tests for the code eval suite driver (#221, `scripts/eval_code_suite.py`).

These pin the issue's acceptance criteria directly:

* **deterministic, per-instance records** — the driver is run twice at the same seed and the
  transcripts are compared byte-for-byte;
* **no pass@1 gating** — every scored record is teacher-forced (CE / accuracy / rank), which
  is checked structurally against the shared record schema;
* **decontam blocklist wired** — the blocklist's sha256 is echoed into the results JSON.

The driver runs with `--stub-model --byte-tokenizer`, so no backend, no checkpoint and no
network are involved.
"""

import argparse
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts/eval_code_suite.py"


def _script_module():
    """Import `scripts/eval_code_suite.py` as a module without running it --
    the `tests/test_build_domain_val_sets.py:22-29` idiom -- so `_run_tsc` can
    be called directly with a monkeypatched oracle, no subprocess."""
    spec = importlib.util.spec_from_file_location("eval_code_suite", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(REPO_ROOT))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.pop(0)
    return mod

OFFLINE = ("--stub-model", "--byte-tokenizer", "--context-lens", "512",
           "--depths", "0.0,0.5,1.0", "--batch-size", "4")


def _run(tmp_path, tag, *extra):
    out = tmp_path / f"{tag}.json"
    transcript = tmp_path / f"{tag}.jsonl"
    res = subprocess.run(
        [sys.executable, str(SCRIPT), *OFFLINE, "--seed", "0",
         "--output", str(out), "--transcript", str(transcript), *extra],
        cwd=REPO_ROOT, capture_output=True, text=True)
    return res, out, transcript


@pytest.fixture(scope="module")
def offline_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("code_suite")
    res, out, transcript = _run(tmp, "a", "--suites", "recall,needle,fim,external")
    assert res.returncode == 0, res.stderr
    return json.loads(out.read_text()), transcript, tmp


def test_the_offline_run_scores_every_requested_suite(offline_run):
    results, _, _ = offline_run
    assert set(results["summaries"]) == {"recall", "needle", "fim", "external"}
    assert results["suites_skipped"] == {}
    assert results["n_records"] > 0


def test_running_twice_at_the_same_seed_gives_byte_identical_records(offline_run):
    """THE acceptance check. A nondeterministic probe shows up here as a diff."""
    _, transcript_a, tmp = offline_run
    res, _, transcript_b = _run(tmp, "b", "--suites", "recall,needle,fim,external")
    assert res.returncode == 0, res.stderr
    assert transcript_a.read_bytes() == transcript_b.read_bytes()


def test_the_results_json_is_deterministic_apart_from_its_timing_block(offline_run):
    results_a, _, tmp = offline_run
    res, out_c, _ = _run(tmp, "c", "--suites", "recall,needle,fim,external")
    assert res.returncode == 0, res.stderr
    results_c = json.loads(out_c.read_text())
    # Wall-clock is quarantined in exactly one place, so a caller can diff the rest.
    results_a.pop("timing")
    results_c.pop("timing")
    assert results_a == results_c


def test_a_different_seed_moves_the_records(offline_run):
    """Anti-vacuity for the determinism test: identical output must not be because the seed
    is ignored."""
    _, transcript_a, tmp = offline_run
    res = subprocess.run(
        [sys.executable, str(SCRIPT), *OFFLINE, "--seed", "17",
         "--suites", "recall,needle,fim,external",
         "--transcript", str(tmp / "seed17.jsonl")],
        cwd=REPO_ROOT, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert (tmp / "seed17.jsonl").read_bytes() != transcript_a.read_bytes()


def test_every_record_uses_the_shared_schema_and_is_teacher_forced(offline_run):
    from src.eval.code_suite import RECORD_FIELDS

    _, transcript, _ = offline_run
    records = [json.loads(line) for line in transcript.read_text().splitlines()]
    assert records
    for rec in records:
        assert tuple(sorted(rec)) == tuple(sorted(RECORD_FIELDS))
        # Teacher-forced: every scored record has a token span and a CE. Nothing generates,
        # so there is no pass@1 field anywhere.
        assert rec["n_scored_tokens"] > 0 and rec["ce_nats"] is not None
    assert {r["suite"] for r in records} >= {"code_recall", "code_needle", "fim"}


def test_the_transcript_is_ordered_by_suite_then_id(offline_run):
    _, transcript, _ = offline_run
    records = [json.loads(line) for line in transcript.read_text().splitlines()]
    keys = [(r["suite"], r["id"]) for r in records]
    assert keys == sorted(keys)


def test_the_blocklist_hash_is_echoed_into_the_results(offline_run, tmp_path):
    from src.eval.code_suite import sha256_file

    results, _, _ = offline_run
    blocklist = Path(results["config"]["blocklist"])
    if blocklist.exists():
        assert results["config"]["blocklist_sha256"] == sha256_file(blocklist)
    else:
        # Not built in this tree — the driver must record null, not omit the field.
        assert results["config"]["blocklist_sha256"] is None


def test_the_config_echo_records_the_run_identity(offline_run):
    results, _, _ = offline_run
    cfg = results["config"]
    assert cfg["seed"] == 0 and cfg["temperature"] == 0.0
    assert cfg["tokenizer"]["kind"] == "byte"
    assert cfg["model"]["kind"] == "stub" and "NOT quality numbers" in cfg["model"]["warning"]
    # The external manifest rides in the results, so the exact pin a run measured against is
    # visible in its own output rather than only in src/eval/external_sets.py. #304 filled
    # every revision; an entry that ever loses its pin shows up here as a null.
    sets = results["sources"]["external"]["sets"]
    assert set(sets)
    assert all(re.fullmatch(r"[0-9a-f]{40}", v["revision"] or "") for v in sets.values())
    assert all(v["pinned"] is True for v in sets.values())


def test_fim_reports_both_keyings_from_one_run(offline_run):
    results, _, _ = offline_run
    assert set(results["summaries"]["fim"]["by_key"]) == {"prefix_len", "recall_distance"}


def test_domain_bpb_without_an_index_is_a_loud_skip(tmp_path):
    res, out, _ = _run(tmp_path, "skip", "--suites", "recall,domain-bpb")
    assert res.returncode == 0, res.stderr
    results = json.loads(out.read_text())
    assert "domain-bpb" in results["suites_skipped"]
    assert "--domains-json" in results["suites_skipped"]["domain-bpb"]
    assert "SKIPPED" in res.stdout
    # The suite that COULD run still ran — a skip must not take the run down.
    assert "recall" in results["summaries"]


def test_unknown_suite_is_rejected(tmp_path):
    res, _, _ = _run(tmp_path, "bad", "--suites", "not-a-suite")
    assert res.returncode != 0
    assert "unknown suite" in res.stderr


def test_a_tokenizer_must_be_chosen(tmp_path):
    res = subprocess.run([sys.executable, str(SCRIPT), "--stub-model"],
                         cwd=REPO_ROOT, capture_output=True, text=True)
    assert res.returncode != 0
    assert "--byte-tokenizer" in res.stderr


# --------------------------------------------------------------------------------------- #
# Regression: `_run_tsc` must call the oracle by its REAL method name (#220).
#
# scripts/eval_code_suite.py:359 called `oracle.diagnose(artifact)` -- `CompositeOracle`
# (src/lsp/oracle.py) has never had a `diagnose` method, only `diagnostics`. That is the
# ONLY `.diagnose(` call site in the repo, so `--suites tsc` raised AttributeError on its
# very first row. This pins the fix by monkeypatching in a stub oracle with no `diagnose`
# method at all, so the pre-fix code fails loudly and the fixed code passes -- no node
# toolchain needed, so it runs in CI.
# --------------------------------------------------------------------------------------- #

class _StubOracle:
    """Minimal stand-in for `CompositeOracle`: only what `_run_tsc` actually
    uses (`diagnostics`, `close`, `sources_active`, `n_calls`, `wall_s`) --
    deliberately NO `diagnose` method, so calling that name raises
    `AttributeError` exactly as it would against the real class."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.sources_active = ["ts"]
        self.n_calls = 0
        self.wall_s = 0.0

    def diagnostics(self, source: str):
        from src.lsp.diagnostics import Diagnostic
        self.n_calls += 1
        if "gorblak" in source:
            return [Diagnostic(code="TS2339", line=1, col=1, message="stub finding", offset=0)]
        return []

    def close(self) -> None:
        pass


def test_run_tsc_calls_the_oracle_by_its_real_method_name(monkeypatch, tmp_path):
    mod = _script_module()
    monkeypatch.setattr("src.lsp.oracle.resolve_oracle", lambda kind: True)
    monkeypatch.setattr("src.lsp.oracle.CompositeOracle", _StubOracle)

    tsc_set = tmp_path / "tsc_set.jsonl"
    rows = [
        {"id": "clean-1", "prompt": "const x = 1;\n", "gold_completion": "",
         "error_class": "none", "expected_diagnostic": None},
        {"id": "error-1", "prompt": "console.log(u.", "gold_completion": "gorblak);\n",
         "error_class": "unfamiliar_member_access", "expected_diagnostic": "TS2339"},
    ]
    with open(tsc_set, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    args = argparse.Namespace(tsc_set=tsc_set, limit=None)
    result, src = mod._run_tsc(args)

    assert result["summary"]["n"] == 2
    assert result["summary"]["clean_rate"] == 0.5   # one clean, one flagged
    assert src["sources_active"] == ["ts"]


def test_composite_oracle_has_no_diagnose_method():
    from src.lsp.oracle import CompositeOracle

    assert not hasattr(CompositeOracle, "diagnose")


def test_repo_recall_suite_runs_and_topological_beats_random(tmp_path):
    res, out, transcript = _run(tmp_path, "repo_recall", "--suites", "repo_recall")
    assert res.returncode == 0, res.stderr
    results = json.loads(out.read_text())
    assert "repo_recall" in results["summaries"]
    summary = results["summaries"]["repo_recall"]
    assert summary["topo_top1_accuracy"] > summary["random_top1_accuracy"]

def test_eval_code_suite_moe_diag_outputs_specialization_report(tmp_path):
    # Build synthetic domain val sets with code, prose, and math
    import numpy as np
    from src.data.pack import pack_ids
    out_domains = tmp_path / "domains"
    out_domains.mkdir(parents=True, exist_ok=True)

    domains_meta = {}
    for d, tokens in [
        ("typescript", np.arange(1000, dtype=np.uint16)),
        ("rfc", np.arange(1000, dtype=np.uint16)),
        ("openwebmath", np.arange(1000, dtype=np.uint16)),
    ]:
        d_dir = out_domains / d
        d_dir.mkdir(parents=True, exist_ok=True)
        packed = d_dir / "val.bin"
        pack_ids(tokens, packed, dtype=np.uint16, n_bytes=len(tokens))
        (d_dir / "val.meta.json").write_text(json.dumps({"dtype": "uint16", "n_tokens": len(tokens), "n_bytes": len(tokens)}))
        domains_meta[d] = {
            "packed": str(packed.relative_to(out_domains)),
            "group_value": d,
            "n_docs": 1,
            "n_tokens": len(tokens),
            "n_bytes": len(tokens),
            "dtype": "uint16",
        }

    index = {"config": {}, "domains": domains_meta, "dropped_domains": {}}
    domains_json = out_domains / "domains.json"
    domains_json.write_text(json.dumps(index))

    out_results = tmp_path / "eval_results.json"
    res = subprocess.run(
        [sys.executable, str(SCRIPT), "--stub-model", "--byte-tokenizer",
         "--domains-json", str(domains_json), "--moe-diag", "--suites", "",
         "--output", str(out_results), "--seed", "0"],
        cwd=REPO_ROOT, capture_output=True, text=True)

    assert res.returncode == 0, res.stderr
    # Acceptance criterion: outputs non-code vs code routing specialization reports
    assert "Non-Code vs Code Routing Specialization Report" in res.stdout
    assert "MoE routing overlap by domain pair" in res.stdout
    assert "code vs non-code" in res.stdout
    assert "[moe-cross-domain-collapse]" in res.stdout

    results = json.loads(out_results.read_text())
    assert "moe_diag" in results["summaries"]
    diag = results["summaries"]["moe_diag"]
    assert "category_matrix" in diag
    assert "code" in diag["category_matrix"]
    assert "code_vs_noncode_overlap" in diag
    assert "moe_domain_overlap_noncode" in diag
    assert "moe_domain_overlap_code_vs_prose" in diag
    assert "cross_domain_alert" in diag


# --------------------------------------------------------------------------------------- #
# POC Post-Train Diagnostic Orchestrator & Acceptance Bridge (#426)
# --------------------------------------------------------------------------------------- #

POC_SCRIPT = REPO_ROOT / "scripts/eval_poc_post_train.py"


def test_poc_post_train_plan_supports_32k_needle_and_fails_fast_on_invalid_config():
    from src.eval.poc_post_train_eval import FULL_32K_CONTEXT_LENS, POCPostTrainEvalPlan

    plan = POCPostTrainEvalPlan(
        suites=("recall", "needle", "fim", "external"),
        context_lens=FULL_32K_CONTEXT_LENS,
        config_path="config/code-small-moe.yaml",
        checkpoint_path="runs/poc/weights.safetensors",
        backend="cuda",
        tokenizer_json="artifacts/tokenizer.json",
    )
    plan.validate()
    cmd = plan.build_eval_code_suite_cmd(suite_output_path="/tmp/out.json")
    ctx_idx = cmd.index("--context-lens")
    assert cmd[ctx_idx + 1] == "512,1024,4096,16384,32768"
    suites_idx = cmd.index("--suites")
    assert cmd[suites_idx + 1] == "recall,needle,fim,external"

    # Non-positive context length
    with pytest.raises(ValueError, match="positive integers"):
        POCPostTrainEvalPlan(
            context_lens=(512, 0, 32768), stub_model=True, byte_tokenizer=True
        ).validate()

    # Empty suite list
    with pytest.raises(ValueError, match="suites must be non-empty"):
        POCPostTrainEvalPlan(suites=(), stub_model=True, byte_tokenizer=True).validate()

    # Unknown suite name
    with pytest.raises(ValueError, match="unknown suite"):
        POCPostTrainEvalPlan(suites=("recall", "bogus"), stub_model=True, byte_tokenizer=True).validate()

    # Missing config for non-stub run
    with pytest.raises(ValueError, match="config_path"):
        POCPostTrainEvalPlan(stub_model=False, byte_tokenizer=True).validate()

    # Missing checkpoint for non-stub live run fails fast (refusing untrained_init)
    with pytest.raises(ValueError, match="checkpoint_path"):
        POCPostTrainEvalPlan(
            config_path="config/code-small-moe.yaml",
            stub_model=False,
            byte_tokenizer=True,
        ).validate()

    # NaN / out-of-range depths fail fast
    with pytest.raises(ValueError, match="depths"):
        POCPostTrainEvalPlan(
            depths=(0.0, float("nan")), stub_model=True, byte_tokenizer=True
        ).validate()


def _write_valid_safetensors(path: Path) -> str:
    """Write a minimal structurally valid safetensors file and return its SHA-256 hex digest."""
    import hashlib
    import struct

    tensor_bytes = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
    header = {
        "__metadata__": {"format": "gorgon-test"},
        "embed.weight": {
            "dtype": "F32",
            "shape": [2, 2],
            "data_offsets": [0, len(tensor_bytes)],
        },
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    payload = struct.pack("<Q", len(header_bytes)) + header_bytes + tensor_bytes
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def test_poc_post_train_acceptance_bridge_trained_vs_fail_closed(tmp_path):
    from src.eval.poc_post_train_eval import (
        POCPostTrainEvalPlan,
        build_poc_post_train_report,
    )

    real_ckpt = tmp_path / "weights.safetensors"
    ckpt_sha = _write_valid_safetensors(real_ckpt)

    plan = POCPostTrainEvalPlan(
        config_path="config/code-small-moe.yaml",
        checkpoint_path=str(real_ckpt),
        backend="cuda",
        tokenizer_json="artifacts/tokenizer.json",
        context_lens=(512, 1024, 4096, 16384, 32768),
    )
    passing_suite = {
        "config": {
            "model": {
                "kind": "cuda",
                "config": "config/code-small-moe.yaml",
                "checkpoint": str(real_ckpt),
                "checkpoint_sha256": ckpt_sha,
            },
            "tokenizer": {"kind": "swift", "tokenizer_json": "artifacts/tokenizer.json"},
            "seed": 0,
        },
        "summaries": {
            "recall": {"overall": {"mrr": 0.42, "rank_top1_rate": 0.30, "ce": 2.9, "token_accuracy": 0.45}},
            "needle": {"overall": {"ce": 2.1, "token_accuracy": 0.60}},
            "fim": {"overall": {"ce": 2.5, "token_accuracy": 0.50}},
            "external": {"overall": {"ce": 2.7, "token_accuracy": 0.48}},
        },
        "suites_skipped": {},
        "n_records": 40,
    }
    passing_routing = {
        "model_spec": {"config_path": "config/code-small-moe.yaml"},
        "histograms": {
            "typescript": [[100, 100, 100, 100, 0, 0, 0, 0]],
            "math": [[0, 0, 0, 0, 100, 100, 100, 100]],
        },
    }

    rep_pass = build_poc_post_train_report(
        plan, passing_suite, routing_report=passing_routing, command="eval_poc_post_train.py ..."
    )
    assert rep_pass["accepted"] is True
    assert rep_pass["gate_status"] == "PASSED"
    assert rep_pass["provenance_kind"] == "trained_checkpoint"
    assert rep_pass["hardware_pending"] is False
    assert rep_pass["provenance"]["artifacts_verified_on_disk"] is True
    assert rep_pass["provenance"]["checkpoint_sha256"] == ckpt_sha
    assert rep_pass["poc_685m_signoff_status"] == "verified"
    assert rep_pass["acceptance"]["recall_check"]["passed"] is True
    assert rep_pass["acceptance"]["routing_check"]["passed"] is True

    # Fabricated / non-existent checkpoint path in offline replay mode fails closed (accepted=False)
    fabricated_suite = json.loads(json.dumps(passing_suite))
    fabricated_suite["config"]["model"]["checkpoint"] = "runs/does_not_exist_685m/weights.safetensors"
    rep_fab = build_poc_post_train_report(plan, fabricated_suite, routing_report=passing_routing)
    assert rep_fab["accepted"] is False
    assert rep_fab["acceptance"]["accepted"] is False
    assert rep_fab["gate_status"] == "HARDWARE_PENDING"
    assert rep_fab["hardware_pending"] is True
    assert rep_fab["provenance"]["artifacts_verified_on_disk"] is False
    assert rep_fab["provenance"]["checkpoint_sha256"] is None
    assert rep_fab["poc_685m_signoff_status"] == "hardware_pending"

    # Arbitrary non-safetensors file cannot clear hardware_pending even with matching SHA-256
    import hashlib
    corrupt_ckpt = tmp_path / "corrupt.safetensors"
    corrupt_bytes = b"safetensors-test-fixture-bytes"
    corrupt_ckpt.write_bytes(corrupt_bytes)
    corrupt_suite = json.loads(json.dumps(passing_suite))
    corrupt_suite["config"]["model"]["checkpoint"] = str(corrupt_ckpt)
    corrupt_suite["config"]["model"]["checkpoint_sha256"] = hashlib.sha256(corrupt_bytes).hexdigest()
    rep_corrupt = build_poc_post_train_report(plan, corrupt_suite, routing_report=passing_routing)
    assert rep_corrupt["accepted"] is False
    assert rep_corrupt["gate_status"] == "HARDWARE_PENDING"
    assert rep_corrupt["hardware_pending"] is True
    assert rep_corrupt["provenance"]["artifacts_verified_on_disk"] is False

    # Valid safetensors file without expected checkpoint_sha256 identity fails closed
    no_sha_suite = json.loads(json.dumps(passing_suite))
    del no_sha_suite["config"]["model"]["checkpoint_sha256"]
    rep_no_sha = build_poc_post_train_report(plan, no_sha_suite, routing_report=passing_routing)
    assert rep_no_sha["accepted"] is False
    assert rep_no_sha["gate_status"] == "HARDWARE_PENDING"
    assert rep_no_sha["hardware_pending"] is True
    assert rep_no_sha["provenance"]["artifacts_verified_on_disk"] is False

    # Spoofed code-small-moe.yaml with wrong dimensions fails closed
    spoof_cfg = tmp_path / "code-small-moe.yaml"
    spoof_cfg.write_text("d_model: 32\nn_layers: 2\nmoe_every: 3\nn_experts: 2\ntop_k: 1\nvocab_size: 256\n", encoding="utf-8")
    spoof_suite = json.loads(json.dumps(passing_suite))
    spoof_suite["config"]["model"]["config"] = str(spoof_cfg)
    rep_spoof = build_poc_post_train_report(plan, spoof_suite, routing_report=passing_routing)
    assert rep_spoof["accepted"] is False
    assert rep_spoof["gate_status"] == "HARDWARE_PENDING"
    assert rep_spoof["hardware_pending"] is True
    assert rep_spoof["provenance"]["artifacts_verified_on_disk"] is False

    # Untrained initialization (missing checkpoint) fails closed even when MRR and routing pass
    untrained_suite = json.loads(json.dumps(passing_suite))
    untrained_suite["config"]["model"]["checkpoint"] = None
    rep_untrained = build_poc_post_train_report(plan, untrained_suite, routing_report=passing_routing)
    assert rep_untrained["accepted"] is False
    assert rep_untrained["provenance_kind"] == "untrained_init"
    assert rep_untrained["gate_status"] == "UNTRAINED_INIT"
    assert rep_untrained["acceptance"]["recall_check"]["status"] == "UNTRAINED_INIT"

    # Mismatched config provenance between recall and routing artifacts fails closed as BLIND
    mismatched_routing = json.loads(json.dumps(passing_routing))
    mismatched_routing["model_spec"]["config_path"] = "config/code-small-dense.yaml"
    rep_mismatch = build_poc_post_train_report(plan, passing_suite, routing_report=mismatched_routing)
    assert rep_mismatch["accepted"] is False
    assert rep_mismatch["gate_status"] == "BLIND"
    assert rep_mismatch["acceptance"]["routing_check"]["status"] == "BLIND"
    assert "provenance mismatch" in rep_mismatch["acceptance"]["routing_check"]["message"]

    # Below-threshold MRR fails honestly with exact MRR and threshold in message
    low_mrr_suite = json.loads(json.dumps(passing_suite))
    low_mrr_suite["summaries"]["recall"]["overall"]["mrr"] = 0.10
    rep_fail = build_poc_post_train_report(plan, low_mrr_suite, routing_report=passing_routing)
    assert rep_fail["accepted"] is False
    assert rep_fail["gate_status"] == "FAILED"
    assert rep_fail["hardware_pending"] is False
    assert rep_fail["poc_685m_signoff_status"] == "failed"
    assert rep_fail["acceptance"]["recall_check"]["passed"] is False
    assert "0.1000" in rep_fail["acceptance"]["recall_check"]["message"]
    assert "0.1500" in rep_fail["acceptance"]["recall_check"]["message"]

    # Missing MRR -> BLIND, accepted == False
    blind_suite = json.loads(json.dumps(passing_suite))
    blind_suite["summaries"]["recall"]["overall"]["mrr"] = None
    rep_blind = build_poc_post_train_report(plan, blind_suite, routing_report=passing_routing)
    assert rep_blind["accepted"] is False
    assert rep_blind["gate_status"] == "BLIND"
    assert rep_blind["hardware_pending"] is False
    assert rep_blind["poc_685m_signoff_status"] == "blind"
    assert rep_blind["acceptance"]["recall_check"]["status"] == "BLIND"

    # Malformed non-dict suite_results fails closed as BLIND without crashing
    rep_malformed = build_poc_post_train_report(plan, ["not-a-dict"], routing_report=passing_routing)  # type: ignore[arg-type]
    assert rep_malformed["accepted"] is False
    assert rep_malformed["gate_status"] == "BLIND"

    # Top-level model.kind=stub keeps provenance_kind, gate_status, and provenance.backend consistent
    top_stub_suite = {
        "model": {"kind": "stub"},
        "summaries": {"recall": {"overall": {"mrr": 0.90}}},
    }
    rep_top_stub = build_poc_post_train_report(plan, top_stub_suite, routing_report=passing_routing)
    assert rep_top_stub["accepted"] is False
    assert rep_top_stub["provenance_kind"] == "stub_offline"
    assert rep_top_stub["gate_status"] == "STUB_ONLY"
    assert rep_top_stub["provenance"]["backend"] == "stub"


def test_poc_post_train_cli_stub_fails_closed(tmp_path):
    out = tmp_path / "poc_stub.json"
    res = subprocess.run(
        [
            sys.executable, str(POC_SCRIPT),
            "--stub-model", "--byte-tokenizer",
            "--suites", "recall,needle,fim,external",
            "--context-lens", "512",
            "--depths", "0.0,1.0",
            "--limit", "2",
            "--output", str(out),
        ],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert res.returncode == 0, res.stderr
    report = json.loads(out.read_text())
    assert report["provenance_kind"] == "stub_offline"
    assert report["gate_status"] == "STUB_ONLY"
    assert report["accepted"] is False
    assert report["hardware_pending"] is True
    assert set(report["summaries"]) == {"recall", "needle", "fim", "external"}

    # --strict exits non-zero when not accepted
    res_strict = subprocess.run(
        [
            sys.executable, str(POC_SCRIPT),
            "--suite-results", str(REPO_ROOT / "results/poc_code_suite.json"),
            "--routing-report", str(REPO_ROOT / "results/routing_specialization_poc.json"),
            "--strict",
            "--output", str(tmp_path / "strict.json"),
        ],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert res_strict.returncode == 1
    strict_rep = json.loads((tmp_path / "strict.json").read_text())
    assert strict_rep["provenance_kind"] == "trained_checkpoint"
    assert strict_rep["gate_status"] == "BLIND"
    assert strict_rep["acceptance"]["recall_check"]["passed"] is True
    assert strict_rep["acceptance"]["routing_check"]["passed"] is False
    assert strict_rep["acceptance"]["routing_check"]["status"] == "BLIND"
    assert strict_rep["accepted"] is False
    assert strict_rep["hardware_pending"] is True

    # Malformed CLI flags and non-object JSON fail cleanly without tracebacks
    res_bad_ctx = subprocess.run(
        [sys.executable, str(POC_SCRIPT), "--stub-model", "--byte-tokenizer", "--context-lens", "abc"],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert res_bad_ctx.returncode != 0
    assert "Traceback" not in res_bad_ctx.stderr

    bad_json = tmp_path / "bad_suite.json"
    bad_json.write_text("[1, 2, 3]", encoding="utf-8")
    res_bad_json = subprocess.run(
        [sys.executable, str(POC_SCRIPT), "--suite-results", str(bad_json)],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert res_bad_json.returncode != 0
    assert "Traceback" not in res_bad_json.stderr

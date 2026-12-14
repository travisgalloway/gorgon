"""Tests for MVP Post-Train Direct Preference Optimization (DPO) & Rejection-FT (#435).

Covers:
1. Circular reasoning loop detection (`detect_circular_reasoning_loop`): repeated sentences,
   n-gram cycles, oscillating reconsideration markers, canonicalized duplicate `<tool_call>`
   invocations, and clean progressive multi-turn reasoning.
2. Trajectory quality scoring (`score_code_trajectory`): strict hierarchy across concise
   clean well-typed passing code vs. verbose, weakly-typed/escape-hatch, syntax-invalid,
   test-failing, and circular-loop trajectories (Python & TypeScript).
3. Rejection sampling filter (`filter_rejection_sampling_trajectories`) & telemetry accounting,
   plus `assert_dataset_allowed()` hard-exclusion enforcement.
4. DPO preference pair construction (`build_dpo_preference_pairs`) and ChatML response-masked
   dataset writing (`write_mvp_dpo_and_rft_datasets`) with `DPOLoader` and `SFTLoader` round-trips
   and over-length drop-not-truncate behavior.
5. `apply_dpo_config_overrides()` and `MVPDPOPlan` validation and deterministic command emission
   targeting `config/code-large-v2.yaml`.
6. `evaluate_mvp_dpo_gate()`: passing case + all 4 fault-injection failure modes
   (`dpo_unimproved`, `dpo_verbose`, `dpo_broken_tests`, `dpo_circular_loop`) + real Python
   `pytest` execution via `SandboxedCodeVerifier`.
7. `scripts/mvp_dpo.py` CLI subcommands (`plan`, `build-data`, `verify --strict`) executed
   without `PYTHONPATH`.
8. Backend-guarded `scripts/dpo.py` E2E test verifying `--seq-len` / `--rope-base` overrides,
   fail-fast invalid override rejection, DPO step convergence, and `weights.safetensors` export.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.data.chat_template import CHAT_EOS
from src.data.dpo_loader import DPOLoader
from src.data.dpo_trajectories import (
    build_dpo_preference_pairs,
    detect_circular_reasoning_loop,
    filter_rejection_sampling_trajectories,
    score_code_trajectory,
    write_mvp_dpo_and_rft_datasets,
)
from src.data.sft_loader import SFTLoader
from src.data.tokenize import ByteTokenizer
from src.model.blocks import load_config
from src.train.mvp_dpo import (
    DEFAULT_MVP_DPO_BENCHMARK,
    DpoStubExecutionSandbox,
    MVPDPOPlan,
    MvpDpoStubModel,
    apply_dpo_config_overrides,
    build_default_mvp_trajectories,
    evaluate_mvp_dpo_gate,
)
from src.train.verifiers.execution import SandboxedCodeVerifier

REPO_ROOT = Path(__file__).resolve().parents[1]
_NO_BACKEND = (
    importlib.util.find_spec("torch") is None
    and importlib.util.find_spec("mlx") is None
)


# --------------------------------------------------------------------------- #
# 1. Circular Reasoning Loop Detection
# --------------------------------------------------------------------------- #

def test_detect_circular_reasoning_loop_mechanisms():
    # Repeated sentences (exact + whitespace/case variations)
    rep_sent = (
        "<think>Check the loop condition on the right boundary!   "
        "CHECK   THE   LOOP   CONDITION   ON   THE   RIGHT   BOUNDARY.</think>\nDone."
    )
    res_sent = detect_circular_reasoning_loop(rep_sent)
    assert res_sent.has_loop is True
    assert "repeated_sentences" in res_sent.reasons
    assert res_sent.repeated_sentences >= 1

    # Repeated n-gram cycles (6-word window appearing 3 times across distinct sentences)
    rep_ngram = (
        "<think>First we verify the binary search loop bounds carefully now, "
        "then second we verify the binary search loop bounds carefully again, "
        "and third we verify the binary search loop bounds carefully forever.</think>"
    )
    res_ngram = detect_circular_reasoning_loop(rep_ngram)
    assert res_ngram.has_loop is True
    assert "repeated_ngrams" in res_ngram.reasons
    assert res_ngram.repeated_ngrams >= 1

    # Oscillating reconsideration markers ("Wait, actually...", "On second thought...")
    osc = (
        "<think>Wait, actually, maybe the return value should be negative. "
        "On second thought, maybe zero is safer.</think>\nReturn 0."
    )
    res_osc = detect_circular_reasoning_loop(osc)
    assert res_osc.has_loop is True
    assert "oscillating_reconsideration" in res_osc.reasons
    assert res_osc.oscillation_hits >= 2

    # Unclosed trailing <think> block after a clean closed <think> is still inspected
    unclosed_think = (
        "<think>Initial brief plan.</think>\n"
        "<think>Wait, actually, let us try approach A. On second thought, try approach B."
    )
    res_unclosed = detect_circular_reasoning_loop(unclosed_think)
    assert res_unclosed.has_loop is True
    assert "oscillating_reconsideration" in res_unclosed.reasons

    # Repeated identical <tool_call> invocations (dict vs stringified JSON key ordering canonicalized)
    dup_tc = (
        '<tool_call>{"arguments": {"b": 2, "a": 1}, "name": "read_file"}</tool_call>\n'
        '<tool_call>{"name": "read_file", "arguments": "{\\"a\\": 1, \\"b\\": 2}"}</tool_call>'
    )
    res_tc = detect_circular_reasoning_loop(dup_tc)
    assert res_tc.has_loop is True
    assert "repeated_tool_calls" in res_tc.reasons
    assert res_tc.repeated_tool_calls == 1

    # Invalid loop-detector thresholds fail fast
    with pytest.raises(ValueError):
        detect_circular_reasoning_loop("hello", min_ngram_words=0)
    with pytest.raises(ValueError):
        detect_circular_reasoning_loop("hello", max_repeated_sentences=1)

    # Clean progressive multi-turn reasoning passes
    clean = (
        "<think>Read search.py to locate the binary search loop. "
        "The condition uses lo < hi, which skips single-element intervals. "
        "Switch to lo <= hi to fix the off-by-one bug.</think>\n"
        '<tool_call>{"name": "read_file", "arguments": {"path": "search.py"}}</tool_call>\n'
        '<tool_call>{"name": "edit_file", "arguments": {"path": "search.py"}}</tool_call>\n'
        "Updated `while lo < hi:` to `while lo <= hi:`."
    )
    res_clean = detect_circular_reasoning_loop(clean)
    assert res_clean.has_loop is False
    assert res_clean.reasons == ()
    assert res_clean.repeated_sentences == 0
    assert res_clean.repeated_ngrams == 0
    assert res_clean.oscillation_hits == 0
    assert res_clean.repeated_tool_calls == 0

    # [M2] Looping/oscillating prose outside <think> cannot bypass detection when a short <think> is present
    outside_osc = (
        "<think>Short plan.</think>\n"
        "Wait, let me reconsider this return value carefully. "
        "Actually, let me check again whether zero is better."
    )
    res_out_osc = detect_circular_reasoning_loop(outside_osc)
    assert res_out_osc.has_loop is True
    assert "oscillating_reconsideration" in res_out_osc.reasons

    outside_rep = (
        "<think>Brief check.</think>\n"
        "We should verify the edge case carefully. "
        "We should verify the edge case carefully."
    )
    res_out_rep = detect_circular_reasoning_loop(outside_rep)
    assert res_out_rep.has_loop is True
    assert "repeated_sentences" in res_out_rep.reasons

    # Fenced code blocks & distinct tool calls outside <think> are stripped before prose loop checks
    fenced_clean = (
        "<think>Emit helper.</think>\n"
        '<tool_call>{"name": "read_file", "arguments": {"path": "a.py"}}</tool_call>\n'
        "```python\n"
        "# Check the loop condition on the right boundary.\n"
        "# Check the loop condition on the right boundary.\n"
        "return max(lo, min(x, hi))\n"
        "```\n"
        "Applied the fix."
    )
    assert detect_circular_reasoning_loop(fenced_clean).has_loop is False


# --------------------------------------------------------------------------- #
# 2. Trajectory Quality Scoring Hierarchy
# --------------------------------------------------------------------------- #

def test_score_code_trajectory_strict_preference_hierarchy():
    py_prompt = "def clamp_value(x: int, lo: int, hi: int) -> int:\n"
    concise = score_code_trajectory(
        "    return max(lo, min(x, hi))\n",
        prompt=py_prompt,
        language="python",
        test_passed=True,
    )
    verbose = score_code_trajectory(
        (
            "    # Step 1: check lower bound\n"
            "    # Step 2: check upper bound\n"
            "    temp_val = x\n"
            "    if temp_val < lo:\n"
            "        temp_val = lo\n"
            "    intermediate_val = temp_val\n"
            "    if intermediate_val > hi:\n"
            "        intermediate_val = hi\n"
            "    final_result = intermediate_val\n"
            "    return final_result\n"
        ),
        prompt=py_prompt,
        language="python",
        test_passed=True,
    )
    weakly_typed = score_code_trajectory(
        "    val: Any = max(lo, min(x, hi))  # type: ignore\n    return val\n",
        prompt=py_prompt,
        language="python",
        test_passed=True,
    )
    syntax_err = score_code_trajectory(
        "    return max(lo, min(x, hi)\n",
        prompt=py_prompt,
        language="python",
        test_passed=False,
    )
    failing = score_code_trajectory(
        "    return x\n",
        prompt=py_prompt,
        language="python",
        test_passed=False,
    )

    assert concise.syntax_clean is True
    assert syntax_err.syntax_clean is False
    assert syntax_err.syntax_errors >= 1
    assert weakly_typed.escape_hatches
    assert concise.quality_score > verbose.quality_score
    assert concise.quality_score > weakly_typed.quality_score
    assert concise.quality_score > syntax_err.quality_score
    assert concise.quality_score > failing.quality_score

    # Markdown-fenced indented Python body stitches cleanly with function header
    fenced = score_code_trajectory(
        "```python\n    return max(lo, min(x, hi))\n```",
        prompt=py_prompt,
        language="python",
        test_passed=True,
    )
    assert fenced.syntax_clean is True
    assert fenced.syntax_errors == 0

    # TypeScript syntax + escape-hatch checks
    ts_prompt = "export function clampNumber(x: number, lo: number, hi: number): number {\n"
    ts_clean = score_code_trajectory(
        "  return Math.max(lo, Math.min(x, hi));\n}\n",
        prompt=ts_prompt,
        language="typescript",
        test_passed=True,
    )
    ts_hatch = score_code_trajectory(
        "  // @ts-ignore\n  return (Math.max(lo, Math.min(x, hi)) as any);\n}\n",
        prompt=ts_prompt,
        language="typescript",
        test_passed=True,
    )
    ts_bad_syntax = score_code_trajectory(
        "  return Math.max(lo, Math.min(x, hi);\n}\n",
        prompt=ts_prompt,
        language="typescript",
        test_passed=False,
    )
    assert ts_clean.syntax_clean is True
    assert ts_bad_syntax.syntax_clean is False
    assert ts_clean.quality_score > ts_hatch.quality_score > ts_bad_syntax.quality_score

    # Dialogue loop penalty
    dlg_clean = score_code_trajectory(
        "<think>Inspect rows[0] crash and guard empty input.</think>\nAdd `if not rows: return []`.",
        is_dialogue=True,
        test_passed=True,
    )
    dlg_loop = score_code_trajectory(
        (
            "<think>Wait, let me reconsider why rows is empty. "
            "Actually, let me check again why rows is empty.</think>\nAdd guard."
        ),
        is_dialogue=True,
        test_passed=True,
    )
    assert dlg_clean.has_circular_loop is False
    assert dlg_loop.has_circular_loop is True
    assert dlg_clean.quality_score > dlg_loop.quality_score


# --------------------------------------------------------------------------- #
# 3. Rejection Sampling Filter, Clean-License Guard & DPO/RFT Dataset Round-Trip
# --------------------------------------------------------------------------- #

def test_rejection_sampling_filter_telemetry_and_license_guard():
    py_prompt = "def clamp_value(x: int, lo: int, hi: int) -> int:\n"
    candidates = [
        {
            "task_id": "t1",
            "prompt": py_prompt,
            "completion": "    return max(lo, min(x, hi))\n",
            "language": "python",
            "test_passed": True,
        },
        {
            "task_id": "t1",
            "prompt": py_prompt,
            "completion": "    return x\n",
            "language": "python",
            "test_passed": False,
        },
        {
            "task_id": "t1",
            "prompt": py_prompt,
            "completion": "    return max(lo, min(x, hi)\n",
            "language": "python",
            "test_passed": True,
        },
        {
            "task_id": "t1",
            "prompt": py_prompt,
            "completion": (
                "    # Wait, let me reconsider this clamp logic\n"
                "    # Actually, let me check again this clamp logic\n"
                "    return max(lo, min(x, hi))\n"
            ),
            "language": "python",
            "test_passed": True,
        },
        {
            "task_id": "t1",
            "prompt": py_prompt,
            "completion": (
                "    # Step 1: check lower bound\n"
                "    # Step 2: check upper bound\n"
                "    temp_val = x\n"
                "    if temp_val < lo:\n"
                "        temp_val = lo\n"
                "    intermediate_val = temp_val\n"
                "    if intermediate_val > hi:\n"
                "        intermediate_val = hi\n"
                "    final_result = intermediate_val\n"
                "    return final_result\n"
            ),
            "language": "python",
            "test_passed": True,
        },
    ]

    kept, tel = filter_rejection_sampling_trajectories(candidates, max_per_prompt=1)
    assert len(kept) == 1
    assert kept[0]["task_id"] == "t1"
    assert kept[0]["license"] == "cc0"
    assert tel["n_total"] == 5
    assert tel["n_kept"] == 1
    assert tel["n_rejected_failed_tests"] == 1
    assert tel["n_rejected_syntax"] == 1
    assert tel["n_rejected_loop"] == 1
    assert tel["n_rejected_verbose_or_low_quality"] == 1
    assert (
        tel["n_kept"]
        + tel["n_rejected_failed_tests"]
        + tel["n_rejected_loop"]
        + tel["n_rejected_syntax"]
        + tel["n_rejected_verbose_or_low_quality"]
        == tel["n_total"]
    )

    # Hard-excluded Claude-contaminated dataset source must fail fast
    with pytest.raises(ValueError):
        filter_rejection_sampling_trajectories(
            candidates, source="swe-bench/swe-smith-trajectories"
        )
    with pytest.raises(ValueError):
        build_dpo_preference_pairs(
            candidates, source="swe-gym/swe-gym-trajectories"
        )

    # Empty completions are never kept for RFT or chosen for DPO; identical/failing pairs skipped
    edge_trajs = [
        {"task_id": "empty_only", "prompt": "Q?", "completion": "   ", "is_dialogue": True, "test_passed": True},
        {"task_id": "dup_only", "prompt": py_prompt, "completion": "    return max(lo, min(x, hi))\n", "test_passed": True},
        {"task_id": "dup_only", "prompt": py_prompt, "completion": "    return max(lo, min(x, hi))\n", "test_passed": True},
        {"task_id": "fail_only", "prompt": py_prompt, "completion": "    return x\n", "test_passed": False},
        {"task_id": "fail_only", "prompt": py_prompt, "completion": "    return lo\n", "test_passed": False},
    ]
    kept_edge, _ = filter_rejection_sampling_trajectories(edge_trajs)
    assert [r["task_id"] for r in kept_edge] == ["dup_only"]
    pairs_edge, stats_edge = build_dpo_preference_pairs(edge_trajs)
    assert pairs_edge == []
    assert stats_edge["n_skipped_no_clean"] == 2
    assert stats_edge["n_skipped_margin"] == 1
    assert stats_edge["license"] == "cc0"

    # [M3] Empty/whitespace completions never shadow valid verbose/failing rejected candidates
    shadow_trajs = [
        {
            "task_id": "t_shadow",
            "prompt": py_prompt,
            "completion": "    return max(lo, min(x, hi))\n",
            "language": "python",
            "test_passed": True,
            "license": "mit",
        },
        {
            "task_id": "t_shadow",
            "prompt": py_prompt,
            "completion": "   \n  ",
            "language": "python",
            "test_passed": False,
            "license": "mit",
        },
        {
            "task_id": "t_shadow",
            "prompt": py_prompt,
            "completion": "    return x\n",
            "language": "python",
            "test_passed": False,
            "license": "mit",
        },
        # Group where the only contrasting candidate is whitespace -> skipped
        {
            "task_id": "t_empty_rejected_only",
            "prompt": py_prompt,
            "completion": "    return max(lo, min(x, hi))\n",
            "language": "python",
            "test_passed": True,
            "license": "apache-2.0",
        },
        {
            "task_id": "t_empty_rejected_only",
            "prompt": py_prompt,
            "completion": "   ",
            "language": "python",
            "test_passed": False,
            "license": "apache-2.0",
        },
    ]
    shadow_pairs, shadow_stats = build_dpo_preference_pairs(shadow_trajs)
    assert len(shadow_pairs) == 1
    assert shadow_pairs[0]["task_id"] == "t_shadow"
    assert shadow_pairs[0]["rejected_chars"] > 0
    assert shadow_pairs[0]["rejected_messages"][-1]["content"].strip() == "return x"
    assert shadow_stats["n_skipped_margin"] == 1
    assert shadow_stats["license"] == "mit"

    # [L2] Mixed licenses produce sorted comma-joined summary in telemetry
    _, mixed_tel = filter_rejection_sampling_trajectories(shadow_trajs, max_per_prompt=1)
    assert mixed_tel["license"] == "apache-2.0,mit"


def test_dpo_and_rft_dataset_chatml_round_trip_and_over_length_drop(tmp_path: Path):
    tok = ByteTokenizer()
    trajectories = build_default_mvp_trajectories()
    pairs, stats = build_dpo_preference_pairs(trajectories)
    assert stats["n_pairs"] == len(DEFAULT_MVP_DPO_BENCHMARK)
    assert all(p["chosen_score"] > p["rejected_score"] for p in pairs)
    assert all(p["license"] == "cc0" for p in pairs)

    dpo_dir = tmp_path / "dpo"
    rft_dir = tmp_path / "rft"
    summary = write_mvp_dpo_and_rft_datasets(
        trajectories,
        tok,
        dpo_out_dir=dpo_dir,
        rft_out_dir=rft_dir,
        max_seq_len=2048,
        val_frac=0.2,
        seed=42,
    )
    assert summary["dpo"]["chat_eos"] == CHAT_EOS
    assert summary["rft"]["chat_eos"] == CHAT_EOS
    assert summary["dpo"]["n_train"] >= 1 and summary["dpo"]["n_val"] >= 1
    assert summary["rft"]["n_train"] >= 1 and summary["rft"]["n_val"] >= 1

    # DPOLoader & SFTLoader must load the generated JSONL files directly
    dpo_loader = DPOLoader(
        dpo_dir / "train.jsonl", seq_len=2048, batch_size=2, vocab_size=tok.vocab_size
    )
    batch = next(dpo_loader.epoch(reseed=0))
    assert len(batch) == 6
    c_in, c_tgt, c_mask, r_in, r_tgt, r_mask = batch
    assert c_in.shape == c_tgt.shape == c_mask.shape
    assert r_in.shape == r_tgt.shape == r_mask.shape
    assert float(c_mask.sum()) > 0.0 and float(r_mask.sum()) > 0.0

    sft_loader = SFTLoader(
        rft_dir / "train.jsonl", seq_len=2048, batch_size=2, vocab_size=tok.vocab_size
    )
    s_in, s_tgt, s_mask = next(sft_loader.epoch(reseed=0))
    assert s_in.shape == s_tgt.shape == s_mask.shape
    assert float(s_mask.sum()) > 0.0

    # Verify exact ChatML rendering (no double-wrapped <|im_start|>) and CHAT_EOS mask alignment
    for split in ("train.jsonl", "val.jsonl"):
        for raw_line in (rft_dir / split).read_text(encoding="utf-8").splitlines():
            row = json.loads(raw_line)
            full_text = tok.decode(row["input_ids"] + [row["target_ids"][-1]])
            assert "<|im_start|>user\n<|im_start|>" not in full_text
            masked_targets = [
                tid for tid, m in zip(row["target_ids"], row["loss_mask"]) if m == 1
            ]
            assert tok.decode(masked_targets).endswith(CHAT_EOS)

    # Over-length records are dropped rather than truncated
    short_summary = write_mvp_dpo_and_rft_datasets(
        trajectories,
        tok,
        dpo_out_dir=tmp_path / "dpo_short",
        rft_out_dir=tmp_path / "rft_short",
        max_seq_len=32,
        val_frac=0.2,
        seed=0,
    )
    assert short_summary["dpo"]["n_dropped_over_len"] > 0
    assert short_summary["rft"]["n_dropped_over_len"] > 0

    # [M4] Importing src.train.mvp_dpo must never transitively pull src.lsp into sys.modules
    res_imp = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, src.train.mvp_dpo; "
                "lsp_mods = [m for m in sys.modules if m == 'src.lsp' or m.startswith('src.lsp.')]; "
                "assert not lsp_mods, f'unexpected src.lsp import: {lsp_mods}'"
            ),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert res_imp.returncode == 0, res_imp.stderr


# --------------------------------------------------------------------------- #
# 4. Config Overrides & MVPDPOPlan Validation
# --------------------------------------------------------------------------- #

def test_apply_dpo_config_overrides_and_plan_validation():
    base_cfg = load_config(str(REPO_ROOT / "config" / "code-large-v2.yaml"))
    scaled = apply_dpo_config_overrides(base_cfg, seq_len=32768, rope_base=1_000_000.0)
    assert scaled.seq_len == 32768
    assert scaled.rope_base == 1_000_000.0
    assert base_cfg.seq_len != 32768  # original dataclass unchanged

    for bad_seq in (0, -16, True, "32768"):
        with pytest.raises(ValueError):
            apply_dpo_config_overrides(base_cfg, seq_len=bad_seq)  # type: ignore[arg-type]
    for bad_rope in (0.0, -100.0, float("nan"), float("inf"), False):
        with pytest.raises(ValueError):
            apply_dpo_config_overrides(base_cfg, rope_base=bad_rope)  # type: ignore[arg-type]

    plan = MVPDPOPlan(seq_len=32768, rope_base=1_000_000.0)
    eff_cfg = plan.validate()
    assert eff_cfg.seq_len == 32768
    assert eff_cfg.rope_base == 1_000_000.0

    rft_cmd = plan.build_rft_command()
    dpo_cmd = plan.build_dpo_command()
    assert "scripts/sft.py" in rft_cmd
    assert "--corpus-form" in rft_cmd and "generic" in rft_cmd
    assert "--seq-len" in rft_cmd and "32768" in rft_cmd
    assert "scripts/dpo.py" in dpo_cmd
    assert "--beta" in dpo_cmd and "0.1" in dpo_cmd
    assert "--rope-base" in dpo_cmd and "1000000.0" in dpo_cmd
    assert str(plan.rft_out_dir / "weights.safetensors") in dpo_cmd

    plan_no_chain = MVPDPOPlan(chain_from_rft=False)
    assert str(plan_no_chain.init_checkpoint) in plan_no_chain.build_dpo_command()

    # Invalid hyperparameters fail fast
    for kwargs in (
        {"beta": 0.0},
        {"beta": -0.1},
        {"base_lr": 0.0},
        {"grad_clip": -1.0},
        {"epochs": 0},
        {"batch_size": 0},
        {"grad_accum": 0},
        {"backend": "tpu"},
        {"config_path": Path("config/does-not-exist.yaml")},
        {"seq_len": 0},
    ):
        with pytest.raises(ValueError):
            MVPDPOPlan(**kwargs).validate()  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# 5. Statistical Verification Gate + Fault-Injection + Real Python Execution
# --------------------------------------------------------------------------- #

def test_evaluate_mvp_dpo_gate_pass_and_fault_injections():
    tok = ByteTokenizer()
    baseline = MvpDpoStubModel(tok, mode="unaligned_baseline")
    aligned = MvpDpoStubModel(tok, mode="dpo_aligned")

    report = evaluate_mvp_dpo_gate(
        baseline,
        aligned,
        tok,
        sandbox=DpoStubExecutionSandbox(),
        seed=0,
    )
    assert report["passed"] is True
    assert report["n_tasks"] == 14
    assert report["n_coding_tasks"] == 10
    assert report["n_dialogue_tasks"] == 4
    assert report["preference_win_rate"] > 0.5
    assert report["p_value"] < 0.05
    assert report["verbosity_reduced"] is True
    assert report["aligned_mean_tokens"] < report["baseline_mean_tokens"]
    assert report["aligned_mean_chars"] < report["baseline_mean_chars"]
    assert report["aligned_test_pass_rate"] == 1.0
    assert report["aligned_circular_loop_count"] == 0
    assert report["aligned_syntax_errors"] == 0
    assert report["failure_reasons"] == []

    # Fault injection 1: unimproved
    rep_unimp = evaluate_mvp_dpo_gate(
        baseline, MvpDpoStubModel(tok, mode="dpo_unimproved"), tok
    )
    assert rep_unimp["passed"] is False
    assert any("preference_win_rate" in r for r in rep_unimp["failure_reasons"])

    # Fault injection 2: verbose regression (100% passing & loop-free & syntax-clean, but verbose)
    rep_verb = evaluate_mvp_dpo_gate(
        baseline, MvpDpoStubModel(tok, mode="dpo_verbose"), tok
    )
    assert rep_verb["passed"] is False
    assert rep_verb["verbosity_reduced"] is False
    assert rep_verb["aligned_test_pass_rate"] == 1.0
    assert rep_verb["aligned_circular_loop_count"] == 0
    assert rep_verb["aligned_syntax_errors"] == 0
    assert any("verbosity_not_reduced" in r for r in rep_verb["failure_reasons"])

    # Fault injection 3: broken tests (produces losses > 0; verify [M1] bootstrap CI brackets win_rate in [0, 1])
    rep_broken = evaluate_mvp_dpo_gate(
        baseline, MvpDpoStubModel(tok, mode="dpo_broken_tests"), tok
    )
    assert rep_broken["passed"] is False
    assert rep_broken["aligned_test_pass_rate"] < 1.0
    assert rep_broken["losses"] > 0
    assert rep_broken["wins"] > 0
    ci_lo, ci_hi = rep_broken["bootstrap_ci_95"]
    assert 0.0 <= ci_lo <= rep_broken["preference_win_rate"] <= ci_hi <= 1.0
    assert any("test_pass_rate_regressed" in r for r in rep_broken["failure_reasons"])

    # Fault injection 4: circular reasoning loops
    rep_loop = evaluate_mvp_dpo_gate(
        baseline, MvpDpoStubModel(tok, mode="dpo_circular_loop"), tok
    )
    assert rep_loop["passed"] is False
    assert rep_loop["aligned_circular_loop_count"] > 0
    assert any("circular_reasoning_loops_detected" in r for r in rep_loop["failure_reasons"])

    # Fault injection 5: syntax errors
    rep_syn = evaluate_mvp_dpo_gate(
        baseline, MvpDpoStubModel(tok, mode="dpo_syntax_error"), tok
    )
    assert rep_syn["passed"] is False
    assert rep_syn["aligned_syntax_errors"] > 0
    assert any("residual_syntax_errors" in r for r in rep_syn["failure_reasons"])


def test_evaluate_mvp_dpo_gate_real_python_pytest_execution():
    tok = ByteTokenizer()
    py_tasks = [t for t in DEFAULT_MVP_DPO_BENCHMARK if t.language == "python"]
    assert len(py_tasks) == 8
    assert all(len(t.tests) >= 5 for t in py_tasks)

    with SandboxedCodeVerifier(timeout_s=5.0, memory_limit_mb=512) as sandbox:
        report = evaluate_mvp_dpo_gate(
            MvpDpoStubModel(tok, mode="unaligned_baseline"),
            MvpDpoStubModel(tok, mode="dpo_aligned"),
            tok,
            tasks=py_tasks,
            sandbox=sandbox,
            seed=0,
        )
    assert report["passed"] is True
    assert report["aligned_test_pass_rate"] == 1.0
    assert report["baseline_test_pass_rate"] == 1.0


# --------------------------------------------------------------------------- #
# 6. CLI Subcommands (Zero PYTHONPATH)
# --------------------------------------------------------------------------- #

def test_scripts_mvp_dpo_cli_subcommands_without_pythonpath(tmp_path: Path):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)

    plan_json = tmp_path / "plan.json"
    res_plan = subprocess.run(
        [
            sys.executable,
            "scripts/mvp_dpo.py",
            "plan",
            "--config",
            "config/code-large-v2.yaml",
            "--json-out",
            str(plan_json),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert res_plan.returncode == 0, res_plan.stderr
    plan_data = json.loads(plan_json.read_text(encoding="utf-8"))
    assert "scripts/sft.py" in plan_data["rft_command"]
    assert "scripts/dpo.py" in plan_data["dpo_command"]

    dpo_dir = tmp_path / "cli_dpo"
    rft_dir = tmp_path / "cli_rft"
    res_data = subprocess.run(
        [
            sys.executable,
            "scripts/mvp_dpo.py",
            "build-data",
            "--dpo-out",
            str(dpo_dir),
            "--rft-out",
            str(rft_dir),
            "--byte-fallback",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert res_data.returncode == 0, res_data.stderr
    assert (dpo_dir / "train.jsonl").exists()
    assert (rft_dir / "train.jsonl").exists()

    verify_json = tmp_path / "verify.json"
    res_ok = subprocess.run(
        [
            sys.executable,
            "scripts/mvp_dpo.py",
            "verify",
            "--stub-model",
            "--byte-fallback",
            "--strict",
            "--json-out",
            str(verify_json),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert res_ok.returncode == 0, res_ok.stderr
    assert json.loads(verify_json.read_text(encoding="utf-8"))["passed"] is True

    for bad_mode in (
        "dpo_unimproved",
        "dpo_verbose",
        "dpo_broken_tests",
        "dpo_circular_loop",
        "dpo_syntax_error",
    ):
        res_fail = subprocess.run(
            [
                sys.executable,
                "scripts/mvp_dpo.py",
                "verify",
                "--stub-model",
                "--stub-aligned-mode",
                bad_mode,
                "--byte-fallback",
                "--strict",
            ],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        assert res_fail.returncode == 1, f"{bad_mode} should exit 1 under --strict"


# --------------------------------------------------------------------------- #
# 7. Real-Backend `scripts/dpo.py` E2E Test (Guarded for Portable CI)
# --------------------------------------------------------------------------- #

@pytest.mark.skipif(_NO_BACKEND, reason="no hardware backend (torch/mlx) installed")
def test_scripts_dpo_e2e_with_overrides_and_weights_export(tmp_path: Path):
    from src.model.backend import get_backend

    # 1. Fail-fast on invalid --seq-len before loading weights
    bad = subprocess.run(
        [
            sys.executable,
            "scripts/dpo.py",
            "--config",
            "config/toy-moe.yaml",
            "--seq-len",
            "0",
            "--data",
            str(tmp_path / "missing_data"),
            "--init",
            str(tmp_path / "missing.safetensors"),
            "--out",
            str(tmp_path / "bad_out"),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0
    assert "seq_len" in bad.stderr

    # 2. Build tiny ChatML DPO dataset compatible with ByteTokenizer (vocab 256)
    tok = ByteTokenizer()
    tiny_trajs = [
        {
            "task_id": f"tiny_{i}",
            "prompt": f"def f{i}(x: int) -> int:\n",
            "completion": f"    return x + {i}\n",
            "language": "python",
            "test_passed": True,
        }
        for i in range(4)
    ] + [
        {
            "task_id": f"tiny_{i}",
            "prompt": f"def f{i}(x: int) -> int:\n",
            "completion": f"    # verbose\n    temp_val = x + {i}\n    return temp_val\n",
            "language": "python",
            "test_passed": True,
        }
        for i in range(4)
    ]
    dpo_dir = tmp_path / "dpo_data"
    rft_dir = tmp_path / "rft_data"
    write_mvp_dpo_and_rft_datasets(
        tiny_trajs,
        tok,
        dpo_out_dir=dpo_dir,
        rft_out_dir=rft_dir,
        max_seq_len=256,
        val_frac=0.25,
        seed=0,
    )

    # 3. Save initial toy MoE weights with overridden seq_len=256 / rope_base=500000.0
    backend = get_backend("auto")
    cfg = apply_dpo_config_overrides(
        load_config(str(REPO_ROOT / "config" / "toy-moe.yaml")),
        seq_len=256,
        rope_base=500_000.0,
    )
    backend.seed(0)
    init_model = backend.model_cls(cfg)
    init_weights = tmp_path / "init.safetensors"
    init_model.save(str(init_weights))

    # 4. Run single-driver scripts/dpo.py with --seq-len & --rope-base overrides
    out_dir = tmp_path / "dpo_run"
    res = subprocess.run(
        [
            sys.executable,
            "scripts/dpo.py",
            "--config",
            "config/toy-moe.yaml",
            "--seq-len",
            "256",
            "--rope-base",
            "500000.0",
            "--data",
            str(dpo_dir),
            "--init",
            str(init_weights),
            "--out",
            str(out_dir),
            "--total-steps",
            "2",
            "--batch-size",
            "1",
            "--grad-accum",
            "1",
            "--beta",
            "0.1",
            "--base-lr",
            "1e-4",
            "--log-every",
            "1",
            "--eval-every",
            "2",
            "--ckpt-every",
            "2",
            "--eval-batches",
            "1",
            "--seed",
            "0",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"scripts/dpo.py failed:\n{res.stderr}\n{res.stdout}"
    assert (out_dir / "weights.safetensors").exists()
    assert (out_dir / "metrics.jsonl").exists()
    metrics = [
        json.loads(line)
        for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(metrics) >= 2

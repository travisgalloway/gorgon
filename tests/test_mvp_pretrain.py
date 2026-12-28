"""Tests for MVP 50B-70B pretraining orchestration and stability monitor (#430)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from scripts.mvp_pretrain import main as cli_main
from src.train.mvp_pretrain import (
    CompletionThresholds,
    MVPPretrainPlan,
    MonitorThresholds,
    build_cloud_pod_command,
    build_consolidate_command,
    build_decay_torchrun_command,
    build_torchrun_command,
    evaluate_completion_file,
    evaluate_completion_log,
    evaluate_metrics_file,
    evaluate_metrics_log,
    project_run_metrics,
    validate_decay_plan,
    validate_plan,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PROD_CONFIG = str(REPO_ROOT / "config" / "code-large-v2.yaml")


def _healthy_records(n: int = 12) -> list[dict]:
    rows = []
    for step in range(n):
        rows.append(
            {
                "step": step * 10,
                "tokens_per_sec": 295_000.0 + step * 500.0,
                "loss": 2.8 - step * 0.08,
                "train_bpb": 1.15 - step * 0.03,
                "val_bpb": 1.18 - step * 0.025,
                "grad_norm": 1.2 + (step % 3) * 0.1,
                "moe_max_vio": 0.09,
                "moe_first_layer_max_vio": 0.11,
                "moe_util_var": 0.02,
            }
        )
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# 1. Plan validation, command generation & projections
# ─────────────────────────────────────────────────────────────────────────────


def test_valid_60b_plan_generates_cloud_pod_and_torchrun_commands() -> None:
    plan = MVPPretrainPlan(
        config_path=PROD_CONFIG,
        hardware_template="4x-a100-sxm4",
        ep_size=4,
        total_tokens=60_000_000_000,
        batch_size=4,
        grad_accum=8,
        data_uri="s3://gorgon-training/data/shards/",
        network_volume_id="vol-mvp-1",
        r2_ckpt_uri="s3://gorgon-training/ckpt/mvp",
        max_budget_usd=750.0,
    )
    validated = validate_plan(plan)

    assert validated.world_size == 4
    assert validated.ep_size == 4
    assert validated.dp_size == 1
    assert validated.optimizer == "muon"
    assert validated.precision == "bf16"
    assert validated.n_experts == 32
    assert validated.global_tokens_per_step == 4 * validated.seq_len * 8 * 1
    assert validated.total_steps == 60_000_000_000 // validated.global_tokens_per_step

    pod_cmd = build_cloud_pod_command(validated)
    assert pod_cmd[:6] == ["python", "scripts/cloud_pod.py", "launch", "--template", "4x-a100-sxm4", "--gpu-count"]
    assert "4" in pod_cmd
    assert "--network-volume-id" in pod_cmd and "vol-mvp-1" in pod_cmd
    assert "--max-budget" in pod_cmd and "750.00" in pod_cmd

    train_cmd = build_torchrun_command(validated)
    assert train_cmd[:4] == ["torchrun", "--standalone", "--nproc_per_node=4", "scripts/train_dist.py"]
    assert "--stream-r2-shards" in train_cmd
    assert "--verify-manifest" in train_cmd
    assert "s3://gorgon-training/data/shards/" in train_cmd
    assert "--r2-ckpt-uri" in train_cmd and "s3://gorgon-training/ckpt/mvp" in train_cmd
    assert "--freeze-router-bias-at-decay" in train_cmd

    proj = project_run_metrics(validated)
    assert proj["estimated_hours"] > 0.0
    assert proj["estimated_cost_usd"] > 0.0
    assert proj["hourly_rate_usd"] == pytest.approx(9.96)


def test_invalid_token_budget_and_topology_fail_fast(tmp_path: Path) -> None:
    # Below 50B
    with pytest.raises(ValueError, match="50B-70B"):
        validate_plan(MVPPretrainPlan(config_path=PROD_CONFIG, total_tokens=10_000_000_000))

    # Above 70B
    with pytest.raises(ValueError, match="50B-70B"):
        validate_plan(MVPPretrainPlan(config_path=PROD_CONFIG, total_tokens=90_000_000_000))

    # ep_size does not divide world_size (4x template with ep_size=3)
    with pytest.raises(ValueError, match="divisible"):
        validate_plan(MVPPretrainPlan(config_path=PROD_CONFIG, hardware_template="4x-a100-sxm4", ep_size=3))

    # Non-Muon config rejected
    cfg_data = yaml.safe_load(Path(PROD_CONFIG).read_text(encoding="utf-8"))
    cfg_data["optimizer"] = "adamw"
    bad_opt = tmp_path / "adamw.yaml"
    bad_opt.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")
    with pytest.raises(ValueError, match="optimizer='muon'"):
        validate_plan(MVPPretrainPlan(config_path=str(bad_opt)))

    # Non-bf16 precision rejected
    cfg_data["optimizer"] = "muon"
    cfg_data["precision"] = "fp32"
    bad_prec = tmp_path / "fp32.yaml"
    bad_prec.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")
    with pytest.raises(ValueError, match="precision='bf16'"):
        validate_plan(MVPPretrainPlan(config_path=str(bad_prec)))

    # Unknown hardware template
    with pytest.raises(ValueError, match="Unknown hardware_template"):
        validate_plan(MVPPretrainPlan(config_path=PROD_CONFIG, hardware_template="99x-b200"))


# ─────────────────────────────────────────────────────────────────────────────
# 2. Telemetry & acceptance monitoring
# ─────────────────────────────────────────────────────────────────────────────


def test_monitor_healthy_metrics_passes() -> None:
    report = evaluate_metrics_log(_healthy_records())
    assert report.passed is True
    assert report.failures == []
    assert report.summary["mean_tokens_per_sec"] > 250_000.0
    assert report.summary["bpb_metric"] == "val_bpb"
    assert report.summary["bpb_drop"] > 0.0


def test_monitor_fails_on_low_throughput() -> None:
    rows = _healthy_records()
    for r in rows:
        r["tokens_per_sec"] = 180_000.0
    report = evaluate_metrics_log(rows)
    assert report.passed is False
    assert any("throughput" in f for f in report.failures)


def test_monitor_fails_on_flat_diverging_or_nan_bpb() -> None:
    # Flat BPB
    flat = _healthy_records()
    for r in flat:
        r["val_bpb"] = 1.10
    rep_flat = evaluate_metrics_log(flat)
    assert rep_flat.passed is False
    assert any("bpb_trend" in f for f in rep_flat.failures)

    # Diverging BPB (increases)
    div = _healthy_records()
    for i, r in enumerate(div):
        r["val_bpb"] = 1.0 + i * 0.05
    rep_div = evaluate_metrics_log(div)
    assert rep_div.passed is False
    assert any("bpb_trend" in f for f in rep_div.failures)

    # Non-finite BPB
    nan_rows = _healthy_records()
    nan_rows[-1]["val_bpb"] = float("nan")
    rep_nan = evaluate_metrics_log(nan_rows)
    assert rep_nan.passed is False
    assert any("non-finite" in f for f in rep_nan.failures)


def test_monitor_fails_on_grad_norm_explosion_or_nan() -> None:
    high_gn = _healthy_records()
    high_gn[5]["grad_norm"] = 45.0
    rep = evaluate_metrics_log(high_gn, MonitorThresholds(max_grad_norm=20.0))
    assert rep.passed is False
    assert any("grad_norm" in f for f in rep.failures)

    nan_gn = _healthy_records()
    nan_gn[3]["grad_norm"] = float("inf")
    rep_nan = evaluate_metrics_log(nan_gn)
    assert rep_nan.passed is False
    assert any("grad_norm" in f for f in rep_nan.failures)


def test_monitor_fails_on_lfb_collapse() -> None:
    rows = _healthy_records()
    rows[-1]["moe_max_vio"] = 0.85
    rows[-1]["moe_first_layer_max_vio"] = 0.90
    rows[-1]["moe_util_var"] = 0.40
    report = evaluate_metrics_log(rows)
    assert report.passed is False
    assert any("lfb:moe_max_vio" in f for f in report.failures)
    assert any("lfb:moe_first_layer_max_vio" in f for f in report.failures)
    assert any("lfb:moe_util_var" in f for f in report.failures)


# ─────────────────────────────────────────────────────────────────────────────
# 3. CLI end-to-end tests (`scripts/mvp_pretrain.py`)
# ─────────────────────────────────────────────────────────────────────────────


def test_cli_plan_and_monitor_subcommands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # 1. plan --json succeeds
    rc = cli_main(
        [
            "plan",
            "--config",
            PROD_CONFIG,
            "--template",
            "8x-h100-sxm",
            "--ep-size",
            "4",
            "--total-tokens",
            "65000000000",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["projections"]["world_size"] == 8
    assert payload["projections"]["dp_size"] == 2
    assert payload["projections"]["ep_size"] == 4
    assert "--stream-r2-shards" in payload["torchrun_command"]
    assert "--gpu-count 8" in payload["cloud_pod_command"]

    # 2. invalid plan returns exit code 2
    rc_bad = cli_main(["plan", "--config", PROD_CONFIG, "--total-tokens", "1000"])
    assert rc_bad == 2
    _ = capsys.readouterr()

    # 3. monitor healthy JSONL returns 0 under --strict
    healthy_file = tmp_path / "healthy.jsonl"
    healthy_file.write_text("\n".join(json.dumps(r) for r in _healthy_records()) + "\n", encoding="utf-8")
    rc_ok = cli_main(["monitor", str(healthy_file), "--strict", "--json"])
    assert rc_ok == 0
    mon_ok = json.loads(capsys.readouterr().out)
    assert mon_ok["passed"] is True

    # 4. monitor unhealthy JSONL returns 1 under --strict
    bad_rows = _healthy_records()
    for r in bad_rows:
        r["tokens_per_sec"] = 100_000.0
    bad_file = tmp_path / "bad.jsonl"
    bad_file.write_text("\n".join(json.dumps(r) for r in bad_rows) + "\n", encoding="utf-8")
    rc_fail = cli_main(["monitor", str(bad_file), "--strict", "--json"])
    assert rc_fail == 1
    mon_fail = json.loads(capsys.readouterr().out)
    assert mon_fail["passed"] is False
    assert mon_fail["failures"]

    # Direct evaluate_metrics_file check
    assert evaluate_metrics_file(healthy_file).passed is True


# ─────────────────────────────────────────────────────────────────────────────
# 4. Adversarial boundary, CLI flag parity & monitor edge cases (#430)
# ─────────────────────────────────────────────────────────────────────────────


def test_budget_exact_boundaries_and_ep_expert_divisibility(tmp_path: Path) -> None:
    """50B and 70B inclusive boundaries pass; +/-1 token fails; ep_size must divide n_experts."""
    v50 = validate_plan(MVPPretrainPlan(config_path=PROD_CONFIG, total_tokens=50_000_000_000))
    v70 = validate_plan(MVPPretrainPlan(config_path=PROD_CONFIG, total_tokens=70_000_000_000))
    assert v50.plan.total_tokens == 50_000_000_000
    assert v70.plan.total_tokens == 70_000_000_000

    with pytest.raises(ValueError, match="50B-70B"):
        validate_plan(MVPPretrainPlan(config_path=PROD_CONFIG, total_tokens=49_999_999_999))
    with pytest.raises(ValueError, match="50B-70B"):
        validate_plan(MVPPretrainPlan(config_path=PROD_CONFIG, total_tokens=70_000_000_001))

    # Override allows small smoke budget, but still rejects <= 0
    v_smoke = validate_plan(
        MVPPretrainPlan(config_path=PROD_CONFIG, total_tokens=1_000_000, allow_non_mvp_budget=True)
    )
    assert v_smoke.total_steps >= 1
    with pytest.raises(ValueError, match="total_tokens must be > 0"):
        validate_plan(MVPPretrainPlan(config_path=PROD_CONFIG, total_tokens=0, allow_non_mvp_budget=True))

    # ep_size divides world_size=4, but does NOT divide n_experts=6
    cfg_data = yaml.safe_load(Path(PROD_CONFIG).read_text(encoding="utf-8"))
    cfg_data["n_experts"] = 6
    cfg_6exp = tmp_path / "six_experts.yaml"
    cfg_6exp.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")
    with pytest.raises(ValueError, match="divisible"):
        validate_plan(MVPPretrainPlan(config_path=str(cfg_6exp), hardware_template="4x-a100-sxm4", ep_size=4))


def test_generated_commands_match_real_cli_parsers(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Generated cloud_pod.py and torchrun commands parse cleanly through their real CLI parsers."""
    import sys
    from unittest import mock
    from scripts.train_dist import _parse_args as train_dist_parse
    from scripts import cloud_pod

    plan = MVPPretrainPlan(
        config_path=PROD_CONFIG,
        hardware_template="8x-h100-sxm",
        ep_size=4,
        total_tokens=60_000_000_000,
        data_uri="s3://gorgon-training/data/shards/",
        network_volume_id="vol-cli-check",
        r2_ckpt_uri="s3://gorgon-training/ckpt/mvp",
        max_budget_usd=1200.0,
        max_runtime_hours=24.0,
    )
    validated = validate_plan(plan)

    # 1. Verify torchrun command flags against scripts/train_dist.py::_parse_args
    train_cmd = build_torchrun_command(validated)
    assert train_cmd[3] == "scripts/train_dist.py"
    with mock.patch.object(sys, "argv", train_cmd[3:]):
        dist_args = train_dist_parse()
    assert dist_args.stream_r2_shards is True
    assert dist_args.verify_manifest is True
    assert dist_args.ep_size == 4
    assert dist_args.total_tokens == 60_000_000_000
    assert dist_args.data_uri == "s3://gorgon-training/data/shards/"
    assert dist_args.r2_ckpt_uri == "s3://gorgon-training/ckpt/mvp"
    assert dist_args.max_budget_usd == pytest.approx(1200.0)
    assert dist_args.freeze_router_bias_at_decay is True

    # 2. Verify cloud_pod.py command flags against scripts/cloud_pod.py::main
    pod_cmd = build_cloud_pod_command(validated)
    assert pod_cmd[:3] == ["python", "scripts/cloud_pod.py", "launch"]
    captured: dict = {}

    def fake_create(self, **kwargs):
        captured.update(kwargs)
        return {"id": "pod-e2e-check", "name": kwargs["name"], "desiredStatus": "RUNNING"}

    with mock.patch("scripts.cloud_pod.DEFAULT_TRACKER_FILE", tmp_path / "tracker.json"), mock.patch(
        "scripts.cloud_pod.load_env", return_value={"RUNPOD_API_KEY": "dummy"}
    ), mock.patch.object(cloud_pod.RunPodClient, "get_pods", return_value=[]), mock.patch.object(
        cloud_pod.RunPodClient, "create_pod", new=fake_create
    ):
        with mock.patch.object(sys, "argv", pod_cmd[1:] + ["--no-wait"]):
            cloud_pod.main()
    assert captured["gpu_count"] == 8
    assert captured["network_volume_id"] == "vol-cli-check"
    assert captured["env"]["TORCH_NCCL_ASYNC_ERROR_HANDLING"] == "1"


def test_monitor_adversarial_edge_cases_and_strict_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Cover empty/malformed JSONL, single-point BPB/NaN, oscillating BPB, and strict vs non-strict CLI."""
    # 1. Empty / blank-only JSONL fails record_count
    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text("\n   \n", encoding="utf-8")
    rep_empty = evaluate_metrics_file(empty_file)
    assert rep_empty.passed is False
    assert any("insufficient step records" in f for f in rep_empty.failures)

    # 2. Malformed JSONL raises ValueError with line number; CLI exits with code 2 cleanly
    malformed = tmp_path / "malformed.jsonl"
    malformed.write_text('{"step": 0}\n{not valid json\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"malformed\.jsonl:2"):
        evaluate_metrics_file(malformed)
    rc_mal = cli_main(["monitor", str(malformed), "--strict"])
    assert rc_mal == 2
    assert "Monitor error:" in capsys.readouterr().err

    # 3. Single finite val_bpb falls back to train_bpb; single NaN val_bpb MUST fail even if train_bpb is healthy
    one_val = _healthy_records(6)
    for idx, row in enumerate(one_val):
        if idx > 0:
            row.pop("val_bpb")
    rep_fallback = evaluate_metrics_log(one_val)
    assert rep_fallback.passed is True
    assert rep_fallback.summary["bpb_metric"] == "train_bpb"

    one_val_nan = _healthy_records(6)
    for idx, row in enumerate(one_val_nan):
        if idx > 0:
            row.pop("val_bpb")
    one_val_nan[0]["val_bpb"] = float("nan")
    rep_nan_single = evaluate_metrics_log(one_val_nan)
    assert rep_nan_single.passed is False
    assert any("non-finite val_bpb" in f for f in rep_nan_single.failures)

    # 4. Oscillating / terminal-rebound BPB fails bpb_trend
    osc = _healthy_records(9)
    bpb_seq = [1.5, 0.8, 1.5, 0.8, 1.5, 0.8, 1.4, 0.9, 1.4]
    for row, val in zip(osc, bpb_seq):
        row["val_bpb"] = val
    rep_osc = evaluate_metrics_log(osc)
    assert rep_osc.passed is False
    assert any("bpb_trend" in f for f in rep_osc.failures)

    # 5. Non-strict CLI returns 0 even when report.passed is False; --strict returns 1
    bad_file = tmp_path / "osc.jsonl"
    bad_file.write_text("\n".join(json.dumps(r) for r in osc) + "\n", encoding="utf-8")
    rc_nonstrict = cli_main(["monitor", str(bad_file), "--json"])
    assert rc_nonstrict == 0
    assert json.loads(capsys.readouterr().out)["passed"] is False

    rc_strict = cli_main(["monitor", str(bad_file), "--strict", "--json"])
    assert rc_strict == 1
    assert json.loads(capsys.readouterr().out)["passed"] is False


def test_seq_len_override_emits_curriculum_flag_and_parses_in_train_dist() -> None:
    """Overriding seq_len emits --curriculum 1.0:<seq_len>:<batch_size>; default omits it."""
    import sys
    from unittest import mock
    from scripts.train_dist import _parse_args as train_dist_parse
    from src.train.curriculum import build_curriculum

    # Default seq_len matches config -> no --curriculum flag
    default_validated = validate_plan(MVPPretrainPlan(config_path=PROD_CONFIG))
    default_cmd = build_torchrun_command(default_validated)
    assert "--curriculum" not in default_cmd

    # Overridden seq_len -> emits --curriculum 1.0:<seq_len>:<batch_size>
    override_seq = 1024 if default_validated.config_seq_len != 1024 else 2048
    plan = MVPPretrainPlan(config_path=PROD_CONFIG, batch_size=6, seq_len=override_seq)
    validated = validate_plan(plan)
    assert validated.seq_len == override_seq
    cmd = build_torchrun_command(validated)
    assert "--curriculum" in cmd
    spec = cmd[cmd.index("--curriculum") + 1]
    assert spec == f"1.0:{override_seq}:6"

    with mock.patch.object(sys, "argv", cmd[3:]):
        dist_args = train_dist_parse()
    assert dist_args.curriculum == spec
    cur = build_curriculum(
        dist_args.curriculum,
        base_seq_len=validated.config_seq_len,
        base_batch_size=dist_args.batch_size,
        grad_accum=dist_args.grad_accum,
        total_tokens=dist_args.total_tokens,
    )
    assert len(cur.stages) == 1
    assert cur.stages[0].seq_len == override_seq
    assert cur.stages[0].batch_size == 6


def test_project_run_metrics_finiteness_and_cli_plan_error_exits(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Non-finite/non-positive target_tps and missing --config exit cleanly with code 2."""
    from dataclasses import replace

    validated = validate_plan(MVPPretrainPlan(config_path=PROD_CONFIG))
    for bad_tps in (0.0, -100.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite and > 0"):
            project_run_metrics(validated, target_tok_per_sec=bad_tps)

    bad_rate_plan = replace(validated, hourly_rate_usd=float("nan"))
    with pytest.raises(ValueError, match="hourly_rate_usd"):
        project_run_metrics(bad_rate_plan)

    # CLI --target-tps nan -> exit 2 + stderr
    rc_nan = cli_main(["plan", "--config", PROD_CONFIG, "--target-tps", "nan"])
    assert rc_nan == 2
    assert "Plan validation error:" in capsys.readouterr().err

    # CLI --target-tps 0 -> exit 2 + stderr
    rc_zero = cli_main(["plan", "--config", PROD_CONFIG, "--target-tps", "0"])
    assert rc_zero == 2
    assert "Plan validation error:" in capsys.readouterr().err

    # CLI missing --config -> exit 2 + stderr
    rc_missing = cli_main(["plan", "--config", str(tmp_path / "does_not_exist.yaml")])
    assert rc_missing == 2
    assert "Plan validation error:" in capsys.readouterr().err


def test_default_mvp_plan_r2_ckpt_sync_cadence_and_runtime_limit_wiring(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """#431: Default MVP plan emits ckpt_every=1000, DEFAULT_R2_CKPT_URI, and forwards --max-runtime-seconds."""
    import sys
    from unittest import mock
    from scripts.train_dist import _parse_args as train_dist_parse
    from src.data.r2_sync import DEFAULT_R2_CKPT_URI

    plan = MVPPretrainPlan(config_path=PROD_CONFIG, max_runtime_hours=12.0)
    assert plan.r2_ckpt_uri == DEFAULT_R2_CKPT_URI == "s3://gorgon-training/ckpt/mvp/"
    assert plan.ckpt_every == 1000

    validated = validate_plan(plan)
    train_cmd = build_torchrun_command(validated)
    assert train_cmd[train_cmd.index("--ckpt-every") + 1] == "1000"
    assert train_cmd[train_cmd.index("--r2-ckpt-uri") + 1] == "s3://gorgon-training/ckpt/mvp/"
    assert train_cmd[train_cmd.index("--max-runtime-seconds") + 1] == "43200"

    # Full CLI parity with scripts/train_dist.py::_parse_args
    with mock.patch.object(sys, "argv", train_cmd[3:]):
        dist_args = train_dist_parse()
    assert dist_args.ckpt_every == 1000
    assert dist_args.r2_ckpt_uri == "s3://gorgon-training/ckpt/mvp/"
    assert dist_args.max_runtime_seconds == pytest.approx(43200.0)

    # CLI plan --no-r2-ckpt-sync and --ckpt-every override
    rc = cli_main(
        [
            "plan",
            "--config",
            PROD_CONFIG,
            "--no-r2-ckpt-sync",
            "--ckpt-every",
            "250",
            "--max-runtime-hours",
            "12.0",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    argv = payload["torchrun_argv"]
    assert "--r2-ckpt-uri" not in argv
    assert argv[argv.index("--ckpt-every") + 1] == "250"
    assert argv[argv.index("--max-runtime-seconds") + 1] == "43200"

    # Tiny positive max_runtime_hours clamps --max-runtime-seconds to >= 1 and parses cleanly
    tiny_validated = validate_plan(MVPPretrainPlan(config_path=PROD_CONFIG, max_runtime_hours=0.0001))
    tiny_cmd = build_torchrun_command(tiny_validated)
    assert tiny_cmd[tiny_cmd.index("--max-runtime-seconds") + 1] == "1"
    with mock.patch.object(sys, "argv", tiny_cmd[3:]):
        tiny_args = train_dist_parse()
    assert tiny_args.max_runtime_seconds == pytest.approx(1.0)


# ─────────────────────────────────────────────────────────────────────────────
# 5. WSD 20% cosine decay orchestration & 50B-70B completion verification (#432)
# ─────────────────────────────────────────────────────────────────────────────


def _completed_60b_wsd_records(
    *,
    total_tokens: int = 60_000_000_000,
    total_steps: int = 100,
    base_lr: float = 3e-4,
    min_lr_ratio: float = 0.1,
    decay_frac: float = 0.2,
    include_val_ppl: bool = True,
) -> list[dict]:
    from src.train.schedule import WSDSchedule

    decay_steps = max(1, round(total_steps * decay_frac))
    sched = WSDSchedule(
        base_lr=base_lr,
        warmup_steps=10,
        total_steps=total_steps,
        decay_steps=decay_steps,
        min_lr_ratio=min_lr_ratio,
        decay_shape="cosine",
    )
    rows: list[dict] = []
    for step in range(0, total_steps + 1, 5):
        frac = step / total_steps
        row: dict = {
            "step": step,
            "tokens": int(round(total_tokens * frac)),
            "lr": sched.lr_at(step),
            "tokens_per_sec": 300_000.0,
            "val_loss": 2.40 - 0.65 * frac,
            "val_bpb": 1.15 - 0.30 * frac,
            "grad_norm": 1.1 + 0.1 * (step % 2),
            "moe_max_vio": 0.08,
            "moe_first_layer_max_vio": 0.10,
            "moe_util_var": 0.02,
        }
        if include_val_ppl:
            row["val_perplexity"] = round(float(2.718281828459045 ** row["val_loss"]), 4)
        rows.append(row)
    return rows


def test_decay_plan_command_generation_and_validation() -> None:
    """#432: Decay-phase torchrun + consolidation commands enforce WSD cosine invariants and parse cleanly."""
    import sys
    from unittest import mock
    from scripts.consolidate_checkpoint import _parse_args as consolidate_parse
    from scripts.train_dist import _parse_args as train_dist_parse

    plan = MVPPretrainPlan(
        config_path=PROD_CONFIG,
        hardware_template="4x-a100-sxm4",
        ep_size=4,
        total_tokens=60_000_000_000,
        out_dir="runs/mvp-60b",
        r2_ckpt_uri="s3://gorgon-training/ckpt/mvp/",
        lr_schedule="wsd",
        decay_frac=0.2,
        decay_shape="cosine",
        freeze_router_bias_at_decay=True,
    )
    validated = validate_plan(plan)
    validate_decay_plan(validated)

    decay_resume_cmd = build_decay_torchrun_command(validated, resume_dir="runs/mvp-60b/resume")
    assert "--lr-schedule" in decay_resume_cmd and decay_resume_cmd[decay_resume_cmd.index("--lr-schedule") + 1] == "wsd"
    assert "--decay-frac" in decay_resume_cmd and decay_resume_cmd[decay_resume_cmd.index("--decay-frac") + 1] == "0.2"
    assert "--decay-shape" in decay_resume_cmd and decay_resume_cmd[decay_resume_cmd.index("--decay-shape") + 1] == "cosine"
    assert "--freeze-router-bias-at-decay" in decay_resume_cmd
    assert "--resume" in decay_resume_cmd and decay_resume_cmd[decay_resume_cmd.index("--resume") + 1] == "runs/mvp-60b/resume"
    assert "--r2-ckpt-uri" in decay_resume_cmd

    with mock.patch.object(sys, "argv", decay_resume_cmd[3:]):
        dist_args = train_dist_parse()
    assert dist_args.lr_schedule == "wsd"
    assert dist_args.decay_shape == "cosine"
    assert dist_args.decay_frac == pytest.approx(0.2)
    assert dist_args.freeze_router_bias_at_decay is True
    assert str(dist_args.resume) == "runs/mvp-60b/resume"

    # Branching via --init instead of --resume
    decay_init_cmd = build_decay_torchrun_command(validated, init_weights="runs/stable/weights.safetensors")
    assert "--init" in decay_init_cmd and "--resume" not in decay_init_cmd

    # Mutually exclusive resume_dir + init_weights rejected
    with pytest.raises(ValueError, match="Cannot specify both"):
        build_decay_torchrun_command(validated, resume_dir="runs/r", init_weights="runs/w.safetensors")

    # Paired post-decay consolidation command parses cleanly through scripts/consolidate_checkpoint.py
    cons_cmd = build_consolidate_command(
        validated,
        baseline_out="runs/mvp-baseline",
        publish_uri="s3://gorgon-training/baselines/mvp/",
        max_val_perplexity=8.0,
        max_val_bpb=0.95,
    )
    assert cons_cmd[:2] == ["python", "scripts/consolidate_checkpoint.py"]
    assert "--require-completion" in cons_cmd
    c_args = consolidate_parse(cons_cmd[2:])
    assert c_args.source == "runs/mvp-60b/resume"
    assert str(c_args.out) == "runs/mvp-baseline"
    assert str(c_args.metrics) == "runs/mvp-60b/metrics.jsonl"
    assert c_args.require_completion is True
    assert c_args.min_tokens == 60_000_000_000
    assert c_args.publish_uri == "s3://gorgon-training/baselines/mvp/"
    assert c_args.max_val_ppl == pytest.approx(8.0)
    assert c_args.max_val_bpb == pytest.approx(0.95)

    # Non-WSD, non-cosine, zero decay_frac, and unfrozen router bias fail fast
    bad_sched = validate_plan(MVPPretrainPlan(config_path=PROD_CONFIG, lr_schedule="cosine"))
    with pytest.raises(ValueError, match="lr_schedule='wsd'"):
        validate_decay_plan(bad_sched)

    bad_shape = validate_plan(MVPPretrainPlan(config_path=PROD_CONFIG, decay_shape="sqrt"))
    with pytest.raises(ValueError, match="decay_shape='cosine'"):
        validate_decay_plan(bad_shape)

    bad_frac = validate_plan(MVPPretrainPlan(config_path=PROD_CONFIG, decay_frac=0.0))
    with pytest.raises(ValueError, match="decay_frac"):
        validate_decay_plan(bad_frac)

    bad_freeze = validate_plan(MVPPretrainPlan(config_path=PROD_CONFIG, freeze_router_bias_at_decay=False))
    with pytest.raises(ValueError, match="freeze_router_bias_at_decay"):
        validate_decay_plan(bad_freeze)


def test_completion_verification_passes_on_60b_wsd_cosine_trace() -> None:
    """#432: Completed 60B WSD cosine trace passes token budget, LR floor, val perplexity/BPB, and stability."""
    rows = _completed_60b_wsd_records(total_tokens=60_000_000_000)
    report = evaluate_completion_log(
        rows,
        thresholds=CompletionThresholds(
            min_tokens=50_000_000_000,
            max_tokens=70_000_000_000,
            max_val_perplexity=8.0,
            max_val_bpb=0.95,
        ),
    )
    assert report.passed is True
    assert report.failures == []
    assert report.tokens_completed == 60_000_000_000
    assert report.final_step == 100
    assert report.peak_lr == pytest.approx(3e-4)
    assert report.final_lr == pytest.approx(3e-5)
    assert report.wsd_decay_verified is True
    assert report.final_val_perplexity is not None and report.final_val_perplexity <= 8.0
    assert report.final_val_bpb is not None and report.final_val_bpb <= 0.95

    # Also derives val_perplexity from val_loss when val_perplexity key is absent
    rows_loss_only = _completed_60b_wsd_records(include_val_ppl=False)
    rep_loss = evaluate_completion_log(
        rows_loss_only,
        thresholds=CompletionThresholds(max_val_perplexity=8.0, max_val_bpb=0.95),
    )
    assert rep_loss.passed is True
    assert rep_loss.final_val_perplexity == pytest.approx(report.final_val_perplexity, rel=1e-3)


def test_completion_verification_rejects_incomplete_undecayed_or_regressed_traces() -> None:
    """#432: Under-budget tokens, un-decayed/rebounding LR, missed perplexity/BPB ceiling, or NaN fail."""
    # 1. Incomplete token budget (40B < 50B)
    short_rows = _completed_60b_wsd_records(total_tokens=40_000_000_000)
    rep_short = evaluate_completion_log(short_rows)
    assert rep_short.passed is False
    assert any("token_budget" in f for f in rep_short.failures)

    # 2. Un-decayed LR (stays flat at peak 3e-4 through step 100)
    flat_lr_rows = _completed_60b_wsd_records()
    for r in flat_lr_rows:
        r["lr"] = 3e-4
    rep_flat = evaluate_completion_log(flat_lr_rows)
    assert rep_flat.passed is False
    assert rep_flat.wsd_decay_verified is False
    assert any("wsd_decay" in f for f in rep_flat.failures)

    # 3. Non-monotonic LR bump inside decay window
    bump_rows = _completed_60b_wsd_records()
    bump_rows[-2]["lr"] = 2.9e-4  # step 95 jumps back up above step 90
    rep_bump = evaluate_completion_log(bump_rows)
    assert rep_bump.passed is False
    assert rep_bump.wsd_decay_verified is False
    assert any("non-monotonic" in f for f in rep_bump.failures)

    # 4. Missed validation perplexity & BPB ceilings
    high_val_rows = _completed_60b_wsd_records()
    rep_ceil = evaluate_completion_log(
        high_val_rows,
        thresholds=CompletionThresholds(max_val_perplexity=3.0, max_val_bpb=0.5),
    )
    assert rep_ceil.passed is False
    assert any("val_perplexity" in f for f in rep_ceil.failures)
    assert any("val_bpb" in f for f in rep_ceil.failures)

    # 5. Non-finite val_bpb fails even without explicit ceiling
    nan_rows = _completed_60b_wsd_records()
    nan_rows[-1]["val_bpb"] = float("nan")
    rep_nan = evaluate_completion_log(nan_rows)
    assert rep_nan.passed is False
    assert any("non-finite val_bpb" in f for f in rep_nan.failures)


def test_cli_decay_plan_and_verify_completion_subcommands(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """#432: CLI `decay-plan` and `verify-completion` emit JSON and enforce strict exit codes."""
    rc_plan = cli_main(
        [
            "decay-plan",
            "--config",
            PROD_CONFIG,
            "--template",
            "4x-a100-sxm4",
            "--ep-size",
            "4",
            "--total-tokens",
            "60000000000",
            "--resume-dir",
            "runs/mvp-pretrain/resume",
            "--baseline-out",
            "runs/mvp-baseline",
            "--publish-uri",
            "s3://gorgon-training/baselines/mvp/",
            "--json",
        ]
    )
    assert rc_plan == 0
    payload = json.loads(capsys.readouterr().out)
    assert "--decay-shape cosine" in payload["decay_torchrun_command"]
    assert "--freeze-router-bias-at-decay" in payload["decay_torchrun_command"]
    assert "--resume runs/mvp-pretrain/resume" in payload["decay_torchrun_command"]
    assert "--require-completion" in payload["consolidate_command"]

    # Non-cosine decay-plan exits with code 2
    rc_bad_plan = cli_main(["decay-plan", "--config", PROD_CONFIG, "--decay-shape", "sqrt"])
    assert rc_bad_plan == 2
    assert "Decay plan validation error:" in capsys.readouterr().err

    # Passing completion file exits 0 under --strict
    ok_file = tmp_path / "completed_60b.jsonl"
    ok_file.write_text(
        "\n".join(json.dumps(r) for r in _completed_60b_wsd_records()) + "\n",
        encoding="utf-8",
    )
    rc_ok = cli_main(
        ["verify-completion", str(ok_file), "--max-val-ppl", "8.0", "--max-val-bpb", "0.95", "--strict", "--json"]
    )
    assert rc_ok == 0
    ok_out = json.loads(capsys.readouterr().out)
    assert ok_out["passed"] is True
    assert ok_out["wsd_decay_verified"] is True
    assert evaluate_completion_file(ok_file).passed is True

    # Failing completion file exits 1 under --strict
    short_file = tmp_path / "incomplete_30b.jsonl"
    short_file.write_text(
        "\n".join(json.dumps(r) for r in _completed_60b_wsd_records(total_tokens=30_000_000_000)) + "\n",
        encoding="utf-8",
    )
    rc_fail = cli_main(["verify-completion", str(short_file), "--strict", "--json"])
    assert rc_fail == 1
    fail_out = json.loads(capsys.readouterr().out)
    assert fail_out["passed"] is False
    assert fail_out["failures"]

    # Missing file exits 2
    rc_missing = cli_main(["verify-completion", str(tmp_path / "missing.jsonl"), "--strict"])
    assert rc_missing == 2
    assert "Completion verification error:" in capsys.readouterr().err


def test_decay_plan_adversarial_bounds_and_parser_parity() -> None:
    """#432: Adversarial decay_frac bounds, --init parser parity, and consolidate command validation."""
    import sys
    from dataclasses import replace
    from unittest import mock
    from scripts.consolidate_checkpoint import _parse_args as consolidate_parse
    from scripts.train_dist import _parse_args as train_dist_parse

    base_validated = validate_plan(MVPPretrainPlan(config_path=PROD_CONFIG, total_tokens=60_000_000_000))

    # decay_frac boundary & non-finite rejections (0, negative, >0.5, NaN, Inf)
    for bad_frac in (0.0, -0.1, 0.5001, 0.8, float("nan"), float("inf"), float("-inf")):
        mut_plan = replace(base_validated.plan, decay_frac=bad_frac)
        mut_val = replace(base_validated, plan=mut_plan)
        with pytest.raises(ValueError, match="decay_frac"):
            validate_decay_plan(mut_val)

    # Exact upper boundary 0.5 passes
    val_half = validate_plan(MVPPretrainPlan(config_path=PROD_CONFIG, decay_frac=0.5))
    validate_decay_plan(val_half)

    # --init branch parses cleanly through scripts/train_dist.py::_parse_args
    init_cmd = build_decay_torchrun_command(base_validated, init_weights="runs/stable/weights.safetensors")
    with mock.patch.object(sys, "argv", init_cmd[3:]):
        init_args = train_dist_parse()
    assert str(init_args.init) == "runs/stable/weights.safetensors"
    assert init_args.resume is None

    # build_consolidate_command rejects bad args and emits --max-tokens for >70B override
    with pytest.raises(ValueError, match="baseline_out"):
        build_consolidate_command(base_validated, baseline_out="   ")
    for bad_val in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="max_val_perplexity"):
            build_consolidate_command(base_validated, baseline_out="runs/out", max_val_perplexity=bad_val)
        with pytest.raises(ValueError, match="max_val_bpb"):
            build_consolidate_command(base_validated, baseline_out="runs/out", max_val_bpb=bad_val)

    big_val = validate_plan(
        MVPPretrainPlan(config_path=PROD_CONFIG, total_tokens=80_000_000_000, allow_non_mvp_budget=True)
    )
    big_cmd = build_consolidate_command(big_val, baseline_out="runs/big-baseline")
    big_args = consolidate_parse(big_cmd[2:])
    assert big_args.min_tokens == 80_000_000_000
    assert big_args.max_tokens == 80_000_000_000
    assert "--decay-frac" not in big_cmd
    assert big_args.decay_frac == pytest.approx(0.2)

    # Non-default decay_frac is forwarded to scripts/consolidate_checkpoint.py
    custom_decay_val = validate_plan(MVPPretrainPlan(config_path=PROD_CONFIG, decay_frac=0.3))
    custom_decay_cmd = build_consolidate_command(custom_decay_val, baseline_out="runs/decay30-baseline")
    assert "--decay-frac" in custom_decay_cmd
    custom_decay_args = consolidate_parse(custom_decay_cmd[2:])
    assert custom_decay_args.decay_frac == pytest.approx(0.3)


def test_completion_verification_adversarial_edge_cases(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """#432: OverflowError in exp(val_loss), decay-phase val regression, NaN threshold bypasses, and CLI exit codes."""
    # 1. Exact 50B / 70B token boundaries pass; +/-1 token fails
    assert evaluate_completion_log(_completed_60b_wsd_records(total_tokens=50_000_000_000)).passed is True
    assert evaluate_completion_log(_completed_60b_wsd_records(total_tokens=70_000_000_000)).passed is True
    assert evaluate_completion_log(_completed_60b_wsd_records(total_tokens=49_999_999_999)).passed is False
    rep_over = evaluate_completion_log(_completed_60b_wsd_records(total_tokens=70_000_000_001))
    assert rep_over.passed is False
    assert any("token_budget" in f for f in rep_over.failures)

    # 2. val_loss overflow (exp(1000) -> OverflowError) handled cleanly as non-finite failure
    overflow_rows = _completed_60b_wsd_records(include_val_ppl=False)
    overflow_rows[-1]["val_loss"] = 1000.0
    rep_ovf = evaluate_completion_log(overflow_rows)
    assert rep_ovf.passed is False
    assert any("val_perplexity" in f for f in rep_ovf.failures)

    # 3. Missing val_perplexity/val_loss/val_bpb fails when ceilings are configured
    no_val_rows = _completed_60b_wsd_records()
    for r in no_val_rows:
        r.pop("val_perplexity", None)
        r.pop("val_loss", None)
        r.pop("val_bpb", None)
    rep_missing_val = evaluate_completion_log(
        no_val_rows,
        thresholds=CompletionThresholds(max_val_perplexity=8.0, max_val_bpb=0.95),
    )
    assert rep_missing_val.passed is False
    assert any("no val_perplexity or val_loss" in f for f in rep_missing_val.failures)
    assert any("no val_bpb" in f for f in rep_missing_val.failures)

    # 4. LR decays partially but never reaches floor (stops at 1.5e-4 vs 3e-5 floor)
    partial_lr = _completed_60b_wsd_records()
    for r in partial_lr:
        if r["step"] >= 80:
            frac = (r["step"] - 80) / 20.0
            r["lr"] = 3e-4 - frac * 1.5e-4
    rep_floor = evaluate_completion_log(partial_lr)
    assert rep_floor.passed is False
    assert rep_floor.wsd_decay_verified is False
    assert any("outside floor target" in f for f in rep_floor.failures)

    # 5. Degrading validation loss during decay phase fails even when final < initial
    decay_regress = _completed_60b_wsd_records()
    for r in decay_regress:
        if r["step"] < 80:
            r["val_bpb"] = 1.50 - 0.70 * (r["step"] / 80.0)
            r["val_perplexity"] = 12.0 - 7.0 * (r["step"] / 80.0)
        else:
            frac = (r["step"] - 80) / 20.0
            r["val_bpb"] = 0.80 + 0.30 * frac  # regresses 0.80 -> 1.10 (< 1.50 initial!)
            r["val_perplexity"] = 5.0 + 3.0 * frac  # regresses 5.0 -> 8.0 (< 12.0 initial!)
    rep_deg = evaluate_completion_log(decay_regress)
    assert rep_deg.passed is False
    assert any("val_bpb_trend" in f for f in rep_deg.failures)
    assert any("val_perplexity_trend" in f for f in rep_deg.failures)

    # 6. Non-finite lr / tokens / grad_norm / step fail cleanly
    for field_name, bad_val in (
        ("lr", float("nan")),
        ("tokens", float("inf")),
        ("grad_norm", float("nan")),
        ("step", float("nan")),
    ):
        bad_rows = _completed_60b_wsd_records()
        bad_rows[-1][field_name] = bad_val
        rep_nf = evaluate_completion_log(bad_rows)
        assert rep_nf.passed is False

    # 7. Invalid CompletionThresholds (NaN bypass attempts, decay_frac<=0, max<min) raise ValueError
    good_rows = _completed_60b_wsd_records()
    for bad_thr in (
        CompletionThresholds(min_lr_ratio=float("nan")),
        CompletionThresholds(lr_floor_rel_tol=float("nan")),
        CompletionThresholds(lr_monotonic_tol=float("nan")),
        CompletionThresholds(decay_frac=0.0),
        CompletionThresholds(decay_frac=float("nan")),
        CompletionThresholds(min_tokens=60_000_000_000, max_tokens=50_000_000_000),
    ):
        with pytest.raises(ValueError):
            evaluate_completion_log(good_rows, thresholds=bad_thr)

    # 8. CLI exit codes: malformed JSONL -> 2, empty JSONL under --strict -> 1, non-strict failure -> 0, bad threshold -> 2
    malformed = tmp_path / "malformed_comp.jsonl"
    malformed.write_text('{"step": 0}\n{bad\n', encoding="utf-8")
    assert cli_main(["verify-completion", str(malformed), "--strict"]) == 2
    _ = capsys.readouterr()

    empty_f = tmp_path / "empty_comp.jsonl"
    empty_f.write_text("\n", encoding="utf-8")
    assert cli_main(["verify-completion", str(empty_f), "--strict"]) == 1
    _ = capsys.readouterr()
    assert cli_main(["verify-completion", str(empty_f)]) == 0
    _ = capsys.readouterr()

    ok_f = tmp_path / "ok_comp.jsonl"
    ok_f.write_text("\n".join(json.dumps(r) for r in good_rows) + "\n", encoding="utf-8")
    assert cli_main(["verify-completion", str(ok_f), "--min-lr-ratio", "nan", "--strict"]) == 2
    assert "Completion verification error:" in capsys.readouterr().err

    # 9. min_lr_ratio == 0.0 allows full cosine decay to final_lr == 0.0, while rejecting peak_lr <= 0 and lr < 0
    import math
    zero_floor_rows = [dict(r) for r in good_rows]
    for r in zero_floor_rows:
        if r["step"] >= 80:
            frac = (r["step"] - 80) / 20.0
            r["lr"] = 0.5 * 3e-4 * (1.0 + math.cos(math.pi * frac))
    assert zero_floor_rows[-1]["lr"] == pytest.approx(0.0)
    rep_zero = evaluate_completion_log(zero_floor_rows, thresholds=CompletionThresholds(min_lr_ratio=0.0))
    assert rep_zero.passed is True
    assert rep_zero.wsd_decay_verified is True
    assert rep_zero.final_lr == pytest.approx(0.0)

    # min_lr_ratio > 0.0 still rejects lr == 0.0
    rep_zero_disallowed = evaluate_completion_log(zero_floor_rows, thresholds=CompletionThresholds(min_lr_ratio=0.1))
    assert rep_zero_disallowed.passed is False
    assert any("non-positive lr" in f for f in rep_zero_disallowed.failures)

    # min_lr_ratio == 0.0 rejects all-zero LR (peak_lr <= 0) and negative LR
    all_zero_lr = [dict(r, lr=0.0) for r in zero_floor_rows]
    rep_all_zero = evaluate_completion_log(all_zero_lr, thresholds=CompletionThresholds(min_lr_ratio=0.0))
    assert rep_all_zero.passed is False
    assert any("peak_lr" in f for f in rep_all_zero.failures)

    neg_lr = [dict(r) for r in zero_floor_rows]
    neg_lr[-1]["lr"] = -1e-6
    rep_neg = evaluate_completion_log(neg_lr, thresholds=CompletionThresholds(min_lr_ratio=0.0))
    assert rep_neg.passed is False
    assert any("negative lr" in f for f in rep_neg.failures)


def test_gorgon_010_30b_plan_validates_and_wires_wsd_curriculum(capsys) -> None:
    """config/gorgon-0.1.0.yaml with 30B budget validates without --allow-non-mvp-budget and emits --curriculum."""
    cfg_010 = str(REPO_ROOT / "config" / "gorgon-0.1.0.yaml")
    plan = MVPPretrainPlan(
        config_path=cfg_010,
        hardware_template="8x-h100-sxm",
        ep_size=4,
        total_tokens=30_000_000_000,
        batch_size=4,
        grad_accum=8,
        decay_shape="linear",
    )
    validated = validate_plan(plan)
    assert validated.pre_decay_snapshot_tag == "0.1.0-stable-27B"
    assert validated.pre_decay_snapshot_tokens == 27_000_000_000
    assert validated.curriculum_spec is not None
    assert ":2048," in validated.curriculum_spec
    assert ":4096," in validated.curriculum_spec
    assert ":8192," in validated.curriculum_spec
    assert ":32768," in validated.curriculum_spec
    assert validated.curriculum_spec.endswith(":65536")

    cmd = build_torchrun_command(validated)
    assert "--curriculum" in cmd
    assert cmd[cmd.index("--curriculum") + 1] == validated.curriculum_spec
    assert "--r2-cache-dir" in cmd
    assert cmd[cmd.index("--r2-cache-dir") + 1] == "/tmp/gorgon-cache"
    assert "--ckpt-every-minutes" in cmd
    assert cmd[cmd.index("--ckpt-every-minutes") + 1] == "15"

    # CLI plan --json exposes snapshot metadata and curriculum
    rc = cli_main([
        "plan",
        "--config", cfg_010,
        "--template", "8x-h100-sxm",
        "--total-tokens", "30000000000",
        "--decay-shape", "linear",
        "--json",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["pre_decay_snapshot_tag"] == "0.1.0-stable-27B"
    assert payload["pre_decay_snapshot_tokens"] == 27_000_000_000
    assert payload["curriculum_spec"] == validated.curriculum_spec

    # Out-of-range non-0.1.0 budgets (e.g. 20B or 40B) are still rejected without override
    with pytest.raises(ValueError, match="30B"):
        validate_plan(MVPPretrainPlan(config_path=cfg_010, total_tokens=20_000_000_000))
    with pytest.raises(ValueError, match="30B"):
        validate_plan(MVPPretrainPlan(config_path=PROD_CONFIG, total_tokens=30_000_000_000))


def test_mvp_pretrain_cloud_type_forwarding_and_validation(capsys: pytest.CaptureFixture[str]) -> None:
    """#573: MVPPretrainPlan validates cloud_type and forwards --cloud-type to cloud_pod.py launch."""
    cfg_010 = str(REPO_ROOT / "config" / "gorgon-0.1.0.yaml")
    validated = validate_plan(
        MVPPretrainPlan(
            config_path=cfg_010,
            hardware_template="8x-h100-sxm",
            ep_size=8,
            total_tokens=30_000_000_000,
            cloud_type="COMMUNITY",
            hourly_rate_usd=21.52,
            max_budget_usd=350.0,
        )
    )
    pod_cmd = build_cloud_pod_command(validated)
    assert "--cloud-type" in pod_cmd
    assert pod_cmd[pod_cmd.index("--cloud-type") + 1] == "COMMUNITY"

    rc = cli_main([
        "plan",
        "--config", cfg_010,
        "--template", "8x-h100-sxm",
        "--ep-size", "8",
        "--total-tokens", "30000000000",
        "--cloud-type", "COMMUNITY",
        "--hourly-rate-usd", "21.52",
        "--json",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert "--cloud-type COMMUNITY" in payload["cloud_pod_command"]
    assert payload["projections"]["hourly_rate_usd"] == pytest.approx(21.52)

    with pytest.raises(ValueError, match="cloud_type"):
        validate_plan(MVPPretrainPlan(config_path=cfg_010, total_tokens=30_000_000_000, cloud_type="SPOT"))

    # Default cloud_type=None omits --cloud-type flag completely
    default_validated = validate_plan(
        MVPPretrainPlan(
            config_path=cfg_010,
            hardware_template="8x-h100-sxm",
            ep_size=8,
            total_tokens=30_000_000_000,
        )
    )
    assert "--cloud-type" not in build_cloud_pod_command(default_validated)

    # Adversarial invalid cloud_type values are rejected strictly
    for bad_cloud_type in ("community", " COMMUNITY ", "", "   ", "SPOT"):
        with pytest.raises(ValueError, match="cloud_type"):
            validate_plan(
                MVPPretrainPlan(
                    config_path=cfg_010,
                    total_tokens=30_000_000_000,
                    cloud_type=bad_cloud_type,
                )
            )

    # CLI rejects invalid --cloud-type values
    with pytest.raises(SystemExit) as exc_info:
        cli_main(["plan", "--config", cfg_010, "--total-tokens", "30000000000", "--cloud-type", "community"])
    assert exc_info.value.code == 2


def test_mvp_pretrain_provider_validation_and_forwarding(capsys: pytest.CaptureFixture[str]) -> None:
    """#614: MVPPretrainPlan rejects colab with exit code 2 and forwards non-default --provider."""
    cfg_010 = str(REPO_ROOT / "config" / "gorgon-0.1.0.yaml")

    # 1. Default provider='runpod' omits --provider for backwards compatibility
    rp_val = validate_plan(
        MVPPretrainPlan(
            config_path=cfg_010,
            hardware_template="4x-h100-sxm",
            ep_size=4,
            total_tokens=30_000_000_000,
        )
    )
    rp_cmd = build_cloud_pod_command(rp_val)
    assert "--provider" not in rp_cmd

    # 2. Shadeform and Vast forward --provider <name> to cloud_pod.py launch
    for prov in ("shadeform", "vast", "skypilot"):
        v = validate_plan(
            MVPPretrainPlan(
                config_path=cfg_010,
                hardware_template="4x-h100-sxm",
                ep_size=4,
                total_tokens=30_000_000_000,
                provider=prov,
            )
        )
        cmd = build_cloud_pod_command(v)
        assert "--provider" in cmd
        assert cmd[cmd.index("--provider") + 1] == prov

    rc_sf = cli_main([
        "plan",
        "--config", cfg_010,
        "--template", "4x-h100-sxm",
        "--total-tokens", "30000000000",
        "--provider", "shadeform",
        "--json",
    ])
    assert rc_sf == 0
    payload = json.loads(capsys.readouterr().out)
    assert "--provider shadeform" in payload["cloud_pod_command"]

    # 3. Colab is rejected by validate_plan() and exits with code 2 from CLI
    with pytest.raises(ValueError, match="colab"):
        validate_plan(
            MVPPretrainPlan(
                config_path=cfg_010,
                hardware_template="4x-a100-sxm4",
                ep_size=4,
                total_tokens=30_000_000_000,
                provider="colab",
            )
        )

    rc_colab = cli_main([
        "plan",
        "--config", cfg_010,
        "--template", "4x-a100-sxm4",
        "--total-tokens", "30000000000",
        "--provider", "colab",
    ])
    assert rc_colab == 2
    assert "Plan validation error:" in capsys.readouterr().err



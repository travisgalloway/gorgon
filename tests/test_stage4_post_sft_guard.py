"""Tests for Stage 4 post-SFT checkpoint provenance and ordering guard (#551)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.model.blocks import MambaConfig
from src.train.checkpoint import (
    load_config_sidecar,
    load_quant_sidecar,
    load_stage_provenance,
    save_stage_provenance,
    save_weights,
)
from src.train.mvp_rlvr import MVPRLVRPlan
from src.train.post_sft_guard import (
    POST_SFT_ALLOWED_STAGES,
    StageProvenanceError,
    build_stage_provenance,
    verify_post_sft_checkpoint,
)


def _tiny_cfg() -> MambaConfig:
    return MambaConfig(
        d_model=32,
        n_layers=2,
        vocab_size=64,
        seq_len=16,
        d_state=8,
        d_conv=4,
        expand=2,
        head_dim=16,
    )


def test_provenance_save_weights_roundtrip_and_config_sidecar_clean(tmp_path: Path, capsys):
    weights_path = tmp_path / "weights.safetensors"
    cfg = _tiny_cfg()
    meta = build_stage_provenance(
        "sft",
        sft_completed=True,
        sft_steps=120,
        multi_turn=True,
        source_checkpoint="runs/pretrain/weights.safetensors",
    )
    save_weights({"w": np.zeros((2, 2), dtype=np.float32)}, str(weights_path), config=cfg, stage_meta=meta)

    loaded_meta = load_stage_provenance(str(weights_path))
    assert loaded_meta == meta

    loaded_cfg = load_config_sidecar(str(weights_path))
    captured = capsys.readouterr()
    assert loaded_cfg == cfg
    assert "dropping fields unknown" not in captured.out
    assert load_quant_sidecar(str(weights_path)) is None


def test_provenance_backward_compatibility_for_pretrain_and_quant_sidecars(tmp_path: Path):
    weights_path = tmp_path / "pretrain.safetensors"
    cfg = _tiny_cfg()
    quant = {"mode": "int8", "group_size": 32, "targets": ["blocks.0"]}
    save_weights({"w": np.ones((2, 2), dtype=np.float32)}, str(weights_path), config=cfg, quant=quant)

    assert load_stage_provenance(str(weights_path)) is None
    assert load_config_sidecar(str(weights_path)) == cfg
    assert load_quant_sidecar(str(weights_path)) == quant

    # Attaching stage_meta preserves existing config and quant blocks atomically
    sft_meta = build_stage_provenance("sft", sft_completed=True, sft_steps=42, multi_turn=True)
    save_stage_provenance(str(weights_path), sft_meta)
    assert load_stage_provenance(str(weights_path)) == sft_meta
    assert load_config_sidecar(str(weights_path)) == cfg
    assert load_quant_sidecar(str(weights_path)) == quant


def test_provenance_sidecar_without_config(tmp_path: Path):
    weights_path = tmp_path / "meta_only.safetensors"
    meta = build_stage_provenance("sft", sft_completed=True, sft_steps=10)
    save_weights({"w": np.zeros((2,), dtype=np.float32)}, str(weights_path), stage_meta=meta)
    assert load_stage_provenance(str(weights_path)) == meta


@pytest.mark.parametrize(
    "bad_meta,match",
    [
        (None, "missing post-SFT provenance"),
        ({"stage": "pretrain", "sft_completed": False}, "stage='pretrain'"),
        ({"stage": "pretrain", "sft_completed": True}, "stage='pretrain'"),
        ({"stage": "dpo", "sft_completed": False}, "sft_completed=False"),
        ({"stage": "sft", "sft_completed": False}, "sft_completed=False"),
        ({"stage": "sft", "sft_completed": "yes"}, "sft_completed='yes'"),
        ({"stage": "unknown_stage", "sft_completed": True}, "unsupported stage"),
        ({"stage": "sft", "sft_completed": True, "sft_steps": 0}, "invalid sft_steps"),
        ({"stage": "sft", "sft_completed": True, "sft_steps": -5}, "invalid sft_steps"),
        ({"stage": "sft", "sft_completed": True, "sft_steps": True}, "invalid sft_steps"),
        (
            {"stage": "sft", "sft_completed": True, "sft_steps": 10, "source_checkpoint": "claude-distill/w.safetensors"},
            "non-Gorgon/proprietary",
        ),
        (
            {"stage": "sft", "sft_completed": True, "sft_steps": 10, "teacher": "openai/gpt-4"},
            "non-Gorgon/proprietary",
        ),
        (
            {"stage": "sft", "sft_completed": True, "sft_steps": 10, "origin": "external_teacher"},
            "non-Gorgon/proprietary",
        ),
    ],
)
def test_verify_post_sft_checkpoint_rejects_zero_sft_and_invalid(tmp_path: Path, bad_meta, match):
    ckpt = tmp_path / "weights.safetensors"
    ckpt.write_bytes(b"")
    if bad_meta is not None:
        save_stage_provenance(str(ckpt), bad_meta)

    with pytest.raises(StageProvenanceError, match=match):
        verify_post_sft_checkpoint(ckpt)


@pytest.mark.parametrize(
    "raw_bytes,match",
    [
        (b"{corrupted json", "corrupted or unreadable"),
        (b"\xff\xfe\xfd", "corrupted or unreadable"),
        (b'{"stage_meta": "sft"}', "missing post-SFT provenance"),
        (b'{"stage_meta": ["sft"]}', "missing post-SFT provenance"),
        (b"[]", "missing post-SFT provenance"),
    ],
)
def test_verify_post_sft_checkpoint_rejects_corrupted_sidecar(tmp_path: Path, raw_bytes: bytes, match: str):
    ckpt = tmp_path / "corrupt.safetensors"
    ckpt.write_bytes(b"")
    Path(str(ckpt) + ".config.json").write_bytes(raw_bytes)
    with pytest.raises(StageProvenanceError, match=match):
        verify_post_sft_checkpoint(ckpt)


@pytest.mark.parametrize("stage", sorted(POST_SFT_ALLOWED_STAGES))
def test_verify_post_sft_checkpoint_accepts_valid_stages(tmp_path: Path, stage: str):
    ckpt = tmp_path / f"{stage}.safetensors"
    meta = build_stage_provenance(stage, sft_completed=True, sft_steps=25, multi_turn=True)
    save_stage_provenance(str(ckpt), meta)

    verified = verify_post_sft_checkpoint(ckpt)
    assert verified["stage"] == stage
    assert verified["sft_completed"] is True
    assert verify_post_sft_checkpoint(ckpt, require_multi_turn=True)["multi_turn"] is True


def test_verify_post_sft_checkpoint_enforces_multi_turn_when_requested(tmp_path: Path):
    ckpt = tmp_path / "single_turn_sft.safetensors"
    save_stage_provenance(
        str(ckpt),
        build_stage_provenance("sft", sft_completed=True, sft_steps=10, multi_turn=False),
    )
    assert verify_post_sft_checkpoint(ckpt, require_multi_turn=False)["sft_completed"] is True
    with pytest.raises(StageProvenanceError, match="multi_turn"):
        verify_post_sft_checkpoint(ckpt, require_multi_turn=True)


def test_rlvr_cli_enforce_post_sft_rejects_pretrain_checkpoint_before_model_load(tmp_path: Path):
    import scripts.rlvr as rlvr_cli

    ckpt = tmp_path / "pretrain.safetensors"
    ckpt.write_bytes(b"")
    save_stage_provenance(str(ckpt), {"stage": "pretrain", "sft_completed": False})
    problems = tmp_path / "problems.jsonl"
    problems.write_text(json.dumps({"prompt": "1+1=", "answer": "2"}) + "\n", encoding="utf-8")

    with pytest.raises(StageProvenanceError, match="stage='pretrain'"):
        rlvr_cli.main([
            "--init", str(ckpt),
            "--problems", str(problems),
            "--enforce-post-sft",
        ])


def test_mvp_rlvr_plan_emits_enforce_post_sft_flag():
    plan = MVPRLVRPlan()
    cmd = plan.build_rlvr_command(python_executable="python")
    assert "--enforce-post-sft" in cmd
    assert plan.to_dict()["enforce_post_sft"] is True

    plan_off = MVPRLVRPlan(enforce_post_sft=False)
    assert "--no-enforce-post-sft" in plan_off.build_rlvr_command(python_executable="python")


def test_sft_detect_multi_turn_metadata():
    import scripts.sft as sft_cli

    single_turn = [
        {"input_ids": [1, 2, 3, 4], "target_ids": [2, 3, 4, 5], "loss_mask": [0, 0, 1, 1]},
        {"input_ids": [1, 2, 3, 4], "target_ids": [2, 3, 4, 5], "loss_mask": [0, 1, 1, 0]},
    ]
    assert sft_cli._detect_multi_turn(single_turn) is False

    multi_turn_spans = [
        {"input_ids": [1, 2, 3, 4, 5, 6], "target_ids": [2, 3, 4, 5, 6, 7], "loss_mask": [0, 1, 1, 0, 1, 1]},
    ]
    assert sft_cli._detect_multi_turn(multi_turn_spans) is True
    assert sft_cli._detect_multi_turn(single_turn, {"instruct": {"multi_turn": True}}) is True

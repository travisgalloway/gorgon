"""Post-SFT ordering guard for Stage 4 RLVR, AZR, and SDPO (#551).

Pure RLVR applied directly to a small base model shrinks large-k `pass@k` coverage and
risks entropy collapse (arXiv:2504.13837). This portable guard verifies durable stage
provenance metadata (`stage_meta`) stored in `<weights>.config.json` before any Stage 4
RLVR, AZR self-play, or SDPO self-distillation run starts, and explicitly rejects
zero-SFT or pretraining-only checkpoints.

ABOVE THE SEAM — strictly portable (stdlib only; zero `mlx`, `torch`, or `bitsandbytes`
imports; registered in `tests/test_import_guard.py::PORTABLE_MODULES`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

from .checkpoint import load_stage_provenance

POST_SFT_ALLOWED_STAGES = frozenset({"sft", "rlvr", "azr", "sdpo", "dpo"})

# Disallowed external / proprietary / non-Gorgon provenance markers.
DISALLOWED_CHECKPOINT_PROVENANCE_MARKERS = (
    "claude",
    "anthropic",
    "openai",
    "gpt-",
    "chatgpt",
    "proprietary_teacher",
    "external_teacher",
    "deepseek-r1-distill",
    "non_gorgon",
)


class StageProvenanceError(ValueError):
    """Raised when a checkpoint lacks verified post-SFT provenance for Stage 4 training."""


def _iter_strings(obj: Any):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            yield from _iter_strings(k)
            yield from _iter_strings(v)
    elif isinstance(obj, (list, tuple, set)):
        for item in obj:
            yield from _iter_strings(item)


def _check_clean_gorgon_provenance(ckpt_str: str, prov: Mapping[str, Any]) -> None:
    for text in _iter_strings(prov):
        lowered = text.lower()
        for marker in DISALLOWED_CHECKPOINT_PROVENANCE_MARKERS:
            if marker in lowered:
                raise StageProvenanceError(
                    f"Checkpoint {ckpt_str!r} contains disallowed non-Gorgon/proprietary "
                    f"provenance marker {marker!r}; Stage 4 training strictly requires "
                    "clean-license Gorgon checkpoints."
                )


def build_stage_provenance(
    stage: str,
    *,
    sft_completed: bool,
    sft_steps: Optional[int] = None,
    multi_turn: bool = False,
    source_checkpoint: Optional[str] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a normalized `stage_meta` provenance dict for checkpoint sidecars."""
    stage_norm = str(stage).strip().lower()
    if not stage_norm:
        raise ValueError("stage must be a non-empty string")
    if not isinstance(sft_completed, bool):
        raise ValueError(f"sft_completed must be a bool, got {sft_completed!r}")
    if sft_steps is not None:
        if isinstance(sft_steps, bool) or not isinstance(sft_steps, int) or sft_steps < 0:
            raise ValueError(f"sft_steps must be a non-negative int, got {sft_steps!r}")
    if not isinstance(multi_turn, bool):
        raise ValueError(f"multi_turn must be a bool, got {multi_turn!r}")

    meta: Dict[str, Any] = {
        "stage": stage_norm,
        "sft_completed": sft_completed,
        "multi_turn": multi_turn,
    }
    if sft_steps is not None:
        meta["sft_steps"] = int(sft_steps)
    if source_checkpoint is not None:
        meta["source_checkpoint"] = str(source_checkpoint)
    if extra:
        for k, v in extra.items():
            if k not in meta:
                meta[k] = v
    return meta


def verify_post_sft_checkpoint(
    checkpoint_path: Union[str, Path],
    *,
    require_multi_turn: bool = False,
    explicit_provenance: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Verify that `checkpoint_path` completed SFT before allowing Stage 4 RLVR/AZR/SDPO.

    Rejects missing provenance, `stage == "pretrain"`, `sft_completed != True`, unknown
    stages, or missing `multi_turn=True` when `require_multi_turn=True`.

    Returns the validated provenance dict on success; raises `StageProvenanceError`
    otherwise.
    """
    ckpt_str = str(checkpoint_path)
    if explicit_provenance is not None:
        if not isinstance(explicit_provenance, Mapping):
            raise StageProvenanceError(
                f"Invalid stage provenance for checkpoint {ckpt_str!r}: expected mapping, "
                f"got {type(explicit_provenance).__name__}; refusing zero-SFT RLVR/AZR/SDPO."
            )
        prov = dict(explicit_provenance)
    else:
        try:
            loaded = load_stage_provenance(ckpt_str)
        except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
            raise StageProvenanceError(
                f"Checkpoint {ckpt_str!r} has a corrupted or unreadable stage provenance "
                f"sidecar (`<weights>.config.json`): {exc}; refusing zero-SFT RLVR/AZR/SDPO."
            ) from exc
        if loaded is None:
            raise StageProvenanceError(
                f"Checkpoint {ckpt_str!r} is missing post-SFT provenance (`stage_meta` "
                "in `<weights>.config.json`); zero-SFT RLVR/AZR/SDPO is disallowed "
                "(arXiv:2504.13837). Run SFT (`scripts/sft.py`) first."
            )
        prov = dict(loaded)

    _check_clean_gorgon_provenance(ckpt_str, prov)

    raw_stage = prov.get("stage")
    stage = str(raw_stage).strip().lower() if isinstance(raw_stage, str) else ""
    if stage == "pretrain":
        raise StageProvenanceError(
            f"Checkpoint {ckpt_str!r} has stage='pretrain'; zero-SFT RLVR/AZR/SDPO on a "
            "pretrained base checkpoint is explicitly disallowed (arXiv:2504.13837). "
            "Complete SFT first."
        )
    if stage not in POST_SFT_ALLOWED_STAGES:
        raise StageProvenanceError(
            f"Checkpoint {ckpt_str!r} has unsupported stage={raw_stage!r}; expected one "
            f"of {sorted(POST_SFT_ALLOWED_STAGES)} for Stage 4 post-SFT training."
        )

    if prov.get("sft_completed") is not True:
        raise StageProvenanceError(
            f"Checkpoint {ckpt_str!r} has sft_completed={prov.get('sft_completed')!r}; "
            "zero-SFT RLVR/AZR/SDPO is disallowed (arXiv:2504.13837). Complete SFT first."
        )

    if "sft_steps" in prov and prov["sft_steps"] is not None:
        sft_steps = prov["sft_steps"]
        if isinstance(sft_steps, bool) or not isinstance(sft_steps, int) or sft_steps <= 0:
            raise StageProvenanceError(
                f"Checkpoint {ckpt_str!r} has invalid sft_steps={sft_steps!r}; expected "
                "a positive integer count of completed SFT steps."
            )

    if require_multi_turn and prov.get("multi_turn") is not True:
        raise StageProvenanceError(
            f"Checkpoint {ckpt_str!r} has multi_turn={prov.get('multi_turn')!r}; "
            "multi-turn SFT provenance (`multi_turn=True`) is required for this Stage 4 run."
        )

    return prov

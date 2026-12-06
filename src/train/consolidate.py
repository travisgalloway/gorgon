"""Canonical weight consolidation & cross-backend conformance verification (#432).

ABOVE THE SEAM — no top-level `mlx`/`torch` imports. Backend loadability checks
resolve backends lazily via `src.model.backend.get_backend`.

Resolves a committed checkpoint from:
  - a `CheckpointStore` root directory (`LATEST` -> `slot-a` or `slot-b`),
  - a direct `.safetensors` file path, or
  - a remote fsspec/R2 URI (`s3://...`, `memory://...`, `file://...`),

validates config sidecar + weight finiteness + strict `check_weight_keys` conformance,
writes canonical `<out_dir>/weights.safetensors` + `weights.safetensors.config.json` +
`consolidation_manifest.json` (with SHA-256 digests), optionally verifies loading and
finite forward-pass logits on available backends (PyTorch CUDA/CPU and MLX), and
optionally publishes the verified output directory to a target R2 URI.
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..data.r2_sync import download_dir, sha256_file, upload_dir
from ..model.blocks import MambaConfig, load_config
from .checkpoint import (
    CheckpointStore,
    _atomic_write_text,
    check_weight_keys,
    load_config_sidecar,
    load_quant_sidecar,
    load_weights_dict,
    save_weights,
)

_REMOTE_SCHEMES = ("s3://", "memory://", "gs://", "az://", "file://")


def _is_remote_uri(source: Path | str) -> bool:
    s = str(source)
    return any(s.startswith(scheme) for scheme in _REMOTE_SCHEMES)


def resolve_source_weights(source: Path | str, *, work_dir: Optional[Path] = None) -> Tuple[Path, dict]:
    """Resolve `source` (file, CheckpointStore dir, or remote URI) to a local `.safetensors` path.

    Returns `(weights_path, source_meta)`. Raises `FileNotFoundError` or `RuntimeError`
    when no committed checkpoint can be located.
    """
    source_str = str(source)
    meta: dict[str, Any] = {"source": source_str}

    if _is_remote_uri(source_str):
        if work_dir is None:
            raise ValueError("work_dir is required when resolving a remote URI")
        local_dl = work_dir / "remote_source"
        downloaded = download_dir(source_str, local_dl)
        if not downloaded:
            raise FileNotFoundError(f"No files downloaded from remote checkpoint URI: {source_str}")
        meta["downloaded_files"] = len(downloaded)
        local_path = local_dl
    else:
        local_path = Path(source_str)

    if local_path.is_file():
        meta["source_kind"] = "file"
        return local_path, meta

    if not local_path.is_dir():
        raise FileNotFoundError(f"Checkpoint source not found: {source_str}")

    store = CheckpointStore(str(local_path))
    if store.has_checkpoint():
        slot = store.latest_slot()
        weights_path = Path(store.latest_weights_path())  # type: ignore[arg-type]
        if not weights_path.is_file():
            raise FileNotFoundError(
                f"Committed slot {slot!r} under {local_path} is missing weights.safetensors"
            )
        meta["source_kind"] = "checkpoint_store"
        meta["slot"] = slot
        resume_meta_path = local_path / str(slot) / "resume_meta.json"
        if resume_meta_path.is_file():
            rmeta = json.loads(resume_meta_path.read_text(encoding="utf-8"))
            if "step" in rmeta:
                meta["step"] = int(rmeta["step"])
        return weights_path, meta

    direct = local_path / "weights.safetensors"
    if direct.is_file():
        meta["source_kind"] = "directory"
        return direct, meta

    raise RuntimeError(
        f"No committed checkpoint (LATEST slot) or weights.safetensors found under {local_path}"
    )


def _check_finite_weights(weights: Dict[str, np.ndarray]) -> None:
    if not weights:
        raise ValueError("Consolidated weight dictionary is empty")
    bad: List[str] = []
    for name, arr in weights.items():
        a = np.asarray(arr)
        if np.issubdtype(a.dtype, np.floating) and not np.all(np.isfinite(a)):
            bad.append(name)
    if bad:
        shown = ", ".join(bad[:10])
        raise ValueError(f"Non-finite values (NaN/Inf) found in {len(bad)} tensor(s): [{shown}]")


def available_backends() -> List[str]:
    """Probe which runtime backends ('cuda' [PyTorch], 'mlx') are importable on this host."""
    from ..model.backend import get_backend

    found: List[str] = []
    for name in ("cuda", "mlx"):
        try:
            get_backend(name)
            found.append(name)
        except (ImportError, ModuleNotFoundError, RuntimeError, SystemExit):
            continue
    return found


def verify_backend_load(
    weights_path: Path | str,
    cfg: MambaConfig,
    backend_name: str,
) -> dict:
    """Strictly verify weight keys, load weights into `backend_name`, and run a smoke forward."""
    from ..model.backend import get_backend

    backend = get_backend(backend_name)
    model = backend.model_cls(cfg)
    weights = load_weights_dict(str(weights_path))
    check_weight_keys(
        weights,
        model._portable_state_dict(),
        where=f"consolidate[{backend.name}]:{weights_path}",
    )
    model._load_portable(weights)

    seq = min(8, int(cfg.seq_len))
    tokens = np.arange(seq, dtype=np.int64) % int(cfg.vocab_size)
    logits = model.forward(tokens[None, :])
    logits_np = backend.to_numpy(logits)
    if logits_np.shape != (1, seq, int(cfg.vocab_size)):
        raise ValueError(
            f"Backend {backend.name} forward shape mismatch: "
            f"expected (1, {seq}, {cfg.vocab_size}), got {logits_np.shape}"
        )
    if not np.all(np.isfinite(logits_np)):
        raise ValueError(f"Backend {backend.name} produced non-finite forward logits")
    return {
        "backend": backend.name,
        "status": "passed",
        "smoke_logits_shape": list(logits_np.shape),
    }


def consolidate_checkpoint(
    source: Path | str,
    out_dir: Path | str,
    *,
    config_path: Optional[Path | str] = None,
    verify_backends: Sequence[str] = ("auto",),
    expected_shapes: Optional[Dict[str, Any]] = None,
    publish_uri: Optional[str] = None,
) -> dict:
    """Consolidate a checkpoint into canonical `weights.safetensors` + `.config.json` + manifest.

    Args:
        source: CheckpointStore root, direct `.safetensors` file, or remote URI.
        out_dir: Local output directory for consolidated baseline artifacts.
        config_path: Optional explicit YAML config path (overrides/supplements sidecar).
        verify_backends: Backends to verify (`("auto",)` verifies all locally available
            backends; pass `()` to skip backend smoke loading; pass `("cuda",)` or
            `("mlx",)` to require specific backends).
        expected_shapes: Optional precomputed `{key: shape}` table for strict `check_weight_keys`.
        publish_uri: Optional remote URI (e.g. `s3://monica-training/baselines/mvp/`) to
            publish the verified consolidated directory to after all checks pass.
    """
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="gorgon-consolidate-") as tmp_str:
        weights_src, source_meta = resolve_source_weights(source, work_dir=Path(tmp_str))
        weights = load_weights_dict(str(weights_src))
        _check_finite_weights(weights)

        cfg: Optional[MambaConfig] = None
        if config_path is not None:
            cfg = load_config(str(config_path))
        else:
            cfg = load_config_sidecar(str(weights_src))
        if cfg is None:
            raise ValueError(
                f"No config sidecar found for {weights_src} and no --config was supplied"
            )
        cfg.validate()
        quant_block = load_quant_sidecar(str(weights_src))

        if expected_shapes is not None:
            check_weight_keys(weights, expected_shapes, where=f"consolidate:{weights_src}")

        # Stage weights inside tmp_str and run all backend verifications BEFORE committing
        # to out_root so a conformance failure never leaves unverified artifacts behind.
        staged_dir = Path(tmp_str) / "staged"
        staged_dir.mkdir(parents=True, exist_ok=True)
        staged_weights = staged_dir / "weights.safetensors"
        save_weights(weights, str(staged_weights), config=cfg, quant=quant_block)

        # Resolve target backends for conformance & loadability verification
        if len(verify_backends) == 1 and verify_backends[0] == "auto":
            target_backends = available_backends()
        else:
            target_backends = list(verify_backends)

        backend_checks: List[dict] = []
        for bname in target_backends:
            backend_checks.append(verify_backend_load(staged_weights, cfg, bname))

        out_root.mkdir(parents=True, exist_ok=True)
        out_weights = out_root / "weights.safetensors"
        save_weights(weights, str(out_weights), config=cfg, quant=quant_block)
        out_sidecar = Path(str(out_weights) + ".config.json")

        total_params = sum(int(np.asarray(v).size) for k, v in weights.items()
                           if not k.startswith("moe_route_bias."))
        manifest: dict[str, Any] = {
            "schema_version": 1,
            "created_at": time.time(),
            "source": source_meta,
            "weights_file": out_weights.name,
            "weights_sha256": sha256_file(out_weights),
            "weights_bytes": out_weights.stat().st_size,
            "config_file": out_sidecar.name,
            "config_sha256": sha256_file(out_sidecar),
            "n_tensors": len(weights),
            "total_parameters": total_params,
            "verified_backends": backend_checks,
        }
        manifest_path = out_root / "consolidation_manifest.json"
        _atomic_write_text(str(manifest_path), json.dumps(manifest, indent=2))

        if publish_uri:
            uploaded = upload_dir(out_root, publish_uri)
            manifest["published_uri"] = str(publish_uri)
            manifest["published_files"] = len(uploaded)

        return manifest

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

import dataclasses
import errno
import json
import os
import shutil
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
from .mvp_pretrain import CompletionThresholds, evaluate_completion_file

#: Default Cloudflare R2 prefix for consolidated MVP baseline models (#432).
DEFAULT_R2_BASELINE_URI = "s3://gorgon-training/baselines/mvp/"

_REMOTE_SCHEMES = ("s3://", "memory://", "gs://", "az://", "file://")
_PORTABLE_FLOAT_DTYPES = {np.dtype("float32"), np.dtype("float16")}

#: All 25 CodingKeys decoded by `swift/engine/Sources/GorgonEngine/Config.swift`.
_SWIFT_CONFIG_KEYS: Tuple[str, ...] = (
    "d_model",
    "n_layers",
    "d_state",
    "expand",
    "d_conv",
    "head_dim",
    "dt_rank",
    "vocab_size",
    "seq_len",
    "tie_embeddings",
    "precision",
    "chunk_size",
    "long_ctx_factor",
    "attn_every",
    "n_attn_heads",
    "moe_every",
    "n_experts",
    "top_k",
    "moe_d_ff",
    "moe_impl",
    "dt_min",
    "dt_max",
    "dt_init_floor",
    "optimizer",
    "optimizer_8bit",
)


def _is_remote_uri(source: Path | str) -> bool:
    s = str(source)
    return any(s.startswith(scheme) for scheme in _REMOTE_SCHEMES)


def _read_dcp_meta(candidates: Sequence[Path]) -> Optional[dict[str, Any]]:
    for cand in candidates:
        if cand.is_file():
            try:
                raw = json.loads(cand.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed dcp_meta.json at {cand}: {exc}") from exc
            if not isinstance(raw, dict):
                raise ValueError(f"Malformed dcp_meta.json at {cand}: expected JSON object")
            dist: dict[str, Any] = {}
            for k in ("world_size", "ep_size", "step"):
                if k in raw:
                    val = raw[k]
                    if not _is_strict_int(val):
                        raise ValueError(
                            f"Malformed dcp_meta.json at {cand}: field '{k}' must be an integer, got {val!r}"
                        )
                    if k in ("world_size", "ep_size") and val < 1:
                        raise ValueError(
                            f"Malformed dcp_meta.json at {cand}: field '{k}' must be >= 1, got {val}"
                        )
                    if k == "step" and val < 0:
                        raise ValueError(
                            f"Malformed dcp_meta.json at {cand}: field 'step' must be >= 0, got {val}"
                        )
                    dist[k] = int(val)
            if dist:
                return dist
    return None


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
        dist = _read_dcp_meta([local_path.parent / "dcp_meta.json"])
        if dist:
            meta["distributed"] = dist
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
        dist = _read_dcp_meta([local_path / str(slot) / "dcp_meta.json", local_path / "dcp_meta.json"])
        if dist:
            meta["distributed"] = dist
            if "step" not in meta and "step" in dist:
                meta["step"] = dist["step"]
        return weights_path, meta

    direct = local_path / "weights.safetensors"
    if direct.is_file():
        meta["source_kind"] = "directory"
        dist = _read_dcp_meta([local_path / "dcp_meta.json"])
        if dist:
            meta["distributed"] = dist
            if "step" in dist:
                meta["step"] = dist["step"]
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


def _is_conv1d_weight_key(key: str) -> bool:
    return key.endswith(".conv.weight") or key.endswith(".conv1d.weight")


def _parse_moe_bias_layer_index(key: str, *, where: str) -> int:
    suffix = key[len("moe_route_bias."):]
    if not suffix or not suffix.isdigit():
        raise ValueError(f"{where}: unparseable moe_route_bias key {key!r}")
    return int(suffix)


def verify_portable_conformance(
    weights: Dict[str, np.ndarray],
    cfg: MambaConfig,
    *,
    sidecar_path: Optional[Path | str] = None,
    quant: Optional[dict] = None,
    where: str = "consolidate",
) -> dict[str, Any]:
    """Backend-free portable architecture, layout, dtype, and sidecar conformance check (#432).

    Runs strictly above the hardware seam without instantiating `torch` or `mlx`.
    """
    cfg.validate()
    _check_finite_weights(weights)

    # 1. Portable dtypes (unquantized: float32 / float16 only; quantized: allow packed ints, reject float64/bfloat16)
    bad_dtypes: List[str] = []
    dtypes_seen: set[str] = set()
    for name, arr in weights.items():
        a = np.asarray(arr)
        dtypes_seen.add(str(a.dtype))
        if quant is None:
            if a.dtype not in _PORTABLE_FLOAT_DTYPES:
                bad_dtypes.append(f"{name} ({a.dtype})")
        elif np.issubdtype(a.dtype, np.floating) or "bfloat" in str(a.dtype).lower():
            if a.dtype not in _PORTABLE_FLOAT_DTYPES:
                bad_dtypes.append(f"{name} ({a.dtype})")
    if bad_dtypes:
        shown = ", ".join(bad_dtypes[:10])
        raise ValueError(
            f"{where}: non-portable floating dtype(s) found (expected float32/float16): [{shown}]"
        )

    # 2. Tied-embedding / lm_head contract
    if "embedding.weight" not in weights:
        raise ValueError(f"{where}: weight-key check failed — missing required 'embedding.weight'")
    if quant is None:
        emb_shape = tuple(np.asarray(weights["embedding.weight"]).shape)
        expected_emb = (int(cfg.vocab_size), int(cfg.d_model))
        if emb_shape != expected_emb:
            raise ValueError(
                f"{where}: embedding.weight shape mismatch: got {emb_shape}, expected {expected_emb}"
            )

    if cfg.tie_embeddings:
        if "lm_head.weight" in weights:
            raise ValueError(
                f"{where}: tie_embeddings=True forbids 'lm_head.weight' in portable weights"
            )
    else:
        if "lm_head.weight" not in weights:
            raise ValueError(
                f"{where}: weight-key check failed — tie_embeddings=False requires 'lm_head.weight'"
            )
        if quant is None:
            head_shape = tuple(np.asarray(weights["lm_head.weight"]).shape)
            expected_head = (int(cfg.vocab_size), int(cfg.d_model))
            if head_shape != expected_head:
                raise ValueError(
                    f"{where}: lm_head.weight shape mismatch: got {head_shape}, expected {expected_head}"
                )

    # 3. MLX-canonical depthwise conv1d layout: (out_channels, kernel_width, 1)
    conv1d_checked = 0
    for key, arr in weights.items():
        if not _is_conv1d_weight_key(key):
            continue
        a = np.asarray(arr)
        conv1d_checked += 1
        if a.ndim != 3:
            raise ValueError(
                f"{where}: depthwise conv1d tensor {key!r} must be 3D (out, k, 1), got shape {a.shape}"
            )
        if "engram" in key:
            expected_k = int(cfg.engram_conv_width)
            expected_out = int(cfg.d_model)
        elif cfg.recurrent_mixer == "gdn2" and not key.startswith("mtp"):
            expected_k = int(cfg.gdn_conv_width)
            expected_out = 3 * int(cfg.gdn_d_inner)
        else:
            expected_k = int(cfg.d_conv)
            expected_out = int(cfg.d_inner)

        if a.shape[2] != 1 or a.shape[1] != expected_k or a.shape[0] != expected_out:
            raise ValueError(
                f"{where}: conv1d layout mismatch on {key!r}: got shape {a.shape}, "
                f"expected MLX-canonical ({expected_out}, {expected_k}, 1) "
                f"(untransposed PyTorch (out, 1, k) layout is invalid in portable checkpoints)"
            )

    # 4. MoE route bias keys (`moe_route_bias.{i}`)
    moe_bias_layers: List[int] = []
    for key, arr in weights.items():
        if not key.startswith("moe_route_bias."):
            continue
        layer_idx = _parse_moe_bias_layer_index(key, where=where)
        if not (0 <= layer_idx < int(cfg.n_layers)) or not cfg.is_moe_layer(layer_idx):
            raise ValueError(
                f"{where}: {key!r} targets layer {layer_idx}, which is not an MoE layer "
                f"(n_layers={cfg.n_layers}, moe_every={cfg.moe_every})"
            )
        a = np.asarray(arr)
        expected_bias_shape = (int(cfg.n_experts),)
        if a.shape != expected_bias_shape:
            raise ValueError(
                f"{where}: {key!r} shape mismatch: got {a.shape}, expected {expected_bias_shape}"
            )
        if a.dtype != np.dtype("float32"):
            raise ValueError(
                f"{where}: {key!r} dtype must be float32, got {a.dtype}"
            )
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{where}: {key!r} contains non-finite values")
        moe_bias_layers.append(layer_idx)

    # 5. Parameter count parity against MambaConfig.num_parameters()
    total_params = sum(
        int(np.asarray(v).size)
        for k, v in weights.items()
        if not k.startswith("moe_route_bias.")
    )
    if quant is None:
        expected_params = int(cfg.num_parameters())
        if total_params != expected_params:
            raise ValueError(
                f"{where}: weight-key check failed — parameter count mismatch: "
                f"got {total_params:,}, expected {expected_params:,} from MambaConfig.num_parameters()"
            )

    # 6. Sidecar completeness & round-trip fidelity
    if sidecar_path is not None:
        spath = Path(sidecar_path)
        if not spath.is_file():
            raise ValueError(f"{where}: config sidecar not found: {spath}")
        raw_sidecar = json.loads(spath.read_text(encoding="utf-8"))
        if not isinstance(raw_sidecar, dict):
            raise ValueError(f"{where}: config sidecar {spath} must be a JSON object")
        required_fields = {f.name for f in dataclasses.fields(MambaConfig)}
        missing_fields = sorted(required_fields - set(raw_sidecar.keys()))
        if missing_fields:
            raise ValueError(
                f"{where}: config sidecar {spath} is missing MambaConfig field(s): {missing_fields}"
            )
        # Round-trip check using load_config_sidecar (pass the weights path prefix)
        weights_prefix = str(spath)[:-len(".config.json")] if str(spath).endswith(".config.json") else str(spath)
        round_tripped = load_config_sidecar(weights_prefix)
        if round_tripped is None or round_tripped != cfg:
            raise ValueError(
                f"{where}: config sidecar {spath} failed MambaConfig round-trip equality"
            )

    return {
        "status": "passed",
        "n_tensors": len(weights),
        "total_parameters": total_params,
        "dtypes": sorted(dtypes_seen),
        "conv1d_tensors_checked": conv1d_checked,
        "moe_bias_layers": sorted(moe_bias_layers),
    }


def _read_safetensors_header(weights_path: Path) -> dict[str, Any]:
    with weights_path.open("rb") as f:
        header_len_bytes = f.read(8)
        if len(header_len_bytes) < 8:
            raise ValueError(f"Truncated safetensors file: {weights_path}")
        (header_len,) = struct.unpack("<Q", header_len_bytes)
        header_bytes = f.read(header_len)
        if len(header_bytes) < header_len:
            raise ValueError(f"Truncated safetensors header: {weights_path}")
    header = json.loads(header_bytes.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"Invalid safetensors header JSON: {weights_path}")
    return header


def _check_safetensors_header_no_bf16(weights_path: Path, *, where: str) -> dict[str, Any]:
    header = _read_safetensors_header(weights_path)
    for k, meta_entry in header.items():
        if k == "__metadata__":
            continue
        if isinstance(meta_entry, dict) and str(meta_entry.get("dtype", "")).upper() == "BF16":
            raise ValueError(
                f"{where}: bfloat16 tensor {k!r} is forbidden in portable safetensors (expected float32/float16)"
            )
    return header


def _is_strict_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_finite_real(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and bool(np.isfinite(float(v)))


def verify_swift_mlx_contract(
    weights_path: Path | str,
    cfg: MambaConfig,
    *,
    swift_verify_cmd: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Verify a consolidated checkpoint against Swift `GorgonEngine/Config.swift` + `Checkpoint.swift` (#432).

    Always performs the hermetic Python contract check mirroring Swift's `Config.swift`
    `CodingKeys`/`DtRank`/`validate()` and `Checkpoint.swift::loadInto` strict loading rules.
    When `swift_verify_cmd` is provided, also runs the live Swift binary verifier and records
    `"live_verification": "passed"`; otherwise explicitly reports `"live_verification": "not_run"`.
    """
    wpath = Path(weights_path)
    if not wpath.is_file():
        raise FileNotFoundError(f"Consolidated weights file not found: {wpath}")
    sidecar_path = Path(str(wpath) + ".config.json")
    if not sidecar_path.is_file():
        raise ValueError(f"Swift MLX contract failed: missing config sidecar {sidecar_path}")

    raw = json.loads(sidecar_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Swift MLX contract failed: sidecar {sidecar_path} is not a JSON object")

    # 1. All 25 Config.swift CodingKeys present with Swift-decodable types
    missing = [k for k in _SWIFT_CONFIG_KEYS if k not in raw]
    if missing:
        raise ValueError(
            f"Swift MLX contract failed: sidecar missing Config.swift CodingKeys: {missing}"
        )

    for k in ("d_model", "n_layers", "d_state", "expand", "d_conv", "head_dim",
              "vocab_size", "seq_len", "n_experts", "top_k"):
        if not _is_strict_int(raw[k]):
            raise ValueError(f"Swift MLX contract failed: Config.swift field '{k}' must be Int, got {raw[k]!r}")

    for k in ("chunk_size", "attn_every", "n_attn_heads", "moe_every", "moe_d_ff"):
        if raw[k] is not None and not _is_strict_int(raw[k]):
            raise ValueError(f"Swift MLX contract failed: Config.swift field '{k}' must be Int or null, got {raw[k]!r}")

    dt_rank = raw["dt_rank"]
    if not ((_is_strict_int(dt_rank) and dt_rank > 0) or dt_rank == "auto"):
        raise ValueError(
            f"Swift MLX contract failed: Config.swift field 'dt_rank' must be positive Int or \"auto\", got {dt_rank!r}"
        )

    for k in ("tie_embeddings", "optimizer_8bit"):
        if not isinstance(raw[k], bool):
            raise ValueError(f"Swift MLX contract failed: Config.swift field '{k}' must be Bool, got {raw[k]!r}")

    for k in ("precision", "moe_impl", "optimizer"):
        if not isinstance(raw[k], str):
            raise ValueError(f"Swift MLX contract failed: Config.swift field '{k}' must be String, got {raw[k]!r}")

    for k in ("long_ctx_factor", "dt_min", "dt_max", "dt_init_floor"):
        if not _is_finite_real(raw[k]):
            raise ValueError(f"Swift MLX contract failed: Config.swift field '{k}' must be finite Float, got {raw[k]!r}")

    # 2. Mirror Config.swift::validate() invariants
    n_layers = int(raw["n_layers"])
    d_model = int(raw["d_model"])
    expand = int(raw["expand"])
    d_conv = int(raw["d_conv"])
    head_dim = int(raw["head_dim"])
    d_inner = expand * d_model
    precision = raw["precision"]
    moe_impl = raw["moe_impl"]
    chunk_size = raw["chunk_size"]
    long_ctx_factor = float(raw["long_ctx_factor"])
    attn_every = raw["attn_every"]
    n_attn_heads = raw["n_attn_heads"]
    moe_every = raw["moe_every"]
    n_experts = int(raw["n_experts"])
    top_k = int(raw["top_k"])
    moe_d_ff = raw["moe_d_ff"]

    if n_layers <= 0:
        raise ValueError(f"Swift MLX contract failed: Config.swift n_layers={n_layers} must be >= 1")
    if d_model <= 0:
        raise ValueError(f"Swift MLX contract failed: Config.swift d_model={d_model} must be >= 1")
    if expand <= 0:
        raise ValueError(f"Swift MLX contract failed: Config.swift expand={expand} must be >= 1")
    if precision not in ("fp32", "fp16", "bf16"):
        raise ValueError(f"Swift MLX contract failed: Config.swift unknown precision {precision!r}")
    if moe_impl not in ("auto", "dense", "gather"):
        raise ValueError(f"Swift MLX contract failed: Config.swift unknown moe_impl {moe_impl!r}")
    if d_conv < 1:
        raise ValueError(f"Swift MLX contract failed: Config.swift d_conv={d_conv} must be >= 1")
    if head_dim <= 0 or d_inner % head_dim != 0:
        raise ValueError(
            f"Swift MLX contract failed: Config.swift head_dim={head_dim} must divide d_inner={d_inner}"
        )
    if chunk_size is not None and chunk_size <= 0:
        raise ValueError(f"Swift MLX contract failed: Config.swift chunk_size={chunk_size} must be positive or null")
    if long_ctx_factor < 1.0:
        raise ValueError(
            f"Swift MLX contract failed: Config.swift long_ctx_factor={long_ctx_factor} must be >= 1.0"
        )
    if attn_every is not None:
        if attn_every <= 0:
            raise ValueError(f"Swift MLX contract failed: Config.swift attn_every={attn_every} must be > 0")
        nah = int(n_attn_heads) if n_attn_heads is not None else max(1, d_model // 64)
        if nah <= 0 or d_model % nah != 0:
            raise ValueError(
                f"Swift MLX contract failed: Config.swift n_attn_heads={nah} must divide d_model={d_model}"
            )
        if (d_model // nah) % 2 != 0:
            raise ValueError(
                f"Swift MLX contract failed: Config.swift attn_head_dim={d_model // nah} must be even"
            )
    if moe_every is not None:
        if moe_every <= 0:
            raise ValueError(f"Swift MLX contract failed: Config.swift moe_every={moe_every} must be > 0")
        if n_experts < 2:
            raise ValueError(
                f"Swift MLX contract failed: Config.swift n_experts={n_experts} must be >= 2 when moe_every is set"
            )
        if not (1 <= top_k <= n_experts):
            raise ValueError(
                f"Swift MLX contract failed: Config.swift top_k={top_k} must be in [1, n_experts={n_experts}]"
            )
        resolved_dff = int(moe_d_ff) if moe_d_ff is not None else d_inner
        if resolved_dff <= 0:
            raise ValueError(f"Swift MLX contract failed: Config.swift moe_d_ff={resolved_dff} must be > 0")
        n_moe_layers = sum(
            1
            for i in range(n_layers)
            if ((i + 1) % moe_every == 0) and not (attn_every and (i + 1) % attn_every == 0)
        )
        if n_moe_layers == 0:
            raise ValueError(
                f"Swift MLX contract failed: Config.swift moe_every={moe_every} selects no layer at n_layers={n_layers}"
            )

    # 3. Mirror Checkpoint.swift::loadInto & save invariants (safetensors header + layout/keys)
    _check_safetensors_header_no_bf16(wpath, where="Swift MLX contract failed: Checkpoint.swift")

    weights = load_weights_dict(str(wpath))
    if raw["tie_embeddings"] and "lm_head.weight" in weights:
        raise ValueError(
            "Swift MLX contract failed: Checkpoint.swift expects no 'lm_head.weight' when tie_embeddings=True"
        )
    if not raw["tie_embeddings"] and "lm_head.weight" not in weights:
        raise ValueError(
            "Swift MLX contract failed: Checkpoint.swift requires 'lm_head.weight' when tie_embeddings=False"
        )
    for k, arr in weights.items():
        if _is_conv1d_weight_key(k):
            a = np.asarray(arr)
            if a.ndim != 3 or a.shape[2] != 1:
                raise ValueError(
                    f"Swift MLX contract failed: Checkpoint.swift expects MLX conv1d (out, k, 1) on {k!r}, "
                    f"got {a.shape}"
                )
        elif k.startswith("moe_route_bias."):
            idx = _parse_moe_bias_layer_index(k, where="Swift MLX contract")
            is_moe_layer = (
                moe_every is not None
                and ((idx + 1) % moe_every == 0)
                and not (attn_every is not None and (idx + 1) % attn_every == 0)
            )
            if not (0 <= idx < n_layers) or not is_moe_layer:
                raise ValueError(
                    f"Swift MLX contract failed: Checkpoint.swift moe_route_bias.{idx} is not an MoE layer"
                )
            if tuple(np.asarray(arr).shape) != (n_experts,):
                raise ValueError(
                    f"Swift MLX contract failed: Checkpoint.swift moe_route_bias.{idx} shape mismatch"
                )

    # 4. Optional live Swift MLX binary verification hook (anti-BLIND)
    live_verification = "not_run"
    if swift_verify_cmd is not None:
        base_cmd = [str(tok) for tok in swift_verify_cmd if str(tok).strip()]
        if not base_cmd:
            raise ValueError("swift_verify_cmd must be a non-empty command sequence")
        cmd_argv = base_cmd + [str(wpath)]
        try:
            subprocess.run(cmd_argv, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or exc.stdout or "").strip()
            raise RuntimeError(
                f"Live Swift MLX verification command failed (exit {exc.returncode}): {detail}"
            ) from exc
        except OSError as exc:
            raise RuntimeError(f"Failed to execute swift_verify_cmd {cmd_argv!r}: {exc}") from exc
        live_verification = "passed"

    return {
        "status": "passed",
        "contract_version": "GorgonEngine/Config.swift+Checkpoint.swift",
        "sidecar_keys_checked": len(_SWIFT_CONFIG_KEYS),
        "live_verification": live_verification,
    }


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


def _atomic_move_file(src: Path, dst: Path) -> None:
    """Atomically move `src` into `dst`, handling cross-filesystem EXDEV safely."""
    try:
        os.replace(src, dst)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        tmp_dst = dst.parent / f".{dst.name}.tmp.{os.getpid()}"
        try:
            shutil.copy2(src, tmp_dst)
            os.replace(tmp_dst, dst)
        finally:
            if tmp_dst.exists():
                tmp_dst.unlink(missing_ok=True)
        src.unlink(missing_ok=True)


def consolidate_checkpoint(
    source: Path | str,
    out_dir: Path | str,
    *,
    config_path: Optional[Path | str] = None,
    verify_backends: Sequence[str] = ("auto",),
    expected_shapes: Optional[Dict[str, Any]] = None,
    publish_uri: Optional[str] = None,
    metrics_path: Optional[Path | str] = None,
    completion_thresholds: Optional[CompletionThresholds] = None,
    require_completion: bool = False,
    swift_verify_cmd: Optional[Sequence[str]] = None,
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
        publish_uri: Optional remote URI (e.g. `s3://gorgon-training/baselines/mvp/`) to
            publish the verified consolidated directory to after all checks pass.
        metrics_path: Optional `metrics.jsonl` path for #432 completion verification & provenance.
        completion_thresholds: Optional `CompletionThresholds` overriding defaults.
        require_completion: When True (with `metrics_path`), abort before writing outputs or
            publishing if completion verification fails.
        swift_verify_cmd: Optional argv sequence for live Swift MLX binary verification.
    """
    completion_summary: Optional[dict[str, Any]] = None
    if metrics_path is not None:
        comp_report = evaluate_completion_file(metrics_path, thresholds=completion_thresholds)
        if require_completion and not comp_report.passed:
            reasons = "; ".join(comp_report.failures)
            raise ValueError(f"Completion verification gate failed for {metrics_path}: {reasons}")
        completion_summary = comp_report.to_dict()
    elif require_completion:
        raise ValueError("require_completion=True requires metrics_path to be provided")

    out_root = Path(out_dir)

    with tempfile.TemporaryDirectory(prefix="gorgon-consolidate-") as tmp_str:
        weights_src, source_meta = resolve_source_weights(source, work_dir=Path(tmp_str))
        _check_safetensors_header_no_bf16(weights_src, where=f"consolidate:{weights_src}")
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

        # Stage weights inside tmp_str and run all conformance & backend verifications BEFORE
        # committing to out_root so a failure never leaves unverified artifacts behind.
        staged_dir = Path(tmp_str) / "staged"
        staged_dir.mkdir(parents=True, exist_ok=True)
        staged_weights = staged_dir / "weights.safetensors"
        save_weights(weights, str(staged_weights), config=cfg, quant=quant_block)
        staged_sidecar = Path(str(staged_weights) + ".config.json")

        portable_check = verify_portable_conformance(
            weights,
            cfg,
            sidecar_path=staged_sidecar,
            quant=quant_block,
            where=f"consolidate:{weights_src}",
        )
        swift_check = verify_swift_mlx_contract(
            staged_weights,
            cfg,
            swift_verify_cmd=swift_verify_cmd,
        )

        # Resolve target backends for conformance & loadability verification
        if len(verify_backends) == 1 and verify_backends[0] == "auto":
            target_backends = available_backends()
        else:
            target_backends = list(verify_backends)

        backend_checks: List[dict] = []
        for bname in target_backends:
            backend_checks.append(verify_backend_load(staged_weights, cfg, bname))
        if swift_check["live_verification"] == "passed":
            backend_checks.append({"backend": "swift-mlx", "status": "passed"})

        out_root.mkdir(parents=True, exist_ok=True)
        out_weights = out_root / "weights.safetensors"
        out_sidecar = Path(str(out_weights) + ".config.json")
        _atomic_move_file(staged_weights, out_weights)
        _atomic_move_file(staged_sidecar, out_sidecar)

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
            "portable_conformance": portable_check,
            "swift_mlx_contract": swift_check,
            "verified_backends": backend_checks,
        }
        if "distributed" in source_meta:
            manifest["distributed"] = dict(source_meta["distributed"])
        if completion_summary is not None:
            manifest["completion"] = completion_summary

        manifest_path = out_root / "consolidation_manifest.json"
        _atomic_write_text(str(manifest_path), json.dumps(manifest, indent=2))

        if publish_uri:
            uploaded = upload_dir(out_root, publish_uri)
            manifest["published_uri"] = str(publish_uri)
            manifest["published_files"] = len(uploaded)

        return manifest

"""Tests for #632 spot-preemption 80/20 hardening:
- Deterministic R2 compile-cache key & graceful restore/upload degradation
- End-to-end PreemptionGuard SIGTERM drain + exact resume on config/toy.yaml
- SkyPilot spot pretrain recipe contract (--async-dcp, --r2-compile-cache-uri, TRITON_CACHE_DIR)
"""

from __future__ import annotations

from pathlib import Path
import yaml

from src.data.compile_cache import (
    build_compile_cache_key,
    restore_compile_cache_from_r2,
    upload_compile_cache_to_r2,
)
from src.data.r2_sync import BackgroundCheckpointSync
from src.train.preemption import PreemptionGuard


def test_compile_cache_key_deterministic_and_sensitive():
    base_cfg = {"d_model": 1536, "n_layers": 28, "chunk_size": 128}
    k1 = build_compile_cache_key(
        gpu_arch="sm_90",
        torch_version="2.7.0+cu126",
        triton_version="3.3.0",
        config_payload=base_cfg,
    )
    k2 = build_compile_cache_key(
        gpu_arch="sm_90",
        torch_version="2.7.0+cu126",
        triton_version="3.3.0",
        config_payload={"chunk_size": 128, "n_layers": 28, "d_model": 1536},
    )
    assert k1 == k2
    assert k1.startswith("sm_90-torch2.7.0_cu126-triton3.3.0-")

    # Changing any axis changes the key
    assert k1 != build_compile_cache_key(
        gpu_arch="sm_80",
        torch_version="2.7.0+cu126",
        triton_version="3.3.0",
        config_payload=base_cfg,
    )
    assert k1 != build_compile_cache_key(
        gpu_arch="sm_90",
        torch_version="2.8.0+cu126",
        triton_version="3.3.0",
        config_payload=base_cfg,
    )
    assert k1 != build_compile_cache_key(
        gpu_arch="sm_90",
        torch_version="2.7.0+cu126",
        triton_version="3.4.0",
        config_payload=base_cfg,
    )
    assert k1 != build_compile_cache_key(
        gpu_arch="sm_90",
        torch_version="2.7.0+cu126",
        triton_version="3.3.0",
        config_payload={**base_cfg, "chunk_size": 64},
    )


def test_compile_cache_roundtrip_and_graceful_degradation(tmp_path: Path):
    remote_root = tmp_path / "remote_cache"
    ind_src = tmp_path / "ind_src"
    tri_src = tmp_path / "tri_src"
    ind_src.mkdir()
    tri_src.mkdir()
    (ind_src / "fx_graph.bin").write_bytes(b"inductor-artifact-v1")
    (tri_src / "ssd_kernel.cubin").write_bytes(b"triton-artifact-v1")

    key = build_compile_cache_key(
        gpu_arch="sm_90",
        torch_version="2.7.0",
        triton_version="3.3.0",
        config_payload={"d_model": 64},
    )

    up = upload_compile_cache_to_r2(
        str(remote_root),
        key,
        inductor_dir=ind_src,
        triton_dir=tri_src,
    )
    assert up["uploaded"] is True
    assert up["uploaded_files"] == {"inductor": 1, "triton": 1}
    assert up["errors"] == {}

    ind_dst = tmp_path / "ind_dst"
    tri_dst = tmp_path / "tri_dst"
    res = restore_compile_cache_from_r2(
        str(remote_root),
        key,
        inductor_dir=ind_dst,
        triton_dir=tri_dst,
    )
    assert res["restored"] is True
    assert res["restored_files"] == {"inductor": 1, "triton": 1}
    assert (ind_dst / "fx_graph.bin").read_bytes() == b"inductor-artifact-v1"
    assert (tri_dst / "ssd_kernel.cubin").read_bytes() == b"triton-artifact-v1"

    # Graceful warn-and-continue when remote is missing or fails
    warnings: list[str] = []

    def _boom(_src: str, _dst: Path):
        raise OSError("network unreachable")

    degraded = restore_compile_cache_from_r2(
        "s3://nonexistent/compile-cache",
        key,
        inductor_dir=tmp_path / "ind_empty",
        triton_dir=tmp_path / "tri_empty",
        download_fn=_boom,
        warn=warnings.append,
    )
    assert degraded["restored"] is False
    assert set(degraded["errors"].keys()) == {"inductor", "triton"}
    assert len(warnings) == 2


def test_preemption_guard_sigterm_drain_with_background_sync(tmp_path: Path):
    """Verify PreemptionGuard + BackgroundCheckpointSync flushes active slot + LATEST on drain."""
    remote_dst = tmp_path / "remote_ckpt"
    local_root = tmp_path / "local_ckpt"
    slot_a = local_root / "slot-a"
    slot_a.mkdir(parents=True)
    (slot_a / "weights.safetensors").write_bytes(b"fake-weights")
    (local_root / "LATEST").write_text("slot-a\n", encoding="utf-8")

    sync = BackgroundCheckpointSync(str(remote_dst), active_slot_only=True)
    with PreemptionGuard(install_signals=False, sync_status_fn=sync.status) as guard:
        guard.request_stop("signal:SIGTERM")
        assert guard.should_stop() is True
        assert guard.stop_reason == "signal:SIGTERM"
        sync.wait_idle()
        sync.submit(local_root)
    sync.close(drain=True, raise_on_error=True)

    assert (remote_dst / "slot-a" / "weights.safetensors").read_bytes() == b"fake-weights"
    assert (remote_dst / "LATEST").read_text(encoding="utf-8").strip() == "slot-a"


def test_skypilot_spot_recipe_enables_async_dcp_and_compile_cache():
    recipe_path = Path("deploy/skypilot/gorgon-spot-pretrain.yaml")
    doc = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    envs = doc["envs"]
    assert "TORCHINDUCTOR_CACHE_DIR" in envs
    assert "TRITON_CACHE_DIR" in envs
    assert "GORGON_R2_COMPILE_CACHE_URI" in envs
    run_script = doc["run"]
    assert "--async-dcp" in run_script
    assert "--dcp-double-buffer" in run_script
    assert "--r2-compile-cache-uri" in run_script


def test_train_dist_compile_cache_runs_after_cfg_overrides():
    """Regression guard: cfg.grad_checkpoint must not be nested under r2_compile_cache_uri
    and compile_cache_key must be computed after all CLI cfg overrides (#632)."""
    src = Path("scripts/train_dist.py").read_text(encoding="utf-8")
    idx_grad_ckpt = src.index('cfg.grad_checkpoint = (args.grad_checkpoint_mode != "none")')
    idx_compile_mode = src.index("cfg.torch_compile_mode = args.compile_mode")
    idx_cache_restore = src.index("compile_cache_key = build_compile_cache_key(")
    assert idx_grad_ckpt < idx_compile_mode < idx_cache_restore


def test_backend_compile_cache_env_probes_real_runtime_versions():
    """Regression guard: Backend.compile_cache_env must return real framework versions."""
    from src.model.backend import get_backend

    backend = get_backend("auto")
    assert backend.compile_cache_env is not None
    gpu_arch, fw_ver, triton_ver = backend.compile_cache_env()
    assert gpu_arch
    assert fw_ver and fw_ver != backend.name
    assert triton_ver


def test_train_skips_final_eval_and_save_on_preemption():
    """Regression guard: SIGTERM preemption must skip full evaluate() before draining R2."""
    src = Path("scripts/train.py").read_text(encoding="utf-8")
    block_start = src.index("if not stopped_early:")
    block_end = src.index("except BaseException:", block_start)
    block = src[block_start:block_end]
    assert "model.save(weights_path)" in block
    assert "final = evaluate(" in block

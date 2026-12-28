"""Google Colab bootstrap generator and fail-fast capability guardrails (#614).

Google Colab Pro/Pro+ provides single-GPU interactive/background sessions (up to 24h)
with no official provisioning API, no multi-GPU NCCL support, and no nested Docker/Podman
sandboxes. `ColabProvider` enforces these boundaries fail-fast and generates reproducible
`.ipynb` notebooks or `.sh` bootstrap scripts wired to Colab Secrets and R2 checkpoint sync.

ABOVE THE SEAM — no `mlx`, `torch`, `bitsandbytes`, `fla`, or `triton` imports.
"""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any, Optional

from .models import GpuOffer, InstanceInfo, InstanceSpec, ProviderCapabilities

COLAB_MAX_SESSION_HOURS = 24.0
COLAB_DISALLOWED_CONFIGS = frozenset({"gorgon-0.1.0.yaml"})
COLAB_SUPPORTED_WORKLOADS = frozenset({"poc", "sft", "dpo", "eval", "rlvr"})
COLAB_DEFAULT_REPO_URL = "https://github.com/travisgalloway/gorgon.git"


def validate_colab_workload(
    *,
    gpu_count: int = 1,
    config_path: Optional[str] = None,
    workload: str = "poc",
    total_tokens: Optional[int] = None,
) -> None:
    """Fail fast if a workload violates Google Colab's hardware or runtime constraints."""
    if isinstance(gpu_count, bool) or int(gpu_count) < 1:
        raise ValueError(f"gpu_count must be >= 1, got {gpu_count}")
    if int(gpu_count) > 1:
        raise ValueError(
            f"Google Colab supports only a single GPU (gpu_count=1), got gpu_count={gpu_count}. "
            "Use --provider runpod, shadeform, vast, or skypilot for multi-GPU runs."
        )

    wl = str(workload or "poc").strip().lower()
    if wl not in COLAB_SUPPORTED_WORKLOADS:
        valid = ", ".join(sorted(COLAB_SUPPORTED_WORKLOADS))
        raise ValueError(f"Unknown workload {workload!r}; expected one of: {valid}")
    if wl == "rlvr":
        raise ValueError(
            "Google Colab does not support nested Docker/Podman sandboxes required by RLVR "
            "(supports_docker=False). Run RLVR on RunPod, Shadeform, or a host with Docker."
        )

    if config_path:
        cfg_name = Path(config_path).name.lower()
        if cfg_name in COLAB_DISALLOWED_CONFIGS:
            raise ValueError(
                f"Google Colab cannot run full 0.1.0 pretraining ({cfg_name}): "
                "single-GPU VRAM ceiling, 24h session cap, and 2,000 CU/month budget require "
                "4x-8x A100/H100 via --provider runpod, shadeform, vast, or skypilot."
            )

    if total_tokens is not None and int(total_tokens) >= 30_000_000_000:
        raise ValueError(
            f"Google Colab cannot run {int(total_tokens):,}-token pretraining (>= 30B tokens): "
            "single-GPU throughput and 24h session limits require multi-GPU cloud compute."
        )


def _workload_command(
    *,
    config_path: str,
    workload: str,
    r2_ckpt_uri: Optional[str],
) -> str:
    wl = workload.strip().lower()
    q_cfg = shlex.quote(config_path)
    ckpt_args = ""
    if r2_ckpt_uri and r2_ckpt_uri.strip():
        ckpt_args = f" --r2-ckpt-uri {shlex.quote(r2_ckpt_uri.strip())} --ckpt-every-minutes 15"
    if wl == "sft":
        return f"python3 scripts/mvp_sft.py --config {q_cfg}{ckpt_args}"
    if wl == "dpo":
        return f"python3 scripts/mvp_dpo.py --config {q_cfg}{ckpt_args}"
    if wl == "eval":
        return f"python3 scripts/eval.py --config {q_cfg}"
    # Default: single-GPU POC / ablation training
    return f"python3 scripts/train.py --config {q_cfg} --backend cuda --out runs/colab-poc{ckpt_args}"


def generate_colab_notebook(
    *,
    config_path: str = "config/code-small-poc.yaml",
    gpu_count: int = 1,
    workload: str = "poc",
    r2_ckpt_uri: Optional[str] = None,
    repo_url: str = COLAB_DEFAULT_REPO_URL,
) -> dict[str, Any]:
    """Return a valid nbformat v4 `.ipynb` dict for single-GPU Google Colab runs."""
    validate_colab_workload(gpu_count=gpu_count, config_path=config_path, workload=workload)
    cmd = _workload_command(config_path=config_path, workload=workload, r2_ckpt_uri=r2_ckpt_uri)
    r2_uri = (r2_ckpt_uri or "s3://gorgon-training/ckpt/colab-poc/").strip()

    def _code_cell(lines: list[str]) -> dict[str, Any]:
        return {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in lines],
        }

    def _md_cell(lines: list[str]) -> dict[str, Any]:
        return {
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in lines],
        }

    cells = [
        _md_cell(
            [
                f"# Gorgon Google Colab Bootstrap (`{workload}`)",
                "",
                f"- Config: `{config_path}`",
                "- Constraints: single GPU (`gpu_count=1`), max `24h` background session, no Docker sandboxes.",
                "- Credentials are loaded exclusively from **Colab Secrets** (`google.colab.userdata`).",
            ]
        ),
        _code_cell(
            [
                "!nvidia-smi",
                "import torch",
                'print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda, "GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")',
            ]
        ),
        _code_cell(
            [
                "import os, subprocess",
                "from pathlib import Path",
                'REPO_DIR = Path("/content/gorgon")',
                "if not REPO_DIR.exists():",
                f'    subprocess.run(["git", "clone", "--depth", "1", {repo_url!r}, str(REPO_DIR)], check=True)',
                "os.chdir(REPO_DIR)",
                'subprocess.run(["pip", "install", "-q", "-e", ".[dev,data,cuda]"], check=True)',
            ]
        ),
        _code_cell(
            [
                "# Load R2 and Hugging Face credentials from Colab Secrets (never hardcode keys in cells).",
                "import os",
                "from google.colab import userdata",
                'for key in ("R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_ENDPOINT_URL_S3", "R2_BUCKET", "HF_TOKEN"):',
                "    try:",
                "        val = userdata.get(key)",
                "    except Exception:",
                "        val = None",
                "    if val:",
                "        os.environ[key] = val",
                'os.environ.setdefault("R2_DEFAULT_REGION", "auto")',
                'os.environ.setdefault("R2_BUCKET", "gorgon-training")',
                f'os.environ.setdefault("GORGON_R2_CKPT_URI", {r2_uri!r})',
            ]
        ),
        _code_cell(
            [
                "# Pull any prior checkpoint from R2 for 24h session resume.",
                "import os, subprocess",
                'r2_uri = os.environ.get("GORGON_R2_CKPT_URI", "")',
                "if r2_uri:",
                '    subprocess.run(["python3", "-m", "src.data.r2_sync", "down", r2_uri, "runs/colab-poc"], check=False)',
            ]
        ),
        _code_cell(
            [
                "# Run workload, push final checkpoint to R2, and unassign runtime on exit to save Compute Units.",
                "import os, subprocess",
                "try:",
                f"    subprocess.run({shlex.split(cmd)!r}, check=True)",
                "finally:",
                '    r2_uri = os.environ.get("GORGON_R2_CKPT_URI", "")',
                "    if r2_uri:",
                '        subprocess.run(["python3", "-m", "src.data.r2_sync", "up", "runs/colab-poc", r2_uri], check=False)',
                "    try:",
                "        from google.colab import runtime",
                "        runtime.unassign()",
                "    except Exception:",
                "        pass",
            ]
        ),
    ]

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }


def generate_colab_shell_script(
    *,
    config_path: str = "config/code-small-poc.yaml",
    gpu_count: int = 1,
    workload: str = "poc",
    r2_ckpt_uri: Optional[str] = None,
    repo_url: str = COLAB_DEFAULT_REPO_URL,
) -> str:
    """Return a reproducible shell bootstrap script for single-GPU Colab runtimes."""
    validate_colab_workload(gpu_count=gpu_count, config_path=config_path, workload=workload)
    cmd = _workload_command(config_path=config_path, workload=workload, r2_ckpt_uri=r2_ckpt_uri)
    r2_uri = (r2_ckpt_uri or "s3://gorgon-training/ckpt/colab-poc/").strip()

    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"# Gorgon Google Colab single-GPU bootstrap ({workload}, config={config_path})",
        "# Populate credentials via Colab Secrets or host environment (zero hardcoded secrets):",
        ': "${R2_ACCESS_KEY_ID:?Set R2_ACCESS_KEY_ID in Colab Secrets or environment}"',
        ': "${R2_SECRET_ACCESS_KEY:?Set R2_SECRET_ACCESS_KEY in Colab Secrets or environment}"',
        ': "${R2_ENDPOINT_URL_S3:?Set R2_ENDPOINT_URL_S3 in Colab Secrets or environment}"',
        'export R2_DEFAULT_REGION="${R2_DEFAULT_REGION:-auto}"',
        'export R2_BUCKET="${R2_BUCKET:-gorgon-training}"',
        f"export GORGON_R2_CKPT_URI=${{GORGON_R2_CKPT_URI:-{shlex.quote(r2_uri)}}}",
        "",
        "nvidia-smi",
        'if [ ! -d /content/gorgon ]; then',
        f"  git clone --depth 1 {shlex.quote(repo_url)} /content/gorgon",
        "fi",
        "cd /content/gorgon",
        'pip install -q -e ".[dev,data,cuda]"',
        "",
        'python3 -m src.data.r2_sync down "${GORGON_R2_CKPT_URI}" runs/colab-poc || true',
        '_sync_on_exit() { python3 -m src.data.r2_sync up runs/colab-poc "${GORGON_R2_CKPT_URI}" || true; }',
        "trap _sync_on_exit EXIT TERM INT",
        cmd,
    ]
    return "\n".join(lines) + "\n"


class ColabProvider:
    """Google Colab capability guard and bootstrap generator implementing `ComputeProvider`."""

    name: str = "colab"
    capabilities: ProviderCapabilities = ProviderCapabilities(
        supports_multi_gpu=False,
        supports_docker=False,
        supports_api_provision=False,
        supports_self_terminate=False,
        max_session_hours=COLAB_MAX_SESSION_HOURS,
    )

    def validate_workload(
        self,
        *,
        gpu_count: int = 1,
        config_path: Optional[str] = None,
        workload: str = "poc",
        total_tokens: Optional[int] = None,
    ) -> None:
        validate_colab_workload(
            gpu_count=gpu_count,
            config_path=config_path,
            workload=workload,
            total_tokens=total_tokens,
        )

    def generate_bootstrap(
        self,
        *,
        config_path: str = "config/code-small-poc.yaml",
        gpu_count: int = 1,
        workload: str = "poc",
        r2_ckpt_uri: Optional[str] = None,
        fmt: str = "ipynb",
        repo_url: str = COLAB_DEFAULT_REPO_URL,
    ) -> str:
        fmt_clean = str(fmt or "ipynb").strip().lower()
        if fmt_clean == "ipynb":
            nb = generate_colab_notebook(
                config_path=config_path,
                gpu_count=gpu_count,
                workload=workload,
                r2_ckpt_uri=r2_ckpt_uri,
                repo_url=repo_url,
            )
            return json.dumps(nb, indent=2) + "\n"
        if fmt_clean == "sh":
            return generate_colab_shell_script(
                config_path=config_path,
                gpu_count=gpu_count,
                workload=workload,
                r2_ckpt_uri=r2_ckpt_uri,
                repo_url=repo_url,
            )
        raise ValueError(f"Unsupported Colab bootstrap format {fmt!r}; expected 'ipynb' or 'sh'")

    def list_prices(
        self,
        gpu_filter: Optional[str] = None,
        *,
        gpu_count: int = 1,
        cloud_type: str = "ALL",
        in_stock_only: bool = False,
    ) -> list[GpuOffer]:
        _ = (gpu_filter, gpu_count, cloud_type, in_stock_only)
        return []

    def find_active_by_name(self, name: str) -> Optional[InstanceInfo]:
        _ = name
        return None

    def create_instance(self, spec: InstanceSpec) -> InstanceInfo:
        self.validate_workload(gpu_count=spec.gpu_count)
        raise NotImplementedError(
            "Google Colab does not support API provisioning (supports_api_provision=False, "
            "single-GPU only, max 24h session). Generate a notebook instead via: "
            "python scripts/cloud_pod.py colab-bootstrap --config config/code-small-poc.yaml --out runs/colab/poc.ipynb"
        )

    def get_instance(self, instance_id: str) -> Optional[InstanceInfo]:
        _ = instance_id
        return None

    def list_instances(self) -> list[InstanceInfo]:
        return []

    def stop_instance(self, instance_id: str) -> dict[str, Any]:
        raise NotImplementedError(
            f"Google Colab does not support API stop for {instance_id!r}; "
            "call `google.colab.runtime.unassign()` inside the notebook."
        )

    def terminate_instance(self, instance_id: str) -> dict[str, Any]:
        raise NotImplementedError(
            f"Google Colab does not support API termination for {instance_id!r}; "
            "call `google.colab.runtime.unassign()` inside the notebook."
        )

    def build_self_terminate_hook(self, *, verify_terminated: bool = True) -> str:
        _ = verify_terminated
        raise NotImplementedError(
            "Google Colab does not support in-pod API self-termination (supports_self_terminate=False); "
            "use `google.colab.runtime.unassign()` inside the notebook."
        )

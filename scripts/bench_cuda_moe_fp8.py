#!/usr/bin/env python3
"""CUDA MoE, SM90 FP8, Fused-CE, Resident-EP & Wave 2 Go/No-Go benchmark suite (#532).

Empirically benchmarks the Gorgon 0.1.0 CUDA training stack (`config/gorgon-0.1.0.yaml`:
28 paired `[Mamba-2 + MoE]` blocks, `32 top-4 + 1 shared` experts, `d_model=1536`,
`moe_d_ff=1024`, `vocab_size=49152`) across six arms:

  * `moe`       — Grouped-gather vs. `torch._grouped_mm` vs. `Dao-AILab/sonic-moe`
                  with forward+backward fp32 parity against `MoEBlock._moe_dense`.
  * `fp8`       — BF16 vs. `torchao` (`float8_training` rowwise/tensorwise) vs.
                  Transformer Engine (`cuda-fp8`), plus an SM90 FP8 grouped-GEMM
                  backward maturity probe.
  * `ce`        — PyTorch reference CE vs. `Liger-Kernel` and `Cut Cross-Entropy`
                  throughput, peak VRAM delta, fp32 parity, and `Soft-MTP` (`mtp_depth=1`)
                  compatibility.
  * `ep`        — Resident Expert-Parallel (EP) sharding topology check verifying sparse
                  routed experts stay resident on owning EP ranks (zero FSDP2 all-gather).
  * `compile`   — Regional `torch.compile` cold-start latency to step 1 (`< 90s` gate).
  * `stability` — `N`-step training stability (`0` NaN/Inf over 50 steps) + BF16 MFU and
                  peak HBM measurement at target context lengths (`8k`, `64k`).

Examples:
    # Deterministic CPU smoke & parity check (CI / macOS / non-GPU hosts):
    .venv/bin/python scripts/bench_cuda_moe_fp8.py --mode all --device cpu --smoke

    # Full Wave 2 Go/No-Go gate run on Spot 4x H100 SXM (resident EP=4 via torchrun):
    torchrun --standalone --nproc_per_node=4 scripts/bench_cuda_moe_fp8.py \\
        --config config/gorgon-0.1.0.yaml --mode all --device cuda --ep-size 4 \\
        --seq-lens 8192 65536 --json runs/wave2_h100.json --strict-gates

All `torch` and optional CUDA package imports stay local inside functions so `--help`
executes cleanly on any host without pulling in hardware libraries.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import importlib
import inspect
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.train.cuda_bench_gates import (
    GPU_PEAK_BF16_TFLOPS,
    Wave2GateConfig,
    compute_achieved_mfu,
    evaluate_wave2_gates,
    format_markdown_ledger,
)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--config",
        type=Path,
        default=Path("config/gorgon-0.1.0.yaml"),
        help="Model config YAML (default: config/gorgon-0.1.0.yaml)",
    )
    ap.add_argument(
        "--mode",
        choices=("moe", "fp8", "ce", "ep", "compile", "stability", "all"),
        default="all",
        help="Benchmark arm to execute (default: all)",
    )
    ap.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Execution device: auto (cuda if available, else cpu), cuda, or cpu",
    )
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="Use compact 0.1.0-topology proxy dimensions for fast deterministic CPU/CI checks",
    )
    ap.add_argument(
        "--ep-size",
        type=int,
        default=1,
        help="Expert-parallel degree to report/verify (default: 1; set 4 or 8 on multi-GPU nodes)",
    )
    ap.add_argument(
        "--seq-lens",
        type=int,
        nargs="+",
        default=None,
        help="Sequence lengths to benchmark (default: [32] in --smoke, [8192, 65536] on CUDA)",
    )
    ap.add_argument("--warmup", type=int, default=None, help="Warmup iterations per arm")
    ap.add_argument("--iters", type=int, default=None, help="Timed iterations per arm")
    ap.add_argument(
        "--stability-steps",
        type=int,
        default=None,
        help="Training steps for stability gate (default: 3 in --smoke, 50 otherwise)",
    )
    ap.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed")
    ap.add_argument(
        "--json",
        dest="json_out",
        type=Path,
        default=None,
        help="Optional output path to write the structured JSON benchmark report",
    )
    ap.add_argument(
        "--strict-gates",
        action="store_true",
        help="Exit non-zero unless all Wave 2 Go/No-Go gates evaluate to PASS (verdict == 'go')",
    )
    args = ap.parse_args(argv)
    if args.ep_size < 1:
        ap.error("--ep-size must be >= 1")
    if args.warmup is not None and args.warmup < 0:
        ap.error("--warmup must be >= 0")
    if args.iters is not None and args.iters < 1:
        ap.error("--iters must be >= 1")
    if args.stability_steps is not None and args.stability_steps < 1:
        ap.error("--stability-steps must be >= 1")
    if args.seq_lens is not None and any(s < 4 for s in args.seq_lens):
        ap.error("--seq-lens values must be >= 4")
    return args


def _sync_device(torch_mod, device_type: str) -> None:
    if device_type == "cuda":
        torch_mod.cuda.synchronize()


def _reset_peak_mem(torch_mod, device_type: str) -> None:
    if device_type == "cuda":
        torch_mod.cuda.reset_peak_memory_stats()


def _peak_mem_gb(torch_mod, device_type: str) -> Optional[float]:
    if device_type == "cuda":
        return float(torch_mod.cuda.max_memory_allocated()) / float(2**30)
    return None


def _device_for_rank(torch_mod, device_type: str, local_rank: int):
    if device_type == "cuda":
        return torch_mod.device(f"cuda:{local_rank}")
    return torch_mod.device("cpu")


def _dist_reduce_scalar(torch_mod, value: float, op_name: str) -> float:
    """All-reduce a scalar float across the default process group if distributed."""
    dist = getattr(torch_mod, "distributed", None)
    if dist is None or not (dist.is_available() and dist.is_initialized()):
        return float(value)
    reduce_dev = "cuda" if dist.get_backend() == "nccl" else "cpu"
    t = torch_mod.tensor([float(value)], dtype=torch_mod.float64, device=reduce_dev)
    dist.all_reduce(t, op=getattr(dist.ReduceOp, op_name))
    return float(t.item())


def _dist_broadcast_int(torch_mod, value: int, src: int = 0) -> int:
    """Broadcast an integer from `src` across the default process group if distributed."""
    dist = getattr(torch_mod, "distributed", None)
    if dist is None or not (dist.is_available() and dist.is_initialized()):
        return int(value)
    reduce_dev = "cuda" if dist.get_backend() == "nccl" else "cpu"
    t = torch_mod.tensor([int(value)], dtype=torch_mod.int64, device=reduce_dev)
    dist.broadcast(t, src=src)
    return int(t.item())


def _build_training_model_and_step(
    torch_mod,
    cfg,
    *,
    device_type: str,
    local_rank: int,
    ep_size: int,
    seed: int,
):
    """Construct `CUDAMambaModel`, optimizer, and `train_step` — sharded with FSDP2 + resident EP when distributed."""
    from src.model.cuda_backend import CUDAMambaModel
    from src.model.cuda_distributed import (
        build_mesh,
        ep_group as get_ep_group,
        get_rank,
        get_world_size,
        is_distributed,
        make_load_reduce_fn,
        wrap_backbone,
    )
    from src.model.cuda_train_step import make_train_step
    from src.train.parallel import ParallelConfig

    torch_mod.manual_seed(seed)
    dist_active = is_distributed() and get_world_size() > 1
    rank = get_rank() if dist_active else 0
    world_size = get_world_size() if dist_active else 1
    dev_str = f"cuda:{local_rank}" if device_type == "cuda" else "cpu"

    if dist_active:
        eff_ep = (
            ep_size
            if (
                ep_size >= 1
                and world_size % ep_size == 0
                and (not cfg.n_moe_layers or cfg.n_experts % ep_size == 0)
            )
            else 1
        )
        pcfg = ParallelConfig(
            world_size=world_size,
            ep_size=eff_ep,
            n_experts=cfg.n_experts if cfg.n_moe_layers else None,
        )
        model = CUDAMambaModel(
            cfg,
            device=dev_str,
            ep_size=pcfg.ep_size,
            ep_rank=rank % pcfg.ep_size,
        )
        mesh = build_mesh(dp_size=pcfg.dp_size, ep_size=pcfg.ep_size)
        wrap_backbone(
            model,
            mesh["dp"],
            reshard_after_forward=True,
            resident_ep_experts=True,
        )
        ep_pg = get_ep_group(mesh) if pcfg.ep_size > 1 else None
        if ep_pg is not None:
            model.set_ep_group(ep_pg)
        opt = torch_mod.optim.AdamW(model.parameters(), lr=3e-4)
        load_reduce = make_load_reduce_fn()
        train_step = make_train_step(
            model,
            opt,
            grad_clip=1.0,
            load_reduce=load_reduce,
            ep_group=ep_pg,
        )
        return model, opt, train_step, world_size, pcfg.ep_size

    model = CUDAMambaModel(cfg, device=dev_str)
    if device_type == "cpu":
        model = model.to("cpu")
        model._device = torch_mod.device("cpu")
    opt = torch_mod.optim.AdamW(model.parameters(), lr=3e-4)
    train_step = make_train_step(model, opt, grad_clip=1.0)
    return model, opt, train_step, 1, 1


def _detect_gpu_peak_tflops(gpu_name: str) -> float:
    upper = gpu_name.upper()
    if "H100" in upper and "PCIE" in upper:
        return GPU_PEAK_BF16_TFLOPS["H100-PCIE"]
    if "H100" in upper:
        return GPU_PEAK_BF16_TFLOPS["H100-SXM"]
    if "L40S" in upper:
        return GPU_PEAK_BF16_TFLOPS["L40S"]
    if "A100" in upper:
        return GPU_PEAK_BF16_TFLOPS["A100-SXM4"]
    return GPU_PEAK_BF16_TFLOPS["H100-SXM"]


def _import_sonic_moe():
    """Import Dao-AILab/sonic-moe (`sonicmoe` published package name, with `sonic_moe` fallback)."""
    for mod_name in ("sonicmoe", "sonic_moe"):
        try:
            return importlib.import_module(mod_name), mod_name
        except ImportError:
            continue
    return None, None


def _resolve_sonic_moe_activation(sonic_moe_mod, mod_name: Optional[str] = None):
    """Resolve the SwiGLU activation enum/value expected by `sonicmoe.MoE`."""
    act_enum = getattr(sonic_moe_mod, "ActivationType", None)
    if act_enum is None:
        enums_sub = getattr(sonic_moe_mod, "enums", None)
        act_enum = getattr(enums_sub, "ActivationType", None) if enums_sub is not None else None
    if act_enum is None:
        for base in ([mod_name] if mod_name else []) + ["sonicmoe", "sonic_moe"]:
            try:
                enums_mod = importlib.import_module(f"{base}.enums")
                act_enum = getattr(enums_mod, "ActivationType", None)
                if act_enum is not None:
                    break
            except ImportError:
                continue
    if act_enum is not None:
        for attr in ("SWIGLU", "swiglu", "SwiGLU"):
            val = getattr(act_enum, attr, None)
            if val is not None:
                return val
    return "swiglu"


def _probe_optional_packages(torch_mod, device_type: str) -> dict[str, dict[str, Any]]:
    """Lazily probe optional CUDA kernel and FP8 packages without raising ImportError."""
    on_cuda = device_type == "cuda"
    sm_cap: Optional[tuple[int, int]] = (
        tuple(torch_mod.cuda.get_device_capability(0)) if on_cuda else None
    )
    is_hopper = sm_cap is not None and sm_cap >= (9, 0)

    probes: dict[str, dict[str, Any]] = {}

    # 1. torch._grouped_mm / torch.nn.functional.grouped_mm
    gmm_fn = getattr(torch_mod.nn.functional, "grouped_mm", None) or getattr(
        torch_mod, "_grouped_mm", None
    )
    if gmm_fn is None:
        probes["grouped_mm"] = {
            "available": False,
            "reason": "missing_api",
            "detail": f"torch {torch_mod.__version__} does not expose grouped_mm / _grouped_mm",
            "install_hint": "Upgrade to PyTorch >= 2.6 with CUDA 12.4+",
        }
    else:
        try:
            dev = torch_mod.device("cuda:0" if on_cuda else "cpu")
            dt = torch_mod.bfloat16 if on_cuda else torch_mod.float32
            a = torch_mod.randn(4, 16, device=dev, dtype=dt)
            b = torch_mod.randn(2, 16, 16, device=dev, dtype=dt)
            offs = torch_mod.tensor([2, 4], device=dev, dtype=torch_mod.int32)
            _ = gmm_fn(a, b, offs=offs)
            probes["grouped_mm"] = {
                "available": True,
                "reason": "ok",
                "detail": f"{gmm_fn.__name__} supported on {device_type} ({dt})",
                "api": gmm_fn.__name__,
            }
        except Exception as exc:
            probes["grouped_mm"] = {
                "available": False,
                "reason": "unsupported_device_or_dtype",
                "detail": f"{type(exc).__name__}: {exc}",
                "install_hint": "Requires PyTorch >= 2.6 on CUDA SM80+ (bf16)",
            }

    # 2. Dao-AILab/sonic-moe (published module name is `sonicmoe`; fallback `sonic_moe`)
    try:
        sonic_mod, sonic_mod_name = _import_sonic_moe()
    except Exception as exc:
        probes["sonic_moe"] = {
            "available": False,
            "reason": "import_error" if on_cuda else "requires_cuda",
            "detail": f"sonicmoe import failed ({type(exc).__name__}: {exc})",
            "install_hint": "pip install git+https://github.com/Dao-AILab/sonic-moe.git",
        }
    else:
        if sonic_mod is not None:
            if not on_cuda:
                probes["sonic_moe"] = {
                    "available": False,
                    "reason": "requires_cuda",
                    "detail": f"{sonic_mod_name} imported, but requires an NVIDIA CUDA GPU",
                    "install_hint": "Run with --device cuda on an H100/A100 host",
                }
            else:
                probes["sonic_moe"] = {
                    "available": True,
                    "reason": "ok",
                    "detail": f"{sonic_mod_name} imported on CUDA",
                    "module_name": sonic_mod_name,
                }
        else:
            probes["sonic_moe"] = {
                "available": False,
                "reason": "missing_package",
                "detail": "sonicmoe (or sonic_moe) is not installed",
                "install_hint": "pip install git+https://github.com/Dao-AILab/sonic-moe.git",
            }

    # 3. torchao float8_training
    try:
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training  # type: ignore[import-not-found]  # noqa: F401

        if not is_hopper:
            probes["torchao"] = {
                "available": False,
                "reason": "requires_sm90",
                "detail": f"torchao installed, but SM90+ required (detected sm={sm_cap})",
                "install_hint": "Run on NVIDIA H100/Hopper (SM90+)",
            }
        else:
            probes["torchao"] = {
                "available": True,
                "reason": "ok",
                "detail": f"torchao float8_training available on sm{sm_cap[0]}{sm_cap[1]}",
            }
    except ImportError:
        probes["torchao"] = {
            "available": False,
            "reason": "missing_package" if is_hopper else "requires_sm90",
            "detail": "torchao is not installed" + ("" if is_hopper else f" and sm={sm_cap} < (9, 0)"),
            "install_hint": "pip install -e '.[cuda-torchao]' on an H100 (SM90+) host",
        }
    except Exception as exc:
        probes["torchao"] = {
            "available": False,
            "reason": "import_error" if is_hopper else "requires_sm90",
            "detail": f"torchao import failed ({type(exc).__name__}: {exc})"
            + ("" if is_hopper else f"; sm={sm_cap} < (9, 0)"),
            "install_hint": "pip install -e '.[cuda-torchao]' on an H100 (SM90+) host",
        }

    # 4. NVIDIA Transformer Engine (cuda-fp8)
    try:
        import transformer_engine.pytorch as _te  # type: ignore[import-not-found]  # noqa: F401

        if not is_hopper:
            probes["transformer_engine"] = {
                "available": False,
                "reason": "requires_sm90",
                "detail": f"transformer_engine installed, but SM90+ required (detected sm={sm_cap})",
                "install_hint": "Run on NVIDIA H100/Hopper (SM90+)",
            }
        else:
            probes["transformer_engine"] = {
                "available": True,
                "reason": "ok",
                "detail": f"transformer_engine available on sm{sm_cap[0]}{sm_cap[1]}",
            }
    except ImportError:
        probes["transformer_engine"] = {
            "available": False,
            "reason": "missing_package" if is_hopper else "requires_sm90",
            "detail": "transformer_engine is not installed"
            + ("" if is_hopper else f" and sm={sm_cap} < (9, 0)"),
            "install_hint": "pip install -e '.[cuda-fp8]' on an H100 (SM90+) host",
        }
    except Exception as exc:
        probes["transformer_engine"] = {
            "available": False,
            "reason": "import_error" if is_hopper else "requires_sm90",
            "detail": f"transformer_engine import failed ({type(exc).__name__}: {exc})"
            + ("" if is_hopper else f"; sm={sm_cap} < (9, 0)"),
            "install_hint": "pip install -e '.[cuda-fp8]' on an H100 (SM90+) host",
        }

    # 5. Liger-Kernel
    try:
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss  # type: ignore[import-not-found]  # noqa: F401

        probes["liger_kernel"] = {
            "available": True,
            "reason": "ok",
            "detail": "LigerFusedLinearCrossEntropyLoss available",
        }
    except ImportError:
        probes["liger_kernel"] = {
            "available": False,
            "reason": "missing_package",
            "detail": "liger-kernel is not installed",
            "install_hint": "pip install liger-kernel",
        }
    except Exception as exc:
        probes["liger_kernel"] = {
            "available": False,
            "reason": "import_error",
            "detail": f"liger-kernel import failed ({type(exc).__name__}: {exc})",
            "install_hint": "pip install liger-kernel",
        }

    # 6. Cut Cross-Entropy
    try:
        from cut_cross_entropy import linear_cross_entropy  # type: ignore[import-not-found]  # noqa: F401

        probes["cut_cross_entropy"] = {
            "available": True,
            "reason": "ok",
            "detail": "cut_cross_entropy.linear_cross_entropy available",
        }
    except ImportError:
        probes["cut_cross_entropy"] = {
            "available": False,
            "reason": "missing_package",
            "detail": "cut-cross-entropy is not installed",
            "install_hint": "pip install cut-cross-entropy",
        }
    except Exception as exc:
        probes["cut_cross_entropy"] = {
            "available": False,
            "reason": "import_error",
            "detail": f"cut-cross-entropy import failed ({type(exc).__name__}: {exc})",
            "install_hint": "pip install cut-cross-entropy",
        }

    return probes


def _build_bench_config(config_path: Path, *, smoke: bool):
    from src.model.blocks import MambaConfig, load_config

    if smoke:
        return MambaConfig(
            block_mode="paired",
            recurrent_mixer="mamba2",
            d_model=128,
            n_layers=2,
            d_state=16,
            expand=2,
            d_conv=4,
            head_dim=32,
            attn_every=2,
            n_attn_heads=4,
            n_kv_heads=2,
            attn_qk_norm=True,
            attn_output_gate=True,
            n_experts=8,
            top_k=2,
            n_shared_experts=1,
            moe_d_ff=64,
            vocab_size=256,
            seq_len=32,
            precision="fp32",
            use_engram=False,
            use_block_attn_res=True,
            attn_res_block_size=2,
            fused_cross_entropy=True,
            torch_compile_regional=False,
            torch_compile=False,
            optimizer="adamw",
        )
    return load_config(str(config_path))


def _prestack_moe_weights(torch_mod, moe_block, *, compute_dtype):
    """Pre-stack 3D expert weights `(E, in, out)` as persistent `nn.Parameter`s outside timed loops."""
    import torch.nn as nn

    E = moe_block.config.n_experts
    w_gate = nn.Parameter(
        torch_mod.stack(
            [moe_block.experts[str(e)].gate.weight.detach().t() for e in range(E)], dim=0
        )
        .to(compute_dtype)
        .contiguous()
    )
    w_up = nn.Parameter(
        torch_mod.stack(
            [moe_block.experts[str(e)].up.weight.detach().t() for e in range(E)], dim=0
        )
        .to(compute_dtype)
        .contiguous()
    )
    w_down = nn.Parameter(
        torch_mod.stack(
            [moe_block.experts[str(e)].down.weight.detach().t() for e in range(E)], dim=0
        )
        .to(compute_dtype)
        .contiguous()
    )
    return w_gate, w_up, w_down


def _grouped_mm_swiglu(
    torch_mod,
    moe_block,
    x_in,
    gmm_fn,
    *,
    compute_dtype,
    prestacked_weights=None,
):
    """Execute MoEBlock routed SwiGLU experts via `torch._grouped_mm` / `F.grouped_mm`."""
    import torch.nn.functional as F

    xn = moe_block.norm(x_in)
    logits = F.linear(xn.float(), moe_block.router.weight.float())
    probs = F.softmax(logits, dim=-1)
    k = moe_block.config.top_k
    E = moe_block.config.n_experts
    order = torch_mod.argsort(-probs, dim=-1, stable=True)
    topk_ids, _ = torch_mod.sort(order[..., :k], dim=-1)
    gate_kept = torch_mod.gather(probs, -1, topk_ids)
    gate_kept = gate_kept / gate_kept.sum(dim=-1, keepdim=True)

    D = xn.shape[-1]
    lead_shape = xn.shape[:-1]
    flat_x = xn.reshape(-1, D)
    N = flat_x.shape[0]
    flat_ids = topk_ids.reshape(N, k)
    flat_gate = gate_kept.reshape(N, k)

    dispatch = flat_x.unsqueeze(1).expand(N, k, D).reshape(N * k, D)
    dispatch_expert = flat_ids.reshape(-1)
    perm = torch_mod.argsort(dispatch_expert, stable=True)
    sorted_expert = dispatch_expert[perm]
    sorted_x = dispatch.index_select(0, perm).to(compute_dtype)

    counts = torch_mod.bincount(sorted_expert, minlength=E)
    offs = counts.cumsum(dim=0, dtype=torch_mod.int32)

    if prestacked_weights is not None:
        w_gate, w_up, w_down = prestacked_weights
    else:
        w_gate = torch_mod.stack(
            [moe_block.experts[str(e)].gate.weight.t() for e in range(E)], dim=0
        ).to(compute_dtype)
        w_up = torch_mod.stack(
            [moe_block.experts[str(e)].up.weight.t() for e in range(E)], dim=0
        ).to(compute_dtype)
        w_down = torch_mod.stack(
            [moe_block.experts[str(e)].down.weight.t() for e in range(E)], dim=0
        ).to(compute_dtype)

    g = gmm_fn(sorted_x, w_gate, offs=offs)
    u = gmm_fn(sorted_x, w_up, offs=offs)
    h = F.silu(g.float()).to(compute_dtype) * u
    out_sorted = gmm_fn(h, w_down, offs=offs)

    inv_perm = torch_mod.argsort(perm)
    out_dispatch = out_sorted.index_select(0, inv_perm).reshape(N, k, D)
    y = torch_mod.sum(out_dispatch.float() * flat_gate.unsqueeze(-1), dim=1).reshape(*lead_shape, D)

    if len(moe_block.shared_experts):
        y = y + sum(se(xn, compute_dtype).float() for se in moe_block.shared_experts)
    return x_in + y.to(compute_dtype)


def _construct_sonic_moe_module(sonic_moe_mod, cfg, dev, dtype, *, mod_name: Optional[str] = None):
    """Instantiate `sonicmoe.MoE` matching Gorgon's MoE dimensions, or raise `TypeError`/`AttributeError`."""
    moe_cls = getattr(sonic_moe_mod, "MoE", None)
    if moe_cls is None or not callable(moe_cls):
        raise AttributeError("sonicmoe does not expose a callable MoE entrypoint")

    sig = inspect.signature(moe_cls)
    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    swiglu_act = _resolve_sonic_moe_activation(sonic_moe_mod, mod_name=mod_name)
    init_std = float(getattr(cfg, "init_std", 0.02))

    candidate_kwargs: dict[str, Any] = {
        "num_experts": cfg.n_experts,
        "n_experts": cfg.n_experts,
        "num_experts_per_tok": cfg.top_k,
        "top_k": cfg.top_k,
        "hidden_size": cfg.d_model,
        "d_model": cfg.d_model,
        "intermediate_size": cfg.moe_d_ff_resolved,
        "moe_d_ff": cfg.moe_d_ff_resolved,
        "activation_function": swiglu_act,
        "activation": swiglu_act,
        "std": init_std,
        "init_std": init_std,
        "add_bias": False,
        "bias": False,
    }
    if accepts_var_kw:
        kwargs = {
            "num_experts": cfg.n_experts,
            "num_experts_per_tok": cfg.top_k,
            "hidden_size": cfg.d_model,
            "intermediate_size": cfg.moe_d_ff_resolved,
        }
        for opt_key in ("activation_function", "activation", "std", "init_std", "add_bias"):
            if opt_key in params:
                kwargs[opt_key] = candidate_kwargs[opt_key]
    else:
        kwargs = {k: v for k, v in candidate_kwargs.items() if k in params}
        # Ensure all required positional-or-keyword parameters are satisfied
        missing = [
            name
            for name, p in params.items()
            if p.default is inspect.Parameter.empty
            and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
            and name not in kwargs
        ]
        if missing:
            raise TypeError(
                f"sonicmoe.MoE has unsupported required parameters: {missing}"
            )
        if not kwargs:
            raise TypeError("sonicmoe.MoE signature does not match expected MoE dimension kwargs")

    mod = moe_cls(**kwargs)
    if not callable(mod):
        raise TypeError("sonicmoe.MoE() did not return a callable module")
    if hasattr(mod, "to"):
        mod = mod.to(device=dev, dtype=dtype)
    return mod


def _dense_routed_moe_oracle(torch_mod, oracle, x_in):
    """Routed-only SwiGLU dense oracle (no norm, residual, or shared experts) for standalone MoE layers."""
    import torch.nn.functional as F

    logits = F.linear(x_in.float(), oracle.router.weight.float())
    probs = F.softmax(logits, dim=-1)
    k = oracle.config.top_k
    E = oracle.config.n_experts
    order = torch_mod.argsort(-probs, dim=-1, stable=True)
    topk_ids, _ = torch_mod.sort(order[..., :k], dim=-1)
    gate_kept = torch_mod.gather(probs, -1, topk_ids)
    gate_kept = gate_kept / gate_kept.sum(dim=-1, keepdim=True)

    D = x_in.shape[-1]
    lead_shape = x_in.shape[:-1]
    flat_x = x_in.reshape(-1, D).float()
    N = flat_x.shape[0]
    flat_ids = topk_ids.reshape(N, k)
    flat_gate = gate_kept.reshape(N, k)

    y = torch_mod.zeros((N, D), device=x_in.device, dtype=torch_mod.float32)
    for e in range(E):
        mask = flat_ids == e
        if not bool(mask.any().item()):
            continue
        tok_idx, slot_idx = torch_mod.nonzero(mask, as_tuple=True)
        xe = flat_x.index_select(0, tok_idx)
        exp = oracle.experts[str(e)]
        ge = F.linear(xe, exp.gate.weight.float())
        ue = F.linear(xe, exp.up.weight.float())
        ye = F.linear(F.silu(ge) * ue, exp.down.weight.float())
        weights = flat_gate[tok_idx, slot_idx].unsqueeze(-1)
        y.index_add_(0, tok_idx, ye * weights)
    return y.reshape(*lead_shape, D)


def _try_transplant_gorgon_weights_to_sonic(torch_mod, oracle, sonic_mod) -> bool:
    """Transplant Gorgon `oracle` router + SwiGLU expert weights into `sonic_mod` if layout matches."""
    router = getattr(sonic_mod, "router", None)
    c_fc = getattr(sonic_mod, "c_fc", None)
    c_proj = getattr(sonic_mod, "c_proj", None)
    if router is None or c_fc is None or c_proj is None:
        return False
    r_w = getattr(router, "weight", None)
    fc_w = getattr(c_fc, "weight", None)
    proj_w = getattr(c_proj, "weight", None)
    if r_w is None or fc_w is None or proj_w is None:
        return False

    E = oracle.config.n_experts
    D = oracle.config.d_model
    I = oracle.config.moe_d_ff_resolved
    if tuple(r_w.shape) != (E, D):
        return False

    # Build (E, 2*I, D) gate+up stacked tensor and (E, D, I) down stacked tensor
    gate_up_e = torch_mod.stack(
        [
            torch_mod.cat(
                [oracle.experts[str(e)].gate.weight.detach(), oracle.experts[str(e)].up.weight.detach()],
                dim=0,
            )
            for e in range(E)
        ],
        dim=0,
    )
    down_e = torch_mod.stack(
        [oracle.experts[str(e)].down.weight.detach() for e in range(E)],
        dim=0,
    )

    if tuple(fc_w.shape) == (E, 2 * I, D) and tuple(proj_w.shape) == (E, D, I):
        fc_src = gate_up_e
        proj_src = down_e
    elif tuple(fc_w.shape) == (2 * I, D, E) and tuple(proj_w.shape) == (D, I, E):
        fc_src = gate_up_e.permute(1, 2, 0).contiguous()
        proj_src = down_e.permute(1, 2, 0).contiguous()
    else:
        return False

    with torch_mod.no_grad():
        r_w.copy_(oracle.router.weight.detach().to(device=r_w.device, dtype=r_w.dtype))
        fc_w.copy_(fc_src.to(device=fc_w.device, dtype=fc_w.dtype))
        proj_w.copy_(proj_src.to(device=proj_w.device, dtype=proj_w.dtype))
    return True


def _invoke_sonic_moe_tile_rounded(torch_mod, sonic_mod, x_in, *, tile_multiple: int = 64):
    """Run `sonic_mod` with token count padded up to a multiple of `tile_multiple`, slicing back."""
    lead_shape = x_in.shape[:-1]
    d_model = x_in.shape[-1]
    flat = x_in.reshape(-1, d_model)
    n_tokens = flat.shape[0]
    rem = n_tokens % tile_multiple
    if rem != 0:
        pad = tile_multiple - rem
        pad_zeros = torch_mod.zeros((pad, d_model), device=x_in.device, dtype=x_in.dtype)
        flat_padded = torch_mod.cat([flat, pad_zeros], dim=0)
    else:
        flat_padded = flat
    # Try 3D (1, T_pad, D) first, then 2D (T_pad, D) if the module expects 2D input
    try:
        raw_out = sonic_mod(flat_padded.unsqueeze(0))
    except Exception:
        raw_out = sonic_mod(flat_padded)
    out = raw_out[0] if isinstance(raw_out, tuple) else raw_out
    if not isinstance(out, torch_mod.Tensor):
        raise TypeError(f"sonic_moe.MoE forward returned {type(out).__name__}, expected Tensor")
    out_flat = out.reshape(-1, d_model)[:n_tokens]
    return out_flat.reshape(*lead_shape, d_model)


def run_moe_bench(
    torch_mod,
    cfg,
    *,
    device_type: str,
    probes: dict[str, dict[str, Any]],
    warmup: int,
    iters: int,
    seed: int,
    smoke: bool,
    local_rank: int = 0,
) -> dict[str, Any]:
    """Microbenchmark MoE kernels (grouped-gather vs grouped_mm vs SonicMoE) + dense oracle parity."""
    from src.model.cuda_backend import MoEBlock

    dev = _device_for_rank(torch_mod, device_type, local_rank)
    torch_mod.manual_seed(seed)

    # 1. Dense oracle vs grouped-gather fp32 forward+backward parity check
    oracle_cfg = dataclasses.replace(cfg, precision="fp32", moe_impl="dense")
    gather_cfg = dataclasses.replace(cfg, precision="fp32", moe_impl="gather")
    oracle = MoEBlock(oracle_cfg, dev).to(dev)
    gather = MoEBlock(gather_cfg, dev).to(dev)
    gather.load_state_dict(oracle.state_dict())

    batch_parity, seq_parity = (2, 16) if smoke else (2, 64)
    x_ref = torch_mod.randn(batch_parity, seq_parity, cfg.d_model, device=dev, dtype=torch_mod.float32)
    grad_out = torch_mod.randn_like(x_ref)

    x_o = x_ref.detach().clone().requires_grad_(True)
    y_o = oracle(x_o)
    (y_o * grad_out).sum().backward()

    x_g = x_ref.detach().clone().requires_grad_(True)
    y_g = gather(x_g)
    (y_g * grad_out).sum().backward()

    fwd_max_diff = float((y_g.detach() - y_o.detach()).abs().max().item())
    bwd_x_max_diff = float((x_g.grad - x_o.grad).abs().max().item())
    bwd_router_max_diff = float(
        (gather.router.weight.grad - oracle.router.weight.grad).abs().max().item()
    )
    expert_grad_diffs: list[float] = []
    expert_grads_ok = True
    for gp, op in zip(gather.experts.parameters(), oracle.experts.parameters()):
        if gp.grad is None and op.grad is None:
            continue
        if gp.grad is None or op.grad is None:
            expert_grads_ok = False
            continue
        expert_grad_diffs.append(float((gp.grad - op.grad).abs().max().item()))
        if not torch_mod.allclose(gp.grad, op.grad, rtol=1e-4, atol=1e-5):
            expert_grads_ok = False
    bwd_expert_max_diff = max(expert_grad_diffs) if expert_grad_diffs else 0.0
    gather_parity_ok = (
        torch_mod.allclose(y_g.detach(), y_o.detach(), rtol=1e-4, atol=1e-5)
        and torch_mod.allclose(x_g.grad, x_o.grad, rtol=1e-4, atol=1e-5)
        and torch_mod.allclose(
            gather.router.weight.grad, oracle.router.weight.grad, rtol=1e-4, atol=1e-5
        )
        and expert_grads_ok
    )

    # 2. Timing grouped-gather baseline
    timing_prec = "bf16" if device_type == "cuda" else "fp32"
    timing_dtype = torch_mod.bfloat16 if device_type == "cuda" else torch_mod.float32
    timing_cfg = dataclasses.replace(cfg, precision=timing_prec, moe_impl="gather")
    moe_timing = MoEBlock(timing_cfg, dev).to(dev)

    batch_t, seq_t = (2, 32) if smoke else (4, 1024)
    n_tokens = batch_t * seq_t
    # SwiGLU active FLOPs/token (forward + backward ~ 3x forward):
    # 3 GEMMs * 2 * d_model * moe_d_ff * (top_k + n_shared_experts) * 3 (fwd+bwd)
    active_experts = cfg.top_k + cfg.n_shared_experts
    flops_per_iter = 3.0 * (6.0 * cfg.d_model * cfg.moe_d_ff_resolved * active_experts * n_tokens)

    x_t = torch_mod.randn(batch_t, seq_t, cfg.d_model, device=dev, dtype=timing_dtype)

    def _time_fn(fn, *, params: Optional[list[Any]] = None) -> dict[str, Any]:
        tracked = list(moe_timing.parameters()) if params is None else list(params)

        def _zero_tracked() -> None:
            for p in tracked:
                p.grad = None

        for _ in range(warmup):
            _zero_tracked()
            out = fn(x_t)
            out.float().pow(2).mean().backward()
        _sync_device(torch_mod, device_type)
        _reset_peak_mem(torch_mod, device_type)
        times_s: list[float] = []
        grads_finite = True
        for _ in range(iters):
            _zero_tracked()
            t0 = time.perf_counter()
            out = fn(x_t)
            loss = out.float().pow(2).mean()
            loss.backward()
            _sync_device(torch_mod, device_type)
            times_s.append(time.perf_counter() - t0)
            if not bool(torch_mod.isfinite(loss).item()):
                grads_finite = False
            elif not all(
                bool(torch_mod.isfinite(p.grad).all().item())
                for p in tracked
                if p.grad is not None
            ):
                grads_finite = False
        mean_ms = (sum(times_s) / len(times_s)) * 1000.0
        tflops = (flops_per_iter / (mean_ms / 1000.0)) / 1e12 if mean_ms > 0 else 0.0
        return {
            "status": "ok",
            "mean_ms": mean_ms,
            "tflops": tflops,
            "peak_vram_gb": _peak_mem_gb(torch_mod, device_type),
            "grads_finite": grads_finite,
        }

    gather_res = _time_fn(lambda inp: moe_timing(inp))
    gather_res["parity_vs_dense_oracle"] = {
        "passed": bool(gather_parity_ok),
        "fwd_max_abs_diff": fwd_max_diff,
        "bwd_x_max_abs_diff": bwd_x_max_diff,
        "bwd_router_max_abs_diff": bwd_router_max_diff,
        "bwd_expert_max_abs_diff": bwd_expert_max_diff,
    }
    gather_res["speedup_vs_gather"] = 1.0

    # 3. torch._grouped_mm arm (pre-stacked 3D expert weights + full fwd/bwd parity)
    gmm_probe = probes["grouped_mm"]
    if gmm_probe["available"]:
        gmm_fn = getattr(torch_mod.nn.functional, "grouped_mm", None) or getattr(
            torch_mod, "_grouped_mm"
        )
        try:
            # Forward + backward parity check on a clean MoEBlock clone in fp32
            gmm_parity: dict[str, Any] = {
                "passed": None,
                "fwd_max_abs_diff": None,
                "bwd_x_max_abs_diff": None,
                "bwd_router_max_abs_diff": None,
                "bwd_expert_max_abs_diff": None,
            }
            try:
                gmm_clone = MoEBlock(oracle_cfg, dev).to(dev)
                gmm_clone.load_state_dict(oracle.state_dict())
                gmm_clone.zero_grad(set_to_none=True)
                p_weights = _prestack_moe_weights(
                    torch_mod, gmm_clone, compute_dtype=torch_mod.float32
                )
                x_m = x_ref.detach().clone().requires_grad_(True)
                y_m = _grouped_mm_swiglu(
                    torch_mod,
                    gmm_clone,
                    x_m,
                    gmm_fn,
                    compute_dtype=torch_mod.float32,
                    prestacked_weights=p_weights,
                )
                (y_m * grad_out).sum().backward()

                gmm_fwd_diff = float((y_m.detach() - y_o.detach()).abs().max().item())
                gmm_bwd_x_diff = float((x_m.grad - x_o.grad).abs().max().item())
                gmm_bwd_router_diff = float(
                    (gmm_clone.router.weight.grad - oracle.router.weight.grad).abs().max().item()
                )
                w_gate_p, w_up_p, w_down_p = p_weights
                gmm_exp_diffs: list[float] = []
                gmm_exp_ok = True
                for e in range(cfg.n_experts):
                    o_exp = oracle.experts[str(e)]
                    pairs = (
                        (w_gate_p.grad[e].t() if w_gate_p.grad is not None else None, o_exp.gate.weight.grad),
                        (w_up_p.grad[e].t() if w_up_p.grad is not None else None, o_exp.up.weight.grad),
                        (w_down_p.grad[e].t() if w_down_p.grad is not None else None, o_exp.down.weight.grad),
                    )
                    for g_grad, o_grad in pairs:
                        if g_grad is None and o_grad is None:
                            continue
                        if g_grad is None or o_grad is None:
                            gmm_exp_ok = False
                            continue
                        gmm_exp_diffs.append(float((g_grad - o_grad).abs().max().item()))
                        if not torch_mod.allclose(g_grad, o_grad, rtol=1e-4, atol=1e-5):
                            gmm_exp_ok = False
                gmm_bwd_exp_diff = max(gmm_exp_diffs) if gmm_exp_diffs else 0.0
                gmm_parity_ok = bool(
                    torch_mod.allclose(y_m.detach(), y_o.detach(), rtol=1e-4, atol=1e-5)
                    and torch_mod.allclose(x_m.grad, x_o.grad, rtol=1e-4, atol=1e-5)
                    and torch_mod.allclose(
                        gmm_clone.router.weight.grad,
                        oracle.router.weight.grad,
                        rtol=1e-4,
                        atol=1e-5,
                    )
                    and gmm_exp_ok
                )
                gmm_parity = {
                    "passed": gmm_parity_ok,
                    "fwd_max_abs_diff": gmm_fwd_diff,
                    "bwd_x_max_abs_diff": gmm_bwd_x_diff,
                    "bwd_router_max_abs_diff": gmm_bwd_router_diff,
                    "bwd_expert_max_abs_diff": gmm_bwd_exp_diff,
                }
            except Exception as exc:
                gmm_parity["detail"] = f"{type(exc).__name__}: {exc}"

            # Pre-stack 3D expert weights ONCE outside the timed loop
            timing_prestacked = _prestack_moe_weights(
                torch_mod, moe_timing, compute_dtype=timing_dtype
            )
            gmm_tracked_params = [
                *moe_timing.norm.parameters(),
                *moe_timing.router.parameters(),
                *moe_timing.shared_experts.parameters(),
                *timing_prestacked,
            ]
            gmm_res = _time_fn(
                lambda inp: _grouped_mm_swiglu(
                    torch_mod,
                    moe_timing,
                    inp,
                    gmm_fn,
                    compute_dtype=timing_dtype,
                    prestacked_weights=timing_prestacked,
                ),
                params=gmm_tracked_params,
            )
            gmm_res["speedup_vs_gather"] = (
                gather_res["mean_ms"] / gmm_res["mean_ms"] if gmm_res["mean_ms"] > 0 else None
            )
            gmm_res["parity_vs_dense_oracle"] = gmm_parity
        except Exception as exc:
            gmm_res = {
                "status": "unavailable",
                "reason": "runtime_error",
                "detail": f"{type(exc).__name__}: {exc}",
                "torch_version": torch_mod.__version__,
            }
    else:
        gmm_res = {
            "status": "unavailable",
            "reason": gmm_probe["reason"],
            "detail": gmm_probe["detail"],
            "install_hint": gmm_probe.get("install_hint"),
            "torch_version": torch_mod.__version__,
        }

    # 4. Dao-AILab/sonic-moe arm (tile-aware token rounding, real timed fwd+bwd + parity check)
    sonic_probe = probes["sonic_moe"]
    tile_multiple = 64
    if sonic_probe["available"]:
        try:
            sonic_pkg, sonic_pkg_name = _import_sonic_moe()
            if sonic_pkg is None:
                raise ImportError("sonicmoe (or sonic_moe) could not be imported")

            sonic_mod = _construct_sonic_moe_module(
                sonic_pkg, cfg, dev, timing_dtype, mod_name=sonic_pkg_name
            )
            sonic_params = list(sonic_mod.parameters()) if hasattr(sonic_mod, "parameters") else []

            # Attempt weight transplantation from `oracle` for real forward+backward dense-oracle parity.
            # When the installed SonicMoE layout is incompatible, report performance-only/unverified.
            sonic_parity: dict[str, Any] = {
                "passed": None,
                "verified": False,
                "mode": "performance_only_unverified",
                "fwd_max_abs_diff": None,
                "bwd_x_max_abs_diff": None,
            }
            try:
                transplanted = _try_transplant_gorgon_weights_to_sonic(torch_mod, oracle, sonic_mod)
                for p in sonic_params:
                    p.grad = None
                x_s = x_ref.detach().clone().to(dtype=timing_dtype).requires_grad_(True)
                y_s = _invoke_sonic_moe_tile_rounded(
                    torch_mod, sonic_mod, x_s, tile_multiple=tile_multiple
                )
                (y_s.float() * grad_out.float()).sum().backward()
                s_finite = bool(
                    torch_mod.isfinite(y_s).all().item()
                    and x_s.grad is not None
                    and torch_mod.isfinite(x_s.grad).all().item()
                    and all(
                        bool(torch_mod.isfinite(p.grad).all().item())
                        for p in sonic_params
                        if p.grad is not None
                    )
                )
                sonic_parity["fwd_bwd_finite"] = s_finite
                if transplanted:
                    x_routed = x_ref.detach().clone().requires_grad_(True)
                    y_routed = _dense_routed_moe_oracle(torch_mod, oracle, x_routed)
                    (y_routed * grad_out).sum().backward()
                    fwd_diff = float((y_s.detach().float() - y_routed.detach().float()).abs().max().item())
                    bwd_x_diff = float(
                        (x_s.grad.detach().float() - x_routed.grad.detach().float()).abs().max().item()
                    )
                    rtol, atol = (1e-2, 1e-2) if timing_dtype == torch_mod.bfloat16 else (1e-4, 1e-5)
                    passed = bool(
                        s_finite
                        and torch_mod.allclose(
                            y_s.detach().float(), y_routed.detach().float(), rtol=rtol, atol=atol
                        )
                        and torch_mod.allclose(
                            x_s.grad.detach().float(), x_routed.grad.detach().float(), rtol=rtol, atol=atol
                        )
                    )
                    sonic_parity.update(
                        {
                            "passed": passed,
                            "verified": True,
                            "mode": "dense_oracle_parity",
                            "fwd_max_abs_diff": fwd_diff,
                            "bwd_x_max_abs_diff": bwd_x_diff,
                            "detail": "transplanted Gorgon router/expert weights; compared fwd+bwd against routed dense oracle",
                        }
                    )
                else:
                    sonic_parity["detail"] = (
                        "performance-only (unverified vs dense oracle): incompatible SonicMoE weight layout; "
                        "verified finite fwd+bwd with tile-rounded tokens"
                    )
            except Exception as exc:
                sonic_parity["fwd_bwd_finite"] = False
                sonic_parity["detail"] = f"{type(exc).__name__}: {exc}"

            sonic_res = _time_fn(
                lambda inp: _invoke_sonic_moe_tile_rounded(
                    torch_mod, sonic_mod, inp, tile_multiple=tile_multiple
                ),
                params=sonic_params,
            )
            rounded_tokens = ((n_tokens + tile_multiple - 1) // tile_multiple) * tile_multiple
            sonic_res["module_name"] = sonic_pkg_name
            sonic_res["speedup_vs_gather"] = (
                gather_res["mean_ms"] / sonic_res["mean_ms"] if sonic_res["mean_ms"] > 0 else None
            )
            sonic_res["tile_rounding_multiple"] = tile_multiple
            sonic_res["tile_rounded_tokens"] = rounded_tokens
            sonic_res["parity_verified"] = bool(sonic_parity.get("verified", False))
            sonic_res["verification_mode"] = sonic_parity["mode"]
            sonic_res["parity_vs_dense_oracle"] = sonic_parity
        except (AttributeError, TypeError) as exc:
            sonic_res = {
                "status": "unavailable",
                "reason": "unsupported_api",
                "detail": f"{type(exc).__name__}: {exc}",
                "tile_rounding_multiple": tile_multiple,
            }
        except Exception as exc:
            sonic_res = {
                "status": "unavailable",
                "reason": "runtime_error",
                "detail": f"{type(exc).__name__}: {exc}",
                "tile_rounding_multiple": tile_multiple,
            }
    else:
        sonic_res = {
            "status": "unavailable",
            "reason": sonic_probe["reason"],
            "detail": sonic_probe["detail"],
            "install_hint": sonic_probe.get("install_hint"),
        }

    return {
        "dimensions": {
            "d_model": cfg.d_model,
            "moe_d_ff": cfg.moe_d_ff_resolved,
            "n_experts": cfg.n_experts,
            "top_k": cfg.top_k,
            "n_shared_experts": cfg.n_shared_experts,
            "tokens_per_iter": n_tokens,
            "dtype": timing_prec,
        },
        "arms": {
            "grouped_gather": gather_res,
            "torch_grouped_mm": gmm_res,
            "sonic_moe": sonic_res,
        },
    }


def _cosine_sim_flat(torch_mod, a, b) -> float:
    import torch.nn.functional as F

    a_f = a.detach().float().reshape(-1)
    b_f = b.detach().float().reshape(-1)
    if a_f.numel() == 0 or float(a_f.norm().item()) == 0.0 or float(b_f.norm().item()) == 0.0:
        return 1.0 if bool(torch_mod.allclose(a_f, b_f, atol=1e-6)) else 0.0
    return float(F.cosine_similarity(a_f, b_f, dim=0).item())


def _evaluate_fp8_parity(
    torch_mod,
    mod,
    x,
    *,
    ref_out,
    ref_loss: float,
    ref_x_grad,
    ref_param_grads: list[Any],
    forward_ctx=None,
    loss_rel_tol: float = 0.05,
    cos_sim_min: float = 0.98,
) -> dict[str, Any]:
    """Compare forward output, loss, input grad, and parameter grads against the BF16 baseline."""
    mod.zero_grad(set_to_none=True)
    x_p = x.detach().clone().requires_grad_(True)
    ctx = forward_ctx() if forward_ctx is not None else contextlib.nullcontext()
    with ctx:
        out = mod(x_p)
    loss = out.float().pow(2).mean()
    loss.backward()

    loss_val = float(loss.detach().item())
    loss_rel_err = abs(loss_val - ref_loss) / max(abs(ref_loss), 1e-8)
    out_f = out.detach().float()
    out_max_abs_diff = float((out_f - ref_out).abs().max().item())
    out_cos_sim = _cosine_sim_flat(torch_mod, out_f, ref_out)

    x_grad_finite = x_p.grad is not None and bool(torch_mod.isfinite(x_p.grad).all().item())
    bwd_x_max_abs_diff = (
        float((x_p.grad.detach().float() - ref_x_grad).abs().max().item()) if x_grad_finite else float("inf")
    )
    bwd_x_cos_sim = _cosine_sim_flat(torch_mod, x_p.grad, ref_x_grad) if x_grad_finite else 0.0

    mod_params = list(mod.parameters())
    w_diffs: list[float] = []
    w_cos_sims: list[float] = []
    w_grads_finite = len(mod_params) == len(ref_param_grads)
    for p, ref_g in zip(mod_params, ref_param_grads):
        if p.grad is None:
            w_grads_finite = False
            continue
        pg = p.grad.detach().to(torch_mod.float32)
        if not bool(torch_mod.isfinite(pg).all().item()):
            w_grads_finite = False
            continue
        w_diffs.append(float((pg - ref_g).abs().max().item()))
        w_cos_sims.append(_cosine_sim_flat(torch_mod, pg, ref_g))

    bwd_weight_max_abs_diff = max(w_diffs) if w_diffs else float("inf")
    bwd_weight_min_cos_sim = min(w_cos_sims) if w_cos_sims else 0.0
    grads_finite = bool(math.isfinite(loss_val) and x_grad_finite and w_grads_finite)
    passed = bool(
        grads_finite
        and loss_rel_err <= loss_rel_tol
        and out_cos_sim >= cos_sim_min
        and bwd_x_cos_sim >= cos_sim_min
        and bwd_weight_min_cos_sim >= cos_sim_min
    )
    return {
        "passed": passed,
        "grads_finite": grads_finite,
        "loss": loss_val,
        "ref_loss": ref_loss,
        "loss_rel_err": loss_rel_err,
        "out_max_abs_diff": out_max_abs_diff,
        "out_cos_sim": out_cos_sim,
        "bwd_x_max_abs_diff": bwd_x_max_abs_diff,
        "bwd_x_cos_sim": bwd_x_cos_sim,
        "bwd_weight_max_abs_diff": bwd_weight_max_abs_diff,
        "bwd_weight_min_cos_sim": bwd_weight_min_cos_sim,
    }


def _run_fp8_grouped_gemm_expert_probe(
    torch_mod,
    cfg,
    dev,
    scaled_gmm_fn,
    *,
    dtype,
    seed: int,
    cos_sim_min: float = 0.95,
) -> dict[str, Any]:
    """Exercise Gorgon MoE SwiGLU expert shapes via `_scaled_grouped_mm` and compare fwd+bwd vs BF16."""
    import torch.nn.functional as F

    E = cfg.n_experts
    D = cfg.d_model
    I = cfg.moe_d_ff_resolved
    tokens_per_expert = 16
    total_tokens = E * tokens_per_expert
    expert_shapes = {
        "n_experts": E,
        "d_model": D,
        "moe_d_ff": I,
        "tokens_per_expert": tokens_per_expert,
    }

    torch_mod.manual_seed(seed)
    x_base = torch_mod.randn(total_tokens, D, device=dev, dtype=dtype) * 0.5
    grad_out = torch_mod.randn(total_tokens, D, device=dev, dtype=dtype) * 0.5
    w_gate_base = torch_mod.randn(E, D, I, device=dev, dtype=dtype) * (D**-0.5)
    w_up_base = torch_mod.randn(E, D, I, device=dev, dtype=dtype) * (D**-0.5)
    w_down_base = torch_mod.randn(E, I, D, device=dev, dtype=dtype) * (I**-0.5)
    offs = torch_mod.arange(1, E + 1, device=dev, dtype=torch_mod.int32) * tokens_per_expert

    # 1. BF16/reference SwiGLU expert forward + backward
    x_ref = x_base.detach().clone().requires_grad_(True)
    wg_ref = w_gate_base.detach().clone().requires_grad_(True)
    wu_ref = w_up_base.detach().clone().requires_grad_(True)
    wd_ref = w_down_base.detach().clone().requires_grad_(True)
    ref_chunks = []
    for e in range(E):
        s, end = e * tokens_per_expert, (e + 1) * tokens_per_expert
        xe = x_ref[s:end]
        ge = xe @ wg_ref[e]
        ue = xe @ wu_ref[e]
        he = F.silu(ge.float()).to(dtype) * ue
        ref_chunks.append(he @ wd_ref[e])
    y_ref = torch_mod.cat(ref_chunks, dim=0)
    (y_ref.float() * grad_out.float()).sum().backward()

    # 2. FP8 `_scaled_grouped_mm` SwiGLU expert forward + backward
    x_fp8 = x_base.detach().clone().requires_grad_(True)
    wg_fp8 = w_gate_base.detach().clone().requires_grad_(True)
    wu_fp8 = w_up_base.detach().clone().requires_grad_(True)
    wd_fp8 = w_down_base.detach().clone().requires_grad_(True)
    fp8_max = 448.0

    def _fp8_gmm(a_t, b_t):
        s_a = torch_mod.ones((a_t.shape[0], 1), device=dev, dtype=torch_mod.float32)
        s_b = torch_mod.ones((b_t.shape[0], 1, b_t.shape[2]), device=dev, dtype=torch_mod.float32)
        a_q = a_t.clamp(-fp8_max, fp8_max).to(torch_mod.float8_e4m3fn)
        b_q = (
            b_t.clamp(-fp8_max, fp8_max)
            .to(torch_mod.float8_e4m3fn)
            .transpose(-2, -1)
            .contiguous()
            .transpose(-2, -1)
        )
        return scaled_gmm_fn(
            a_q,
            b_q,
            scale_a=s_a,
            scale_b=s_b,
            offs=offs,
            out_dtype=dtype,
        )

    g_fp8 = _fp8_gmm(x_fp8, wg_fp8)
    u_fp8 = _fp8_gmm(x_fp8, wu_fp8)
    h_fp8 = F.silu(g_fp8.float()).to(dtype) * u_fp8
    y_fp8 = _fp8_gmm(h_fp8, wd_fp8)
    (y_fp8.float() * grad_out.float()).sum().backward()

    tensors_fp8 = (x_fp8.grad, wg_fp8.grad, wu_fp8.grad, wd_fp8.grad)
    tensors_ref = (x_ref.grad, wg_ref.grad, wu_ref.grad, wd_ref.grad)
    finite = bool(
        torch_mod.isfinite(y_fp8).all().item()
        and all(t is not None and bool(torch_mod.isfinite(t).all().item()) for t in tensors_fp8)
    )
    fwd_max_abs_diff = float((y_fp8.detach().float() - y_ref.detach().float()).abs().max().item())
    fwd_cos_sim = _cosine_sim_flat(torch_mod, y_fp8, y_ref)
    if finite:
        bwd_x_max_abs_diff = float((x_fp8.grad.detach().float() - x_ref.grad.detach().float()).abs().max().item())
        bwd_x_cos_sim = _cosine_sim_flat(torch_mod, x_fp8.grad, x_ref.grad)
        w_diffs = [
            float((g_f.detach().float() - g_r.detach().float()).abs().max().item())
            for g_f, g_r in zip(tensors_fp8[1:], tensors_ref[1:])
        ]
        w_cos = [
            _cosine_sim_flat(torch_mod, g_f, g_r)
            for g_f, g_r in zip(tensors_fp8[1:], tensors_ref[1:])
        ]
        bwd_weight_max_abs_diff = max(w_diffs)
        bwd_weight_min_cos_sim = min(w_cos)
    else:
        bwd_x_max_abs_diff = float("inf")
        bwd_x_cos_sim = 0.0
        bwd_weight_max_abs_diff = float("inf")
        bwd_weight_min_cos_sim = 0.0

    parity_passed = bool(
        finite
        and fwd_cos_sim >= cos_sim_min
        and bwd_x_cos_sim >= cos_sim_min
        and bwd_weight_min_cos_sim >= cos_sim_min
    )
    return {
        "status": "ok",
        "supported": parity_passed,
        "grads_finite": finite,
        "parity_vs_bf16_experts": {
            "passed": parity_passed,
            "fwd_max_abs_diff": fwd_max_abs_diff,
            "fwd_cos_sim": fwd_cos_sim,
            "bwd_x_max_abs_diff": bwd_x_max_abs_diff,
            "bwd_x_cos_sim": bwd_x_cos_sim,
            "bwd_weight_max_abs_diff": bwd_weight_max_abs_diff,
            "bwd_weight_min_cos_sim": bwd_weight_min_cos_sim,
        },
        "expert_shapes": expert_shapes,
        "reason": "ok" if parity_passed else "parity_mismatch",
        "detail": (
            f"_scaled_grouped_mm SwiGLU expert fwd+bwd ({E}x[{D}->{I}->{D}]) "
            f"compared against BF16 expert reference (parity_passed={parity_passed})"
        ),
    }


def run_fp8_bench(
    torch_mod,
    cfg,
    *,
    device_type: str,
    probes: dict[str, dict[str, Any]],
    warmup: int,
    iters: int,
    seed: int,
    smoke: bool,
    local_rank: int = 0,
) -> dict[str, Any]:
    """Benchmark BF16 vs torchao float8_training vs TE + SM90 FP8 grouped-GEMM backward probe."""
    import torch.nn as nn

    dev = _device_for_rank(torch_mod, device_type, local_rank)
    torch_mod.manual_seed(seed)

    d_model = cfg.d_model
    d_hidden = cfg.d_model * 2 if smoke else cfg.d_model * 4
    batch, seq = (2, 32) if smoke else (4, 1024)
    # Use BF16 on CUDA (and CPU bf16/fp32 fallback)
    base_dtype = torch_mod.bfloat16 if device_type == "cuda" else torch_mod.float32

    def _make_dense_mlp():
        return nn.Sequential(
            nn.Linear(d_model, d_hidden, bias=False),
            nn.SiLU(),
            nn.Linear(d_hidden, d_model, bias=False),
        ).to(device=dev, dtype=base_dtype)

    x = torch_mod.randn(batch, seq, d_model, device=dev, dtype=base_dtype)

    def _bench_module(mod, *, forward_ctx=None) -> dict[str, Any]:
        for _ in range(warmup):
            mod.zero_grad(set_to_none=True)
            ctx = forward_ctx() if forward_ctx is not None else contextlib.nullcontext()
            with ctx:
                out = mod(x)
            out.float().pow(2).mean().backward()
        _sync_device(torch_mod, device_type)
        _reset_peak_mem(torch_mod, device_type)
        times_s: list[float] = []
        finite = True
        for _ in range(iters):
            mod.zero_grad(set_to_none=True)
            t0 = time.perf_counter()
            ctx = forward_ctx() if forward_ctx is not None else contextlib.nullcontext()
            with ctx:
                out = mod(x)
            loss = out.float().pow(2).mean()
            loss.backward()
            _sync_device(torch_mod, device_type)
            times_s.append(time.perf_counter() - t0)
            if not bool(torch_mod.isfinite(loss).item()):
                finite = False
            elif not all(
                bool(torch_mod.isfinite(p.grad).all().item())
                for p in mod.parameters()
                if p.grad is not None
            ):
                finite = False
        mean_ms = (sum(times_s) / len(times_s)) * 1000.0
        return {
            "status": "ok",
            "mean_ms": mean_ms,
            "peak_vram_gb": _peak_mem_gb(torch_mod, device_type),
            "grads_finite": finite,
        }

    # Build a single BF16 baseline module and capture its initial weights + reference fwd/bwd
    bf16_mod = _make_dense_mlp()
    ref_state = {k: v.detach().clone() for k, v in bf16_mod.state_dict().items()}
    bf16_mod.zero_grad(set_to_none=True)
    x_ref = x.detach().clone().requires_grad_(True)
    ref_out_t = bf16_mod(x_ref)
    ref_loss_t = ref_out_t.float().pow(2).mean()
    ref_loss_t.backward()
    ref_out = ref_out_t.detach().float()
    ref_loss = float(ref_loss_t.detach().item())
    ref_x_grad = x_ref.grad.detach().float()
    ref_param_grads = [p.grad.detach().float().clone() for p in bf16_mod.parameters()]

    bf16_res = _bench_module(bf16_mod)
    bf16_res["dtype"] = str(base_dtype).replace("torch.", "")
    bf16_res["ref_loss"] = ref_loss

    arms: dict[str, dict[str, Any]] = {"bf16_baseline": bf16_res}
    best_sm90_speedup: Optional[float] = None

    # torchao rowwise & tensorwise recipes (cloning exact BF16 weights for parity check)
    tao_probe = probes["torchao"]
    if tao_probe["available"]:
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training  # type: ignore[import-not-found]

        for recipe in ("rowwise", "tensorwise"):
            arm_key = f"torchao_{recipe}"
            try:
                mod = _make_dense_mlp()
                mod.load_state_dict(ref_state)
                f8_cfg = Float8LinearConfig.from_recipe_name(recipe)
                convert_to_float8_training(mod, config=f8_cfg)
                parity = _evaluate_fp8_parity(
                    torch_mod,
                    mod,
                    x,
                    ref_out=ref_out,
                    ref_loss=ref_loss,
                    ref_x_grad=ref_x_grad,
                    ref_param_grads=ref_param_grads,
                )
                res = _bench_module(mod)
                speedup = bf16_res["mean_ms"] / res["mean_ms"] if res["mean_ms"] > 0 else None
                res["speedup_vs_bf16"] = speedup
                res["parity_vs_bf16"] = parity
                arms[arm_key] = res
                if (
                    speedup is not None
                    and res["grads_finite"]
                    and parity["passed"]
                    and (best_sm90_speedup is None or speedup > best_sm90_speedup)
                ):
                    best_sm90_speedup = speedup
            except Exception as exc:
                arms[arm_key] = {
                    "status": "unavailable",
                    "reason": "runtime_error",
                    "detail": f"{type(exc).__name__}: {exc}",
                }
    else:
        for recipe in ("rowwise", "tensorwise"):
            arms[f"torchao_{recipe}"] = {
                "status": "unavailable",
                "reason": tao_probe["reason"],
                "detail": tao_probe["detail"],
                "install_hint": tao_probe.get("install_hint"),
            }

    # Transformer Engine (cuda-fp8) — cloning exact BF16 weights for parity check
    te_probe = probes["transformer_engine"]
    if te_probe["available"]:
        try:
            import transformer_engine.pytorch as te  # type: ignore[import-not-found]

            te_mod = nn.Sequential(
                te.Linear(d_model, d_hidden, bias=False),
                nn.SiLU(),
                te.Linear(d_hidden, d_model, bias=False),
            ).to(device=dev, dtype=base_dtype)
            with torch_mod.no_grad():
                te_mod[0].weight.copy_(ref_state["0.weight"].to(device=dev, dtype=base_dtype))
                te_mod[2].weight.copy_(ref_state["2.weight"].to(device=dev, dtype=base_dtype))

            te_ctx = lambda: te.fp8_autocast(enabled=True)
            te_parity = _evaluate_fp8_parity(
                torch_mod,
                te_mod,
                x,
                ref_out=ref_out,
                ref_loss=ref_loss,
                ref_x_grad=ref_x_grad,
                ref_param_grads=ref_param_grads,
                forward_ctx=te_ctx,
            )
            te_res = _bench_module(te_mod, forward_ctx=te_ctx)
            te_speedup = bf16_res["mean_ms"] / te_res["mean_ms"] if te_res["mean_ms"] > 0 else None
            te_res["speedup_vs_bf16"] = te_speedup
            te_res["parity_vs_bf16"] = te_parity
            arms["transformer_engine"] = te_res
            if (
                te_speedup is not None
                and te_res["grads_finite"]
                and te_parity["passed"]
                and (best_sm90_speedup is None or te_speedup > best_sm90_speedup)
            ):
                best_sm90_speedup = te_speedup
        except Exception as exc:
            arms["transformer_engine"] = {
                "status": "unavailable",
                "reason": "runtime_error",
                "detail": f"{type(exc).__name__}: {exc}",
            }
    else:
        arms["transformer_engine"] = {
            "status": "unavailable",
            "reason": te_probe["reason"],
            "detail": te_probe["detail"],
            "install_hint": te_probe.get("install_hint"),
        }

    # Explicit SM90 FP8 grouped-GEMM backward maturity probe (Gorgon MoE expert shapes vs BF16)
    if device_type != "cuda" or tuple(torch_mod.cuda.get_device_capability(0)) < (9, 0):
        grouped_gemm_probe = {
            "status": "unavailable",
            "supported": False,
            "grads_finite": None,
            "expert_shapes": {
                "n_experts": cfg.n_experts,
                "d_model": cfg.d_model,
                "moe_d_ff": cfg.moe_d_ff_resolved,
                "tokens_per_expert": 16,
            },
            "reason": "requires_sm90",
            "detail": "SM90 FP8 grouped-GEMM backward probe requires an NVIDIA Hopper (SM90+) GPU",
        }
    else:
        scaled_gmm = getattr(torch_mod, "_scaled_grouped_mm", None)
        if scaled_gmm is None:
            grouped_gemm_probe = {
                "status": "unavailable",
                "supported": False,
                "grads_finite": None,
                "expert_shapes": {
                    "n_experts": cfg.n_experts,
                    "d_model": cfg.d_model,
                    "moe_d_ff": cfg.moe_d_ff_resolved,
                    "tokens_per_expert": 16,
                },
                "reason": "missing_api",
                "detail": (
                    f"torch {torch_mod.__version__} does not expose _scaled_grouped_mm; "
                    "keep MoE experts in BF16 and restrict FP8 to dense projections"
                ),
            }
        else:
            try:
                grouped_gemm_probe = _run_fp8_grouped_gemm_expert_probe(
                    torch_mod,
                    cfg,
                    dev,
                    scaled_gmm,
                    dtype=torch_mod.bfloat16,
                    seed=seed,
                )
            except Exception as exc:
                grouped_gemm_probe = {
                    "status": "unavailable",
                    "supported": False,
                    "grads_finite": False,
                    "expert_shapes": {
                        "n_experts": cfg.n_experts,
                        "d_model": cfg.d_model,
                        "moe_d_ff": cfg.moe_d_ff_resolved,
                        "tokens_per_expert": 16,
                    },
                    "reason": "backward_unsupported",
                    "detail": f"{type(exc).__name__}: {exc}",
                }

    return {
        "dimensions": {"d_model": d_model, "d_hidden": d_hidden, "batch": batch, "seq": seq},
        "arms": arms,
        "fp8_grouped_gemm_backward_probe": grouped_gemm_probe,
        "best_sm90_fp8_speedup": best_sm90_speedup,
    }


def run_ce_bench(
    torch_mod,
    cfg,
    *,
    device_type: str,
    probes: dict[str, dict[str, Any]],
    warmup: int,
    iters: int,
    seed: int,
    smoke: bool,
    local_rank: int = 0,
) -> dict[str, Any]:
    """Benchmark PyTorch reference CE vs Liger-Kernel / Cut Cross-Entropy + Soft-MTP check."""
    import numpy as np
    import torch.nn.functional as F
    from src.model.cuda_backend import CUDAMambaModel
    from src.model.cuda_train_step import fused_linear_cross_entropy

    dev = _device_for_rank(torch_mod, device_type, local_rank)
    torch_mod.manual_seed(seed)

    batch, seq = (2, 32) if smoke else (2, 2048)
    D = cfg.d_model
    V = cfg.vocab_size

    h_base = torch_mod.randn(batch, seq, D, device=dev, dtype=torch_mod.float32)
    w_base = torch_mod.randn(V, D, device=dev, dtype=torch_mod.float32) * 0.02
    targets = torch_mod.randint(0, V, (batch, seq), device=dev, dtype=torch_mod.long)

    def _ref_ce(h, w, t):
        logits = F.linear(h.reshape(-1, D).float(), w.float())
        return F.cross_entropy(logits, t.reshape(-1), reduction="mean")

    # Compute reference loss & grads for parity comparison
    h_ref = h_base.detach().clone().requires_grad_(True)
    w_ref = w_base.detach().clone().requires_grad_(True)
    loss_ref = _ref_ce(h_ref, w_ref, targets)
    loss_ref.backward()

    def _time_ce(fn) -> dict[str, Any]:
        for _ in range(warmup):
            h = h_base.detach().clone().requires_grad_(True)
            w = w_base.detach().clone().requires_grad_(True)
            loss = fn(h, w, targets)
            loss.backward()
        _sync_device(torch_mod, device_type)
        _reset_peak_mem(torch_mod, device_type)
        times_s: list[float] = []
        last_loss = 0.0
        last_h_grad = None
        last_w_grad = None
        for _ in range(iters):
            h = h_base.detach().clone().requires_grad_(True)
            w = w_base.detach().clone().requires_grad_(True)
            t0 = time.perf_counter()
            loss = fn(h, w, targets)
            loss.backward()
            _sync_device(torch_mod, device_type)
            times_s.append(time.perf_counter() - t0)
            last_loss = float(loss.detach().item())
            last_h_grad = h.grad.detach()
            last_w_grad = w.grad.detach()
        loss_rel = abs(last_loss - float(loss_ref.detach().item())) / max(
            abs(float(loss_ref.detach().item())), 1e-8
        )
        grad_ok = bool(
            torch_mod.allclose(last_h_grad, h_ref.grad, rtol=1e-4, atol=1e-5)
            and torch_mod.allclose(last_w_grad, w_ref.grad, rtol=1e-4, atol=1e-5)
        )
        return {
            "status": "ok",
            "mean_ms": (sum(times_s) / len(times_s)) * 1000.0,
            "peak_vram_gb": _peak_mem_gb(torch_mod, device_type),
            "loss": last_loss,
            "loss_rel_err": loss_rel,
            "parity_passed": bool(loss_rel <= 1e-4 and grad_ok),
        }

    ref_res = _time_ce(_ref_ce)
    arms: dict[str, dict[str, Any]] = {"pytorch_reference": ref_res}

    # Liger-Kernel arm
    if probes["liger_kernel"]["available"]:
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss  # type: ignore[import-not-found]

        liger_loss = LigerFusedLinearCrossEntropyLoss()
        try:
            liger_res = _time_ce(
                lambda h, w, t: liger_loss(w.float(), h.reshape(-1, D).float(), t.reshape(-1))
            )
            if ref_res["peak_vram_gb"] is not None and liger_res["peak_vram_gb"] is not None:
                liger_res["vram_saved_gb"] = ref_res["peak_vram_gb"] - liger_res["peak_vram_gb"]
            arms["liger_kernel"] = liger_res
        except Exception as exc:
            arms["liger_kernel"] = {
                "status": "unavailable",
                "reason": "runtime_error",
                "detail": f"{type(exc).__name__}: {exc}",
            }
    else:
        arms["liger_kernel"] = {
            "status": "unavailable",
            "reason": probes["liger_kernel"]["reason"],
            "detail": probes["liger_kernel"]["detail"],
            "install_hint": probes["liger_kernel"].get("install_hint"),
        }

    # Cut Cross-Entropy arm
    if probes["cut_cross_entropy"]["available"]:
        from cut_cross_entropy import linear_cross_entropy  # type: ignore[import-not-found]

        try:
            cce_res = _time_ce(
                lambda h, w, t: linear_cross_entropy(h.reshape(-1, D).float(), w.float(), t.reshape(-1))
            )
            if ref_res["peak_vram_gb"] is not None and cce_res["peak_vram_gb"] is not None:
                cce_res["vram_saved_gb"] = ref_res["peak_vram_gb"] - cce_res["peak_vram_gb"]
            arms["cut_cross_entropy"] = cce_res
        except Exception as exc:
            arms["cut_cross_entropy"] = {
                "status": "unavailable",
                "reason": "runtime_error",
                "detail": f"{type(exc).__name__}: {exc}",
            }
    else:
        arms["cut_cross_entropy"] = {
            "status": "unavailable",
            "reason": probes["cut_cross_entropy"]["reason"],
            "detail": probes["cut_cross_entropy"]["detail"],
            "install_hint": probes["cut_cross_entropy"].get("install_hint"),
        }

    # Soft-MTP (mtp_depth=1) + fused_linear_cross_entropy compatibility check
    mtp_cfg = dataclasses.replace(
        cfg,
        n_layers=min(cfg.n_layers, 2),
        d_model=min(cfg.d_model, 128),
        d_state=min(cfg.d_state, 16),
        head_dim=min(cfg.head_dim, 32),
        n_attn_heads=min(cfg.n_attn_heads, 4),
        n_kv_heads=min(cfg.n_kv_heads, 2),
        n_experts=min(cfg.n_experts, 4),
        top_k=min(cfg.top_k, 2),
        moe_d_ff=min(cfg.moe_d_ff_resolved, 64),
        vocab_size=min(cfg.vocab_size, 256),
        seq_len=32,
        precision="fp32",
        use_engram=False,
        mtp_depth=1,
        mtp_loss_weight=0.3,
        fused_cross_entropy=True,
        torch_compile=False,
        torch_compile_regional=False,
    )
    mtp_model = CUDAMambaModel(mtp_cfg, device=str(dev))
    if device_type == "cpu":
        mtp_model = mtp_model.to("cpu")
        mtp_model._device = torch_mod.device("cpu")
    rng = np.random.default_rng(seed)
    inp_np = rng.integers(0, mtp_cfg.vocab_size, size=(2, 16), dtype=np.int32)
    tgt_np = rng.integers(0, mtp_cfg.vocab_size, size=(2, 16), dtype=np.int64)
    inp_t = torch_mod.as_tensor(inp_np, dtype=torch_mod.long, device=mtp_model._device)
    tgt_t = torch_mod.as_tensor(tgt_np, dtype=torch_mod.long, device=mtp_model._device)

    # Single trunk forward pass shared by fused_linear_cross_entropy and MTP auxiliary heads
    embed = mtp_model.embedding(inp_t).to(mtp_model._cd)
    h_trunk = mtp_model.norm_f(mtp_model._run_layers(inp_t, embed, None))
    lm_w, lm_b = mtp_model.lm_head_weight()
    loss_fused = fused_linear_cross_entropy(h_trunk, lm_w, tgt_t.reshape(-1), bias=lm_b)
    aux_logits = []
    curr_h = h_trunk
    seq_mtp = inp_t.shape[1]
    for k, mtp_block in enumerate(mtp_model.mtp_blocks, start=1):
        if seq_mtp <= k:
            break
        mtp_logit, curr_h = mtp_block(
            curr_h[:, : seq_mtp - k, :],
            embed[:, k:, :],
            shared_embedding_weight=lm_w,
            return_hidden=True,
        )
        aux_logits.append(mtp_logit)
    loss_aux = F.cross_entropy(
        aux_logits[0].reshape(-1, mtp_cfg.vocab_size).float(),
        tgt_t[:, 1:].reshape(-1),
        reduction="mean",
    )
    total_mtp_loss = loss_fused + float(mtp_cfg.mtp_loss_weight) * loss_aux
    total_mtp_loss.backward()
    mtp_grads_finite = all(
        bool(torch_mod.isfinite(p.grad).all().item())
        for p in mtp_model.parameters()
        if p.grad is not None
    )

    return {
        "dimensions": {"batch": batch, "seq": seq, "d_model": D, "vocab_size": V},
        "arms": arms,
        "soft_mtp_compatibility": {
            "status": "ok" if (bool(torch_mod.isfinite(total_mtp_loss).item()) and mtp_grads_finite) else "fail",
            "mtp_depth": 1,
            "n_aux_heads": len(aux_logits),
            "loss_fused_main": float(loss_fused.detach().item()),
            "loss_mtp_aux": float(loss_aux.detach().item()),
            "grads_finite": mtp_grads_finite,
        },
    }


def run_ep_bench(
    torch_mod,
    cfg,
    *,
    device_type: str,
    ep_size: int,
    smoke: bool,
    local_rank: int = 0,
    seed: int = 0,
) -> dict[str, Any]:
    """Construct a real MoE model, apply `wrap_backbone(..., resident_ep_experts=True)`, and verify DTensor placement."""
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor

    from src.model.cuda_backend import CUDAMambaModel, MoEBlock, PairedBlock
    from src.model.cuda_distributed import (
        build_mesh,
        get_rank,
        get_world_size,
        is_distributed,
        wrap_backbone,
    )
    from src.train.parallel import ParallelConfig, expert_partition

    sig = inspect.signature(wrap_backbone)
    resident_default = sig.parameters.get("resident_ep_experts")
    resident_default_bool = bool(resident_default.default) if resident_default else False

    dist_active = is_distributed() and get_world_size() > 1
    world_size = get_world_size() if dist_active else 1
    rank = get_rank() if dist_active else 0

    if dist_active:
        effective_ep = (
            ep_size
            if (
                ep_size >= 1
                and world_size % ep_size == 0
                and (not cfg.n_moe_layers or cfg.n_experts % ep_size == 0)
            )
            else 1
        )
        dp_size = world_size // effective_ep
        ep_rank = rank % effective_ep
        ep_cfg = dataclasses.replace(
            cfg,
            precision="bf16" if device_type == "cuda" else "fp32",
            torch_compile=False,
            torch_compile_regional=False,
        )
        verification_mode = "live_distributed"
    else:
        effective_ep = ep_size if (ep_size >= 1 and cfg.n_experts % ep_size == 0) else 1
        dp_size = 1
        ep_rank = 0
        # Use a compact 2-layer MoE model preserving target expert count & block mode for fast local verification
        ep_cfg = dataclasses.replace(
            cfg,
            n_layers=min(cfg.n_layers, 2),
            d_model=min(cfg.d_model, 128),
            d_state=min(cfg.d_state, 16),
            head_dim=min(cfg.head_dim, 32),
            n_attn_heads=min(cfg.n_attn_heads, 4),
            n_kv_heads=min(cfg.n_kv_heads, 2),
            moe_d_ff=min(cfg.moe_d_ff_resolved, 64),
            vocab_size=min(cfg.vocab_size, 256),
            seq_len=min(cfg.seq_len, 32),
            precision="fp32",
            use_engram=False,
            torch_compile=False,
            torch_compile_regional=False,
        )
        verification_mode = "single_rank_gloo_smoke"

    partitions = expert_partition(ep_cfg.n_experts, effective_ep)
    expected_local_keys = [str(e) for e in partitions[ep_rank]]

    created_temp_pg = False
    if not is_distributed():
        dist.init_process_group(backend="gloo", store=dist.HashStore(), rank=0, world_size=1)
        created_temp_pg = True

    try:
        torch_mod.manual_seed(seed)
        dev_str = f"cuda:{local_rank}" if (dist_active and device_type == "cuda") else "cpu"
        mesh_dev = "cuda" if (dist_active and device_type == "cuda") else "cpu"

        model = CUDAMambaModel(
            ep_cfg,
            device=dev_str,
            ep_size=effective_ep,
            ep_rank=ep_rank,
        )
        if dev_str == "cpu":
            model = model.to("cpu")
            model._device = torch_mod.device("cpu")

        if dist_active:
            pcfg = ParallelConfig(
                world_size=world_size,
                ep_size=effective_ep,
                n_experts=ep_cfg.n_experts if ep_cfg.n_moe_layers else None,
            )
            mesh = build_mesh(dp_size=pcfg.dp_size, ep_size=pcfg.ep_size)
            target_dp_mesh = mesh["dp"]
        else:
            target_dp_mesh = init_device_mesh(mesh_dev, (1,), mesh_dim_names=("dp",))

        wrap_backbone(
            model,
            target_dp_mesh,
            reshard_after_forward=True,
            resident_ep_experts=True,
        )

        resident_expert_params = 0
        dtensor_expert_params = 0
        fsdp_dense_params = 0
        non_fsdp_dense_params = 0
        local_keys_match = True
        observed_local_keys: list[str] = []

        for layer in model.layers:
            if isinstance(layer, PairedBlock):
                for p in layer.mixer.parameters():
                    if isinstance(p, DTensor):
                        fsdp_dense_params += 1
                    else:
                        non_fsdp_dense_params += 1
                moe = layer.moe
            elif isinstance(layer, MoEBlock):
                moe = layer
            else:
                for p in layer.parameters():
                    if isinstance(p, DTensor):
                        fsdp_dense_params += 1
                    else:
                        non_fsdp_dense_params += 1
                continue

            keys = list(moe.experts.keys())
            observed_local_keys = keys
            if keys != expected_local_keys:
                local_keys_match = False
            for p in moe.experts.parameters():
                if isinstance(p, DTensor):
                    dtensor_expert_params += 1
                else:
                    resident_expert_params += 1
            for dense_sub in (
                moe.router,
                moe.shared_experts,
                getattr(moe, "latent_down", None),
                getattr(moe, "latent_up", None),
            ):
                if dense_sub is None:
                    continue
                for p in dense_sub.parameters():
                    if isinstance(p, DTensor):
                        fsdp_dense_params += 1
                    else:
                        non_fsdp_dense_params += 1

        for p in model.embedding.parameters():
            if isinstance(p, DTensor):
                fsdp_dense_params += 1
            else:
                non_fsdp_dense_params += 1

        if getattr(model, "_use_engram", False) and hasattr(model, "engram_blocks"):
            for block in model.engram_blocks:
                for p in block.parameters():
                    if isinstance(p, DTensor):
                        fsdp_dense_params += 1
                    else:
                        non_fsdp_dense_params += 1

        local_experts_non_dtensor = resident_expert_params > 0 and dtensor_expert_params == 0
        local_dense_fsdp = fsdp_dense_params > 0 and non_fsdp_dense_params == 0
        local_passed = (
            local_dense_fsdp and local_keys_match and (local_experts_non_dtensor if effective_ep > 1 else True)
        )

        if dist_active:
            all_experts_non_dtensor = bool(
                _dist_reduce_scalar(torch_mod, 1.0 if local_experts_non_dtensor else 0.0, "MIN") >= 0.5
            )
            all_dense_fsdp = bool(
                _dist_reduce_scalar(torch_mod, 1.0 if local_dense_fsdp else 0.0, "MIN") >= 0.5
            )
            all_passed = bool(
                _dist_reduce_scalar(torch_mod, 1.0 if local_passed else 0.0, "MIN") >= 0.5
            )
        else:
            all_experts_non_dtensor = local_experts_non_dtensor
            all_dense_fsdp = local_dense_fsdp
            all_passed = local_passed
    finally:
        if created_temp_pg and is_distributed():
            dist.destroy_process_group()

    return {
        "status": "ok" if all_passed else "fail",
        "verification_mode": verification_mode,
        "model_verified": bool(all_passed),
        "requested_ep_size": ep_size,
        "effective_ep_size": effective_ep,
        "dp_size": dp_size,
        "world_size": world_size,
        "n_experts": cfg.n_experts,
        "experts_per_rank": [len(p) for p in partitions],
        "local_expert_keys": observed_local_keys,
        "local_expert_keys_match": local_keys_match,
        "resident_ep_experts_default": resident_default_bool,
        "experts_are_non_dtensor": all_experts_non_dtensor,
        "dense_submodules_fsdp_wrapped": all_dense_fsdp,
        "resident_expert_param_count": resident_expert_params,
        "dtensor_expert_param_count": dtensor_expert_params,
        "fsdp_dense_param_count": fsdp_dense_params,
        "non_fsdp_dense_param_count": non_fsdp_dense_params,
        "policy": (
            "sparse routed MoEBlock.experts stay resident on owning EP ranks "
            "(zero FSDP2 all-gather per microbatch); dense mixer/router/shared_experts "
            "remain FSDP2-sharded over dp_mesh"
        ),
    }


def run_compile_bench(
    torch_mod,
    cfg,
    *,
    device_type: str,
    seed: int,
    smoke: bool,
    local_rank: int = 0,
    ep_size: int = 1,
) -> dict[str, Any]:
    """Measure regional `torch.compile` cold-start latency to step 1 on CUDA."""
    if device_type != "cuda" or smoke:
        return {
            "status": "skipped_cpu" if device_type != "cuda" else "skipped_smoke",
            "regional_compile_cold_start_s": None,
            "detail": (
                "Regional torch.compile cold-start gate (< 90s) requires a CUDA GPU "
                "at production dimensions; reported as hardware_pending on CPU/smoke."
            ),
        }
    import numpy as np
    from src.model.cuda_distributed import barrier, get_rank

    compile_cfg = dataclasses.replace(
        cfg,
        precision="bf16",
        torch_compile_regional=True,
        torch_compile=None,
    )
    barrier()
    t0 = time.perf_counter()
    model, _opt, train_step, world_size, eff_ep = _build_training_model_and_step(
        torch_mod,
        compile_cfg,
        device_type=device_type,
        local_rank=local_rank,
        ep_size=ep_size,
        seed=seed,
    )
    rng = np.random.default_rng(seed + get_rank())
    seq = min(cfg.seq_len, 2048)
    inp = rng.integers(0, cfg.vocab_size, size=(1, seq), dtype=np.int32)
    tgt = rng.integers(0, cfg.vocab_size, size=(1, seq), dtype=np.int32)
    out = train_step(model, [(inp, tgt)], lr=3e-4)
    _sync_device(torch_mod, device_type)
    local_cold_start_s = time.perf_counter() - t0
    cold_start_s = _dist_reduce_scalar(torch_mod, local_cold_start_s, "MAX")
    step1_loss = float(out["loss"])
    local_finite = 1.0 if math.isfinite(step1_loss) else 0.0
    all_finite = bool(_dist_reduce_scalar(torch_mod, local_finite, "MIN") >= 0.5)
    return {
        "status": "ok",
        "regional_compile_cold_start_s": cold_start_s,
        "step1_loss": step1_loss,
        "step1_finite": all_finite,
        "world_size": world_size,
        "effective_ep_size": eff_ep,
    }


def run_stability_bench(
    torch_mod,
    cfg,
    *,
    device_type: str,
    steps: int,
    seq_lens: list[int],
    seed: int,
    smoke: bool,
    local_rank: int = 0,
    ep_size: int = 1,
) -> dict[str, Any]:
    """Run N training steps counting NaN/Inf events, plus CUDA MFU & peak HBM."""
    import numpy as np
    from src.model.cuda_distributed import barrier, get_rank

    run_cfg = dataclasses.replace(
        cfg,
        precision="bf16" if device_type == "cuda" else "fp32",
        torch_compile=False,
        torch_compile_regional=False,
    )
    model, _opt, train_step, world_size, eff_ep = _build_training_model_and_step(
        torch_mod,
        run_cfg,
        device_type=device_type,
        local_rank=local_rank,
        ep_size=ep_size,
        seed=seed,
    )

    dp_size = max(1, world_size // eff_ep)
    dp_rank = get_rank() // eff_ep
    rng = np.random.default_rng(seed + dp_rank)
    primary_seq = seq_lens[0]
    batch = 2 if smoke else 1

    nan_inf_count = 0
    losses: list[float] = []
    barrier()
    _reset_peak_mem(torch_mod, device_type)
    t0 = time.perf_counter()
    for _ in range(steps):
        inp = rng.integers(0, run_cfg.vocab_size, size=(batch, primary_seq), dtype=np.int32)
        tgt = rng.integers(0, run_cfg.vocab_size, size=(batch, primary_seq), dtype=np.int32)
        metrics = train_step(model, [(inp, tgt)], lr=3e-4)
        loss_val = float(metrics["loss"])
        gn_val = float(metrics["grad_norm"])
        losses.append(loss_val)
        if not (math.isfinite(loss_val) and math.isfinite(gn_val)):
            nan_inf_count += 1
    _sync_device(torch_mod, device_type)
    local_elapsed_s = time.perf_counter() - t0
    elapsed_s = _dist_reduce_scalar(torch_mod, local_elapsed_s, "MAX")
    total_nan_inf = int(round(_dist_reduce_scalar(torch_mod, float(nan_inf_count), "SUM")))
    # Only data-parallel replicas (`dp_size = world_size // eff_ep`) contribute independent
    # tokens per step; EP ranks within the same DP group cooperate on the same batch.
    tokens_per_sec = (
        (batch * primary_seq * steps * dp_size) / elapsed_s if elapsed_s > 0 else 0.0
    )

    # CUDA-only measurements (strictly None on CPU — never fabricated)
    bf16_mfu_pct: Optional[float] = None
    peak_hbm_by_seq: dict[int, Optional[float]] = {s: None for s in seq_lens}
    if device_type == "cuda":
        local_peak = _peak_mem_gb(torch_mod, device_type) or 0.0
        peak_hbm_by_seq[primary_seq] = _dist_reduce_scalar(torch_mod, local_peak, "MAX")
        gpu_name = torch_mod.cuda.get_device_name(local_rank)
        peak_tflops = _detect_gpu_peak_tflops(gpu_name)
        active_params = run_cfg.active_num_parameters()
        bf16_mfu_pct = compute_achieved_mfu(
            active_params=active_params,
            tokens_per_sec=tokens_per_sec,
            peak_tflops_per_gpu=peak_tflops,
            num_gpus=world_size,
        )
        for extra_seq in seq_lens[1:]:
            barrier()
            torch_mod.cuda.empty_cache()
            _reset_peak_mem(torch_mod, device_type)
            inp_e = rng.integers(0, run_cfg.vocab_size, size=(1, extra_seq), dtype=np.int32)
            tgt_e = rng.integers(0, run_cfg.vocab_size, size=(1, extra_seq), dtype=np.int32)
            _ = train_step(model, [(inp_e, tgt_e)], lr=3e-4)
            _sync_device(torch_mod, device_type)
            local_extra_peak = _peak_mem_gb(torch_mod, device_type) or 0.0
            peak_hbm_by_seq[extra_seq] = _dist_reduce_scalar(torch_mod, local_extra_peak, "MAX")

    return {
        "status": "ok",
        "steps": steps,
        "nan_inf_count": total_nan_inf,
        "tokens_per_sec": tokens_per_sec,
        "last_loss": losses[-1] if losses else None,
        "bf16_mfu_pct": bf16_mfu_pct,
        "peak_hbm_by_seq_gb": {str(k): v for k, v in peak_hbm_by_seq.items()},
        "peak_hbm_8k_gb": peak_hbm_by_seq.get(8192),
        "peak_hbm_64k_gb": peak_hbm_by_seq.get(65536),
        "world_size": world_size,
        "dp_size": dp_size,
        "effective_ep_size": eff_ep,
    }


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Execute the requested benchmark modes and return the structured report dict."""
    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        raise SystemExit(
            "torch not found — install the CUDA extra first: pip install -e '.[cuda]'"
        ) from exc

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but torch.cuda.is_available() is False.")

    device_type = (
        "cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu"
    )
    world_size_env = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0")) if world_size_env > 1 else 0

    from src.model.cuda_distributed import (
        barrier,
        get_rank,
        get_world_size,
        init_distributed,
        is_distributed,
        is_primary,
        shutdown,
    )

    did_init_dist = False
    if device_type == "cuda" and world_size_env > 1:
        torch.cuda.set_device(local_rank)
    if world_size_env > 1 and not is_distributed():
        init_distributed(backend="nccl" if device_type == "cuda" else "gloo")
        did_init_dist = True

    try:
        rank = get_rank()
        world_size = get_world_size()
        primary = is_primary()
        if device_type == "cuda" and world_size > 1:
            local_rank = int(os.environ.get("LOCAL_RANK", str(rank % max(1, torch.cuda.device_count()))))
            torch.cuda.set_device(local_rank)

        cfg = _build_bench_config(args.config, smoke=args.smoke)

        warmup = args.warmup if args.warmup is not None else (1 if args.smoke else 3)
        iters = args.iters if args.iters is not None else (2 if args.smoke else 10)
        stability_steps = (
            args.stability_steps if args.stability_steps is not None else (3 if args.smoke else 50)
        )
        seq_lens = args.seq_lens if args.seq_lens is not None else ([32] if args.smoke else [8192, 65536])

        probes = _probe_optional_packages(torch, device_type) if primary else {}
        modes = (
            ("moe", "fp8", "ce", "ep", "compile", "stability")
            if args.mode == "all"
            else (args.mode,)
        )

        results: dict[str, Any] = {}
        # Single-GPU kernel microbenchmarks execute on rank 0; barrier syncs before collective arms.
        if primary:
            if "moe" in modes:
                results["moe"] = run_moe_bench(
                    torch, cfg, device_type=device_type, probes=probes,
                    warmup=warmup, iters=iters, seed=args.seed, smoke=args.smoke,
                    local_rank=local_rank,
                )
            if "fp8" in modes:
                results["fp8"] = run_fp8_bench(
                    torch, cfg, device_type=device_type, probes=probes,
                    warmup=warmup, iters=iters, seed=args.seed, smoke=args.smoke,
                    local_rank=local_rank,
                )
            if "ce" in modes:
                results["ce"] = run_ce_bench(
                    torch, cfg, device_type=device_type, probes=probes,
                    warmup=warmup, iters=iters, seed=args.seed, smoke=args.smoke,
                    local_rank=local_rank,
                )
        barrier()

        # Collective full-model arms execute across all ranks (FSDP2 + resident EP when world_size > 1).
        if "ep" in modes:
            results["ep"] = run_ep_bench(
                torch, cfg, device_type=device_type, ep_size=args.ep_size,
                smoke=args.smoke, local_rank=local_rank, seed=args.seed,
            )
            barrier()
        if "compile" in modes:
            results["compile"] = run_compile_bench(
                torch, cfg, device_type=device_type, seed=args.seed, smoke=args.smoke,
                local_rank=local_rank, ep_size=args.ep_size,
            )
            barrier()
        if "stability" in modes:
            results["stability"] = run_stability_bench(
                torch, cfg, device_type=device_type, steps=stability_steps,
                seq_lens=seq_lens, seed=args.seed, smoke=args.smoke,
                local_rank=local_rank, ep_size=args.ep_size,
            )
            barrier()

        stab = results.get("stability", {})
        fp8 = results.get("fp8", {})
        comp = results.get("compile", {})

        gate_measurements = {
            "bf16_mfu_pct": stab.get("bf16_mfu_pct"),
            "sm90_fp8_speedup": fp8.get("best_sm90_fp8_speedup"),
            "peak_hbm_8k_gb": stab.get("peak_hbm_8k_gb"),
            "peak_hbm_64k_gb": stab.get("peak_hbm_64k_gb"),
            "stability_steps": stab.get("steps"),
            "nan_inf_count": stab.get("nan_inf_count"),
            "regional_compile_cold_start_s": comp.get("regional_compile_cold_start_s"),
        }
        wave2_gates = evaluate_wave2_gates(gate_measurements, Wave2GateConfig())

        # Ensure all ranks agree on the rank-0 verdict before destroying the process group
        verdict_to_code = {"go": 0, "hardware_pending": 1, "no_go": 2}
        code_to_verdict = {0: "go", 1: "hardware_pending", 2: "no_go"}
        verdict_code = _dist_broadcast_int(
            torch, verdict_to_code.get(wave2_gates["verdict"], 2), src=0
        )
        wave2_gates["verdict"] = code_to_verdict[verdict_code]

        meta = {
            "config": str(args.config),
            "smoke": bool(args.smoke),
            "mode": args.mode,
            "device": device_type,
            "gpu": torch.cuda.get_device_name(local_rank) if device_type == "cuda" else None,
            "torch_version": torch.__version__,
            "platform": platform.platform(),
            "ep_size": args.ep_size,
            "world_size": world_size,
            "rank": rank,
        }
        ledger_md = format_markdown_ledger(gate_measurements, wave2_gates, meta=meta)

        return {
            "meta": meta,
            "probes": probes,
            "results": results,
            "gate_measurements": gate_measurements,
            "wave2_gates": wave2_gates,
            "markdown_ledger": ledger_md,
        }
    finally:
        if did_init_dist:
            shutdown()


def _sanitize_json(obj: Any) -> Any:
    """Convert non-finite floats to string tokens so JSON output is strictly RFC 8259 compliant."""
    if isinstance(obj, float):
        if math.isnan(obj):
            return "NaN"
        if math.isinf(obj):
            return "Infinity" if obj > 0 else "-Infinity"
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    report = run_benchmark(args)

    if report["meta"].get("rank", 0) == 0:
        print(report["markdown_ledger"])
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            payload = (
                json.dumps(_sanitize_json(report), indent=2, sort_keys=True, allow_nan=False) + "\n"
            )
            args.json_out.write_text(payload, encoding="utf-8")
            print(f"\n[bench_cuda_moe_fp8] wrote JSON report to {args.json_out}")

    verdict = report["wave2_gates"]["verdict"]
    if args.strict_gates:
        return 0 if verdict == "go" else 1
    return 1 if verdict == "no_go" else 0


if __name__ == "__main__":
    raise SystemExit(main())

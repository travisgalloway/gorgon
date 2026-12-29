"""CUDA / PyTorch backend for the Mamba POC (scale-up milestone).

A faithful port of `mlx_backend.py`: a Mamba-2 / SSD block (SCALAR-A selective SSM,
multi-head with one shared B/C group). Written in plain PyTorch ops (no fused kernels)
so it runs on **CPU as well as CUDA** — forward/step parity (and later backend_parity
vs MLX) is therefore validatable on a Mac/Linux box before any CUDA hardware exists. The
optional `mamba-ssm` fused fast path is a separate follow-up (#40).

Two code paths must agree (forward_step_parity, fp32 ~1e-4 rel):

  * `parallel(x)`     : the SSD chunked-matmul scan over the full sequence (training).
  * `recurrence(x, h)`: one-step state update (inference).

This file imports `torch`, so it lives BELOW the seam — nothing portable imports it, and
it stays out of `tests/test_import_guard.py`'s portable set.
"""

from __future__ import annotations

import contextlib
import importlib
import inspect
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _checkpoint


def _dynamo_disable(fn):
    dynamo = getattr(torch, "_dynamo", None)
    if dynamo is not None and hasattr(dynamo, "disable"):
        return dynamo.disable(fn)
    return fn

from .blocks import MambaConfig
from .critic import CriticConfig
from .engram import engram_hash_multipliers
from .interface import ModelInterface, State, Array


_DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


# --------------------------------------------------------------------------- #
# Optional fused fast paths (#40): mamba-ssm SSD kernel + causal-conv1d.
# Both degrade gracefully to the plain-PyTorch path when the package is absent
# or the tensor is on CPU (kernels require CUDA). mamba-ssm's top-level
# __init__.py has a stale transformers import; stub the package so only the ops
# submodule is loaded.
# --------------------------------------------------------------------------- #
_FUSED_SCAN_FN = None          # sentinel: None = not yet tried; False = unavailable


def _fused_scan():
    """Return mamba_chunk_scan_combined, or None if unavailable."""
    global _FUSED_SCAN_FN
    if _FUSED_SCAN_FN is None:
        try:
            import sys, types, importlib.metadata
            if "mamba_ssm" not in sys.modules:
                # Use the canonical PyPI name (hyphen); fall back to underscore for
                # environments where the dist was installed under the import name.
                for _distname in ("mamba-ssm", "mamba_ssm"):
                    try:
                        pkg_dir = str(importlib.metadata.distribution(_distname).locate_file("mamba_ssm"))
                        break
                    except importlib.metadata.PackageNotFoundError:
                        continue
                else:
                    _FUSED_SCAN_FN = False
                    return None
                stub = types.ModuleType("mamba_ssm")
                stub.__path__ = [pkg_dir]
                stub.__package__ = "mamba_ssm"
                sys.modules["mamba_ssm"] = stub
            from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
            _FUSED_SCAN_FN = mamba_chunk_scan_combined
        except Exception:
            _FUSED_SCAN_FN = False
    return _FUSED_SCAN_FN if _FUSED_SCAN_FN else None


try:
    from causal_conv1d import causal_conv1d_fn as _CAUSAL_CONV1D
except Exception:
    _CAUSAL_CONV1D = None


_CAUSAL_CONV1D_SUPPORTS_SEQ_IDX: Optional[bool] = None


def _causal_conv1d_supports_seq_idx() -> bool:
    """Return True if the installed `causal_conv1d_fn` accepts a `seq_idx` kwarg (#617)."""
    global _CAUSAL_CONV1D_SUPPORTS_SEQ_IDX
    if _CAUSAL_CONV1D_SUPPORTS_SEQ_IDX is not None:
        return _CAUSAL_CONV1D_SUPPORTS_SEQ_IDX
    if _CAUSAL_CONV1D is None:
        _CAUSAL_CONV1D_SUPPORTS_SEQ_IDX = False
        return False
    import inspect
    try:
        sig = inspect.signature(_CAUSAL_CONV1D)
        _CAUSAL_CONV1D_SUPPORTS_SEQ_IDX = "seq_idx" in sig.parameters
    except (TypeError, ValueError):
        _CAUSAL_CONV1D_SUPPORTS_SEQ_IDX = False
    return _CAUSAL_CONV1D_SUPPORTS_SEQ_IDX


@_dynamo_disable
def _call_causal_conv1d(x_t, w, bias, activation: Optional[str] = None, seq_idx: Optional[Array] = None):
    if seq_idx is not None:
        return _CAUSAL_CONV1D(x_t, w, bias, activation=activation, seq_idx=seq_idx)
    return _CAUSAL_CONV1D(x_t, w, bias, activation=activation)


_GROUPED_MM_FN = None          # sentinel: None = not yet probed; False = unavailable
_SCALED_GROUPED_MM_FN = None   # sentinel: None = not yet probed; False = unavailable
_TRITON_GMM_KERNELS = None     # lazy (fwd_kernel, wgrad_kernel) tuple or False


def _get_triton_gmm_kernels():
    """Lazily define and cache the persistent Triton grouped-GEMM forward/dA and dB kernels."""
    global _TRITON_GMM_KERNELS
    if _TRITON_GMM_KERNELS is not None:
        return _TRITON_GMM_KERNELS if _TRITON_GMM_KERNELS else None
    try:
        import triton
        import triton.language as tl
        # Triton >=3.3 evaluates stringified `tl.constexpr` annotations (PEP 563)
        # against module globals, not enclosing function locals.
        globals()["tl"] = tl

        @triton.jit
        def _triton_gmm_fwd_kernel(
            a_ptr, b_ptr, y_ptr, offs_ptr,
            E, K, N,
            stride_am, stride_ak,
            stride_be, stride_bk, stride_bn,
            stride_ym, stride_yn,
            NUM_CTAS: tl.constexpr,
            BLOCK_M: tl.constexpr,
            BLOCK_N: tl.constexpr,
            BLOCK_K: tl.constexpr,
            INPUT_PRECISION: tl.constexpr,
        ):
            pid = tl.program_id(0)
            num_n_tiles = tl.cdiv(N, BLOCK_N)
            tile_base = 0
            tile_idx = pid
            zero_i64 = tl.full((), 0, tl.int64)
            for e in range(E):
                end = tl.load(offs_ptr + e).to(tl.int32)
                start = tl.load(offs_ptr + tl.maximum(e - 1, 0), mask=(e > 0), other=0).to(tl.int32)
                m_e = end - start
                if m_e > 0:
                    num_m_tiles = tl.cdiv(m_e, BLOCK_M)
                    num_tiles = num_m_tiles * num_n_tiles
                    e_i64 = zero_i64 + e
                    while tile_idx < tile_base + num_tiles:
                        local_tile = tile_idx - tile_base
                        pid_m = local_tile // num_n_tiles
                        pid_n = local_tile % num_n_tiles
                        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
                        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
                        offs_k = tl.arange(0, BLOCK_K)
                        a_ptrs = (
                            a_ptr
                            + (start + offs_m[:, None]).to(tl.int64) * stride_am
                            + offs_k[None, :].to(tl.int64) * stride_ak
                        )
                        b_ptrs = (
                            b_ptr
                            + e_i64 * stride_be
                            + offs_k[:, None].to(tl.int64) * stride_bk
                            + offs_n[None, :].to(tl.int64) * stride_bn
                        )
                        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                        for k0 in range(0, K, BLOCK_K):
                            k_mask = (k0 + offs_k) < K
                            a_tile = tl.load(
                                a_ptrs,
                                mask=(offs_m[:, None] < m_e) & k_mask[None, :],
                                other=0.0,
                            )
                            b_tile = tl.load(
                                b_ptrs,
                                mask=k_mask[:, None] & (offs_n[None, :] < N),
                                other=0.0,
                            )
                            acc = tl.dot(a_tile, b_tile, acc, input_precision=INPUT_PRECISION)
                            a_ptrs += BLOCK_K * stride_ak
                            b_ptrs += BLOCK_K * stride_bk
                        y_ptrs = (
                            y_ptr
                            + (start + offs_m[:, None]).to(tl.int64) * stride_ym
                            + offs_n[None, :].to(tl.int64) * stride_yn
                        )
                        tl.store(
                            y_ptrs,
                            acc.to(y_ptr.dtype.element_ty),
                            mask=(offs_m[:, None] < m_e) & (offs_n[None, :] < N),
                        )
                        tile_idx += NUM_CTAS
                    tile_base += num_tiles

        @triton.jit
        def _triton_gmm_wgrad_kernel(
            a_ptr, dy_ptr, db_ptr, offs_ptr,
            K, N,
            stride_am, stride_ak,
            stride_dym, stride_dyn,
            stride_dbe, stride_dbk, stride_dbn,
            BLOCK_M: tl.constexpr,
            BLOCK_N: tl.constexpr,
            BLOCK_K: tl.constexpr,
            INPUT_PRECISION: tl.constexpr,
        ):
            pid_kn = tl.program_id(0)
            e = tl.program_id(1)
            num_n_tiles = tl.cdiv(N, BLOCK_N)
            pid_k = pid_kn // num_n_tiles
            pid_n = pid_kn % num_n_tiles
            offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
            offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            end = tl.load(offs_ptr + e).to(tl.int32)
            start = tl.load(offs_ptr + tl.maximum(e - 1, 0), mask=(e > 0), other=0).to(tl.int32)
            m_e = end - start
            acc = tl.zeros((BLOCK_K, BLOCK_N), dtype=tl.float32)
            if m_e > 0:
                offs_m = tl.arange(0, BLOCK_M)
                a_ptrs = (
                    a_ptr
                    + (start + offs_m[None, :]).to(tl.int64) * stride_am
                    + offs_k[:, None].to(tl.int64) * stride_ak
                )
                dy_ptrs = (
                    dy_ptr
                    + (start + offs_m[:, None]).to(tl.int64) * stride_dym
                    + offs_n[None, :].to(tl.int64) * stride_dyn
                )
                for m0 in range(0, m_e, BLOCK_M):
                    m_mask = (m0 + offs_m) < m_e
                    a_tile = tl.load(
                        a_ptrs,
                        mask=(offs_k[:, None] < K) & m_mask[None, :],
                        other=0.0,
                    )
                    dy_tile = tl.load(
                        dy_ptrs,
                        mask=m_mask[:, None] & (offs_n[None, :] < N),
                        other=0.0,
                    )
                    acc = tl.dot(a_tile, dy_tile, acc, input_precision=INPUT_PRECISION)
                    a_ptrs += BLOCK_M * stride_am
                    dy_ptrs += BLOCK_M * stride_dym
            db_ptrs = (
                db_ptr
                + e.to(tl.int64) * stride_dbe
                + offs_k[:, None].to(tl.int64) * stride_dbk
                + offs_n[None, :].to(tl.int64) * stride_dbn
            )
            tl.store(
                db_ptrs,
                acc.to(db_ptr.dtype.element_ty),
                mask=(offs_k[:, None] < K) & (offs_n[None, :] < N),
            )

        _TRITON_GMM_KERNELS = (_triton_gmm_fwd_kernel, _triton_gmm_wgrad_kernel)
    except Exception:
        _TRITON_GMM_KERNELS = False
    return _TRITON_GMM_KERNELS if _TRITON_GMM_KERNELS else None


_SM_COUNT_CACHE: dict[str, int] = {}
_SMEM_BYTES_CACHE: dict[str, int] = {}


def _get_sm_count(device: torch.device) -> int:
    key = str(device)
    cached = _SM_COUNT_CACHE.get(key)
    if cached is not None:
        return cached
    count = int(torch.cuda.get_device_properties(device).multi_processor_count)
    _SM_COUNT_CACHE[key] = count
    return count


def _get_max_smem_bytes(device: torch.device) -> int:
    key = str(device)
    cached = _SMEM_BYTES_CACHE.get(key)
    if cached is not None:
        return cached
    props = torch.cuda.get_device_properties(device)
    smem = int(getattr(props, "shared_memory_per_block_optin", 0) or getattr(props, "shared_memory_per_block", 49152))
    _SMEM_BYTES_CACHE[key] = smem
    return smem


def _triton_gmm_tile_config(
    k_dim: int,
    n_dim: int,
    *,
    dtype: torch.dtype = torch.bfloat16,
    is_wgrad: bool = False,
    max_smem_bytes: int = 163840,
) -> tuple[int, int, int, int, int]:
    """Return `(BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages)` within GPU smem limits (#618)."""
    if dtype == torch.float32:
        return (64, 64, 64, 4, 2)
    if is_wgrad:
        if k_dim >= 128 and n_dim >= 128 and max_smem_bytes >= 100_000:
            return (64, 128, 64, 4, 2)
        return (64, 64, 64, 4, 2)
    if k_dim >= 128 and n_dim >= 128:
        if max_smem_bytes >= 160_000:
            return (128, 128, 64, 8, 3)
        if max_smem_bytes >= 100_000:
            return (128, 64, 64, 4, 2)
    return (64, 64, 64, 4, 2)


def _launch_triton_gmm_fwd(a: Array, b: Array, offs: Array, transpose_b: bool = False) -> Array:
    kernels = _get_triton_gmm_kernels()
    if kernels is None:
        raise RuntimeError("Triton grouped-GEMM kernels are unavailable")
    fwd_kernel, _ = kernels
    a_c = a.contiguous()
    b_c = b.to(a_c.dtype).contiguous() if b.dtype != a_c.dtype else b.contiguous()
    offs_c = offs.to(torch.int32).contiguous()
    total_m, k_dim = a_c.shape
    if transpose_b:
        n_experts, n_dim, b_k = b_c.shape
        stride_bk, stride_bn = b_c.stride(2), b_c.stride(1)
    else:
        n_experts, b_k, n_dim = b_c.shape
        stride_bk, stride_bn = b_c.stride(1), b_c.stride(2)
    if b_k != k_dim:
        raise ValueError(f"_triton_grouped_mm K mismatch: a={a_c.shape}, b={b_c.shape}")
    if total_m > 0 and n_experts > 0 and k_dim > 0 and n_dim > 0:
        y = torch.empty((total_m, n_dim), device=a_c.device, dtype=a_c.dtype)
        num_ctas = 2 * _get_sm_count(a_c.device)
        bm, bn, bk, n_warps, n_stages = _triton_gmm_tile_config(
            k_dim, n_dim, dtype=a_c.dtype, is_wgrad=False,
            max_smem_bytes=_get_max_smem_bytes(a_c.device),
        )
        in_prec = "ieee" if a_c.dtype == torch.float32 else "tf32"
        fwd_kernel[(num_ctas,)](
            a_c, b_c, y, offs_c,
            n_experts, k_dim, n_dim,
            a_c.stride(0), a_c.stride(1),
            b_c.stride(0), stride_bk, stride_bn,
            y.stride(0), y.stride(1),
            NUM_CTAS=num_ctas, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
            INPUT_PRECISION=in_prec,
            num_warps=n_warps, num_stages=n_stages,
        )
        return y
    return torch.zeros((total_m, n_dim), device=a_c.device, dtype=a_c.dtype)


def _launch_triton_gmm_db(a: Array, dy: Array, offs: Array) -> Array:
    kernels = _get_triton_gmm_kernels()
    if kernels is None:
        raise RuntimeError("Triton grouped-GEMM kernels are unavailable")
    _, wgrad_kernel = kernels
    a_c = a.contiguous()
    dy_c = dy.to(a_c.dtype).contiguous()
    offs_c = offs.to(torch.int32).contiguous()
    total_m, k_dim = a_c.shape
    n_experts = offs_c.shape[0]
    n_dim = dy_c.shape[1]
    in_prec = "ieee" if a_c.dtype == torch.float32 else "tf32"
    if n_experts > 0 and total_m > 0 and k_dim > 0 and n_dim > 0:
        db = torch.empty((n_experts, k_dim, n_dim), device=a_c.device, dtype=a_c.dtype)
        bm, bn, bk, n_warps, n_stages = _triton_gmm_tile_config(
            k_dim, n_dim, dtype=a_c.dtype, is_wgrad=True,
            max_smem_bytes=_get_max_smem_bytes(a_c.device),
        )
        grid_kn = ((k_dim + bk - 1) // bk) * ((n_dim + bn - 1) // bn)
        wgrad_kernel[(grid_kn, n_experts)](
            a_c, dy_c, db, offs_c,
            k_dim, n_dim,
            a_c.stride(0), a_c.stride(1),
            dy_c.stride(0), dy_c.stride(1),
            db.stride(0), db.stride(1), db.stride(2),
            BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
            INPUT_PRECISION=in_prec,
            num_warps=n_warps, num_stages=n_stages,
        )
        return db
    return torch.zeros((n_experts, k_dim, n_dim), device=a_c.device, dtype=a_c.dtype)


@torch.library.custom_op("gorgon::triton_grouped_mm", mutates_args=())
def _op_triton_grouped_mm(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    return _launch_triton_gmm_fwd(a, b, offs, transpose_b=False)


@_op_triton_grouped_mm.register_fake
def _op_triton_grouped_mm_fake(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    return a.new_empty((a.shape[0], b.shape[2]))


@torch.library.custom_op("gorgon::triton_grouped_mm_da", mutates_args=())
def _op_triton_grouped_mm_da(dy: torch.Tensor, b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    return _launch_triton_gmm_fwd(dy, b, offs, transpose_b=True)


@_op_triton_grouped_mm_da.register_fake
def _op_triton_grouped_mm_da_fake(dy: torch.Tensor, b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    return dy.new_empty((dy.shape[0], b.shape[1]))


@torch.library.custom_op("gorgon::triton_grouped_mm_db", mutates_args=())
def _op_triton_grouped_mm_db(a: torch.Tensor, dy: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    return _launch_triton_gmm_db(a, dy, offs)


@_op_triton_grouped_mm_db.register_fake
def _op_triton_grouped_mm_db_fake(a: torch.Tensor, dy: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    return a.new_empty((offs.shape[0], a.shape[1], dy.shape[1]))


def _triton_gmm_setup_context(ctx, inputs, output):
    a, b, offs = inputs
    ctx.save_for_backward(a, b, offs)


def _triton_gmm_backward(ctx, dy):
    a, b, offs = ctx.saved_tensors
    dy_a = dy if dy.dtype == a.dtype else dy.to(a.dtype)
    da = torch.ops.gorgon.triton_grouped_mm_da(dy_a, b, offs) if ctx.needs_input_grad[0] else None
    db = torch.ops.gorgon.triton_grouped_mm_db(a, dy_a, offs) if ctx.needs_input_grad[1] else None
    if db is not None and db.dtype != b.dtype:
        db = db.to(b.dtype)
    return da, db, None


_op_triton_grouped_mm.register_autograd(_triton_gmm_backward, setup_context=_triton_gmm_setup_context)


def _triton_grouped_mm(a: Array, b: Array, *, offs: Array) -> Array:
    """Drop-in replacement for `torch._grouped_mm(a, b, offs=offs)` across SM 8.0/9.0/12.0.

    Registered via `torch.library.custom_op` (`gorgon::triton_grouped_mm`) so TorchDynamo
    and TorchInductor trace MoE forward/backward without graph breaks."""
    return torch.ops.gorgon.triton_grouped_mm(a, b, offs)


def _probe_grouped_mm_callable(fn) -> bool:
    """Verify `fn` executes on the active CUDA device with a tiny BF16 tensor."""
    try:
        with torch.no_grad():
            a = torch.zeros((8, 8), device="cuda", dtype=torch.bfloat16)
            b = torch.zeros((1, 8, 8), device="cuda", dtype=torch.bfloat16)
            offs = torch.tensor([8], device="cuda", dtype=torch.int32)
            fn(a, b, offs=offs)
        return True
    except Exception:
        return False


@_dynamo_disable
def _init_grouped_mm_fn():
    global _GROUPED_MM_FN
    if _GROUPED_MM_FN is None:
        if torch.cuda.is_available():
            try:
                major, _ = torch.cuda.get_device_capability()
            except Exception:
                major = 0
            if major >= 8:
                fn = getattr(torch, "_grouped_mm", None) or getattr(F, "grouped_mm", None)
                if fn is not None and _probe_grouped_mm_callable(fn):
                    _GROUPED_MM_FN = fn
                elif _get_triton_gmm_kernels() is not None and _probe_grouped_mm_callable(_triton_grouped_mm):
                    _GROUPED_MM_FN = _triton_grouped_mm
                else:
                    _GROUPED_MM_FN = False
            else:
                _GROUPED_MM_FN = False
        else:
            _GROUPED_MM_FN = False
    return _GROUPED_MM_FN


def _grouped_mm_fn():
    """Return native `torch._grouped_mm` (SM 9.0) or Triton `_triton_grouped_mm`
    (SM 8.0 / SM 9.0 / SM 12.0 fallback) on CUDA, unless disabled via env var."""
    if torch.compiler.is_compiling():
        cached = _GROUPED_MM_FN
        return cached if cached else None
    if os.environ.get("GORGON_DISABLE_GROUPED_MM", "").strip().lower() in ("1", "true", "yes"):
        return None
    force_triton = os.environ.get("GORGON_FORCE_TRITON_GROUPED_MM", "").strip().lower() in (
        "1", "true", "yes"
    )
    if force_triton:
        if torch.cuda.is_available() and _get_triton_gmm_kernels() is not None:
            return _triton_grouped_mm
        return None
    cached = _GROUPED_MM_FN
    if cached is None:
        cached = _init_grouped_mm_fn()
    return cached if cached else None


_FP8_E4M3_MAX = 448.0
# Keyed by `id(b)` -> `(weakref.ref(b), version, shape, device_str, compute_dtype, (b_q, scale_b))`
# with `weakref.finalize` eviction so address reuse (ABA) and stale versions can never poison or leak VRAM.
_FP8_WEIGHT_CACHE: dict[int, tuple[Any, int, tuple[int, ...], str, torch.dtype, tuple[Array, Array]]] = {}
_FP8_WEIGHT_CACHE_MAX = 256
_DEEPGEMM_GROUPED_MM_FN = None
_FLASH_ATTN_3_FN = None


def _deepgemm_grouped_mm_fn():
    """Lazily probe Hopper `deep_gemm.m_grouped_gemm_nt_contiguous` (#619)."""
    global _DEEPGEMM_GROUPED_MM_FN
    if _DEEPGEMM_GROUPED_MM_FN is not None:
        return _DEEPGEMM_GROUPED_MM_FN if _DEEPGEMM_GROUPED_MM_FN else None
    try:
        import deep_gemm  # type: ignore[import-not-found]
        fn = getattr(deep_gemm, "m_grouped_gemm_nt_contiguous", None)
        _DEEPGEMM_GROUPED_MM_FN = fn if fn is not None else False
    except Exception:
        _DEEPGEMM_GROUPED_MM_FN = False
    return _DEEPGEMM_GROUPED_MM_FN if _DEEPGEMM_GROUPED_MM_FN else None


def _flash_attn_3_fn():
    """Lazily probe Hopper `flash_attn_interface.flash_attn_func` (FA3, #619)."""
    global _FLASH_ATTN_3_FN
    if _FLASH_ATTN_3_FN is not None:
        return _FLASH_ATTN_3_FN if _FLASH_ATTN_3_FN else None
    try:
        import flash_attn_interface  # type: ignore[import-not-found]
        fn = getattr(flash_attn_interface, "flash_attn_func", None)
        _FLASH_ATTN_3_FN = fn if fn is not None else False
    except Exception:
        _FLASH_ATTN_3_FN = False
    return _FLASH_ATTN_3_FN if _FLASH_ATTN_3_FN else None


def _quantize_fp8_e4m3_rowwise(x: Array) -> tuple[Array, Array]:
    """Dynamic per-row E4M3 quantization along the last dim; returns `(q_e4m3, scale_f32)`."""
    amax = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = (amax / _FP8_E4M3_MAX).to(torch.float32)
    q = (x.to(torch.float32) / scale).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return q, scale.squeeze(-1)


def _quantize_fp8_weight_cached(b: Array, compute_dtype: torch.dtype) -> tuple[Array, Array]:
    """Cache transposed E4M3 quantized expert weights across `grad_accum` micro-batches (#619).

    Uses weakref identity + `b._version` + `weakref.finalize` eviction so freed FSDP2
    all-gather tensors can never cause `id()` ABA collisions and superseded versions
    are evicted immediately on `optimizer.step()`.
    """
    import weakref

    use_cache = not torch.compiler.is_compiling() and not (
        b.device.type == "cuda" and torch.cuda.is_current_stream_capturing()
    )
    tid = id(b)
    ver = int(b._version)
    shape = tuple(b.shape)
    dev_str = str(b.device)
    if use_cache:
        entry = _FP8_WEIGHT_CACHE.get(tid)
        if entry is not None:
            ref, c_ver, c_shape, c_dev, c_dt, val = entry
            if ref() is b and c_ver == ver and c_shape == shape and c_dev == dev_str and c_dt == compute_dtype:
                return val
    with torch.inference_mode(False), torch.no_grad():
        b_c = b if b.dtype == compute_dtype else b.to(compute_dtype)
        b_t = b_c.transpose(1, 2).contiguous()                    # (E, N, K)
        b_q_t, scale_b = _quantize_fp8_e4m3_rowwise(b_t)          # (E, N, K), (E, N)
        b_q = b_q_t.transpose(1, 2)                               # (E, K, N) col-major K-contig
    result = (b_q, scale_b)
    if use_cache:
        if len(_FP8_WEIGHT_CACHE) >= _FP8_WEIGHT_CACHE_MAX and tid not in _FP8_WEIGHT_CACHE:
            _FP8_WEIGHT_CACHE.clear()
        try:
            ref = weakref.ref(b)
            _FP8_WEIGHT_CACHE[tid] = (ref, ver, shape, dev_str, compute_dtype, result)
            weakref.finalize(b, _FP8_WEIGHT_CACHE.pop, tid, None)
        except TypeError:
            pass
    return result


class _Fp8RowwiseGroupedMM(torch.autograd.Function):
    """Hopper SM 9.0+ dynamic rowwise FP8 forward (`torch._scaled_grouped_mm`) with
    per-step cached weight quantization and exact BF16 grouped-GEMM backward (#619)."""

    @staticmethod
    def forward(ctx, a: Array, b: Array, offs: Array) -> Array:
        a_c = a.contiguous()
        b_c = b if b.dtype == a_c.dtype else b.to(a_c.dtype)
        a_q, scale_a = _quantize_fp8_e4m3_rowwise(a_c)            # (TotalM, K), (TotalM,)
        b_q, scale_b = _quantize_fp8_weight_cached(b, a_c.dtype)  # cached across grad_accum
        offs_c = offs.to(torch.int32).contiguous()
        y = torch._scaled_grouped_mm(
            a_q, b_q, scale_a, scale_b, offs=offs_c, out_dtype=a_c.dtype,
        )
        ctx.save_for_backward(a_c, b_c, offs_c)
        ctx.b_dtype = b.dtype
        return y

    @staticmethod
    def backward(ctx, dy: Array):
        a_c, b_c, offs_c = ctx.saved_tensors
        dy_c = dy.to(a_c.dtype).contiguous()
        da = None
        db = None
        if ctx.needs_input_grad[0]:
            da = torch._grouped_mm(dy_c, b_c.transpose(1, 2), offs=offs_c)
        if ctx.needs_input_grad[1]:
            db = torch._grouped_mm(a_c.transpose(0, 1), dy_c, offs=offs_c)
            if db.dtype != ctx.b_dtype:
                db = db.to(ctx.b_dtype)
        return da, db, None


def _fp8_rowwise_grouped_mm(a: Array, b: Array, *, offs: Array) -> Array:
    """Drop-in Hopper FP8 grouped GEMM for `_Fused3DExperts` when `fp8_training=True`."""
    return _Fp8RowwiseGroupedMM.apply(a, b, offs)


def _probe_scaled_grouped_mm_callable() -> bool:
    """Verify `torch._scaled_grouped_mm` forward + backward on jagged non-square groups."""
    try:
        a = torch.randn((19, 16), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        b = torch.randn((2, 16, 32), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        offs = torch.tensor([3, 19], device="cuda", dtype=torch.int32)
        y = _fp8_rowwise_grouped_mm(a, b, offs=offs)
        y.sum().backward()
        return (
            a.grad is not None
            and b.grad is not None
            and bool(torch.isfinite(y).all())
            and bool(torch.isfinite(a.grad).all())
            and bool(torch.isfinite(b.grad).all())
        )
    except Exception:
        return False


@_dynamo_disable
def _init_scaled_grouped_mm_fn():
    global _SCALED_GROUPED_MM_FN
    if _SCALED_GROUPED_MM_FN is None:
        if torch.cuda.is_available() and hasattr(torch, "_scaled_grouped_mm") and hasattr(torch, "_grouped_mm"):
            try:
                major, _ = torch.cuda.get_device_capability()
            except Exception:
                major = 0
            if major >= 9 and _probe_scaled_grouped_mm_callable():
                _SCALED_GROUPED_MM_FN = _fp8_rowwise_grouped_mm
            else:
                _SCALED_GROUPED_MM_FN = False
        else:
            _SCALED_GROUPED_MM_FN = False
    return _SCALED_GROUPED_MM_FN


def _scaled_grouped_mm_fn():
    """Return Hopper FP8 `_fp8_rowwise_grouped_mm` if supported, else `None`."""
    if torch.compiler.is_compiling():
        cached = _SCALED_GROUPED_MM_FN
        return cached if cached else None
    if os.environ.get("GORGON_DISABLE_FP8_GROUPED_MM", "").strip().lower() in ("1", "true", "yes"):
        return None
    cached = _SCALED_GROUPED_MM_FN
    if cached is None:
        cached = _init_scaled_grouped_mm_fn()
    return cached if cached else None


_CUDA_CAP_MAJOR: Optional[int] = None


def _should_guard_empty_experts(total_tokens: int, n_experts: int, device) -> bool:
    """Return True when `torch._grouped_mm` should filter zero-count experts out of `offs`.

    Guards against PyTorch #152668 (Hopper backward hang on zero-length groups) and
    #172439 (Blackwell SM100/SM120 backward NaNs on zero-length groups) without adding
    a host sync on large Ampere/Hopper microbatches.
    """
    global _CUDA_CAP_MAJOR
    if not torch.compiler.is_compiling():
        env = os.environ.get("GORGON_GUARD_EMPTY_EXPERTS", "").strip().lower()
        if env in ("0", "false", "no"):
            return False
        if env in ("1", "true", "yes"):
            return True
    if total_tokens < n_experts * 16:
        return True
    if getattr(device, "type", None) == "cuda":
        if _CUDA_CAP_MAJOR is None and not torch.compiler.is_compiling() and torch.cuda.is_available():
            try:
                _CUDA_CAP_MAJOR = int(torch.cuda.get_device_capability(device)[0])
            except Exception:
                _CUDA_CAP_MAJOR = 0
        if (_CUDA_CAP_MAJOR or 0) >= 10:
            return True
    return False


@_dynamo_disable
def _run_grouped_mm_3d_guarded(
    gmm_fn,
    sorted_x: Array,
    counts: Array,
    w_gate_up: Array,
    w_down: Array,
    cd,
) -> Array:
    """Empty-expert guarded path for native `torch._grouped_mm` (isolates data-dependent sync)."""
    active = counts > 0
    if not bool(active.all()):
        if not bool(active.any()):
            zero_tie = (w_gate_up.sum() + w_down.sum()).to(cd) * 0.0
            return sorted_x.new_zeros((0, w_down.shape[-1]), dtype=cd) + zero_tie
        counts = counts[active]
        w_gate_up = w_gate_up[active]
        w_down = w_down[active]
    offs = counts.cumsum(dim=0, dtype=torch.int32)
    gu = gmm_fn(sorted_x.to(cd), w_gate_up.to(cd), offs=offs)
    g, u = gu.chunk(2, dim=-1)
    h = _silu(g) * u
    return gmm_fn(h, w_down.to(cd), offs=offs)


def _run_grouped_mm_3d(
    gmm_fn,
    sorted_x: Array,
    counts: Array,
    w_gate_up: Array,
    w_down: Array,
    cd,
) -> Array:
    """Zero-copy fused SwiGLU expert execution on pre-stacked 3D expert weights.

    Dynamo-traceable on the common path (no host sync when `gmm_fn` is `_triton_grouped_mm`
    or Hopper/Ampere microbatches have `total_tokens >= E * 16`)."""
    n_experts = w_gate_up.shape[0]
    if gmm_fn is not _triton_grouped_mm and _should_guard_empty_experts(
        sorted_x.shape[0], n_experts, sorted_x.device
    ):
        return _run_grouped_mm_3d_guarded(gmm_fn, sorted_x, counts, w_gate_up, w_down, cd)
    offs = counts.cumsum(dim=0, dtype=torch.int32)
    gu = gmm_fn(sorted_x.to(cd), w_gate_up.to(cd), offs=offs)
    g, u = gu.chunk(2, dim=-1)
    h = _silu(g) * u
    return gmm_fn(h, w_down.to(cd), offs=offs)


@_dynamo_disable
def _run_fused_3d_loop_fallback(
    sorted_x: Array,
    counts_t: Array,
    w_gate_up: Array,
    w_down: Array,
    cd,
) -> Array:
    n_local = w_gate_up.shape[0]
    counts = counts_t.tolist()
    w_gu_list = w_gate_up.to(cd).unbind(0)
    w_dn_list = w_down.to(cd).unbind(0)
    sx_chunks = sorted_x.to(cd).split(counts, dim=0)
    chunks = []
    for i in range(n_local):
        gu = sx_chunks[i] @ w_gu_list[i]
        g, u = gu.chunk(2, dim=-1)
        chunks.append((_silu(g) * u) @ w_dn_list[i])
    return torch.cat(chunks, dim=0) if chunks else sorted_x.to(cd)[:0]


class _Fused3DExperts(nn.Module):
    """Pre-stacked 3D routed expert weights `(E_local, d_in, 2*d_ff)` and `(E_local, d_ff, d_in)`.

    Eliminates per-layer `torch.stack`/`torch.cat` copies in `torch._grouped_mm` and
    collapses `3 * E` separate `nn.Linear` parameters into 2 contiguous 3D parameters.
    Portable `safetensors` save/load slices and packs these transparently to/from
    `experts.{gid}.{gate,up,down}.weight`.
    """

    def __init__(
        self,
        n_local: int,
        d_in: int,
        d_ff: int,
        local_expert_ids: Sequence[int],
        device=None,
        *,
        fp8_training: bool = False,
    ):
        super().__init__()
        self.d_in = int(d_in)
        self.d_ff = int(d_ff)
        self.fp8_training = bool(fp8_training)
        self.local_expert_ids = [int(i) for i in local_expert_ids]
        self.w_gate_up = nn.Parameter(torch.empty(n_local, d_in, 2 * d_ff, device=device))
        self.w_down = nn.Parameter(torch.empty(n_local, d_ff, d_in, device=device))
        # Mark transposed layout + gate/up split for Muon update-norm parity (#573).
        self.w_gate_up._muon_transposed = True
        self.w_gate_up._muon_split_last_dim = 2
        self.w_down._muon_transposed = True
        bound_in = 1.0 / math.sqrt(d_in)
        bound_ff = 1.0 / math.sqrt(d_ff)
        nn.init.uniform_(self.w_gate_up, -bound_in, bound_in)
        nn.init.uniform_(self.w_down, -bound_ff, bound_ff)

    def forward(
        self,
        sorted_x: Array,
        counts_t: Array,
        cd,
        *,
        gmm_fn=None,
        gmm_aligned: bool = False,
    ) -> Array:
        """Execute routed experts via `torch._grouped_mm` (BF16 CUDA) or loop fallback.

        Calling `self.experts(...)` as an `nn.Module` ensures FSDP2 pre/post-forward
        hooks fire on `moe.experts` to unshard `w_gate_up`/`w_down` from DTensor to
        local compute-dtype tensors before `_run_grouped_mm_3d`.
        """
        n_local = self.w_gate_up.shape[0]
        if (
            self.fp8_training
            and cd == torch.bfloat16
            and sorted_x.is_cuda
            and sorted_x.shape[0] > 0
            and n_local > 0
            and (self.d_in % 16 == 0)
            and (self.d_ff % 16 == 0)
        ):
            fp8_fn = _scaled_grouped_mm_fn()
            if fp8_fn is not None:
                return _run_grouped_mm_3d(
                    fp8_fn, sorted_x, counts_t, self.w_gate_up, self.w_down, cd,
                )
        if (
            gmm_fn is not None
            and gmm_aligned
            and cd == torch.bfloat16
            and sorted_x.is_cuda
            and sorted_x.shape[0] > 0
            and n_local > 0
        ):
            return _run_grouped_mm_3d(
                gmm_fn, sorted_x, counts_t, self.w_gate_up, self.w_down, cd,
            )
        return _run_fused_3d_loop_fallback(sorted_x, counts_t, self.w_gate_up, self.w_down, cd)


def _invert_perm(perm: Array) -> Array:
    """Invert a 1D permutation tensor in O(N) via `scatter_` instead of O(N log N) `argsort`."""
    inv = torch.empty_like(perm)
    inv.scatter_(0, perm, torch.arange(perm.numel(), device=perm.device, dtype=perm.dtype))
    return inv


_TRITON_MOE_PERMUTE_KERNELS = None  # lazy tuple of 4 kernels or False


def _get_triton_moe_permute_kernels():
    """Lazily compile zero-atomic Triton MoE gather and fused weighted-unpermute kernels."""
    global _TRITON_MOE_PERMUTE_KERNELS
    if _TRITON_MOE_PERMUTE_KERNELS is not None:
        return _TRITON_MOE_PERMUTE_KERNELS if _TRITON_MOE_PERMUTE_KERNELS else None
    try:
        import triton
        import triton.language as tl
        # Triton >=3.3 evaluates stringified `tl.constexpr` annotations (PEP 563)
        # against module globals, not enclosing function locals.
        globals()["tl"] = tl

        @triton.jit
        def _moe_gather_fwd_kernel(
            x_ptr, perm_ptr, out_ptr,
            N_slots, D, K_top,
            stride_xn, stride_xd,
            stride_on, stride_od,
            BLOCK_D: tl.constexpr,
        ):
            slot = tl.program_id(0)
            pid_d = tl.program_id(1)
            offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
            mask = (slot < N_slots) & (offs_d < D)
            src_slot = tl.load(perm_ptr + slot, mask=slot < N_slots, other=0).to(tl.int64)
            tok = src_slot // K_top
            val = tl.load(x_ptr + tok * stride_xn + offs_d * stride_xd, mask=mask, other=0.0)
            tl.store(out_ptr + slot * stride_on + offs_d * stride_od, val, mask=mask)

        @triton.jit
        def _moe_gather_bwd_kernel(
            dy_ptr, inv_perm_ptr, dx_ptr,
            N_tok, D, K_top: tl.constexpr,
            stride_yn, stride_yd,
            stride_xn, stride_xd,
            BLOCK_D: tl.constexpr,
        ):
            tok = tl.program_id(0)
            pid_d = tl.program_id(1)
            offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
            mask = (tok < N_tok) & (offs_d < D)
            acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
            base = tok * K_top
            for j in tl.static_range(K_top):
                slot = tl.load(inv_perm_ptr + base + j, mask=tok < N_tok, other=0).to(tl.int64)
                v = tl.load(dy_ptr + slot * stride_yn + offs_d * stride_yd, mask=mask, other=0.0).to(tl.float32)
                acc += v
            tl.store(dx_ptr + tok * stride_xn + offs_d * stride_xd, acc.to(dx_ptr.dtype.element_ty), mask=mask)

        @triton.jit
        def _moe_unperm_fwd_kernel(
            y_sorted_ptr, inv_perm_ptr, gate_ptr, out_ptr,
            N_tok, D, K_top: tl.constexpr,
            stride_yn, stride_yd,
            stride_gn, stride_gk,
            stride_on, stride_od,
            BLOCK_D: tl.constexpr,
        ):
            tok = tl.program_id(0)
            pid_d = tl.program_id(1)
            offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
            mask = (tok < N_tok) & (offs_d < D)
            acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
            base = tok * K_top
            for j in tl.static_range(K_top):
                slot = tl.load(inv_perm_ptr + base + j, mask=tok < N_tok, other=0).to(tl.int64)
                g = tl.load(gate_ptr + tok * stride_gn + j * stride_gk, mask=tok < N_tok, other=0.0).to(tl.float32)
                v = tl.load(y_sorted_ptr + slot * stride_yn + offs_d * stride_yd, mask=mask, other=0.0).to(tl.float32)
                acc += g * v
            tl.store(out_ptr + tok * stride_on + offs_d * stride_od, acc, mask=mask)

        @triton.jit
        def _moe_unperm_bwd_dout_kernel(
            dy_ptr, inv_perm_ptr, gate_ptr, dout_sorted_ptr,
            N_tok, D, K_top: tl.constexpr,
            stride_dyn, stride_dyd,
            stride_gn, stride_gk,
            stride_on, stride_od,
            BLOCK_D: tl.constexpr,
        ):
            tok = tl.program_id(0)
            pid_d = tl.program_id(1)
            offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
            mask = (tok < N_tok) & (offs_d < D)
            dy = tl.load(dy_ptr + tok * stride_dyn + offs_d * stride_dyd, mask=mask, other=0.0).to(tl.float32)
            base = tok * K_top
            for j in tl.static_range(K_top):
                slot = tl.load(inv_perm_ptr + base + j, mask=tok < N_tok, other=0).to(tl.int64)
                g = tl.load(gate_ptr + tok * stride_gn + j * stride_gk, mask=tok < N_tok, other=0.0).to(tl.float32)
                val = (dy * g).to(dout_sorted_ptr.dtype.element_ty)
                tl.store(dout_sorted_ptr + slot * stride_on + offs_d * stride_od, val, mask=mask)

        @triton.jit
        def _moe_unperm_bwd_dgate_kernel(
            dy_ptr, y_sorted_ptr, inv_perm_ptr, dgate_ptr,
            N_tok, D, K_top,
            stride_dyn, stride_dyd,
            stride_yn, stride_yd,
            stride_dgn, stride_dgk,
            BLOCK_D: tl.constexpr,
        ):
            tok = tl.program_id(0)
            j = tl.program_id(1)
            if tok >= N_tok or j >= K_top:
                return
            slot = tl.load(inv_perm_ptr + tok * K_top + j).to(tl.int64)
            acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
            for d_start in range(0, D, BLOCK_D):
                offs_d = d_start + tl.arange(0, BLOCK_D)
                m = offs_d < D
                dy = tl.load(dy_ptr + tok * stride_dyn + offs_d * stride_dyd, mask=m, other=0.0).to(tl.float32)
                yv = tl.load(y_sorted_ptr + slot * stride_yn + offs_d * stride_yd, mask=m, other=0.0).to(tl.float32)
                acc += dy * yv
            dot = tl.sum(acc, axis=0)
            tl.store(dgate_ptr + tok * stride_dgn + j * stride_dgk, dot.to(dgate_ptr.dtype.element_ty))

        _TRITON_MOE_PERMUTE_KERNELS = (
            _moe_gather_fwd_kernel,
            _moe_gather_bwd_kernel,
            _moe_unperm_fwd_kernel,
            _moe_unperm_bwd_dout_kernel,
            _moe_unperm_bwd_dgate_kernel,
        )
    except Exception:
        _TRITON_MOE_PERMUTE_KERNELS = False
    return _TRITON_MOE_PERMUTE_KERNELS if _TRITON_MOE_PERMUTE_KERNELS else None


def _triton_moe_permute_available() -> bool:
    if torch.compiler.is_compiling():
        return bool(_TRITON_MOE_PERMUTE_KERNELS)
    if os.environ.get("GORGON_DISABLE_TRITON_MOE_PERMUTE", "").strip().lower() in ("1", "true", "yes"):
        return False
    return torch.cuda.is_available() and (_get_triton_moe_permute_kernels() is not None)


@torch.library.custom_op("gorgon::triton_moe_gather", mutates_args=())
def _op_triton_moe_gather(flat_x: torch.Tensor, perm: torch.Tensor, inv_perm: torch.Tensor, k: int) -> torch.Tensor:
    kernels = _get_triton_moe_permute_kernels()
    if kernels is None:
        raise RuntimeError("Triton MoE permute kernels are unavailable")
    fwd_k = kernels[0]
    x_c = flat_x.contiguous()
    p_c = perm.contiguous()
    n_slots = p_c.numel()
    d = x_c.shape[1]
    out = torch.empty((n_slots, d), device=x_c.device, dtype=x_c.dtype)
    if n_slots > 0 and d > 0:
        block_d = 256
        grid = (n_slots, (d + block_d - 1) // block_d)
        fwd_k[grid](
            x_c, p_c, out, n_slots, d, int(k),
            x_c.stride(0), x_c.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_D=block_d,
        )
    return out


@_op_triton_moe_gather.register_fake
def _op_triton_moe_gather_fake(flat_x: torch.Tensor, perm: torch.Tensor, inv_perm: torch.Tensor, k: int) -> torch.Tensor:
    return flat_x.new_empty((perm.shape[0], flat_x.shape[1]))


@torch.library.custom_op("gorgon::triton_moe_gather_bwd", mutates_args=())
def _op_triton_moe_gather_bwd(dy: torch.Tensor, inv_perm: torch.Tensor, n_tok: int, k: int) -> torch.Tensor:
    kernels = _get_triton_moe_permute_kernels()
    if kernels is None:
        raise RuntimeError("Triton MoE permute kernels are unavailable")
    bwd_k = kernels[1]
    dy_c = dy.contiguous()
    ip_c = inv_perm.contiguous()
    d = dy_c.shape[1]
    dx = torch.empty((n_tok, d), device=dy_c.device, dtype=dy_c.dtype)
    if n_tok > 0 and d > 0:
        block_d = 256
        grid = (n_tok, (d + block_d - 1) // block_d)
        bwd_k[grid](
            dy_c, ip_c, dx, n_tok, d, int(k),
            dy_c.stride(0), dy_c.stride(1),
            dx.stride(0), dx.stride(1),
            BLOCK_D=block_d,
        )
    return dx


@_op_triton_moe_gather_bwd.register_fake
def _op_triton_moe_gather_bwd_fake(dy: torch.Tensor, inv_perm: torch.Tensor, n_tok: int, k: int) -> torch.Tensor:
    return dy.new_empty((n_tok, dy.shape[1]))


def _triton_moe_gather_setup(ctx, inputs, output):
    flat_x, _perm, inv_perm, k = inputs
    ctx.save_for_backward(inv_perm)
    ctx.n_tok = flat_x.shape[0]
    ctx.k = int(k)
    ctx.x_dtype = flat_x.dtype


def _triton_moe_gather_bwd(ctx, dy):
    (inv_perm,) = ctx.saved_tensors
    dx = torch.ops.gorgon.triton_moe_gather_bwd(dy, inv_perm, ctx.n_tok, ctx.k)
    if dx.dtype != ctx.x_dtype:
        dx = dx.to(ctx.x_dtype)
    return dx, None, None, None


_op_triton_moe_gather.register_autograd(_triton_moe_gather_bwd, setup_context=_triton_moe_gather_setup)


@torch.library.custom_op("gorgon::triton_moe_weighted_unpermute", mutates_args=())
def _op_triton_moe_unperm(out_sorted: torch.Tensor, inv_perm: torch.Tensor, gate_kept: torch.Tensor) -> torch.Tensor:
    kernels = _get_triton_moe_permute_kernels()
    if kernels is None:
        raise RuntimeError("Triton MoE permute kernels are unavailable")
    fwd_k = kernels[2]
    ys_c = out_sorted.contiguous()
    ip_c = inv_perm.contiguous()
    g_c = gate_kept.contiguous()
    n_tok, k = g_c.shape
    d = ys_c.shape[1]
    out = torch.empty((n_tok, d), device=ys_c.device, dtype=torch.float32)
    if n_tok > 0 and d > 0:
        block_d = 256
        grid = (n_tok, (d + block_d - 1) // block_d)
        fwd_k[grid](
            ys_c, ip_c, g_c, out, n_tok, d, int(k),
            ys_c.stride(0), ys_c.stride(1),
            g_c.stride(0), g_c.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_D=block_d,
        )
    return out


@_op_triton_moe_unperm.register_fake
def _op_triton_moe_unperm_fake(out_sorted: torch.Tensor, inv_perm: torch.Tensor, gate_kept: torch.Tensor) -> torch.Tensor:
    return out_sorted.new_empty((gate_kept.shape[0], out_sorted.shape[1]), dtype=torch.float32)


@torch.library.custom_op("gorgon::triton_moe_unperm_bwd_dout", mutates_args=())
def _op_triton_moe_unperm_bwd_dout(
    dy: torch.Tensor, inv_perm: torch.Tensor, gate_kept: torch.Tensor, out_dtype: torch.dtype
) -> torch.Tensor:
    kernels = _get_triton_moe_permute_kernels()
    if kernels is None:
        raise RuntimeError("Triton MoE permute kernels are unavailable")
    bwd_dout_k = kernels[3]
    dy_c = dy.contiguous()
    ip_c = inv_perm.contiguous()
    g_c = gate_kept.contiguous()
    n_tok, k = g_c.shape
    d = dy_c.shape[1]
    dout = torch.empty((n_tok * k, d), device=dy_c.device, dtype=out_dtype)
    if n_tok > 0 and d > 0:
        block_d = 256
        grid = (n_tok, (d + block_d - 1) // block_d)
        bwd_dout_k[grid](
            dy_c, ip_c, g_c, dout, n_tok, d, int(k),
            dy_c.stride(0), dy_c.stride(1),
            g_c.stride(0), g_c.stride(1),
            dout.stride(0), dout.stride(1),
            BLOCK_D=block_d,
        )
    return dout


@_op_triton_moe_unperm_bwd_dout.register_fake
def _op_triton_moe_unperm_bwd_dout_fake(
    dy: torch.Tensor, inv_perm: torch.Tensor, gate_kept: torch.Tensor, out_dtype: torch.dtype
) -> torch.Tensor:
    return dy.new_empty((gate_kept.shape[0] * gate_kept.shape[1], dy.shape[1]), dtype=out_dtype)


@torch.library.custom_op("gorgon::triton_moe_unperm_bwd_dgate", mutates_args=())
def _op_triton_moe_unperm_bwd_dgate(
    dy: torch.Tensor, out_sorted: torch.Tensor, inv_perm: torch.Tensor, k: int, gate_dtype: torch.dtype
) -> torch.Tensor:
    kernels = _get_triton_moe_permute_kernels()
    if kernels is None:
        raise RuntimeError("Triton MoE permute kernels are unavailable")
    bwd_dgate_k = kernels[4]
    dy_c = dy.contiguous()
    ys_c = out_sorted.contiguous()
    ip_c = inv_perm.contiguous()
    n_tok, d = dy_c.shape
    dgate = torch.empty((n_tok, int(k)), device=dy_c.device, dtype=gate_dtype)
    if n_tok > 0 and d > 0:
        bwd_dgate_k[(n_tok, int(k))](
            dy_c, ys_c, ip_c, dgate, n_tok, d, int(k),
            dy_c.stride(0), dy_c.stride(1),
            ys_c.stride(0), ys_c.stride(1),
            dgate.stride(0), dgate.stride(1),
            BLOCK_D=256,
        )
    return dgate


@_op_triton_moe_unperm_bwd_dgate.register_fake
def _op_triton_moe_unperm_bwd_dgate_fake(
    dy: torch.Tensor, out_sorted: torch.Tensor, inv_perm: torch.Tensor, k: int, gate_dtype: torch.dtype
) -> torch.Tensor:
    return dy.new_empty((dy.shape[0], k), dtype=gate_dtype)


def _triton_moe_unperm_setup(ctx, inputs, output):
    out_sorted, inv_perm, gate_kept = inputs
    ctx.save_for_backward(out_sorted, inv_perm, gate_kept)
    ctx.out_dtype = out_sorted.dtype
    ctx.gate_dtype = gate_kept.dtype
    ctx.k = int(gate_kept.shape[1])


def _triton_moe_unperm_bwd(ctx, dy):
    out_sorted, inv_perm, gate_kept = ctx.saved_tensors
    d_out = (
        torch.ops.gorgon.triton_moe_unperm_bwd_dout(dy, inv_perm, gate_kept, ctx.out_dtype)
        if ctx.needs_input_grad[0]
        else None
    )
    d_gate = (
        torch.ops.gorgon.triton_moe_unperm_bwd_dgate(dy, out_sorted, inv_perm, ctx.k, ctx.gate_dtype)
        if ctx.needs_input_grad[2]
        else None
    )
    return d_out, None, d_gate


_op_triton_moe_unperm.register_autograd(_triton_moe_unperm_bwd, setup_context=_triton_moe_unperm_setup)


_SAC_CONTEXT_FN_CACHE = None


def _sac_context_fn():
    """Return a cached PyTorch op-level SAC `context_fn` saving heavy matmuls (including
    grouped MoE GEMMs) while recomputing memory-heavy pointwise, norm, and gather/unpermute ops."""
    global _SAC_CONTEXT_FN_CACHE
    if _SAC_CONTEXT_FN_CACHE is not None:
        return _SAC_CONTEXT_FN_CACHE
    import functools
    from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts

    save_ops = {
        torch.ops.aten.mm.default,
        torch.ops.aten.bmm.default,
        torch.ops.aten.addmm.default,
    }
    if hasattr(torch.ops, "gorgon") and hasattr(torch.ops.gorgon, "triton_grouped_mm"):
        save_ops.add(torch.ops.gorgon.triton_grouped_mm.default)
    if hasattr(torch.ops.aten, "_grouped_mm"):
        save_ops.add(torch.ops.aten._grouped_mm.default)
    if hasattr(torch.ops.aten, "_scaled_grouped_mm"):
        save_ops.add(torch.ops.aten._scaled_grouped_mm.default)

    def _policy(ctx, op, *args, **kwargs):
        return CheckpointPolicy.MUST_SAVE if op in save_ops else CheckpointPolicy.PREFER_RECOMPUTE

    _SAC_CONTEXT_FN_CACHE = functools.partial(create_selective_checkpoint_contexts, _policy)
    return _SAC_CONTEXT_FN_CACHE


@_dynamo_disable
def _run_grouped_mm_experts(
    gmm_fn,
    sorted_x: Array,
    counts: Array,
    experts: nn.ModuleDict,
    expert_ids: Sequence[int],
    cd,
) -> Array:
    """Fused SwiGLU expert execution via `torch._grouped_mm` (2 grouped GEMMs, zero host sync)."""
    n_experts = len(expert_ids)
    inactive_ids: list[int] = []
    if gmm_fn is not _triton_grouped_mm and _should_guard_empty_experts(
        sorted_x.shape[0], n_experts, sorted_x.device
    ):
        active = counts > 0
        if not bool(active.all()):
            active_mask = active.tolist()
            inactive_ids = [expert_ids[i] for i, is_act in enumerate(active_mask) if not is_act]
            if not bool(active.any()):
                d_out = next(iter(experts.values())).down.weight.shape[0]
                zero_tie = sum(
                    experts[str(gid)].gate.weight.sum()
                    + experts[str(gid)].up.weight.sum()
                    + experts[str(gid)].down.weight.sum()
                    for gid in inactive_ids
                ) * 0.0
                return sorted_x.new_zeros((0, d_out), dtype=cd) + zero_tie.to(cd)
            active_idx = [i for i, is_act in enumerate(active_mask) if is_act]
            counts = counts[active]
            expert_ids = [expert_ids[i] for i in active_idx]
    offs = counts.cumsum(dim=0, dtype=torch.int32)
    w_gu = torch.stack(
        [
            torch.cat(
                [experts[str(gid)].gate.weight, experts[str(gid)].up.weight], dim=0
            ).t()
            for gid in expert_ids
        ],
        dim=0,
    ).to(cd)
    w_down = torch.stack(
        [experts[str(gid)].down.weight.t() for gid in expert_ids],
        dim=0,
    ).to(cd)
    gu = gmm_fn(sorted_x.to(cd), w_gu, offs=offs)
    g, u = gu.chunk(2, dim=-1)
    h = _silu(g) * u
    out = gmm_fn(h, w_down, offs=offs)
    if inactive_ids:
        zero_tie = sum(
            experts[str(gid)].gate.weight.sum()
            + experts[str(gid)].up.weight.sum()
            + experts[str(gid)].down.weight.sum()
            for gid in inactive_ids
        ) * 0.0
        out = out + zero_tie.to(cd)
    return out


_FAST_PATH_REPORTED = False


def fast_path_status() -> "tuple[bool, bool]":
    """(fused SSD scan available?, causal-conv1d available?) — the two #40 `cuda-fast`
    kernels. Both gate the fused paths; absent, the SSD scan + conv run in pure PyTorch."""
    return (_fused_scan() is not None, _CAUSAL_CONV1D is not None)


def _report_fast_path_once(device: "torch.device") -> None:
    """On the first CUDA model built, log whether the fused Mamba kernels are active. A
    silent pure-PyTorch fallback on a GPU is a (large) throughput trap during a sweep — make
    it loud so a missing `pip install -e .[cuda-fast]` is caught before a long run, not after."""
    global _FAST_PATH_REPORTED
    if _FAST_PATH_REPORTED or device.type != "cuda":
        return
    _FAST_PATH_REPORTED = True
    scan_ok, conv_ok = fast_path_status()
    if scan_ok and conv_ok:
        print("[cuda] fused Mamba kernels ACTIVE (mamba-ssm SSD scan + causal-conv1d).")
    else:
        import warnings
        missing = ", ".join(n for n, ok in
                            (("mamba-ssm (SSD scan)", scan_ok), ("causal-conv1d", conv_ok)) if not ok)
        warnings.warn(
            f"[cuda] running on GPU WITHOUT fused Mamba kernels — missing: {missing}. "
            "The SSD scan/conv fall back to pure PyTorch (much slower). Install the fast "
            "path with: pip install -e \".[dev,data,cuda-fast]\" (#40).",
            RuntimeWarning, stacklevel=2)


# --------------------------------------------------------------------------- #
# Optional flash-linear-attention (FLA) Triton kernels (#531):
# Lazy sentinel-cached probes mirroring `_fused_scan()` and `_te_linear_cls()`.
# Auto-enabled on CUDA when installed; bypassable via `GORGON_DISABLE_FLA=1`
# for A/B benchmarking and fallback verification.
# --------------------------------------------------------------------------- #
_FLA_CHUNK_GDN_FN = None       # sentinel: None = untried; False = unavailable
_FLA_RECURRENT_GDN_FN = None   # sentinel: None = untried; False = unavailable
_FLA_MAMBA2_SCAN_FN = None     # sentinel: None = untried; False = unavailable
_FLA_SIG_PARAMS: Dict[Any, frozenset[str]] = {}
_FLA_STATUS_REPORTED: set[str] = set()


def _is_cuda_tensor(t: torch.Tensor) -> bool:
    """True iff `t` lives on a CUDA device (isolated helper for hermetic CPU tests)."""
    return t.device.type == "cuda"


def _fla_disabled() -> bool:
    """Explicit kill-switch mirroring `GORGON_DISABLE_METAL_FAST=1`."""
    return os.environ.get("GORGON_DISABLE_FLA", "").strip().lower() in ("1", "true", "yes")


def _fn_params(fn: Any) -> frozenset[str]:
    """Cached callable parameter-name set to absorb FLA kwarg drift across versions."""
    try:
        cached = _FLA_SIG_PARAMS.get(fn)
    except TypeError:
        cached = None
    if cached is not None:
        return cached
    try:
        params = frozenset(inspect.signature(fn).parameters.keys())
    except (TypeError, ValueError):
        params = frozenset()
    try:
        _FLA_SIG_PARAMS[fn] = params
    except TypeError:
        pass
    return params


def _fla_chunk_gdn():
    """Return `fla.ops.gated_delta_rule.chunk_gated_delta_rule`, or None if unavailable/disabled."""
    global _FLA_CHUNK_GDN_FN
    if _fla_disabled():
        return None
    if _FLA_CHUNK_GDN_FN is None:
        try:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule
            _FLA_CHUNK_GDN_FN = chunk_gated_delta_rule
        except Exception:
            _FLA_CHUNK_GDN_FN = False
    return _FLA_CHUNK_GDN_FN if _FLA_CHUNK_GDN_FN else None


def _fla_recurrent_gdn():
    """Return `fla.ops.gated_delta_rule.fused_recurrent_gated_delta_rule`, or None."""
    global _FLA_RECURRENT_GDN_FN
    if _fla_disabled():
        return None
    if _FLA_RECURRENT_GDN_FN is None:
        try:
            from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule
            _FLA_RECURRENT_GDN_FN = fused_recurrent_gated_delta_rule
        except Exception:
            _FLA_RECURRENT_GDN_FN = False
    return _FLA_RECURRENT_GDN_FN if _FLA_RECURRENT_GDN_FN else None


def _is_compatible_mamba2_scan(fn: Any) -> bool:
    """True iff `fn` accepts the 6 positional args `(x, dt, A, B, C, chunk_size)`."""
    if not callable(fn):
        return False
    try:
        sig = inspect.signature(fn)
        sig.bind(None, None, None, None, None, None)
    except (TypeError, ValueError):
        return False
    return True


def _fla_mamba2_scan():
    """Return an FLA Mamba-2 chunk scan kernel if exposed by the installed FLA version, or None."""
    global _FLA_MAMBA2_SCAN_FN
    if _fla_disabled():
        return None
    if _FLA_MAMBA2_SCAN_FN is None:
        for mod_name, attr_name in (
            ("fla.ops.mamba2", "chunk_mamba2"),
            ("fla.ops.mamba2", "mamba_chunk_scan_combined"),
            ("fla.ops.ssd", "chunk_ssd"),
        ):
            try:
                mod = importlib.import_module(mod_name)
                fn = getattr(mod, attr_name, None)
                if _is_compatible_mamba2_scan(fn):
                    _FLA_MAMBA2_SCAN_FN = fn
                    break
            except Exception:
                continue
        else:
            _FLA_MAMBA2_SCAN_FN = False
    return _FLA_MAMBA2_SCAN_FN if _FLA_MAMBA2_SCAN_FN else None


def fla_status() -> Dict[str, bool]:
    """Report per-kernel flash-linear-attention (FLA) availability (#531).

    Probes lazily on demand (never at module import time) and respects
    `GORGON_DISABLE_FLA=1`. Keeps `fast_path_status()`'s 2-tuple untouched.
    """
    disabled = _fla_disabled()
    return {
        "disabled": disabled,
        "chunk_gdn": _fla_chunk_gdn() is not None,
        "recurrent_gdn": _fla_recurrent_gdn() is not None,
        "mamba2_scan": _fla_mamba2_scan() is not None,
    }


def _report_fla_status_once(device: "torch.device", recurrent_mixer: str = "mamba2") -> None:
    """On the first CUDA model built per recurrent mixer, log whether FLA Triton kernels are active (#531)."""
    if device.type != "cuda":
        return
    st = fla_status()
    key = "disabled" if st["disabled"] else recurrent_mixer
    if key in _FLA_STATUS_REPORTED:
        return
    _FLA_STATUS_REPORTED.add(key)
    if st["disabled"]:
        val = os.environ.get("GORGON_DISABLE_FLA", "1").strip()
        print(f"[cuda] FLA Triton kernels DISABLED via GORGON_DISABLE_FLA={val}.")
        return
    if recurrent_mixer == "gdn2":
        if st["chunk_gdn"] and st["recurrent_gdn"]:
            print(
                "[cuda] FLA Triton GDN-2 kernels ACTIVE "
                "(chunk_gated_delta_rule + fused_recurrent_gated_delta_rule)."
            )
        else:
            import warnings
            warnings.warn(
                "[cuda] running GDN-2 on GPU WITHOUT FLA Triton kernels — falling back to "
                "pure PyTorch WY scan. Install with: pip install -e \".[dev,data,cuda-fla]\" (#531).",
                RuntimeWarning,
                stacklevel=2,
            )
    elif st["mamba2_scan"]:
        print("[cuda] FLA Triton Mamba-2 kernel ACTIVE.")


_FLASH_ATTN_VARLEN_FN = None
_FLEX_ATTN_FNS = None
# Keyed by `id(seg_ids)` -> `(weakref.ref(seg_ids), version, shape, dev_str, result)` with
# `weakref.finalize` eviction so transient per-batch `seg_ids` tensors never suffer ABA hits.
_VARLEN_META_CACHE: dict[int, tuple[Any, int, tuple[int, ...], str, tuple[torch.Tensor, int, torch.Tensor]]] = {}
_VARLEN_META_CACHE_MAX = 32


def _flash_attn_varlen_fn():
    """Lazily probe `flash_attn.flash_attn_varlen_func` (#617)."""
    global _FLASH_ATTN_VARLEN_FN
    if _FLASH_ATTN_VARLEN_FN is not None:
        return _FLASH_ATTN_VARLEN_FN if _FLASH_ATTN_VARLEN_FN else None
    try:
        from flash_attn import flash_attn_varlen_func  # type: ignore[import-not-found]
        _FLASH_ATTN_VARLEN_FN = flash_attn_varlen_func
    except Exception:
        _FLASH_ATTN_VARLEN_FN = False
    return _FLASH_ATTN_VARLEN_FN if _FLASH_ATTN_VARLEN_FN else None


def _flex_attention_fns():
    """Lazily probe PyTorch `flex_attention` + `create_block_mask` (#617)."""
    global _FLEX_ATTN_FNS
    if _FLEX_ATTN_FNS is not None:
        return _FLEX_ATTN_FNS if _FLEX_ATTN_FNS else None
    try:
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention
        _FLEX_ATTN_FNS = (flex_attention, create_block_mask)
    except Exception:
        _FLEX_ATTN_FNS = False
    return _FLEX_ATTN_FNS if _FLEX_ATTN_FNS else None


def _build_varlen_metadata(seg_ids: torch.Tensor) -> tuple[torch.Tensor, int, torch.Tensor]:
    """Build cached `(cu_seqlens_i32, max_seqlen, seq_idx_i32)` from `(B, L)` `seg_ids` (#617).

    Computes document boundaries once per `(seg_ids, version)` across all layers so
    Mamba-2, Attention, and Engram share a single `cu_seqlens` / `seq_idx` computation.
    """
    if seg_ids.ndim != 2:
        raise ValueError(f"seg_ids must be 2D (B, L), got shape {tuple(seg_ids.shape)}")
    B, L = seg_ids.shape
    dev = seg_ids.device
    if B == 0 or L == 0:
        empty_cu = torch.zeros((1,), dtype=torch.int32, device=dev)
        empty_idx = torch.zeros((B, L), dtype=torch.int32, device=dev)
        return empty_cu, 0, empty_idx

    import weakref

    use_cache = not torch.compiler.is_compiling() and not (
        dev.type == "cuda" and torch.cuda.is_current_stream_capturing()
    )
    tid = id(seg_ids)
    ver = int(seg_ids._version)
    shape = (B, L)
    dev_str = str(dev)
    if use_cache:
        entry = _VARLEN_META_CACHE.get(tid)
        if entry is not None:
            ref, c_ver, c_shape, c_dev, val = entry
            if ref() is seg_ids and c_ver == ver and c_shape == shape and c_dev == dev_str:
                return val

    with torch.inference_mode(False), torch.no_grad():
        is_start = torch.ones((B, L), dtype=torch.bool, device=dev)
        if L > 1:
            is_start[:, 1:] = seg_ids[:, 1:] != seg_ids[:, :-1]
        starts = torch.nonzero(is_start.reshape(-1), as_tuple=False).reshape(-1).to(torch.int32)
        end = torch.tensor([B * L], dtype=torch.int32, device=dev)
        cu_seqlens = torch.cat([starts, end], dim=0)
        lens = cu_seqlens[1:] - cu_seqlens[:-1]
        max_seqlen = int(lens.max().item()) if lens.numel() else 0
        seq_idx = seg_ids.to(torch.int32).contiguous()

    result = (cu_seqlens, max_seqlen, seq_idx)
    if use_cache:
        if len(_VARLEN_META_CACHE) >= _VARLEN_META_CACHE_MAX and tid not in _VARLEN_META_CACHE:
            _VARLEN_META_CACHE.clear()
        try:
            ref = weakref.ref(seg_ids)
            _VARLEN_META_CACHE[tid] = (ref, ver, shape, dev_str, result)
            weakref.finalize(seg_ids, _VARLEN_META_CACHE.pop, tid, None)
        except TypeError:
            pass
    return result


def _seg_ids_to_cu_seqlens(seg_ids: torch.Tensor) -> torch.Tensor:
    """Convert Gorgon's `(B, L)` document-id tensor into 1D `cu_seqlens` offsets (#531, #617)."""
    cu_i32, _, _ = _build_varlen_metadata(seg_ids)
    return cu_i32.to(torch.long)


def _varlen_attention_cuda(
    q_cd: Array,
    k_cd: Array,
    v_cd: Array,
    seg_ids: Array,
    *,
    scale: float,
    n_rep: int,
) -> Optional[Array]:
    """Zero-`O(L^2)`-mask packed attention on CUDA via `flash_attn_varlen_func` or `flex_attention` (#617).

    Inputs are `(B, H, L, Dh)` / `(B, H_kv, L, Dh)`. Returns `(B, H, L, Dh)` on hit or
    `None` to fall back to dense block-diagonal SDPA.
    """
    if q_cd.device.type != "cuda":
        return None
    B, H, L, Dh = q_cd.shape
    H_kv = k_cd.shape[1]
    fa_varlen = _flash_attn_varlen_fn()
    if fa_varlen is not None and q_cd.dtype in (torch.float16, torch.bfloat16):
        cu_seqlens, max_seqlen, _ = _build_varlen_metadata(seg_ids)
        q_flat = q_cd.transpose(1, 2).reshape(B * L, H, Dh).contiguous()
        k_flat = k_cd.transpose(1, 2).reshape(B * L, H_kv, Dh).contiguous()
        v_flat = v_cd.transpose(1, 2).reshape(B * L, H_kv, Dh).contiguous()
        out_flat = fa_varlen(
            q_flat,
            k_flat,
            v_flat,
            cu_seqlens,
            cu_seqlens,
            max_seqlen,
            max_seqlen,
            softmax_scale=scale,
            causal=True,
        )
        return out_flat.reshape(B, L, H, Dh).transpose(1, 2)

    flex_fns = _flex_attention_fns()
    # Gate `flex_attention` on `torch.compiler.is_compiling()` so eager mode never
    # executes uncompiled `flex_attention` or allocates uncached per-layer BlockMasks.
    if (
        flex_fns is not None
        and torch.compiler.is_compiling()
        and q_cd.dtype in (torch.float16, torch.bfloat16)
    ):
        flex_attention, create_block_mask = flex_fns

        def _doc_causal_mask(b, h, q_idx, kv_idx):
            return (q_idx >= kv_idx) & (seg_ids[b, q_idx] == seg_ids[b, kv_idx])

        block_mask = create_block_mask(_doc_causal_mask, B=B, H=None, Q_LEN=L, KV_LEN=L, device=q_cd.device)
        return flex_attention(
            q_cd, k_cd, v_cd, block_mask=block_mask, scale=scale, enable_gqa=(n_rep > 1)
        )
    return None


# --------------------------------------------------------------------------- #
# fp8 MoE-expert linears (#214/#240, live): NVIDIA Transformer Engine (TE) `te.Linear`
# on Hopper+ (sm_90) for the expert gate/up/down GEMMs only. Mirrors the
# `_fused_scan()` / `_report_fast_path_once()` lazy-probe + warn-once pattern above.
# `_Expert`/`MoEBlock` (below) build their linears via `_expert_linear` AND wrap the
# expert-compute region in `MoEBlock._fp8_ctx`'s `fp8_autocast`, so a config that sets
# `fp8_experts: true` on a Hopper+ box now actually runs the GEMMs in fp8 — not just
# reachable code. Un-verified without Hopper hardware (see `tests/test_cuda_fp8.py`'s
# GPU-gated acceptance tests and `docs/infrastructure.md`'s manual checklist).
# --------------------------------------------------------------------------- #
_TE_LINEAR_CLS = None      # sentinel: None = untried, False = unavailable/pre-Hopper


def _te_linear_cls():
    """Return `transformer_engine.pytorch.Linear`, or None if TE is unavailable or the
    device is pre-Hopper. Mirrors `_fused_scan()`. Hopper check uses
    `get_device_capability()[0] >= 9`: TE also runs on Blackwell (sm_100+), so `>= 9`
    is the correct forward-compatible lower bound, not an exact sm_90 match."""
    global _TE_LINEAR_CLS
    if _TE_LINEAR_CLS is None:
        try:
            if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9:
                _TE_LINEAR_CLS = False
                return None
            from transformer_engine.pytorch import Linear as _TELinear
            _TE_LINEAR_CLS = _TELinear
        except Exception:
            _TE_LINEAR_CLS = False
    return _TE_LINEAR_CLS if _TE_LINEAR_CLS else None


def fp8_status() -> bool:
    """Is the fp8 expert-linear path (TE + Hopper) available? Mirrors `fast_path_status()`."""
    return _te_linear_cls() is not None


_FP8_STATUS_REPORTED = False


def _report_fp8_status_once(device: "torch.device") -> None:
    """On the first CUDA model built with `fp8_experts=True` and at least one MoE
    layer, log whether TE fp8 is active. Like `_report_fast_path_once`, a silent bf16
    fallback on a GPU is a throughput trap during a sweep — make it loud. Called from
    `CUDAMambaModel.__init__` (#214)."""
    global _FP8_STATUS_REPORTED
    if _FP8_STATUS_REPORTED or device.type != "cuda":
        return
    _FP8_STATUS_REPORTED = True
    if fp8_status():
        print("[cuda] fp8 MoE experts ACTIVE (Transformer Engine, Hopper+).")
    else:
        import warnings
        warnings.warn(
            "[cuda] fp8_experts=True but Transformer Engine is unavailable or the "
            "device is pre-Hopper — MoE experts fall back to bf16/fp16 nn.Linear. "
            "Install the fp8 path with: pip install -e \".[dev,data,cuda-fp8]\" on a "
            "Hopper+ (sm_90) GPU (#240).",
            RuntimeWarning, stacklevel=2)


# === expert linear construction (#214, fully wired) =======================
# `_Expert.__init__` (below) builds its three linears (gate/up/down) via this helper:
# `te.Linear` when fp8 is available (TE keeps fp32 master weights and casts to fp8 at
# the GEMM, analogous to `_linear`'s cast-at-matmul above), else a plain bf16/fp16
# `nn.Linear`. `device`/`params_dtype=torch.float32` are passed through explicitly so
# TE builds the weight directly on the right device, in fp32 — the same
# fp32-master-weights invariant `_linear`'s cast-at-matmul documents everywhere else in
# this module (mixed precision never stores a low-precision master copy). A `te.Linear`
# called OUTSIDE an `fp8_autocast()` context still runs — but silently in bf16, not
# fp8 — so `MoEBlock._fp8_ctx` (below) must wrap every call site. `te.Linear` also
# graph-breaks `torch.compile` like `mamba-ssm` (safe/opaque, same as the fused scan
# above).
def _expert_linear(d_in: int, d_out: int, config: MambaConfig, device):
    cls = _te_linear_cls() if getattr(config, "fp8_experts", False) else None
    if cls is not None:
        return cls(d_in, d_out, bias=False, device=device, params_dtype=torch.float32)
    return nn.Linear(d_in, d_out, bias=False)       # bf16/fp16 fallback (no TE / pre-Hopper)
# ===========================================================================


def _silu(x: Array) -> Array:
    return F.silu(x)


def _softplus(x: Array) -> Array:
    # log(1 + exp(x)), numerically stable via logaddexp(x, 0) to match the MLX path.
    return torch.logaddexp(x, torch.zeros_like(x))


# --------------------------------------------------------------------------- #
# Mixed precision (mirrors mlx_backend): fp32 master weights + fp16/bf16 compute.
# Params stay fp32; cast to `compute_dtype` (cd) AT THE MATMUL SITE. For fp32 every
# cast is a no-op (returns the tensor unchanged), so the fp32 path stays verbatim and
# toy parity/conformance is bit-faithful.
# --------------------------------------------------------------------------- #
def _f32(t: Array) -> Array:
    return t if t.dtype == torch.float32 else t.to(torch.float32)


def _cast(t: Array, cd) -> Array:
    return t if t.dtype == cd else t.to(cd)


def _to_tensor(x: Any, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        if x.device.type == "cpu" and device.type == "cuda" and x.is_pinned():
            return x.to(dtype=dtype, device=device, non_blocking=True)
        return x.to(dtype=dtype, device=device)
    t = torch.as_tensor(np.asarray(x), dtype=dtype)
    if device.type == "cuda":
        return t.pin_memory().to(device=device, non_blocking=True)
    return t.to(device=device)


def _linear(layer: nn.Linear, x: Array, cd) -> Array:
    """nn.Linear with operands cast to `cd`. fp32 routes to the original call verbatim
    (fp16 @ fp32 would promote back to fp32, so BOTH operands must be cast)."""
    if cd == torch.float32:
        return layer(x)
    # Route FSDP2-wrapped linears AND nn.Linear subclasses (e.g. torchao Float8Linear,
    # TE Linear) through module `__call__` under autocast so hooks and FP8 cast paths fire.
    if type(layer) is not nn.Linear or hasattr(layer, "unshard"):
        with torch.amp.autocast(device_type=x.device.type, dtype=cd):
            return layer(x.to(cd))
    y = x.to(cd) @ layer.weight.to(cd).t()
    if layer.bias is not None:                       # in/x/out_proj are bias-free; dt_proj has bias
        y = y + layer.bias.to(cd)
    return y


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #
_LIGER_RMS_NORM_FN = None       # sentinel: None = not yet probed; False = unavailable


def _liger_rms_norm_fn():
    """Return `LigerRMSNormFunction.apply` on CUDA unless disabled via `GORGON_DISABLE_LIGER=1`."""
    global _LIGER_RMS_NORM_FN
    if os.environ.get("GORGON_DISABLE_LIGER", "").strip().lower() in ("1", "true", "yes"):
        return None
    if _LIGER_RMS_NORM_FN is None:
        if torch.cuda.is_available():
            try:
                from liger_kernel.ops.rms_norm import LigerRMSNormFunction  # type: ignore[import-not-found]
                _LIGER_RMS_NORM_FN = LigerRMSNormFunction.apply
            except Exception:
                _LIGER_RMS_NORM_FN = False
        else:
            _LIGER_RMS_NORM_FN = False
    return _LIGER_RMS_NORM_FN if _LIGER_RMS_NORM_FN else None


def _is_dynamo_compiling() -> bool:
    """Return True when executing inside a `torch.compile` Dynamo trace."""
    compiler_mod = getattr(torch, "compiler", None)
    fn = getattr(compiler_mod, "is_compiling", None)
    return bool(fn()) if callable(fn) else False


@_dynamo_disable
def _call_liger_rms_norm(fn, x: Array, weight: Array, eps: float) -> Array:
    return fn(x, weight, eps, 0.0, "llama", False)


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: Array) -> Array:
        if x.dtype == torch.float32:                 # fp32 path: original op, bit-identical
            norm = torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
            return self.weight * (x * norm)
        if x.is_cuda:
            if not _is_dynamo_compiling() or os.environ.get("GORGON_LIGER_IN_COMPILE", "").strip().lower() in (
                "1", "true", "yes"
            ):
                fn = _liger_rms_norm_fn()
                if fn is not None:
                    return _call_liger_rms_norm(fn, x, self.weight.to(x.dtype), self.eps)
        # Mixed precision: reduce in fp32 (weight is fp32), return in x's dtype.
        # Under torch.compile, TorchInductor fuses this with adjacent residual adds/casts.
        xf = x.to(torch.float32)
        norm = torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + self.eps)
        return (self.weight * (xf * norm)).to(x.dtype)


def _segsum(x: Array) -> Array:
    """Lower-triangular segment-sum. out[..., i, j] = sum_{j < k <= i} x_k for i >= j,
    and -inf above the diagonal. `exp(_segsum(g))` is the within-window decay matrix of
    a scalar SSM (1-semiseparable); the -inf upper triangle exp's to 0 (causality)."""
    T = x.shape[-1]
    xc = torch.cumsum(x, dim=-1)
    seg = xc[..., :, None] - xc[..., None, :]
    mask = torch.tril(torch.ones((T, T), dtype=torch.bool, device=x.device))
    return seg.masked_fill(~mask, float("-inf"))


def _pad_seg_chunks(seg_ids: Array, B: int, Q: int, nc: int, pad: int) -> Array:
    """Pad `seg_ids` (B, L) to Lp = nc * Q with trailing doc id and reshape to (B, nc, Q)."""
    seg = seg_ids
    if pad:
        seg = torch.cat([seg, seg[:, -1:].expand(B, pad)], dim=1)
    return seg.reshape(B, nc, Q)


def _chunk_seg_mask(seg_ids: Array, B: int, Q: int, nc: int, pad: int) -> Array:
    """Boundary mask for the SSD inter-chunk decay matrix (#68, #482).

    Supports both chunk-aligned and arbitrary mid-chunk unaligned document boundaries:
    state c (chunk m = c - 1's final state; c = 0 is the zero initial state) carries
    into entering chunk z (0 <= z < nc) iff m < z, every chunk boundary in [m, z - 1]
    preserves the document id (`seg_last[t] == seg_first[t + 1]`), and every strictly
    intermediate chunk k in (m, z) is single-document (monolithic).

    `seg_ids` (B, L) document ids -> (B, nc+1, nc+1) bool.
    """
    seg_c = _pad_seg_chunks(seg_ids, B, Q, nc, pad)             # (B, nc, Q)
    dev = seg_c.device
    seg_first = seg_c[:, :, 0]                                  # (B, nc)
    seg_last = seg_c[:, :, -1]                                  # (B, nc)
    mono = (seg_c == seg_c[:, :, :1]).all(dim=-1)               # (B, nc) bool

    if nc > 1:
        edge_break = (seg_last[:, :-1] != seg_first[:, 1:]).to(torch.int32)
        edge_csum = torch.cat(
            [torch.zeros((B, 1), dtype=torch.int32, device=dev), torch.cumsum(edge_break, dim=1)],
            dim=1,
        )                                                       # (B, nc)
    else:
        edge_csum = torch.zeros((B, 1), dtype=torch.int32, device=dev)

    chunk_break = (~mono).to(torch.int32)                       # (B, nc)
    mono_csum = torch.cat(
        [torch.zeros((B, 1), dtype=torch.int32, device=dev), torch.cumsum(chunk_break, dim=1)],
        dim=1,
    )                                                           # (B, nc+1)

    same_edge = edge_csum[:, :, None] == edge_csum[:, None, :]          # (B, nc, nc) [b, z, m]
    same_mono = mono_csum[:, :nc, None] == mono_csum[:, None, 1:]       # (B, nc, nc) [b, z, m]
    idx = torch.arange(nc, device=dev)
    lower = idx[:, None] > idx[None, :]                                 # (nc, nc): z > m
    inner = same_edge & same_mono & lower[None, :, :]                   # (B, nc, nc)

    mask = torch.zeros((B, nc + 1, nc + 1), dtype=torch.bool, device=dev)
    mask[:, :nc, 1:] = inner
    return mask


class SelectiveSSM(nn.Module):
    """Scalar-A Mamba-2 / SSD selective state space (see mlx_backend.SelectiveSSM)."""

    def __init__(self, config: MambaConfig):
        super().__init__()
        self.config = config
        d_inner, d_state = config.d_inner, config.d_state
        dt_rank, H = config.dt_rank_resolved, config.n_heads

        # x_proj produces (dt_pre, B, C); B and C are one group, shared across heads.
        self.x_proj = nn.Linear(d_inner, dt_rank + 2 * d_state, bias=False)
        # dt is PER-HEAD in Mamba-2: dt_proj maps dt_rank -> n_heads.
        self.dt_proj = nn.Linear(dt_rank, H, bias=True)

        # Scalar decay A per head, stored as log: A = -exp(A_log). S4D-real init.
        self.A_log = nn.Parameter(torch.log(torch.arange(1, H + 1, dtype=torch.float32)))
        self.D = nn.Parameter(torch.ones(H))         # (H,) skip per head

        self._init_dt_bias()

    def _init_dt_bias(self) -> None:
        """LOAD-BEARING dt-projection bias init (inverse-softplus into a small positive
        range), per-head. Without this the model fails to learn recall.

            dt   = uniform(log(dt_min), log(dt_max)).exp().clamp(min=dt_init_floor)
            bias = dt + log(-expm1(-dt))          # inverse softplus
        """
        c = self.config
        u = torch.empty(c.n_heads).uniform_(math.log(c.dt_min), math.log(c.dt_max))
        dt = torch.clamp(torch.exp(u), min=c.dt_init_floor)
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))   # (H,)

    # --- shared projections --------------------------------------------------
    def _project(self, x: Array, *, keep_bc_compute_dtype: bool = False):
        """x: (..., d_inner) -> delta (..., H), a (H,), B (..., N), C (..., N).

        `x_proj` is the heavy SSM GEMM (runs in compute dtype); its outputs upcast to
        fp32 so the rest of the scan runs in fp32, unless `keep_bc_compute_dtype=True`
        (used by the fused CUDA BF16 scan to avoid a BF16->FP32->BF16 round-trip)."""
        cd = _DTYPES[self.config.precision]
        dt_rank, d_state = self.config.dt_rank_resolved, self.config.d_state
        proj = _linear(self.x_proj, x, cd)
        dt_pre = _f32(proj[..., :dt_rank])
        if keep_bc_compute_dtype and cd != torch.float32:
            B = proj[..., dt_rank:dt_rank + d_state]
            C = proj[..., dt_rank + d_state:]
        else:
            B = _f32(proj[..., dt_rank:dt_rank + d_state])
            C = _f32(proj[..., dt_rank + d_state:])
        delta = _softplus(
            F.linear(dt_pre, _f32(self.dt_proj.weight), _f32(self.dt_proj.bias))
        )      # (..., H) per head, fp32
        # Long-context extension (#54): mirror mlx_backend — divide the discretization
        # step so per-step decay moves toward 1, enlarging the receptive field at
        # inference. Guarded so factor 1.0 (default) leaves delta byte-identical.
        if self.config.long_ctx_factor != 1.0:
            delta = delta / self.config.long_ctx_factor
        a = -torch.exp(_f32(self.A_log))             # (H,) scalar decay, fp32
        return delta, a, B, C

    @_dynamo_disable
    def _parallel_fused_cuda(
        self,
        x: Array,
        delta: Array,
        a: Array,
        Bm: Array,
        Cm: Array,
        seg_ids: Optional[Array],
        Q: int,
        cd,
        *,
        return_state: bool = False,
        initial_state: Optional[Array] = None,
        z: Optional[Array] = None,
    ):
        """Dynamo-disabled fused mamba-ssm scan helper (keeps `_fn_params` frozenset out of Dynamo frames).

        Passes compute-dtype `cd` for `X, B, C` (and optional `z` gate) so Hopper/Ampere
        BF16 Tensor Cores execute the chunk GEMMs (`tl.dot`) while `delta`, `a`, `D`, and
        internal `dA_cumsum`/state passing stay in FP32. On `precision="fp32"`,
        `cd == torch.float32` (bit-identical).
        """
        fn = _fused_scan()
        if fn is None:
            return None
        fn_params = _fn_params(fn)
        if initial_state is not None and "initial_states" not in fn_params:
            return None
        B_, L, d_inner = x.shape
        H, P, _ = self.config.n_heads, self.config.head_dim, self.config.d_state
        X = _cast(x, cd).reshape(B_, L, H, P)
        B_in = _cast(Bm, cd)[:, :, None, :]
        C_in = _cast(Cm, cd)[:, :, None, :]
        D_f32 = _f32(self.D)
        si = seg_ids.to(torch.int32) if seg_ids is not None else None
        extra_kw: Dict[str, Any] = {}
        if initial_state is not None:
            extra_kw["initial_states"] = _f32(initial_state)
        fused_z = False
        if z is not None and "z" in fn_params:
            extra_kw["z"] = _cast(z, cd).reshape(B_, L, H, P)
            fused_z = True
        if return_state:
            Y, final = fn(
                X, delta, a, B_in, C_in, Q,
                D=D_f32, seq_idx=si, dt_softplus=False,
                return_final_states=True, **extra_kw,
            )
            final = _f32(final).reshape(B_, H, P, self.config.d_state)
            y_out = _cast(Y.reshape(B_, L, d_inner), cd)
            if z is not None and not fused_z:
                y_out = y_out * _silu(z)
            return y_out, final
        Y = fn(
            X, delta, a, B_in, C_in, Q,
            D=D_f32, seq_idx=si, dt_softplus=False, **extra_kw,
        )
        y_out = _cast(Y.reshape(B_, L, d_inner), cd)
        if z is not None and not fused_z:
            y_out = y_out * _silu(z)
        return y_out

    @_dynamo_disable
    def parallel(self, x: Array, seg_ids: Array = None, *,
                 return_state: bool = False, initial_state: Optional[Array] = None,
                 z: Optional[Array] = None) -> Array | Tuple[Array, Array]:
        """SSD chunked-matmul scan. x: (B, L, d_inner) -> (B, L, d_inner).

        Dispatches to `mamba_chunk_scan_combined` (#40) when the tensor is on CUDA and
        mamba-ssm is installed; otherwise falls back to the pure-PyTorch path.

        Pads L up to a multiple of the chunk length Q (padded steps carry zero input and
        are trimmed). All decays are exp of non-positive sums, so it is overflow-safe.

        `seg_ids` (B, L) document ids (chunk-aligned boundaries) makes the scan
        packing-aware (#68): the inter-chunk state carry is masked so recurrent state can't
        bleed across documents. `None` is the original single-segment scan.

        `return_state` (keyword-only, prefill #165) additionally returns the end-of-sequence
        SSM state (B, H, P, N) — the fused kernel's `return_final_states`, or the
        `new_states[:, -1]` entry the fallback normally discards. Exact under padding:
        padded steps have `delta = 0`, so they contribute no input and apply identity decay.

        `initial_state` (optional `(B, H, P, N)` fp32, #555) seeds the scan from an
        existing SSM state for stateful suffix prefill."""
        B_, L, d_inner = x.shape
        if (return_state or initial_state is not None) and seg_ids is not None:
            raise NotImplementedError(
                "parallel(..., return_state=True / initial_state!=None) does not support seg_ids: "
                "_chunk_seg_mask leaves row nc (the carry-out row) of decay_chunk "
                "masked to all zeros — precisely because S_enter drops it — so the "
                "carry-out would silently read as zeros. See ModelInterface.prefill.")
        H, P, N = self.config.n_heads, self.config.head_dim, self.config.d_state
        Q = self.config.chunk_size or 64
        cd = _DTYPES[self.config.precision]
        use_cuda_fused_bc = _is_cuda_tensor(x) and cd != torch.float32 and _fused_scan() is not None and _fla_mamba2_scan() is None
        delta, a, Bm, Cm = self._project(x, keep_bc_compute_dtype=use_cuda_fused_bc)

        # --- optional FLA Mamba-2 Triton fast path (#531) -------------------------
        fla_m2 = _fla_mamba2_scan() if _is_cuda_tensor(x) else None
        if fla_m2 is not None:
            params = _fn_params(fla_m2)
            use_varlen = seg_ids is not None
            if not use_varlen or "cu_seqlens" in params or "seq_idx" in params:
                X = _f32(x).reshape(B_, L, H, P)
                fla_kwargs: Dict[str, Any] = {}
                has_d = "D" in params
                if has_d:
                    fla_kwargs["D"] = self.D
                if "dt_softplus" in params:
                    fla_kwargs["dt_softplus"] = False
                if use_varlen and "cu_seqlens" in params:
                    fla_kwargs["cu_seqlens"] = _seg_ids_to_cu_seqlens(seg_ids)
                    X_in = X.reshape(1, B_ * L, H, P)
                    dt_in = delta.reshape(1, B_ * L, H)
                    B_in = Bm.reshape(1, B_ * L, 1, N)
                    C_in = Cm.reshape(1, B_ * L, 1, N)
                else:
                    if use_varlen:
                        fla_kwargs["seq_idx"] = seg_ids.to(torch.int32)
                    X_in = X
                    dt_in = delta
                    B_in = Bm[:, :, None, :]
                    C_in = Cm[:, :, None, :]
                if initial_state is not None:
                    if "initial_states" in params:
                        fla_kwargs["initial_states"] = _f32(initial_state)
                    elif "initial_state" in params:
                        fla_kwargs["initial_state"] = _f32(initial_state)
                    else:
                        fla_m2 = None
                if fla_m2 is not None and return_state:
                    if "return_final_states" in params:
                        fla_kwargs["return_final_states"] = True
                    elif "output_final_state" in params:
                        fla_kwargs["output_final_state"] = True
                    else:
                        fla_m2 = None
                if fla_m2 is not None:
                    res = fla_m2(X_in, dt_in, a, B_in, C_in, Q, **fla_kwargs)
                    if return_state:
                        Y, final = res
                        Y = Y.reshape(B_, L, H, P)
                        if not has_d:
                            Y = Y + X * self.D[None, None, :, None]
                        final = _f32(final).reshape(B_, H, P, N)
                        y_out = _cast(Y.reshape(B_, L, d_inner), cd)
                        if z is not None:
                            y_out = y_out * _silu(z)
                        return y_out, final
                    Y = res[0] if isinstance(res, tuple) else res
                    Y = Y.reshape(B_, L, H, P)
                    if not has_d:
                        Y = Y + X * self.D[None, None, :, None]
                    y_out = _cast(Y.reshape(B_, L, d_inner), cd)
                    if z is not None:
                        y_out = y_out * _silu(z)
                    return y_out

        # --- fused CUDA fast path (#40) -------------------------------------------
        if _is_cuda_tensor(x):
            fused_out = self._parallel_fused_cuda(
                x, delta, a, Bm, Cm, seg_ids, Q, cd,
                return_state=return_state, initial_state=initial_state, z=z,
            )
            if fused_out is not None:
                return fused_out
        if Bm.dtype != torch.float32:
            Bm = _f32(Bm)
            Cm = _f32(Cm)

        # --- pure-PyTorch fallback ------------------------------------------------
        X = _f32(x).reshape(B_, L, H, P)             # whole scan runs in fp32

        rem = L % Q
        pad = (Q - rem) % Q
        if pad != 0:
            zc = lambda t, shp: torch.cat([t, t.new_zeros(shp)], dim=1)
            X, delta = zc(X, (B_, pad, H, P)), zc(delta, (B_, pad, H))
            Bm, Cm = zc(Bm, (B_, pad, N)), zc(Cm, (B_, pad, N))
        Lp, nc = L + pad, (L + pad) // Q
        g = delta * a                                # (B,Lp,H) log-decay (<= 0)
        Xin = delta[..., None] * X                   # (B,Lp,H,P) input = dt * X

        gc = g.reshape(B_, nc, Q, H).permute(0, 3, 1, 2)     # (B,H,nc,Q)
        Xc = Xin.reshape(B_, nc, Q, H, P)
        Bc = Bm.reshape(B_, nc, Q, N)
        Cc = Cm.reshape(B_, nc, Q, N)
        Acum = torch.cumsum(gc, dim=-1)                      # (B,H,nc,Q)

        seg_c = _pad_seg_chunks(seg_ids, B_, Q, nc, pad) if seg_ids is not None else None

        # 1) intra-chunk diagonal block (attention-like, within each chunk)
        Lmask = torch.exp(_segsum(gc))                       # (B,H,nc,Q,Q)
        CB = torch.einsum("bcin,bcjn->bcij", Cc, Bc)         # (B,nc,Q,Q)
        if seg_c is not None:
            intra_mask = (seg_c[:, :, :, None] == seg_c[:, :, None, :]).to(CB.dtype)
            CB = CB * intra_mask
        Ydiag = torch.einsum("bhcij,bcij,bcjhp->bcihp", Lmask, CB, Xc)
        # 2) each chunk's final state, from that chunk's inputs only
        decay_end = torch.exp(Acum[..., -1:] - Acum)         # (B,H,nc,Q)
        if seg_c is not None:
            end_mask = (seg_c == seg_c[:, :, -1:])[:, None, :, :].to(decay_end.dtype)
            decay_end = decay_end * end_mask
        states = torch.einsum("bhcj,bcjhp,bcjn->bchpn", decay_end, Xc, Bc)
        # 3) inter-chunk recurrence over the nc chunk-states, as a matmul against an
        # (nc+1, nc+1) decay matrix (Dao & Gu SSD form): O(nc^2) but nc is small.
        init_s = (
            _f32(initial_state)[:, None]
            if initial_state is not None
            else states.new_zeros((B_, 1, H, P, N))
        )
        states = torch.cat([init_s, states], dim=1)
        chunk_tot = F.pad(Acum[..., -1], (1, 0))             # (B,H,nc+1)
        decay_chunk = torch.exp(_segsum(chunk_tot))          # (B,H,nc+1,nc+1)
        if seg_ids is not None:                              # #68/#482: cross-doc reset
            seg_mask = _chunk_seg_mask(seg_ids, B_, Q, nc, pad)   # (B,nc+1,nc+1) bool
            decay_chunk = decay_chunk * seg_mask[:, None].to(decay_chunk.dtype)
        new_states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)
        S_enter = new_states[:, :-1]                         # (B,nc,H,P,N)
        # 4) off-diagonal output: entering state decayed to each position
        out_decay = torch.exp(Acum)                          # (B,H,nc,Q)
        if seg_c is not None:
            enter_mask = (seg_c == seg_c[:, :, :1])[:, None, :, :].to(out_decay.dtype)
            out_decay = out_decay * enter_mask
        Yoff = torch.einsum("bcin,bchpn,bhci->bcihp", Cc, S_enter, out_decay)

        Y = (Ydiag + Yoff).reshape(B_, Lp, H, P)[:, :L]      # (B,L,H,P)
        Y = Y + X[:, :L] * self.D[None, None, :, None]       # skip
        Y = _cast(Y.reshape(B_, L, d_inner), cd)             # back to compute dtype
        if z is not None:
            Y = Y * _silu(z)
        if return_state:
            return Y, new_states[:, -1]                      # (B,H,P,N) fp32 carry-out
        return Y

    def mixing_matrix(self, x: Array) -> Array:
        """Materialize the dense (B, H, L, L) 1-semiseparable mixing matrix M such that
        `einsum('bhij,bjhp->bihp', M, X) == parallel(x)` (X = head-split input) in the
        single-segment case — torch port of `mlx_backend.SelectiveSSM.mixing_matrix`. This is
        the matrix the SSD scan applies; the distillation `mixing-match` stage (#100) matches it
        against the teacher's attention. Folds in the per-step `delta` scaling and per-head `D`
        skip; does NOT model the `seg_ids` path. Dense O(L^2) — a training-time auxiliary."""
        B_, L, _ = x.shape
        delta, a, Bm, Cm = self._project(x)          # delta (B,L,H); Bm,Cm (B,L,N) — fp32
        gh = (delta * a).permute(0, 2, 1)            # (B,H,L) log-decay (<= 0)
        decay = torch.exp(_segsum(gh))               # (B,H,L,L): exp(cumA_i-cumA_j), causal
        CB = torch.einsum("bin,bjn->bij", Cm, Bm)    # (B,L,L) shared B/C group
        delta_col = delta.permute(0, 2, 1)[:, :, None, :]            # (B,H,1,L) delta_j
        M = decay * CB[:, None] * delta_col                          # (B,H,L,L)
        eye = torch.eye(L, dtype=M.dtype, device=M.device)
        return M + self.D[None, :, None, None] * eye[None, None]     # + D skip on the diagonal

    def recurrence(self, x: Array, state: State) -> Tuple[Array, State]:
        """One timestep. x: (B, d_inner), state h: (B, H, P, N) -> y: (B, d_inner)."""
        B_ = x.shape[0]
        H, P = self.config.n_heads, self.config.head_dim
        cd = _DTYPES[self.config.precision]
        delta, a, Bm, Cm = self._project(x)          # delta (B,H); Bm,Cm (B,N) — fp32
        Xh = _f32(x).reshape(B_, H, P)               # scan + state stay fp32
        dA = torch.exp(delta * a)                    # (B,H)
        dBx = (delta[..., None] * Xh)[..., None] * Bm[:, None, None, :]   # (B,H,P,N)
        h = dA[:, :, None, None] * state + dBx        # (B,H,P,N) — fp32 state
        y = torch.sum(h * Cm[:, None, None, :], dim=-1) + Xh * self.D[None, :, None]
        return _cast(y.reshape(B_, -1), cd), h


def _conv_window(x_main: Array, k: int) -> Array:
    """The conv state after consuming `x_main` (B, L, d_inner) — torch port of
    `mlx_backend._conv_window` (#165).

    `step` keeps `window[:, 1:]`, so after L tokens the state is the LAST `k-1` rows of
    `x_main` — post-`in_proj`, PRE-conv, pre-SiLU. `L < k-1` LEFT-zero-pads (what an
    initially zeroed window plus L pushes leaves behind); `k == 1` needs an explicit empty
    window (`x_main[:, -0:]` is the whole array). Emitted fp32 to match a stepped window."""
    B_, L, di = x_main.shape
    w = k - 1
    if w <= 0:
        return x_main.new_zeros((B_, 0, di), dtype=torch.float32)
    tail = _f32(x_main[:, max(0, L - w):])                   # (B, min(L,w), di)
    missing = w - tail.shape[1]
    if missing:
        tail = torch.cat([tail.new_zeros((B_, missing, di)), tail], dim=1)
    return tail


class MambaBlock(nn.Module):
    """pre-norm -> input proj -> split main+gate -> causal depthwise conv -> SiLU
    -> selective SSM -> * SiLU(gate) -> output proj, with a residual."""

    def __init__(self, config: MambaConfig):
        super().__init__()
        self.config = config
        d_inner = config.d_inner
        self.norm = RMSNorm(config.d_model)
        self.in_proj = nn.Linear(config.d_model, 2 * d_inner, bias=False)
        self.conv = nn.Conv1d(d_inner, d_inner, config.d_conv,
                              groups=d_inner, padding=config.d_conv - 1)
        self.ssm = SelectiveSSM(config)
        self.out_proj = nn.Linear(d_inner, config.d_model, bias=False)

    def _conv_seq(self, x_main: Array, cd, *, fused_silu: bool = False) -> Array:
        """Causal depthwise conv in `cd`. Uses causal_conv1d_fn (#40) on CUDA when
        available; falls back to F.conv1d. When `fused_silu=True`, fuses SiLU into
        `causal_conv1d_fn(..., activation='silu')` on CUDA (or applies `_silu` after
        trimming to L in the fallback path)."""
        c = self.conv
        if _CAUSAL_CONV1D is not None and x_main.device.type == "cuda" and 2 <= self.config.d_conv <= 4:
            # causal_conv1d_fn: (B, C, L) x (C, K) -> (B, C, L), no extra padding needed.
            # Our weight is (d_inner, 1, K) in torch Conv1d format; squeeze the group dim.
            w = c.weight.to(cd).squeeze(1)             # (d_inner, K)
            y = _call_causal_conv1d(
                x_main.transpose(1, 2).to(cd),
                w,
                c.bias.to(cd),
                activation=("silu" if fused_silu else None),
            )
            return y.transpose(1, 2)
        y = F.conv1d(x_main.transpose(1, 2).to(cd), c.weight.to(cd), c.bias.to(cd),
                     c.stride, c.padding, c.dilation, c.groups)
        y = y.transpose(1, 2)
        if fused_silu:
            return _silu(y[:, :x_main.shape[1]])
        return y

    def _conv_seq_seg(self, x_main: Array, cd, seg: Array, *, fused_silu: bool = False) -> Array:
        """Boundary-aware causal depthwise conv (#68, #617) — torch port. Taps reaching into a
        previous document are zeroed, so the conv window can't bleed across a packed
        boundary (the conv is part of the per-doc recurrent state). `seg` is (B, L).
        Returns length L, matching the full conv exactly within a single document."""
        c = self.conv
        K = self.config.d_conv
        if (
            _CAUSAL_CONV1D is not None
            and _causal_conv1d_supports_seq_idx()
            and x_main.device.type == "cuda"
            and 2 <= K <= 4
        ):
            _, _, seq_idx = _build_varlen_metadata(seg)
            w = c.weight.to(cd).squeeze(1)
            y = _call_causal_conv1d(
                x_main.transpose(1, 2).to(cd),
                w,
                c.bias.to(cd),
                activation=("silu" if fused_silu else None),
                seq_idx=seq_idx,
            )
            return y.transpose(1, 2)
        B_, L, _ = x_main.shape
        x = x_main.to(cd)
        w = c.weight.to(cd)                         # (d_inner, 1, K) torch Conv1d layout
        acc = None
        for k in range(K):
            shift = K - 1 - k                       # how far this tap reaches into the past
            wk = w[:, 0, k]                          # (d_inner,)
            if shift == 0:
                xs = x
            elif shift >= L:
                continue                            # tap reaches entirely before the start
            else:
                xs = F.pad(x[:, :L - shift], (0, 0, shift, 0))   # x[t-shift]
                same = seg[:, shift:] == seg[:, :-shift]         # (B, L-shift)
                valid = F.pad(same, (shift, 0)).to(cd)           # 0 across boundary
                xs = xs * valid[..., None]
            term = xs * wk
            acc = term if acc is None else acc + term
        if acc is None:                             # K > L: all taps reach before the start
            acc = torch.zeros((B_, L, x.shape[-1]), dtype=cd, device=x.device)
        out = acc + c.bias.to(cd)
        return _silu(out) if fused_silu else out

    def forward(self, x: Array, seg_ids: Array = None, *, return_delta: bool = False) -> Array:
        L = x.shape[1]
        cd = _DTYPES[self.config.precision]
        xn = self.norm(x)
        x_main, z = torch.chunk(_linear(self.in_proj, xn, cd), 2, dim=-1)   # (B,L,di) each
        # Causal depthwise conv: pad both sides (d_conv-1), keep the first L outputs. With
        # seg_ids the conv is boundary-aware so its window can't cross a packed doc boundary.
        if seg_ids is None:
            xc = self._conv_seq(x_main, cd, fused_silu=True)[:, :L]
        else:
            xc = self._conv_seq_seg(x_main, cd, seg_ids, fused_silu=True)
        if _is_cuda_tensor(xc) and _fused_scan() is not None and _fla_mamba2_scan() is None:
            y = self.ssm.parallel(xc, seg_ids, z=z)
        else:
            y = self.ssm.parallel(xc, seg_ids)
            y = y * _silu(z)
        delta = _linear(self.out_proj, y, cd)
        return delta if return_delta else (x + delta)

    forward_seq = forward

    def forward_delta(self, x: Array, seg_ids: Array = None) -> Array:
        return self.forward(x, seg_ids, return_delta=True)

    def forward_prefill(self, x: Array, seg_ids: Array = None, *,
                        state: Optional[State] = None, return_delta: bool = False) -> Tuple[Array, State]:
        """`forward_seq` plus the (conv_state, ssm_state) pair `step` would have left (#165, #555)
        — torch port of `mlx_backend.MambaBlock.forward_prefill`."""
        L = x.shape[1]
        cd = _DTYPES[self.config.precision]
        xn = self.norm(x)
        x_main, z = torch.chunk(_linear(self.in_proj, xn, cd), 2, dim=-1)   # (B,L,di) each
        if state is not None:
            conv_state, ssm_state = state
            k = self.config.d_conv
            if k > 1:
                x_ext = torch.cat([conv_state.to(cd), x_main.to(cd)], dim=1)
                c = self.conv
                xc_raw = F.conv1d(
                    x_ext.transpose(1, 2), c.weight.to(cd), c.bias.to(cd),
                    c.stride, 0, c.dilation, c.groups
                ).transpose(1, 2)
                new_conv = _f32(x_ext[:, -(k - 1):])
            else:
                xc_raw = self._conv_seq(x_main, cd)[:, :L]
                new_conv = _conv_window(x_main, k)
            xc = _silu(xc_raw)
            y, new_ssm = self.ssm.parallel(xc, seg_ids, return_state=True, initial_state=ssm_state)
        else:
            xc = _silu(self._conv_seq(x_main, cd)[:, :L])
            y, new_ssm = self.ssm.parallel(xc, seg_ids, return_state=True)
            new_conv = _conv_window(x_main, self.config.d_conv)
        y = y * _silu(z)
        delta = _linear(self.out_proj, y, cd)
        out = delta if return_delta else (x + delta)
        return out, (new_conv, new_ssm)

    def mixing_matrix(self, x: Array) -> Array:
        """This block's head-split SSM mixing matrix (B, H, L, L), for distillation
        `mixing-match` (#100). Runs the block front-end (norm -> in_proj main -> causal conv
        -> SiLU) then materializes the SSM matrix on that input. Torch port of
        `mlx_backend.MambaBlock.mixing_matrix`."""
        L = x.shape[1]
        cd = _DTYPES[self.config.precision]
        xn = self.norm(x)
        x_main, _ = torch.chunk(_linear(self.in_proj, xn, cd), 2, dim=-1)
        xc = _silu(self._conv_seq(x_main, cd)[:, :L])
        return self.ssm.mixing_matrix(xc)

    def step(self, x: Array, state: State, *, return_delta: bool = False) -> Tuple[Array, State]:
        conv_state, ssm_state = state                        # (B,k-1,di), (B,H,P,N)
        cd = _DTYPES[self.config.precision]
        xn = self.norm(x)
        x_main, z = torch.chunk(_linear(self.in_proj, xn, cd), 2, dim=-1)   # (B,di) each
        window = torch.cat([conv_state, x_main[:, None, :]], dim=1)         # (B,k,di)
        # depthwise conv at this timestep: sum over kernel positions (in cd to match
        # forward_seq; cast no-ops for fp32). torch conv weight is (di, 1, k).
        wk = self.conv.weight[:, 0, :].t()                   # (k, di)
        conv_out = (torch.sum(window.to(cd) * wk.to(cd)[None], dim=1)
                    + self.conv.bias.to(cd))                 # (B, di)
        xc = _silu(conv_out)
        y, new_ssm = self.ssm.recurrence(xc, ssm_state)
        y = y * _silu(z)
        delta = _linear(self.out_proj, y, cd)
        out = delta if return_delta else (x + delta)
        return out, (window[:, 1:], new_ssm)


# --------------------------------------------------------------------------- #
# Hybrid attention (#67): causal MHA with RoPE — torch port of the MLX block.
# --------------------------------------------------------------------------- #
_ROPE_RANGE_CACHE: dict[tuple[int, int, float, str], Tuple[Array, Array]] = {}
_ROPE_RANGE_CACHE_MAX = 64


def _rope_cos_sin(positions: Array, head_dim: int, base: float = 10000.0) -> Tuple[Array, Array]:
    """RoPE cos/sin for absolute `positions` (fp32). Computed on the fly (no buffer),
    so the parameter set matches MLX exactly. Returns (T, head_dim) each."""
    half = head_dim // 2
    device = positions.device
    inv_freq = torch.exp(-math.log(float(base))
                         * torch.arange(0, half, dtype=torch.float32, device=device) / half)
    ang = positions.to(torch.float32)[:, None] * inv_freq[None, :]    # (T, half)
    cos = torch.cat([torch.cos(ang), torch.cos(ang)], dim=-1)         # (T, head_dim)
    sin = torch.cat([torch.sin(ang), torch.sin(ang)], dim=-1)
    return cos, sin


def _rope_cos_sin_range(
    length: int, head_dim: int, device: torch.device, base: float = 10000.0
) -> Tuple[Array, Array]:
    """Cached RoPE (cos, sin) for `positions = 0..length-1` (fp32, no nn.Module buffer)."""
    if torch.compiler.is_compiling() or (
        device.type == "cuda" and torch.cuda.is_current_stream_capturing()
    ):
        return _rope_cos_sin(torch.arange(length, device=device), head_dim, base=base)
    key = (int(length), int(head_dim), float(base), str(device))
    cached = _ROPE_RANGE_CACHE.get(key)
    if cached is not None:
        return cached
    with torch.inference_mode(False), torch.no_grad():
        val = _rope_cos_sin(torch.arange(length, device=device), head_dim, base=base)
    if len(_ROPE_RANGE_CACHE) >= _ROPE_RANGE_CACHE_MAX:
        _ROPE_RANGE_CACHE.clear()
    _ROPE_RANGE_CACHE[key] = val
    return val


def _rotate_half(x: Array) -> Array:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def _apply_rope(x: Array, cos: Array, sin: Array) -> Array:
    # x: (B, H, T, Dh); cos/sin: (T, Dh) -> broadcast over (B, H).
    return x * cos[None, None] + _rotate_half(x) * sin[None, None]


# --------------------------------------------------------------------------- #
# Phase-Rotated Trapezoidal GDN-2 (#464, Option C): decoupled erase/write
# delta-rule recurrent mixer with chunkwise WY parallel scan (+ lazy FLA #531).
# --------------------------------------------------------------------------- #


def _invert_unit_lower_tri(M: Array) -> Array:
    """Exact inverse of (I + M) for strictly lower-triangular M (..., Q, Q) in fp32.

    Torch mirror of `mlx_backend._invert_unit_lower_tri` using block-recursive
    Schur complement in O(log Q) batched matmuls with O(1)-bounded intermediates.
    """
    Q = M.shape[-1]
    if Q == 1:
        return torch.ones_like(M)
    P = 1 << (Q - 1).bit_length()
    if P != Q:
        M_pad = F.pad(M, (0, P - Q, 0, P - Q))
    else:
        M_pad = M
    batch_shape = M_pad.shape[:-2]
    T_blk = torch.ones(batch_shape + (P, 1, 1), dtype=M.dtype, device=M.device)
    s = 1
    while s < P:
        nb = P // (2 * s)
        T_pairs = T_blk.reshape(batch_shape + (nb, 2, s, s))
        T11 = T_pairs[..., 0, :, :]
        T22 = T_pairs[..., 1, :, :]
        M21 = torch.stack(
            [M_pad[..., (2 * i + 1) * s : (2 * i + 2) * s, (2 * i) * s : (2 * i + 1) * s]
             for i in range(nb)],
            dim=-3,
        )
        T21 = -torch.matmul(torch.matmul(T22, M21), T11)
        zeros = torch.zeros_like(T11)
        top = torch.cat([T11, zeros], dim=-1)
        bot = torch.cat([T21, T22], dim=-1)
        T_blk = torch.cat([top, bot], dim=-2)
        s *= 2
    return T_blk[..., 0, :Q, :Q]


def _gdn2_rope_cos_sin_batched(positions: Array, head_dim: int) -> Tuple[Array, Array]:
    """RoPE cos/sin for batched positions `(B, L)` or `(B,)` in fp32."""
    half = head_dim // 2
    inv_freq = torch.exp(
        -math.log(10000.0)
        * torch.arange(0, half, dtype=torch.float32, device=positions.device)
        / half
    )
    ang = positions.to(torch.float32)[..., None] * inv_freq
    cos = torch.cat([torch.cos(ang), torch.cos(ang)], dim=-1)
    sin = torch.cat([torch.sin(ang), torch.sin(ang)], dim=-1)
    return cos, sin


def _safe_l2_norm(x: Array, eps: float = 1e-6) -> Array:
    """Overflow-safe L2 normalization along the last dimension (#484).

    Rescales by a detached `scale = max(max(|x|), 1.0)` so normal-range inputs
    (`max(|x|) <= 1.0`) remain bit-identical to `x / sqrt(sum(x^2) + eps)` while
    extreme magnitudes (`|x| > 1.84e19`) avoid fp32 `x * x` overflow and keep
    exact finite gradients.
    """
    scale = torch.clamp(torch.amax(torch.abs(x), dim=-1, keepdim=True), min=1.0).detach()
    xs = x / scale
    eps_scaled = (eps / scale) / scale
    return xs / torch.sqrt(torch.sum(xs * xs, dim=-1, keepdim=True) + eps_scaled)


class GDN2Block(nn.Module):
    """Phase-Rotated Trapezoidal Gated DeltaNet-2 recurrent block (#464, Option C).

    Torch mirror of `mlx_backend.GDN2Block` with identical submodule names and
    portable weight layout so MLX<->CUDA weights round-trip cleanly.
    """

    def __init__(self, config: MambaConfig):
        super().__init__()
        self.config = config
        self.n_heads = config.gdn_n_heads_resolved
        self.head_dim = config.gdn_head_dim
        self.d_gdn = config.gdn_d_inner
        self.conv_width = config.gdn_conv_width
        self.use_rope = config.gdn_use_rope_phase
        self.use_trapezoidal = config.gdn_use_trapezoidal

        self.norm = RMSNorm(config.d_model)
        self.qkv_proj = nn.Linear(config.d_model, 3 * self.d_gdn, bias=False)
        self.g_proj = nn.Linear(config.d_model, self.d_gdn, bias=False)
        self.alpha_proj = nn.Linear(config.d_model, self.n_heads, bias=True)
        self.b_proj = nn.Linear(config.d_model, self.n_heads, bias=True)
        self.w_proj = nn.Linear(config.d_model, self.n_heads, bias=True)
        with torch.no_grad():
            self.alpha_proj.bias.fill_(2.0)
            self.b_proj.bias.zero_()
            self.w_proj.bias.zero_()
        if self.use_trapezoidal:
            self.gamma_proj = nn.Linear(config.d_model, self.n_heads, bias=True)
            with torch.no_grad():
                self.gamma_proj.bias.fill_(-2.0)

        self.conv = nn.Conv1d(
            3 * self.d_gdn,
            3 * self.d_gdn,
            self.conv_width,
            groups=3 * self.d_gdn,
            padding=self.conv_width - 1,
        )
        self.out_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(self.d_gdn, config.d_model, bias=False)

    def _conv_seq(self, qkv: Array, cd) -> Array:
        c = self.conv
        if (
            _CAUSAL_CONV1D is not None
            and qkv.device.type == "cuda"
            and self.conv_width in (2, 3, 4)
        ):
            w = c.weight.to(cd).squeeze(1)
            y = _call_causal_conv1d(qkv.transpose(1, 2).to(cd), w, c.bias.to(cd))
            return y.transpose(1, 2)
        y = F.conv1d(
            qkv.transpose(1, 2).to(cd),
            c.weight.to(cd),
            c.bias.to(cd),
            c.stride,
            c.padding,
            c.dilation,
            c.groups,
        )
        return y.transpose(1, 2)

    def _conv_seq_seg(self, qkv: Array, cd, seg: Array) -> Array:
        c = self.conv
        K = self.conv_width
        B_, L, _ = qkv.shape
        x = qkv.to(cd)
        w = c.weight.to(cd)                                  # (3*d_gdn, 1, K)
        acc = None
        for k in range(K):
            shift = K - 1 - k
            wk = w[:, 0, k]
            if shift == 0:
                xs = x
            elif shift >= L:
                continue
            else:
                xs = F.pad(x[:, : L - shift], (0, 0, shift, 0))
                same = seg[:, shift:] == seg[:, :-shift]
                valid = F.pad(same, (shift, 0)).to(cd)
                xs = xs * valid[..., None]
            term = xs * wk
            acc = term if acc is None else acc + term
        if acc is None:
            acc = torch.zeros((B_, L, x.shape[-1]), dtype=cd, device=x.device)
        return acc + c.bias.to(cd)

    def _chunkwise_scan(
        self,
        q: Array,
        k: Array,
        v_bar: Array,
        alpha: Array,
        b: Array,
        w: Array,
        seg: Array = None,
        *,
        return_state: bool = False,
        initial_state: Optional[Array] = None,
    ) -> Tuple[Array, Array]:
        """Chunkwise WY parallel GDN-2 scan in fp32 (with lazy FLA CUDA fast path #531)."""
        fla_fn = _fla_chunk_gdn() if _is_cuda_tensor(q) else None
        if fla_fn is not None and b.numel() > 0 and bool((b >= 1e-2).all().item()):
            params = _fn_params(fla_fn)
            use_varlen = seg is not None
            if (not use_varlen or "cu_seqlens" in params) and (
                initial_state is None or "initial_state" in params
            ):
                B_, L, H, D = q.shape
                g_log = torch.log(alpha.clamp(1e-6, 1.0))
                v_scaled = (w / b)[..., None] * v_bar
                fla_kwargs: Dict[str, Any] = {
                    "g": g_log,
                    "beta": b,
                    "scale": 1.0,
                    "output_final_state": return_state,
                }
                if initial_state is not None:
                    fla_kwargs["initial_state"] = _f32(initial_state)
                if "head_first" in params:
                    fla_kwargs["head_first"] = False
                if use_varlen:
                    cu_seqlens = _seg_ids_to_cu_seqlens(seg)
                    q_in = q.reshape(1, B_ * L, H, D)
                    k_in = k.reshape(1, B_ * L, H, D)
                    v_in = v_scaled.reshape(1, B_ * L, H, D)
                    fla_kwargs["g"] = g_log.reshape(1, B_ * L, H)
                    fla_kwargs["beta"] = b.reshape(1, B_ * L, H)
                    fla_kwargs["cu_seqlens"] = cu_seqlens
                else:
                    q_in, k_in, v_in = q, k, v_scaled
                y_fla, S_fla = fla_fn(q_in, k_in, v_in, **fla_kwargs)
                if use_varlen:
                    y_fla = y_fla.reshape(B_, L, H, D)
                if S_fla is None:
                    S_fla = torch.zeros(
                        (B_, self.n_heads, self.head_dim, self.head_dim),
                        dtype=torch.float32,
                        device=q.device,
                    )
                return y_fla.to(torch.float32), S_fla.to(torch.float32)

        B_, L, H, D = q.shape
        dev = q.device
        Q = self.config.chunk_size or 64
        if L < Q:
            Q = 1 << (L - 1).bit_length()
        rem = L % Q
        pad_len = (Q - rem) if rem else 0
        if pad_len:
            q = F.pad(q, (0, 0, 0, 0, 0, pad_len))
            k = F.pad(k, (0, 0, 0, 0, 0, pad_len))
            v_bar = F.pad(v_bar, (0, 0, 0, 0, 0, pad_len))
            alpha = torch.cat(
                [alpha, torch.ones((B_, pad_len, H), dtype=torch.float32, device=dev)], dim=1
            )
            b = F.pad(b, (0, 0, 0, pad_len))
            w = F.pad(w, (0, 0, 0, pad_len))
            if seg is not None:
                seg = torch.cat(
                    [seg, torch.full((B_, pad_len), -1, dtype=seg.dtype, device=dev)], dim=1
                )

        L_pad = L + pad_len
        n_chunks = L_pad // Q
        q_c = q.reshape(B_, n_chunks, Q, H, D).permute(0, 3, 1, 2, 4)
        k_c = k.reshape(B_, n_chunks, Q, H, D).permute(0, 3, 1, 2, 4)
        v_c = v_bar.reshape(B_, n_chunks, Q, H, D).permute(0, 3, 1, 2, 4)
        g_c = torch.log(alpha.clamp(1e-6, 1.0)).reshape(B_, n_chunks, Q, H).permute(0, 3, 1, 2)
        b_c = b.reshape(B_, n_chunks, Q, H).permute(0, 3, 1, 2)
        w_c = w.reshape(B_, n_chunks, Q, H).permute(0, 3, 1, 2)

        idx_q = torch.arange(Q, device=dev)
        tril_strict = idx_q[:, None] > idx_q[None, :]
        tril_inc = idx_q[:, None] >= idx_q[None, :]
        zero_f = torch.zeros((), dtype=torch.float32, device=dev)

        if seg is None:
            Gamma = torch.cumsum(g_c, dim=-1)
            decay_diff = Gamma[..., :, None] - Gamma[..., None, :]
            exp_diff_strict = torch.where(
                tril_strict, torch.exp(decay_diff.clamp(-60.0, 0.0)), zero_f
            )
            exp_diff_inc = torch.where(
                tril_inc, torch.exp(decay_diff.clamp(-60.0, 0.0)), zero_f
            )
            kk = torch.matmul(k_c, k_c.transpose(-1, -2))
            M = (b_c[..., :, None] * exp_diff_strict) * kk
            T = _invert_unit_lower_tri(M)
            exp_Gamma = torch.exp(Gamma)
            Uv_all = torch.matmul(T, w_c[..., :, None] * v_c)
            Wk_all = torch.matmul(T, (b_c * exp_Gamma)[..., :, None] * k_c)
            qk = torch.matmul(q_c, k_c.transpose(-1, -2))
            A_all = qk * exp_diff_inc
            end_decay = torch.exp((Gamma[..., -1:] - Gamma).clamp(-60.0, 0.0))
            k_end = k_c * end_decay[..., :, None]
            q_scaled = q_c * exp_Gamma[..., :, None]
            chunk_decay = torch.exp(Gamma[..., -1])

            S = (
                _f32(initial_state).clone()
                if initial_state is not None
                else torch.zeros((B_, H, D, D), dtype=torch.float32, device=dev)
            )
            ys = []
            for c_idx in range(n_chunks):
                U = Uv_all[:, :, c_idx] - torch.matmul(Wk_all[:, :, c_idx], S)
                y_c = torch.matmul(q_scaled[:, :, c_idx], S) + torch.matmul(A_all[:, :, c_idx], U)
                ys.append(y_c)
                S = (
                    chunk_decay[:, :, c_idx][..., None, None] * S
                    + torch.matmul(k_end[:, :, c_idx].transpose(-1, -2), U)
                )
            y_out = torch.stack(ys, dim=2)
        else:
            seg_c = seg.reshape(B_, n_chunks, Q)
            same_seg = seg_c[:, :, :, None] == seg_c[:, :, None, :]
            mask_strict = (same_seg & tril_strict)[:, None]
            mask_inc = (same_seg & tril_inc)[:, None]
            Gamma = torch.matmul(mask_inc.to(torch.float32), g_c[..., :, None])[..., 0]
            decay_diff = Gamma[..., :, None] - Gamma[..., None, :]
            exp_diff_strict = torch.where(
                mask_strict, torch.exp(decay_diff.clamp(-60.0, 0.0)), zero_f
            )
            exp_diff_inc = torch.where(
                mask_inc, torch.exp(decay_diff.clamp(-60.0, 0.0)), zero_f
            )
            kk = torch.matmul(k_c, k_c.transpose(-1, -2))
            M = (b_c[..., :, None] * exp_diff_strict) * kk
            T = _invert_unit_lower_tri(M)
            Uv_all = torch.matmul(T, w_c[..., :, None] * v_c)
            qk = torch.matmul(q_c, k_c.transpose(-1, -2))
            A_all = qk * exp_diff_inc
            end_same = (seg_c == seg_c[:, :, -1:])[:, None].to(torch.float32)
            end_decay = torch.exp((Gamma[..., -1:] - Gamma).clamp(-60.0, 0.0)) * end_same
            k_end = k_c * end_decay[..., :, None]

            S = torch.zeros((B_, H, D, D), dtype=torch.float32, device=dev)
            prev_last_seg = torch.full((B_,), -2, dtype=seg.dtype, device=dev)
            ys = []
            for c_idx in range(n_chunks):
                sc = seg_c[:, c_idx]
                cont = (sc == prev_last_seg[:, None])[:, None, :].to(torch.float32)
                exp_Gamma_in = torch.exp(Gamma[:, :, c_idx]) * cont
                Wk = torch.matmul(
                    T[:, :, c_idx],
                    (b_c[:, :, c_idx] * exp_Gamma_in)[..., :, None] * k_c[:, :, c_idx],
                )
                U = Uv_all[:, :, c_idx] - torch.matmul(Wk, S)
                y_c = (
                    torch.matmul(q_c[:, :, c_idx] * exp_Gamma_in[..., :, None], S)
                    + torch.matmul(A_all[:, :, c_idx], U)
                )
                ys.append(y_c)
                S = (
                    exp_Gamma_in[..., -1][..., None, None] * S
                    + torch.matmul(k_end[:, :, c_idx].transpose(-1, -2), U)
                )
                prev_last_seg = sc[:, -1]
            y_out = torch.stack(ys, dim=2)

        y_out = y_out.permute(0, 2, 3, 1, 4).reshape(B_, L_pad, H, D)[:, :L]
        return y_out, S

    def _run_seq(self, x: Array, seg_ids: Array = None, *, return_state: bool = False,
                 state: Optional[State] = None, return_delta: bool = False):
        if (return_state or state is not None) and seg_ids is not None:
            raise NotImplementedError("GDN2Block.forward_prefill does not support seg_ids")
        B_, L, _ = x.shape
        H, D = self.n_heads, self.head_dim
        cd = _DTYPES[self.config.precision]
        dev = x.device
        xn = self.norm(x)

        qkv_pre = _linear(self.qkv_proj, xn, cd)
        g_gate = _linear(self.g_proj, xn, cd)
        alpha = torch.sigmoid(_f32(_linear(self.alpha_proj, xn, cd)))
        b = 2.0 * torch.sigmoid(_f32(_linear(self.b_proj, xn, cd)))
        w = 2.0 * torch.sigmoid(_f32(_linear(self.w_proj, xn, cd)))
        gamma = (
            torch.sigmoid(_f32(_linear(self.gamma_proj, xn, cd))) if self.use_trapezoidal else None
        )

        if state is not None:
            conv_state_in, S_in, prev_v_in, pos_offset_in = state
            if self.conv_width > 1:
                qkv_ext = torch.cat([conv_state_in.to(cd), qkv_pre.to(cd)], dim=1)
                c = self.conv
                qkv_conv = F.conv1d(
                    qkv_ext.transpose(1, 2), c.weight.to(cd), c.bias.to(cd),
                    c.stride, 0, c.dilation, c.groups
                ).transpose(1, 2)
                new_conv_state = _f32(qkv_ext[:, -(self.conv_width - 1):])
            else:
                qkv_conv = self._conv_seq(qkv_pre, cd)[:, :L]
                new_conv_state = _conv_window(qkv_pre, self.conv_width)
        else:
            S_in = None
            prev_v_in = None
            pos_offset_in = None
            if seg_ids is None:
                qkv_conv = self._conv_seq(qkv_pre, cd)[:, :L]
            else:
                qkv_conv = self._conv_seq_seg(qkv_pre, cd, seg_ids)
            new_conv_state = _conv_window(qkv_pre, self.conv_width) if return_state else None
        qkv = _f32(_silu(qkv_conv))
        q, k, v = torch.chunk(qkv, 3, dim=-1)
        q = q.reshape(B_, L, H, D)
        k = k.reshape(B_, L, H, D)
        v = v.reshape(B_, L, H, D)

        q = _safe_l2_norm(q, eps=1e-6)
        k = _safe_l2_norm(k, eps=1e-6)

        if self.use_rope:
            idx = torch.arange(L, dtype=torch.int32, device=dev)[None, :].expand(B_, L)
            if pos_offset_in is not None:
                pos = pos_offset_in.to(torch.int32)[:, None] + idx
            elif seg_ids is None:
                pos = idx
            else:
                is_start = torch.cat(
                    [torch.ones((B_, 1), dtype=torch.bool, device=dev), seg_ids[:, 1:] != seg_ids[:, :-1]],
                    dim=1,
                )
                doc_start = torch.cummax(
                    torch.where(is_start, idx, torch.zeros_like(idx)), dim=1
                ).values
                pos = idx - doc_start
            cos, sin = _gdn2_rope_cos_sin_batched(pos, D)
            cos = cos[:, :, None, :]
            sin = sin[:, :, None, :]
            q = q * cos + _rotate_half(q) * sin
            k = k * cos + _rotate_half(k) * sin

        if self.use_trapezoidal:
            if prev_v_in is not None:
                v_prev = torch.cat([_f32(prev_v_in)[:, None], v[:, :-1]], dim=1)
            else:
                v_prev = F.pad(v[:, :-1], (0, 0, 0, 0, 1, 0))
                if seg_ids is not None:
                    same_prev = torch.cat(
                        [torch.zeros((B_, 1), dtype=torch.bool, device=dev), seg_ids[:, 1:] == seg_ids[:, :-1]],
                        dim=1,
                    )
                    v_prev = v_prev * same_prev[:, :, None, None].to(torch.float32)
            v_bar = (1.0 - gamma[..., None]) * v + gamma[..., None] * v_prev
        else:
            v_bar = v

        y, S_last = self._chunkwise_scan(
            q, k, v_bar, alpha, b, w, seg=seg_ids, return_state=return_state, initial_state=S_in
        )
        y = self.out_norm(y).reshape(B_, L, self.d_gdn)
        y = _cast(y, cd) * _silu(g_gate)
        delta = _linear(self.out_proj, y, cd)
        out = delta if return_delta else (x + delta)
        if not return_state:
            return out
        prev_v_state = (
            v[:, -1] if self.use_trapezoidal else torch.zeros((B_, 0), dtype=torch.float32, device=dev)
        )
        pos_state = (
            pos_offset_in.to(torch.int32) + L
            if pos_offset_in is not None
            else torch.full((B_,), L, dtype=torch.int32, device=dev)
        )
        return out, (new_conv_state, S_last, prev_v_state, pos_state)

    def forward(self, x: Array, seg_ids: Array = None, *, return_delta: bool = False) -> Array:
        return self._run_seq(x, seg_ids, return_state=False, return_delta=return_delta)

    forward_seq = forward

    def forward_delta(self, x: Array, seg_ids: Array = None) -> Array:
        return self._run_seq(x, seg_ids, return_state=False, return_delta=True)

    def forward_prefill(self, x: Array, seg_ids: Array = None, *,
                        state: Optional[State] = None, return_delta: bool = False) -> Tuple[Array, State]:
        return self._run_seq(x, seg_ids, return_state=True, state=state, return_delta=return_delta)

    def step(self, x: Array, state: State, *, reset_mask: Array = None, return_delta: bool = False) -> Tuple[Array, State]:
        conv_state, S_state, prev_v, pos_offset = state
        B_ = x.shape[0]
        H, D = self.n_heads, self.head_dim
        cd = _DTYPES[self.config.precision]

        if reset_mask is not None:
            rm = torch.as_tensor(reset_mask, dtype=torch.bool, device=x.device).reshape(B_)
            conv_state = torch.where(rm[:, None, None], torch.zeros_like(conv_state), conv_state)
            S_state = torch.where(rm[:, None, None, None], torch.zeros_like(S_state), S_state)
            if self.use_trapezoidal:
                prev_v = torch.where(rm[:, None, None], torch.zeros_like(prev_v), prev_v)
            pos_offset = torch.where(rm, torch.zeros_like(pos_offset), pos_offset)

        xn = self.norm(x)
        qkv_pre = _linear(self.qkv_proj, xn, cd)
        g_gate = _linear(self.g_proj, xn, cd)
        alpha = torch.sigmoid(_f32(_linear(self.alpha_proj, xn, cd)))
        b = 2.0 * torch.sigmoid(_f32(_linear(self.b_proj, xn, cd)))
        w = 2.0 * torch.sigmoid(_f32(_linear(self.w_proj, xn, cd)))
        gamma = (
            torch.sigmoid(_f32(_linear(self.gamma_proj, xn, cd))) if self.use_trapezoidal else None
        )

        window = torch.cat([conv_state, qkv_pre[:, None, :]], dim=1)
        wk = self.conv.weight[:, 0, :].t()                   # (K, 3*d_gdn)
        conv_out = torch.sum(window.to(cd) * wk.to(cd)[None], dim=1) + self.conv.bias.to(cd)
        qkv = _f32(_silu(conv_out))
        q, k, v = torch.chunk(qkv, 3, dim=-1)
        q = q.reshape(B_, H, D)
        k = k.reshape(B_, H, D)
        v = v.reshape(B_, H, D)

        q = _safe_l2_norm(q, eps=1e-6)
        k = _safe_l2_norm(k, eps=1e-6)

        if self.use_rope:
            cos, sin = _gdn2_rope_cos_sin_batched(pos_offset, D)
            cos = cos[:, None, :]
            sin = sin[:, None, :]
            q = q * cos + _rotate_half(q) * sin
            k = k * cos + _rotate_half(k) * sin

        if self.use_trapezoidal:
            v_bar = (1.0 - gamma[..., None]) * v + gamma[..., None] * prev_v
            new_prev_v = v
        else:
            v_bar = v
            new_prev_v = prev_v

        fla_rec = _fla_recurrent_gdn() if _is_cuda_tensor(q) else None
        if fla_rec is not None and b.numel() > 0 and bool((b >= 1e-2).all().item()):
            params = _fn_params(fla_rec)
            g_log = torch.log(alpha.clamp(1e-6, 1.0))
            v_scaled = (w / b)[..., None] * v_bar
            fla_kwargs: Dict[str, Any] = {
                "g": g_log[:, None, :],
                "beta": b[:, None, :],
                "scale": 1.0,
                "initial_state": _f32(S_state),
                "output_final_state": True,
            }
            if "head_first" in params:
                fla_kwargs["head_first"] = False
            y_fla, S_fla = fla_rec(
                q[:, None, :, :],
                k[:, None, :, :],
                v_scaled[:, None, :, :],
                **fla_kwargs,
            )
            y = y_fla[:, 0].to(torch.float32)
            S_new = S_fla.to(torch.float32)
        else:
            S_hat = alpha[..., None, None] * _f32(S_state)
            Sk = torch.sum(S_hat * k[..., :, None], dim=-2)
            u = w[..., None] * v_bar - b[..., None] * Sk
            S_new = S_hat + k[..., :, None] * u[..., None, :]
            y = torch.sum(S_new * q[..., :, None], dim=-2)

        y = self.out_norm(y).reshape(B_, self.d_gdn)
        y = _cast(y, cd) * _silu(g_gate)
        delta = _linear(self.out_proj, y, cd)
        out = delta if return_delta else (x + delta)
        return out, (window[:, 1:], S_new, new_prev_v, pos_offset + 1)


def _softmax_lastdim(scores: Array) -> Array:
    scores = scores - torch.amax(scores, dim=-1, keepdim=True)
    w = torch.exp(scores)
    return w / torch.sum(w, dim=-1, keepdim=True)


def _quantize_kv8(x: Array) -> Array:
    """Per-token per-head symmetric INT8 fake-quantization for KV8 cache (#462)."""
    x32 = _f32(x)
    absmax = x32.abs().amax(dim=-1, keepdim=True)
    scale = absmax.clamp(min=1e-7) / 127.0
    q = torch.round(x32 / scale).clamp(-127.0, 127.0)
    return q * scale


class AttentionBlock(nn.Module):
    """Pre-norm causal multi-head attention with RoPE (mirror of mlx_backend.AttentionBlock).

    Same `forward_seq` / `step` contract and the same submodule names/shapes
    (`norm`, `qkv_proj`, `o_proj`) so portable weights round-trip MLX<->torch. State is
    a (k_cache, v_cache) pair, each (B, H, T, Dh), grown one token per `step`."""

    def __init__(self, config: MambaConfig):
        super().__init__()
        self.config = config
        self.use_mla = bool(config.use_mla)
        self.H = config.n_attn_heads_resolved
        self.H_kv = config.n_kv_heads_resolved
        self.Dh = config.attn_head_dim
        self.n_rep = self.H // self.H_kv
        self.use_qk_norm = bool(config.attn_qk_norm)
        self.use_output_gate = bool(config.attn_output_gate)
        self.kv_cache_bits = config.kv_cache_bits
        self.rope_base = float(config.rope_base)
        d_attn = self.H * self.Dh
        d_kv = self.H_kv * self.Dh
        self.norm = RMSNorm(config.d_model)
        if self.use_mla:
            self.dc = config.mla_latent_dim_resolved
            self.dr = config.mla_rope_dim_resolved
            self.w_dkv = nn.Linear(config.d_model, self.dc, bias=False)
            self.w_uk = nn.Linear(self.dc, d_attn, bias=False)
            self.w_uv = nn.Linear(self.dc, d_attn, bias=False)
            self.w_kr = nn.Linear(config.d_model, self.dr, bias=False)
            self.q_proj = nn.Linear(config.d_model, d_attn, bias=False)
            self.q_rope_proj = nn.Linear(config.d_model, self.H * self.dr, bias=False)
        else:
            self.qkv_proj = nn.Linear(config.d_model, d_attn + 2 * d_kv, bias=False)
            if self.use_qk_norm:
                self.q_norm = RMSNorm(self.Dh)
                self.k_norm = RMSNorm(self.Dh)
        if self.use_output_gate:
            self.g_proj = nn.Linear(config.d_model, d_attn, bias=False)
        self.o_proj = nn.Linear(d_attn, config.d_model, bias=False)
        # Opt-in MuonClip QK-clip max pre-softmax logit tracking (#457, arXiv:2507.20534).
        # Off by default (when qk_clip_threshold is None) so inference/eval has zero overhead.
        self._track_qk_max: bool = config.qk_clip_threshold is not None
        self._qk_max_logits: Optional[torch.Tensor] = None

    def set_qk_clip_tracking(self, flag: bool) -> None:
        self._track_qk_max = bool(flag)
        if not self._track_qk_max:
            self._qk_max_logits = None

    def pop_qk_max_logits(self) -> Optional[torch.Tensor]:
        out = self._qk_max_logits
        self._qk_max_logits = None
        return out

    @_dynamo_disable
    @torch.no_grad()
    def _record_qk_max(self, q: Array, k: Array, scale: float,
                       seg_ids: Array = None, chunk_size: int = 1024) -> None:
        """Record per-head max pre-softmax causal attention logit without O(L^2) peak RAM."""
        L = q.shape[2]
        # Upcast fp16 to fp32 (avoids >65504 dot-product overflow before scaling);
        # pre-scale q before matmul so bf16/fp32 also stay well-conditioned.
        if q.dtype == torch.float16:
            q_f = q.detach().float() * scale
            k_f = k.detach().float()
        else:
            q_f = q.detach() * scale
            k_f = k.detach()
        head_max: Optional[torch.Tensor] = None
        for start in range(0, L, chunk_size):
            end = min(L, start + chunk_size)
            q_c = q_f[:, :, start:end, :]                            # (B, H, C, D)
            k_c = k_f[:, :, :end, :]                                 # (B, H, end, D)
            scores = torch.matmul(q_c, k_c.transpose(-1, -2))        # (B, H, C, end)
            qi = torch.arange(start, end, device=q.device)[:, None]
            kj = torch.arange(0, end, device=q.device)[None, :]
            allow = kj <= qi                                         # (C, end)
            if seg_ids is not None:
                same = seg_ids[:, start:end, None] == seg_ids[:, None, :end]  # (B, C, end)
                allow = allow[None, :, :] & same
                scores = scores.masked_fill(~allow[:, None, :, :], float("-inf"))
            else:
                scores = scores.masked_fill(~allow[None, None, :, :], float("-inf"))
            c_max = scores.amax(dim=(0, 2, 3)).float()               # (H,)
            head_max = c_max if head_max is None else torch.maximum(head_max, c_max)
        if head_max is not None:
            if self._qk_max_logits is None:
                self._qk_max_logits = head_max
            else:
                self._qk_max_logits = torch.maximum(self._qk_max_logits, head_max)

    @property
    def W_DKV(self):
        return self.w_dkv

    @property
    def W_UK(self):
        return self.w_uk

    @property
    def W_UV(self):
        return self.w_uv

    @property
    def W_KR(self):
        return self.w_kr

    @property
    def w_q(self):
        return self.q_proj

    @property
    def W_Q(self):
        return self.q_proj

    @property
    def w_qr(self):
        return self.q_rope_proj

    @property
    def W_QR(self):
        return self.q_rope_proj

    def _qkv(self, xn: Array, cd):
        B = xn.shape[0]
        T = xn.shape[1] if xn.dim() == 3 else 1
        qkv = _linear(self.qkv_proj, xn, cd)                 # (B,[T,]d_attn + 2*d_kv)
        d_attn = self.H * self.Dh
        d_kv = self.H_kv * self.Dh
        q = qkv[..., :d_attn]
        k = qkv[..., d_attn:d_attn + d_kv]
        v = qkv[..., d_attn + d_kv:]
        q = _f32(q).reshape(B, T, self.H, self.Dh).permute(0, 2, 1, 3)
        k = _f32(k).reshape(B, T, self.H_kv, self.Dh).permute(0, 2, 1, 3)
        v = _f32(v).reshape(B, T, self.H_kv, self.Dh).permute(0, 2, 1, 3)
        if self.use_qk_norm:
            q = _f32(self.q_norm(q))
            k = _f32(self.k_norm(k))
        return q, k, v

    def _apply_output_gate(self, out: Array, xn: Array, cd) -> Array:
        if not self.use_output_gate:
            return out
        gate = _f32(_linear(self.g_proj, xn, cd))
        return _f32(out) * torch.sigmoid(gate)

    def _forward_mla(self, x: Array, seg_ids: Array = None, *, return_delta: bool = False) -> Array:
        cd = _DTYPES[self.config.precision]
        B, L, _ = x.shape
        xn = self.norm(x)
        qc = _linear(self.q_proj, xn, cd)
        qc = _f32(qc).reshape(B, L, self.H, self.Dh).permute(0, 2, 1, 3)
        qr = _linear(self.q_rope_proj, xn, cd)
        qr = _f32(qr).reshape(B, L, self.H, self.dr).permute(0, 2, 1, 3)
        cos, sin = _rope_cos_sin_range(L, self.dr, x.device, base=self.rope_base)
        qr = _apply_rope(qr, cos, sin)

        c_kv = _linear(self.w_dkv, xn, cd)
        if self.kv_cache_bits == 8:
            c_kv = _cast(_quantize_kv8(c_kv), cd)
        kc = _linear(self.w_uk, c_kv, cd)
        kc = _f32(kc).reshape(B, L, self.H, self.Dh).permute(0, 2, 1, 3)
        v = _linear(self.w_uv, c_kv, cd)
        v = _f32(v).reshape(B, L, self.H, self.Dh).permute(0, 2, 1, 3)

        kr = _linear(self.w_kr, xn, cd)
        kr = _f32(kr).reshape(B, 1, L, self.dr)
        kr = _apply_rope(kr, cos, sin)
        if self.kv_cache_bits == 8:
            kr = _quantize_kv8(kr)

        q_full = torch.cat([qc, qr], dim=-1).to(cd)
        k_full = torch.cat([kc, kr.expand(-1, self.H, -1, -1)], dim=-1).to(cd)
        v = v.to(cd)
        scale = 1.0 / math.sqrt(self.Dh + self.dr)
        if self._track_qk_max and self.training:
            self._record_qk_max(q_full, k_full, scale, seg_ids=seg_ids)

        if seg_ids is None:
            out = F.scaled_dot_product_attention(q_full, k_full, v, is_causal=True, scale=scale)
        else:
            causal = torch.tril(torch.ones((L, L), dtype=torch.bool, device=x.device))
            same = seg_ids[:, :, None] == seg_ids[:, None, :]
            allow = causal[None] & same
            out = F.scaled_dot_product_attention(
                q_full, k_full, v, attn_mask=allow[:, None], scale=scale)
        out = out.permute(0, 2, 1, 3).reshape(B, L, self.H * self.Dh)
        out = self._apply_output_gate(out, xn, cd)
        delta = _linear(self.o_proj, _cast(out, cd), cd)
        return delta if return_delta else (x + delta)

    def _forward_prefill_mla(self, x: Array, seg_ids: Array = None, *,
                             state: Optional[State] = None, return_delta: bool = False) -> Tuple[Array, State]:
        cd = _DTYPES[self.config.precision]
        B, L, _ = x.shape
        t0 = 0
        c_kv_prev = k_r_prev = None
        if state is not None:
            c_kv_prev, k_r_prev = state
            t0 = int(c_kv_prev.shape[2])
        xn = self.norm(x)
        qc = _linear(self.q_proj, xn, cd)
        qc = _f32(qc).reshape(B, L, self.H, self.Dh).permute(0, 2, 1, 3)
        qr = _linear(self.q_rope_proj, xn, cd)
        qr = _f32(qr).reshape(B, L, self.H, self.dr).permute(0, 2, 1, 3)
        cos, sin = _rope_cos_sin(torch.arange(t0, t0 + L, device=x.device), self.dr, base=self.rope_base)
        qr = _apply_rope(qr, cos, sin)

        c_kv = _linear(self.w_dkv, xn, cd)
        if self.kv_cache_bits == 8:
            c_kv = _cast(_quantize_kv8(c_kv), cd)
        c_kv_f32 = _f32(c_kv).reshape(B, 1, L, self.dc)

        kr = _linear(self.w_kr, xn, cd)
        kr = _f32(kr).reshape(B, 1, L, self.dr)
        kr = _apply_rope(kr, cos, sin)
        if self.kv_cache_bits == 8:
            kr = _quantize_kv8(kr)

        if c_kv_prev is not None:
            c_kv_cache = torch.cat([c_kv_prev, c_kv_f32], dim=2)
            k_r_cache = torch.cat([k_r_prev, kr], dim=2)
        else:
            c_kv_cache = c_kv_f32
            k_r_cache = kr

        total_len = t0 + L
        c_kv_flat = c_kv_cache.reshape(B, total_len, self.dc)
        kc = _linear(self.w_uk, c_kv_flat, cd)
        kc = _f32(kc).reshape(B, total_len, self.H, self.Dh).permute(0, 2, 1, 3)
        v = _linear(self.w_uv, c_kv_flat, cd)
        v = _f32(v).reshape(B, total_len, self.H, self.Dh).permute(0, 2, 1, 3)

        q_full = torch.cat([qc, qr], dim=-1).to(cd)
        k_full = torch.cat([kc, k_r_cache.expand(-1, self.H, -1, -1)], dim=-1).to(cd)
        scale = 1.0 / math.sqrt(self.Dh + self.dr)
        if t0 == 0:
            out = F.scaled_dot_product_attention(
                q_full, k_full, v.to(cd), is_causal=True, scale=scale)
        else:
            qi = torch.arange(L, device=x.device)[:, None]
            kj = torch.arange(total_len, device=x.device)[None, :]
            allow = kj <= (t0 + qi)
            out = F.scaled_dot_product_attention(
                q_full, k_full, v.to(cd), attn_mask=allow[None, None], scale=scale)
        out = out.permute(0, 2, 1, 3).reshape(B, L, self.H * self.Dh)
        out = self._apply_output_gate(out, xn, cd)
        delta = _linear(self.o_proj, _cast(out, cd), cd)
        return (delta if return_delta else (x + delta)), (c_kv_cache, k_r_cache)

    def _step_mla(self, x: Array, state: State, *, return_delta: bool = False) -> Tuple[Array, State]:
        cd = _DTYPES[self.config.precision]
        c_kv_cache, k_r_cache = state
        t = c_kv_cache.shape[2]
        B = x.shape[0]
        xn = self.norm(x)

        qc = _linear(self.q_proj, xn, cd)
        qc = _f32(qc).reshape(B, 1, self.H, self.Dh).permute(0, 2, 1, 3)
        qr = _linear(self.q_rope_proj, xn, cd)
        qr = _f32(qr).reshape(B, 1, self.H, self.dr).permute(0, 2, 1, 3)
        cos, sin = _rope_cos_sin(torch.arange(t, t + 1, device=x.device), self.dr, base=self.rope_base)
        qr = _apply_rope(qr, cos, sin)

        c_t = _linear(self.w_dkv, xn, cd)
        if self.kv_cache_bits == 8:
            c_t = _cast(_quantize_kv8(c_t), cd)
        c_t_f32 = _f32(c_t).reshape(B, 1, 1, self.dc)
        kr_t = _linear(self.w_kr, xn, cd)
        kr_t_f32 = _f32(kr_t).reshape(B, 1, 1, self.dr)
        kr_t_f32 = _apply_rope(kr_t_f32, cos, sin)
        if self.kv_cache_bits == 8:
            kr_t_f32 = _quantize_kv8(kr_t_f32)

        c_kv_cache = torch.cat([c_kv_cache, c_t_f32], dim=2)
        k_r_cache = torch.cat([k_r_cache, kr_t_f32], dim=2)

        c_kv_flat = c_kv_cache.reshape(B, t + 1, self.dc)
        kc = _linear(self.w_uk, c_kv_flat, cd)
        kc = _f32(kc).reshape(B, t + 1, self.H, self.Dh).permute(0, 2, 1, 3)
        v = _linear(self.w_uv, c_kv_flat, cd)
        v = _f32(v).reshape(B, t + 1, self.H, self.Dh).permute(0, 2, 1, 3)

        scale = 1.0 / math.sqrt(self.Dh + self.dr)
        scores_c = qc @ kc.transpose(-1, -2)
        scores_r = qr @ k_r_cache.transpose(-1, -2)
        scores = (scores_c + scores_r) * scale

        out = _softmax_lastdim(scores) @ v
        out = out.permute(0, 2, 1, 3).reshape(B, self.H * self.Dh)
        out = self._apply_output_gate(out, xn, cd)
        delta = _linear(self.o_proj, _cast(out, cd), cd)
        return (delta if return_delta else (x + delta)), (c_kv_cache, k_r_cache)

    def forward(self, x: Array, seg_ids: Array = None, *, return_delta: bool = False) -> Array:
        if self.use_mla:
            return self._forward_mla(x, seg_ids, return_delta=return_delta)
        cd = _DTYPES[self.config.precision]
        L = x.shape[1]
        xn = self.norm(x)
        q, k, v = self._qkv(xn, cd)                          # q:(B,H,L,Dh), k/v:(B,H_kv,L,Dh) fp32
        cos, sin = _rope_cos_sin_range(L, self.Dh, x.device, base=self.rope_base)
        q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
        if self.kv_cache_bits == 8:
            k, v = _quantize_kv8(k), _quantize_kv8(v)
        # SDPA (#144): fuses QKᵀ/softmax/AV and never materializes the (B,H,L,L) score
        # tensor — the O(L²) memory hot spot at seq 8192. Use native `enable_gqa=True`
        # on `seg_ids is None` when `n_rep > 1` to avoid materializing duplicated KV heads.
        q_cd, k_cd, v_cd = q.to(cd), k.to(cd), v.to(cd)
        scale = 1.0 / math.sqrt(self.Dh)
        if seg_ids is None:
            if self._track_qk_max and getattr(self, "_track_qk_max_now", True) and self.training:
                k_max = k_cd.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k_cd
                self._record_qk_max(q_cd, k_max, scale, seg_ids=None)
            fa3 = (
                _flash_attn_3_fn()
                if (
                    q_cd.device.type == "cuda"
                    and q_cd.dtype in (torch.float16, torch.bfloat16)
                    and torch.cuda.get_device_capability(q_cd.device)[0] >= 9
                )
                else None
            )
            if fa3 is not None:
                fa3_out = fa3(
                    q_cd.transpose(1, 2),
                    k_cd.transpose(1, 2),
                    v_cd.transpose(1, 2),
                    softmax_scale=scale,
                    causal=True,
                )
                out = (fa3_out[0] if isinstance(fa3_out, tuple) else fa3_out).transpose(1, 2)
            elif self.n_rep > 1:
                out = F.scaled_dot_product_attention(
                    q_cd, k_cd, v_cd, is_causal=True, scale=scale, enable_gqa=True,
                )
            else:
                out = F.scaled_dot_product_attention(
                    q_cd, k_cd, v_cd, is_causal=True, scale=scale,
                )
        else:
            out = _varlen_attention_cuda(
                q_cd, k_cd, v_cd, seg_ids, scale=scale, n_rep=self.n_rep
            )
            if self._track_qk_max and getattr(self, "_track_qk_max_now", True) and self.training:
                k_max = k_cd.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k_cd
                self._record_qk_max(q_cd, k_max, scale, seg_ids=seg_ids)
            if out is None:
                k_attn = k_cd.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k_cd
                v_attn = v_cd.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v_cd
                # Block-diagonal: a token only attends within its own document (#68). Exact for
                # arbitrary boundaries (attention needs no chunk-alignment, unlike the SSM scan).
                # The causal diagonal keeps each row's self-key, so no row is fully masked (no NaN).
                causal = torch.tril(torch.ones((L, L), dtype=torch.bool, device=x.device))
                same = seg_ids[:, :, None] == seg_ids[:, None, :]        # (B,L,L)
                allow = causal[None] & same                             # (B,L,L)
                out = F.scaled_dot_product_attention(
                    q_cd, k_attn, v_attn, attn_mask=allow[:, None], scale=scale)  # (B,H,L,Dh)
        out = out.permute(0, 2, 1, 3).reshape(x.shape[0], L, self.H * self.Dh)
        out = self._apply_output_gate(out, xn, cd)
        delta = _linear(self.o_proj, _cast(out, cd), cd)
        return delta if return_delta else (x + delta)

    forward_seq = forward

    def forward_delta(self, x: Array, seg_ids: Array = None) -> Array:
        return self.forward(x, seg_ids, return_delta=True)

    def forward_prefill(self, x: Array, seg_ids: Array = None, *,
                        state: Optional[State] = None, return_delta: bool = False) -> Tuple[Array, State]:
        """`forward_seq` plus the (k_cache, v_cache) pair `step` would have built (#165, #555).

        `k` is captured POST-QK-Norm and POST-RoPE but BEFORE head repetition and the
        `to(cd)` SDPA cast, and `v` likewise, so both stay fp32 (B, H_kv, L, Dh) — the
        exact shape and dtype `step` keeps its caches in. When `state` is provided, RoPE
        positions start at `t0 = k_cache.shape[2]` and new K/V are concatenated onto the
        prior cache with an explicit `(L, t0 + L)` causal offset mask."""
        if self.use_mla:
            return self._forward_prefill_mla(x, seg_ids, state=state, return_delta=return_delta)
        cd = _DTYPES[self.config.precision]
        L = x.shape[1]
        t0 = 0
        k_prev = v_prev = None
        if state is not None:
            k_prev, v_prev = state
            t0 = int(k_prev.shape[2])
        xn = self.norm(x)
        q, k, v = self._qkv(xn, cd)                          # q:(B,H,L,Dh), k/v:(B,H_kv,L,Dh) fp32
        cos, sin = _rope_cos_sin(torch.arange(t0, t0 + L, device=x.device), self.Dh, base=self.rope_base)
        q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
        if self.kv_cache_bits == 8:
            k, v = _quantize_kv8(k), _quantize_kv8(v)
        if k_prev is not None:
            k_cache = torch.cat([k_prev, k], dim=2)
            v_cache = torch.cat([v_prev, v], dim=2)
        else:
            k_cache, v_cache = k, v                          # fp32 caches, pre-repeat & pre-cast
        k_attn = k_cache.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k_cache
        v_attn = v_cache.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v_cache
        if t0 == 0:
            out = F.scaled_dot_product_attention(
                q.to(cd), k_attn.to(cd), v_attn.to(cd), is_causal=True, scale=1.0 / math.sqrt(self.Dh))
        else:
            qi = torch.arange(L, device=x.device)[:, None]
            kj = torch.arange(t0 + L, device=x.device)[None, :]
            allow = kj <= (t0 + qi)
            out = F.scaled_dot_product_attention(
                q.to(cd), k_attn.to(cd), v_attn.to(cd), attn_mask=allow[None, None],
                scale=1.0 / math.sqrt(self.Dh))
        out = out.permute(0, 2, 1, 3).reshape(x.shape[0], L, self.H * self.Dh)
        out = self._apply_output_gate(out, xn, cd)
        delta = _linear(self.o_proj, _cast(out, cd), cd)
        return (delta if return_delta else (x + delta)), (k_cache, v_cache)

    def step(self, x: Array, state: State, *, return_delta: bool = False) -> Tuple[Array, State]:
        if self.use_mla:
            return self._step_mla(x, state, return_delta=return_delta)
        cd = _DTYPES[self.config.precision]
        k_cache, v_cache = state                             # (B,H_kv,T,Dh) each, fp32
        t = k_cache.shape[2]                                 # absolute position
        xn = self.norm(x)                                    # x: (B, d_model)
        q, k, v = self._qkv(xn, cd)                          # q:(B,H,1,Dh), k/v:(B,H_kv,1,Dh) fp32
        cos, sin = _rope_cos_sin(torch.arange(t, t + 1, device=x.device), self.Dh, base=self.rope_base)
        q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
        if self.kv_cache_bits == 8:
            k, v = _quantize_kv8(k), _quantize_kv8(v)
        k_cache = torch.cat([k_cache, k], dim=2)             # (B,H_kv,t+1,Dh)
        v_cache = torch.cat([v_cache, v], dim=2)
        k_attn = k_cache.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k_cache
        v_attn = v_cache.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v_cache
        scores = (q @ k_attn.transpose(-1, -2)) / math.sqrt(self.Dh)   # (B,H,1,t+1)
        out = _softmax_lastdim(scores) @ v_attn              # (B,H,1,Dh)
        out = out.permute(0, 2, 1, 3).reshape(x.shape[0], self.H * self.Dh)
        out = self._apply_output_gate(out, xn, cd)
        delta = _linear(self.o_proj, _cast(out, cd), cd)
        return (delta if return_delta else (x + delta)), (k_cache, v_cache)


# --------------------------------------------------------------------------- #
# Sparse Mixture-of-Experts FFN block (#53, CUDA grouped-gather routing #214) — torch
# port of mlx_backend's MoE block, now with a real gathered-dispatch kernel alongside
# the dense evaluate-every-expert reference.
# --------------------------------------------------------------------------- #
_ROUTE_EPS = 1e-9      # #217: log-guard for the router-entropy diagnostic. Must be
                       # IDENTICAL to mlx_backend.py's — the two backends' entropies are
                       # compared at fp32 ~1e-4 by the parity test.


class _Expert(nn.Module):
    """A SwiGLU FFN expert: down(silu(gate(x)) * up(x)). Bias-free. Torch port of
    `mlx_backend._Expert`, built via `_expert_linear`: a plain `nn.Linear` unless
    `config.fp8_experts` resolves a Transformer Engine `te.Linear` (fp32 master
    weights, fp8 GEMM). The fp8_autocast context that actually makes a `te.Linear` run
    in fp8 (rather than silently in bf16) is entered by the CALLER — see
    `MoEBlock._fp8_ctx` — not here, so this class stays agnostic to it.

    `_linear` (this module's helper) reaches into `layer.weight` directly to cast
    operands to the compute dtype at the matmul site — correct for `nn.Linear`, but it
    would silently bypass a `te.Linear`'s own fp8 GEMM/amax bookkeeping entirely. `self._te`
    is cached at construction so `forward` can branch: a TE linear is always called
    directly (module `__call__`), never routed through `_linear`.
    """

    def __init__(self, d_model: int, d_ff: int, config: MambaConfig, device):
        super().__init__()
        cls = _te_linear_cls() if getattr(config, "fp8_experts", False) else None
        self._te = cls is not None
        self.gate = _expert_linear(d_model, d_ff, config, device)
        self.up = _expert_linear(d_model, d_ff, config, device)
        self.down = _expert_linear(d_ff, d_model, config, device)

    def forward(self, xn: Array, cd) -> Array:
        if self._te:
            # TE linears own their GEMM (fp8 under an fp8_autocast context — #214/#240).
            # Hopper FP8 Tensor Cores (cuBLASLt) require leading dimension lda % 16 == 0
            # for both forward and backward (wgrad GEMM). Grouped-gather routing dispatches
            # arbitrary slice sizes `c` (including 0 or non-multiples of 16) to each expert.
            # Flatten to 2D, pad total rows N to a positive multiple of 16 if needed, and slice back.
            orig_shape = xn.shape
            D = orig_shape[-1]
            flat_x = xn.reshape(-1, D)
            N = flat_x.shape[0]
            rem = N % 16
            if rem != 0 or N == 0:
                pad = (16 - rem) if rem != 0 else 16
                flat_x_padded = torch.cat([flat_x, flat_x.new_zeros((pad, D))], dim=0)
                out = self.down(_silu(self.gate(flat_x_padded)) * self.up(flat_x_padded))
                out = out[:N]
            else:
                out = self.down(_silu(self.gate(flat_x)) * self.up(flat_x))
            return out.reshape(orig_shape)
        return _linear(self.down,
                       _silu(_linear(self.gate, xn, cd)) * _linear(self.up, xn, cd), cd)


class _AllToAllSingle(torch.autograd.Function):
    """Differentiable `dist.all_to_all_single` for Expert Parallel dispatch/combine (#480).

    Forward scatters rows according to `(in_splits, out_splits)` across `group`; backward
    runs the transposed `all_to_all_single` with swapped split sizes `(out_splits, in_splits)`.
    Zero entries in `in_splits`/`out_splits` (including an all-zero local split) are handled
    cleanly without NaN or shape errors.
    """

    @staticmethod
    def forward(ctx, inp: torch.Tensor, in_splits: List[int], out_splits: List[int], group):
        import torch.distributed as dist

        ctx.in_splits = list(in_splits)
        ctx.out_splits = list(out_splits)
        ctx.group = group
        out = inp.new_empty((sum(ctx.out_splits), *inp.shape[1:]))
        dist.all_to_all_single(
            out,
            inp.contiguous(),
            output_split_sizes=ctx.out_splits,
            input_split_sizes=ctx.in_splits,
            group=group,
        )
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        import torch.distributed as dist

        grad_inp = grad_out.new_empty((sum(ctx.in_splits), *grad_out.shape[1:]))
        dist.all_to_all_single(
            grad_inp,
            grad_out.contiguous(),
            output_split_sizes=ctx.in_splits,
            input_split_sizes=ctx.out_splits,
            group=ctx.group,
        )
        return grad_inp, None, None, None


class MoEBlock(nn.Module):
    """Sparse Mixture-of-Experts FFN block (#53), interleaved like `AttentionBlock` —
    torch port of `mlx_backend.MoEBlock`, plus a real grouped-gather dispatch kernel
    (#214) alongside the dense evaluate-every-expert reference. Same `forward_seq(x)->x`
    / `step(x, state)->(x, state)` contract as the other blocks; stateless (pointwise
    over the sequence), so forward and step compute the same function by construction.

    `moe_impl` picks the compute strategy, resolved once at construction:
      * "dense"  — evaluate every expert, mask+renormalize the top_k gates. Exact and
        FLOP-accountable but not wall-clock-sparse. This is the MLX/Swift reference — the
        oracle every gather test below is checked against, so it must never be deleted.
      * "gather" — dispatch each token only to its top_k chosen experts.
      * "auto"   — dense when top_k >= n_experts or n_experts == 1 (gather buys nothing
        there), else gather.
    """

    _MOE_BIAS_PREFIX = "moe_route_bias."   # kept for symmetry with the model-level prefix

    def __init__(self, config: MambaConfig, device, ep_size: int = 1, ep_rank: int = 0):
        super().__init__()
        self.config = config
        self.norm = RMSNorm(config.d_model)
        self.router = nn.Linear(config.d_model, config.n_experts, bias=False)
        d_ff = config.moe_d_ff_resolved
        self._latent_dim = config.moe_latent_dim
        d_expert = config.moe_expert_dim
        if self._latent_dim is not None:
            self.latent_down = nn.Linear(config.d_model, d_expert, bias=False)
            self.latent_norm = RMSNorm(d_expert)
            self.latent_up = nn.Linear(d_expert, config.d_model, bias=False)

        # Expert parallel (#271): each rank builds ONLY its shard of the global expert
        # set. `ep_size == 1` (the default, and every config before #271) gives every
        # rank the full `range(n_experts)` shard, in order — a ModuleDict keyed by the
        # STRINGIFIED global expert index produces the exact same `named_parameters()`
        # prefixes (`experts.0.gate.weight`, ...) a `ModuleList` did, so the portable
        # weight keys, `check_weight_keys`, `upcycle.py`, and the Swift parity fixtures
        # are all untouched at ep_size == 1.
        from ..train.parallel import expert_partition
        self.ep_size = int(ep_size)
        self.ep_rank = int(ep_rank)
        self.ep_group = None    # set post-construction by cuda_distributed once a PG exists
        self._local_expert_ids = expert_partition(config.n_experts, self.ep_size)[self.ep_rank]
        E = config.n_experts
        if self.ep_size > 1:
            if config.moe_impl == "dense":
                raise ValueError(
                    "expert parallel (ep_size > 1) requires moe_impl='gather' or "
                    "'auto' — 'dense' evaluates every expert locally, which is "
                    "incompatible with a partitioned expert set."
                )
            if config.top_k >= E:
                raise ValueError(
                    f"expert parallel (ep_size > 1) requires top_k ({config.top_k}) < "
                    f"n_experts ({E}) — top_k >= n_experts routes every token to every "
                    "expert (the dense path), which is incompatible with a partitioned "
                    "expert set."
                )
            self._use_gather = True     # EP dispatch IS the gather path (all-to-all)
        elif config.moe_impl == "dense":
            self._use_gather = False
        elif config.moe_impl == "gather":
            self._use_gather = True
        else:                                          # "auto"
            self._use_gather = not (config.top_k >= E or E == 1)

        self._use_fused_3d = (
            bool(getattr(config, "moe_fused_3d", False))
            and self._use_gather
            and not (config.fp8_experts and fp8_status())
        )
        if self._use_fused_3d:
            self.experts = _Fused3DExperts(
                len(self._local_expert_ids), d_expert, d_ff, self._local_expert_ids,
                device=device, fp8_training=bool(getattr(config, "fp8_training", False)),
            )
        else:
            self.experts = nn.ModuleDict(
                {str(i): _Expert(d_expert, d_ff, config, device)
                 for i in self._local_expert_ids})
        # Shared experts (#214, DeepSeek-V2/V3 form): every token goes through every
        # shared expert unconditionally; combined ADDITIVELY in `_moe`, outside the
        # router softmax/top-k renormalization. Empty ModuleList for n_shared_experts=0.
        # NOT sharded by EP: every rank runs the full set on its own token shard, same
        # as the pre-#271 behavior (dispatch is only for the top-k ROUTED experts).
        self.shared_experts = nn.ModuleList(
            [_Expert(config.d_model, d_ff, config, device)
             for _ in range(config.n_shared_experts)])

        # Loss-Free-Balancing (#213 D1), torch port. MLX excludes the bias/counts from
        # the parameter tree via a leading-underscore-attribute convention baked into
        # `nn.Module.valid_parameter_filter`; torch has no such convention, so
        # `register_buffer(..., persistent=False)` does the ACTUAL work here — verified:
        # absent from `named_parameters()` AND `state_dict()`, `load_state_dict(strict=
        # True)` does not demand it, and — unlike a plain attribute — it IS moved by
        # `.to()` (a plain attribute would silently stay on the wrong device the first
        # time a bias activates on GPU; `persistent=True` would make every load raise on
        # a missing key). The leading underscore on these names is therefore load-bearing
        # in MLX but purely COSMETIC here — kept only for cross-backend name parity.
        self.register_buffer("_route_bias", torch.zeros(E), persistent=False)
        self._bias_active = False
        self._count_loads = False
        self.register_buffer("_load_counts", torch.zeros(E), persistent=False)
        # #217 routing diagnostics, torch mirror of mlx_backend.MoEBlock. `persistent=False`
        # for the same reason as `_load_counts`: absent from `state_dict()`, moved by `.to()`.
        self.register_buffer("_entropy_sum", torch.zeros(()), persistent=False)
        self.register_buffer("_n_routed_t", torch.zeros((), dtype=torch.int64), persistent=False)
        # Eagerly probe grouped-GEMM, Hopper FP8, and Triton MoE permute outside compiled frames.
        if torch.cuda.is_available() and _GROUPED_MM_FN is None:
            _init_grouped_mm_fn()
        if torch.cuda.is_available() and _TRITON_MOE_PERMUTE_KERNELS is None:
            _get_triton_moe_permute_kernels()
        if (
            getattr(config, "fp8_training", False)
            and torch.cuda.is_available()
            and _SCALED_GROUPED_MM_FN is None
            and os.environ.get("GORGON_DISABLE_FP8_GROUPED_MM", "").strip().lower() not in ("1", "true", "yes")
        ):
            _init_scaled_grouped_mm_fn()
        # #488 Rollout Routing Replay (R3): record rollout topk_ids during prefill/step
        # and replay them during training forward while keeping router softmax grads live.
        self._record_routing: bool = False
        self._recorded_routing: List[np.ndarray] = []
        self._replay_topk_ids: Optional[Array] = None

    def set_route_bias(self, vec) -> None:
        """Set the per-expert selection bias (#213) — `vec` a `list[float]` of length
        `n_experts`. Mutates the buffer IN PLACE (`copy_`), never rebinds it, so it stays
        the exact object `.to()` already placed on the right device."""
        if len(vec) != self.config.n_experts:
            raise ValueError(
                f"route bias has {len(vec)} entries, expected "
                f"n_experts={self.config.n_experts}."
            )
        self._route_bias.copy_(
            torch.as_tensor(vec, dtype=torch.float32, device=self._route_bias.device))
        self._bias_active = True

    def route_bias(self) -> list:
        return [float(b) for b in self._route_bias.tolist()] if self._bias_active else []

    def set_load_counting(self, flag: bool) -> None:
        self._count_loads = bool(flag)

    def pop_load(self) -> list:
        """Per-expert token counts accumulated since the last pop, then reset."""
        counts = self._load_counts.clone()
        self._load_counts.zero_()
        return [float(c) for c in counts.tolist()]

    @property
    def _n_routed(self) -> int:
        return int(self._n_routed_t.item())

    @_n_routed.setter
    def _n_routed(self, val: int) -> None:
        self._n_routed_t.fill_(int(val))

    def pop_routing_stats_tensors(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Drain load, entropy, and token-count accumulators without a host sync."""
        counts = self._load_counts.detach().clone()
        self._load_counts.zero_()
        ent = self._entropy_sum.detach().clone()
        self._entropy_sum.zero_()
        n_t = self._n_routed_t.detach().clone()
        self._n_routed_t.zero_()
        return counts, ent, n_t

    def pop_routing_stats(self) -> dict:
        """This block's routing diagnostics since the last pop, then reset. Torch mirror
        of `mlx_backend.MoEBlock.pop_routing_stats` — see there for the full contract.

        DRAINS the load accumulator too (calls `pop_load()`), so a caller must use either
        this or `pop_load()` for a given step, never both (#217)."""
        load = self.pop_load()
        n = int(self._n_routed_t.item())
        total = float(self._entropy_sum.item()) if n else 0.0
        self._entropy_sum.zero_()
        self._n_routed_t.zero_()
        return {"load": load, "entropy": (total / n) if n else None, "n_tokens": int(n)}

    def set_routing_record(self, flag: bool) -> None:
        """Enable/disable recording of top_k expert indices during rollout (#488 R3)."""
        self._record_routing = bool(flag)

    def pop_recorded_routing(self) -> List[np.ndarray]:
        """Return and clear recorded rollout top_k expert indices (`int32` numpy arrays)."""
        recorded = self._recorded_routing
        self._recorded_routing = []
        return recorded

    def set_replay_routing(self, topk_ids: Optional[np.ndarray]) -> None:
        """Set or clear replayed top_k expert indices for training forward (#488 R3)."""
        if topk_ids is None:
            self._replay_topk_ids = None
            return
        arr = np.asarray(topk_ids, dtype=np.int64)
        if arr.ndim < 1 or arr.shape[-1] != self.config.top_k:
            raise ValueError(
                f"replay topk_ids must end with top_k={self.config.top_k}; got shape {arr.shape}"
            )
        if arr.size > 0 and (int(arr.min()) < 0 or int(arr.max()) >= self.config.n_experts):
            raise ValueError(
                f"replay topk_ids values must lie in [0, {self.config.n_experts}); "
                f"got range [{int(arr.min())}, {int(arr.max())}]"
            )
        if arr.size > 0 and self.config.top_k > 1:
            sorted_ids = np.sort(arr, axis=-1)
            if np.any(sorted_ids[..., 1:] == sorted_ids[..., :-1]):
                raise ValueError(
                    "replay topk_ids must contain unique expert IDs per token"
                )
        self._replay_topk_ids = torch.as_tensor(
            arr, dtype=torch.long, device=self.router.weight.device
        )

    @contextlib.contextmanager
    def _fp8_ctx(self):
        """Context manager for the expert-compute region (#214/#240). A `te.Linear`
        called OUTSIDE an `fp8_autocast` context silently runs in bf16, not fp8, so
        `_expert_linear` alone does not turn fp8 on — every expert GEMM call site in
        `_moe` must be wrapped in this. A no-op context when fp8 is off or
        unavailable, so the non-fp8 path is untouched byte-for-byte (no TE import even
        attempted). The router's logits/probs are computed by the CALLER, above this
        context — the router is a plain `nn.Linear` and always routes in fp32, and
        must stay bit-identical between fp8 and bf16 runs regardless (see the
        zero-tolerance routing-identity test in `tests/test_cuda_fp8.py`)."""
        if not (self.config.fp8_experts and fp8_status()):
            yield
            return
        import transformer_engine.pytorch as te
        from transformer_engine.common.recipe import DelayedScaling
        cd = torch.bfloat16 if self.config.precision == "bf16" else (
            torch.float16 if self.config.precision == "fp16" else torch.float32)
        with torch.autocast("cuda", dtype=cd), te.fp8_autocast(enabled=True, fp8_recipe=DelayedScaling()):
            yield

    def _moe_dense(self, xn: Array, cd, gate: Array) -> Array:
        # `self.experts` is a ModuleDict (see __init__) — `.values()` in insertion
        # (== ascending global-id) order, matching `gate`'s expert axis.
        outs = torch.stack([e(xn, cd) for e in self.experts.values()], dim=-2)  # (...,E,d_model)
        return torch.sum(gate.unsqueeze(-1) * _f32(outs), dim=-2)       # combine in fp32

    def _moe_gather(self, xn: Array, cd, topk_ids: Array, gate_kept: Array) -> Array:
        """Grouped-gather routing (#214): dispatch each token only to its top_k chosen
        experts, instead of `_moe_dense`'s evaluate-every-expert-then-mask.

        Two-step gather — `expand` then `index_select` — is DELIBERATELY NOT the
        one-shot `flat.index_select(0, perm // k)`: that form's backward is `index_add_`
        with repeated indices, a CUDA atomic reduction whose summation order varies run
        to run and would break the bit-exact resume the smoke gate asserts (see the
        determinism note at `cuda_muon.py:25-27`). This form's backward is a
        deterministic `sum` (from the `expand`) composed with a permutation
        `index_select` — at the cost of one extra `(N*k, D)` buffer, noted for the FSDP
        follow-up.

        Loops over ALL E experts, deliberately with no `if count == 0: continue`: a
        zero-row GEMM still yields a real, exactly-zero, finite `weight.grad` (matching
        the dense path), whereas skipping the call leaves that expert's `.grad` as
        `None` and `Muon.step` (`cuda_muon.py:65-67`) then skips its momentum decay
        while the dense path decays it — a silent, impl-dependent training divergence.
        """
        E, k = self.config.n_experts, self.config.top_k
        D = xn.shape[-1]
        lead_shape = xn.shape[:-1]
        flat_x = xn.reshape(-1, D)
        N = flat_x.shape[0]
        flat_ids = topk_ids.reshape(N, k)
        flat_gate = gate_kept.reshape(N, k)

        dispatch_expert = flat_ids.reshape(-1)              # (N*k,) expert id per slot

        perm = torch.argsort(dispatch_expert, stable=True)  # group dispatch slots by expert
        sorted_expert = dispatch_expert[perm]
        use_triton_perm = (
            self.training
            and cd == torch.bfloat16
            and flat_x.is_cuda
            and _triton_moe_permute_available()
        )
        inv_perm: Optional[Array] = None
        if use_triton_perm:
            inv_perm = _invert_perm(perm)
            sorted_x = torch.ops.gorgon.triton_moe_gather(flat_x, perm, inv_perm, k)
        elif self.training and cd == torch.bfloat16 and flat_x.is_cuda:
            # Skip materializing the (N*k, D) expand buffer on CUDA BF16 training.
            sorted_x = flat_x.index_select(0, torch.div(perm, k, rounding_mode="floor"))
        else:
            # (N,D) -> (N,k,D) -> (N*k,D): deterministic sum backward for fp32/CPU parity.
            dispatch = flat_x.unsqueeze(1).expand(N, k, D).reshape(N * k, D)
            sorted_x = dispatch.index_select(0, perm)

        # Static-shape (E,) expert counts via scatter_add_ (avoids unbacked SymInt from bincount).
        counts_t = torch.zeros(E, dtype=torch.int64, device=sorted_expert.device)
        counts_t.scatter_add_(
            0, sorted_expert.to(torch.int64), torch.ones_like(sorted_expert, dtype=torch.int64),
        )
        gmm_fn = _grouped_mm_fn()
        gmm_aligned = (D % 8 == 0) and (self.config.moe_d_ff_resolved % 8 == 0)
        if self._use_fused_3d:
            out_sorted = self.experts(
                sorted_x, counts_t, cd, gmm_fn=gmm_fn, gmm_aligned=gmm_aligned,
            )
        elif (
            gmm_fn is not None
            and gmm_aligned
            and cd == torch.bfloat16
            and sorted_x.is_cuda
            and sorted_x.shape[0] > 0
            and not (self.config.fp8_experts and fp8_status())
        ):
            out_sorted = _run_grouped_mm_experts(
                gmm_fn, sorted_x, counts_t, self.experts, range(E), cd,
            )
        else:
            counts = counts_t.tolist()   # one host sync
            chunks = []
            offset = 0
            for e in range(E):                     # ALL experts — see the no-`continue` note above
                c = counts[e]
                chunks.append(self.experts[str(e)](sorted_x[offset:offset + c], cd))
                offset += c
            out_sorted = torch.cat(chunks, dim=0)                 # (N*k, D)

        if inv_perm is None:
            inv_perm = _invert_perm(perm)                     # O(N) permutation inverse
        if use_triton_perm:
            combined = torch.ops.gorgon.triton_moe_weighted_unpermute(out_sorted, inv_perm, flat_gate)
        else:
            out_dispatch = out_sorted.index_select(0, inv_perm).reshape(N, k, D)
            combined = torch.sum(_f32(out_dispatch) * flat_gate.unsqueeze(-1), dim=1)   # (N,D)
        return combined.reshape(*lead_shape, D)

    @_dynamo_disable
    def _moe_gather_ep(self, xn: Array, cd, topk_ids: Array, gate_kept: Array) -> Array:
        """Expert-parallel twin of `_moe_gather` (#271): each token's top_k dispatch
        rows are routed via TWO `all_to_all_single` round trips through `self.ep_group`
        — once out to the rank that owns each chosen expert, once back with the
        result — instead of a purely-local grouped-gather. Both hops are permutations
        (index_select-based, same discipline as `_moe_gather`'s determinism note): the
        backward of an all_to_all is the transposed all_to_all, not an atomic
        scatter-add, so bit-exact resume still holds AT A FIXED world_size (not across
        a world_size change — that is a separate, documented limitation, see
        `cuda_distributed.load_resume_dcp`).

        `expert_partition` makes global expert ids CONTIGUOUS per EP rank, so sorting
        dispatch slots by expert id ascending (as `_moe_gather` already does) also
        groups them by destination rank — the existing `perm`/`sorted_expert` sort is
        reused as-is; only the per-expert local loop becomes a cross-rank exchange.
        """
        import torch.distributed as dist

        E, k = self.config.n_experts, self.config.top_k
        ep_size = self.ep_size
        per_rank = E // ep_size
        D = xn.shape[-1]
        lead_shape = xn.shape[:-1]
        flat_x = xn.reshape(-1, D)
        N = flat_x.shape[0]
        flat_ids = topk_ids.reshape(N, k)
        flat_gate = gate_kept.reshape(N, k)

        dispatch_expert = flat_ids.reshape(-1)

        perm = torch.argsort(dispatch_expert, stable=True)
        sorted_expert = dispatch_expert[perm]
        if self.training and cd == torch.bfloat16 and flat_x.is_cuda:
            sorted_x = flat_x.index_select(0, torch.div(perm, k, rounding_mode="floor"))
        else:
            dispatch = flat_x.unsqueeze(1).expand(N, k, D).reshape(N * k, D)
            sorted_x = dispatch.index_select(0, perm)

        # How many dispatch slots go to each EP rank (contiguous blocks of `per_rank`
        # experts per rank — see `src.train.parallel.expert_partition`).
        counts_per_expert = torch.bincount(sorted_expert, minlength=E)
        send_counts = counts_per_expert.reshape(ep_size, per_rank).sum(dim=1).to(torch.long)
        recv_counts = torch.zeros_like(send_counts)
        dist.all_to_all_single(recv_counts, send_counts, group=self.ep_group)
        send_list, recv_list = send_counts.tolist(), recv_counts.tolist()

        recv_x = _AllToAllSingle.apply(sorted_x, send_list, recv_list, self.ep_group)
        recv_expert = sorted_expert.new_zeros(sum(recv_list))
        dist.all_to_all_single(recv_expert, sorted_expert, output_split_sizes=recv_list,
                               input_split_sizes=send_list, group=self.ep_group)

        # Group received rows by LOCAL expert (every received row's global id is one of
        # THIS rank's local ids by construction of the count exchange above).
        local_ids = self._local_expert_ids
        lo = local_ids[0] if local_ids else 0
        n_local = len(local_ids)
        local_perm = torch.argsort(recv_expert, stable=True)
        recv_expert_sorted = recv_expert[local_perm]
        recv_x_sorted = recv_x.index_select(0, local_perm)
        local_counts = (torch.bincount(recv_expert_sorted - lo, minlength=n_local)
                        if recv_expert_sorted.numel() else torch.zeros(n_local, dtype=torch.long, device=recv_x_sorted.device))
        gmm_fn = _grouped_mm_fn()
        gmm_aligned = (D % 8 == 0) and (self.config.moe_d_ff_resolved % 8 == 0)
        if self._use_fused_3d:
            out_local_sorted = self.experts(
                recv_x_sorted, local_counts, cd, gmm_fn=gmm_fn, gmm_aligned=gmm_aligned,
            )
        elif (
            gmm_fn is not None
            and gmm_aligned
            and cd == torch.bfloat16
            and recv_x_sorted.is_cuda
            and recv_x_sorted.shape[0] > 0
            and n_local > 0
            and not (self.config.fp8_experts and fp8_status())
        ):
            out_local_sorted = _run_grouped_mm_experts(
                gmm_fn, recv_x_sorted, local_counts, self.experts, local_ids, cd,
            )
        else:
            local_counts_list = local_counts.tolist()
            chunks = []
            offset = 0
            for i, gid in enumerate(local_ids):    # no `continue` on c==0 — see _moe_gather's note
                c = local_counts_list[i]
                chunks.append(self.experts[str(gid)](recv_x_sorted[offset:offset + c], cd))
                offset += c
            out_local_sorted = (torch.cat(chunks, dim=0) if chunks
                                else recv_x_sorted.new_zeros((0, D)))

        inv_local_perm = _invert_perm(local_perm)
        out_recv_order = out_local_sorted.index_select(0, inv_local_perm)

        out_sorted = _AllToAllSingle.apply(out_recv_order, recv_list, send_list, self.ep_group)

        inv_perm = _invert_perm(perm)
        out_dispatch = out_sorted.index_select(0, inv_perm).reshape(N, k, D)
        combined = torch.sum(_f32(out_dispatch) * flat_gate.unsqueeze(-1), dim=1)
        return combined.reshape(*lead_shape, D)

    def _moe(self, xn: Array, *, return_aux: bool = False):
        cd = _DTYPES[self.config.precision]
        E, k = self.config.n_experts, self.config.top_k
        # #488 FP32 router projection guard: promote both activations and router weights
        # to fp32 BEFORE the linear matmul regardless of `config.precision` (bf16/fp16)
        # or any outer `torch.amp.autocast` context. Route through `self.router(...)`
        # when master weights are fp32 so FSDP2 hooks fire cleanly when `self.router`
        # is independently sharded under resident EP (#532).
        with torch.amp.autocast(device_type=xn.device.type, enabled=False):
            if self.router.weight.dtype == torch.float32:
                logits = self.router(_f32(xn))
            else:
                logits = F.linear(_f32(xn), _f32(self.router.weight))  # (..., E) — strictly fp32
        probs = F.softmax(logits, dim=-1)                    # UNBIASED — always the gate weight
        seq_aux: Optional[Array] = None

        if self._count_loads:
            # #217 — see mlx_backend.MoEBlock._moe for the full rationale (outside the
            # k<E guard; gated by _count_loads; grad_checkpoint doubles numerator AND
            # denominator so the ratio is exact). Kept literally in step with MLX: the
            # two entropies are compared at fp32 ~1e-4 in tests.
            with torch.no_grad():
                ent = -(probs * torch.log(probs + _ROUTE_EPS)).sum(dim=-1)
                self._entropy_sum.add_(ent.sum())
                self._n_routed_t.add_(probs.numel() // E)

        if k < E:                                             # keep EXACTLY top_k per token
            replaying = self._replay_topk_ids is not None
            if replaying:
                expected_shape = (*xn.shape[:-1], k)
                if tuple(self._replay_topk_ids.shape) != expected_shape:
                    raise ValueError(
                        f"replay topk_ids shape {tuple(self._replay_topk_ids.shape)} "
                        f"does not match expected {expected_shape}"
                    )
                topk_ids = self._replay_topk_ids
                if topk_ids.device != xn.device:
                    topk_ids = topk_ids.to(xn.device)
                if self._record_routing:
                    # #533: capture the live training router's top-k selection (detached)
                    # even while R3 replay overrides expert dispatch, so rollout-vs-train
                    # router agreement telemetry is never vacuously 100%.
                    with torch.no_grad():
                        sel = (logits + self._route_bias) if self._bias_active else probs
                        live_order = torch.argsort(-sel, dim=-1, stable=True)
                        live_topk_ids, _ = torch.sort(live_order[..., :k], dim=-1)
                        self._recorded_routing.append(
                            live_topk_ids.to(torch.int32).cpu().numpy()
                        )
            else:
                # Loss-Free-Balancing (#213 D2): when active, rank by the BIASED selection
                # score `logits + route_bias` (LOGIT space); the gate weight below stays
                # `probs` (unbiased) regardless. Unbiased: rank by `probs`, NOT `logits` —
                # softmax can collide two distinct fp32 logits into one prob, so the two
                # tie-break differently; this must mirror `mlx_backend.py` literally.
                sel = (logits + self._route_bias) if self._bias_active else probs
                if self.training and cd == torch.bfloat16 and xn.is_cuda and not self._record_routing:
                    # Fast warp-level top-k on CUDA BF16 training (fp32/eval keeps stable argsort).
                    topk_ids = torch.topk(sel, k, dim=-1, sorted=False).indices
                else:
                    # `stable=True` is the WHOLE tie-break contract: verified to match MLX's
                    # `argsort(argsort(-x)) < k` double-argsort on every tested tie pattern.
                    # `torch.topk` is DISQUALIFIED on fp32 parity — it diverges on ties.
                    order = torch.argsort(-sel, dim=-1, stable=True)       # descending rank
                    topk_ids, _ = torch.sort(order[..., :k], dim=-1)       # ascending: dense-order sum
                if self._record_routing:
                    self._recorded_routing.append(
                        topk_ids.detach().to(torch.int32).cpu().numpy()
                    )

            if self._count_loads:
                # Per-expert load bookkeeping for the balancer (#213), detached from the
                # graph (topk_ids already carries no grad) and accumulated; `pop_load()`
                # reads + resets it. Uses static-shape scatter_add_ to stay Dynamo-friendly.
                flat_topk = topk_ids.reshape(-1).to(torch.int64)
                counts = torch.zeros(E, dtype=self._load_counts.dtype, device=flat_topk.device)
                counts.scatter_add_(
                    0, flat_topk, torch.ones(flat_topk.numel(), dtype=self._load_counts.dtype, device=flat_topk.device),
                )
                self._load_counts.add_(counts)

            if return_aux:
                alpha = float(getattr(self.config, "moe_seq_aux_loss_alpha", 0.0))
                if alpha > 0.0:
                    with torch.no_grad():
                        aux_mask = torch.zeros(probs.shape, dtype=torch.float32, device=probs.device)
                        aux_mask.scatter_(-1, topk_ids, 1.0)
                    p_3d = probs.unsqueeze(0) if probs.ndim == 2 else probs
                    m_3d = aux_mask.unsqueeze(0) if aux_mask.ndim == 2 else aux_mask
                    T = p_3d.shape[1]
                    if p_3d.shape[0] > 0 and T > 0:
                        f_i = (E / float(k * T)) * m_3d.sum(dim=1)
                        p_i = p_3d.mean(dim=1)
                        seq_aux = alpha * (f_i * p_i).sum(dim=-1).mean()
                    else:
                        seq_aux = torch.zeros((), dtype=torch.float32, device=probs.device)
                else:
                    seq_aux = torch.zeros((), dtype=torch.float32, device=probs.device)

            x_routed = _linear(self.latent_down, _cast(xn, cd), cd) if self._latent_dim is not None else xn
            with self._fp8_ctx():                          # expert GEMMs only (#214/#240)
                if self._use_gather:
                    gate_kept = torch.gather(probs, -1, topk_ids)
                    denom = gate_kept.sum(-1, keepdim=True)
                    if replaying:
                        denom = torch.clamp(denom, min=1e-12)
                    gate_kept = gate_kept / denom
                    if self.ep_size > 1:
                        y = self._moe_gather_ep(x_routed, cd, topk_ids, gate_kept)
                    else:
                        y = self._moe_gather(x_routed, cd, topk_ids, gate_kept)
                else:
                    mask = torch.zeros_like(probs, dtype=torch.bool)
                    mask.scatter_(-1, topk_ids, True)
                    gate = torch.where(mask, probs, torch.zeros_like(probs))
                    denom = gate.sum(-1, keepdim=True)
                    if replaying:
                        denom = torch.clamp(denom, min=1e-12)
                    gate = gate / denom   # renormalize the kept gates
                    y = self._moe_dense(x_routed, cd, gate)
        else:
            if return_aux:
                seq_aux = torch.zeros((), dtype=torch.float32, device=probs.device)
            x_routed = _linear(self.latent_down, _cast(xn, cd), cd) if self._latent_dim is not None else xn
            with self._fp8_ctx():
                y = self._moe_dense(x_routed, cd, probs)            # softmax already sums to 1

        if self._latent_dim is not None:
            y = _f32(_linear(self.latent_up, _cast(self.latent_norm(y), cd), cd))

        if len(self.shared_experts):
            # Additive, OUTSIDE the router softmax/top-k renormalization (DeepSeek-V2/V3
            # form). Guarded so n_shared_experts=0 takes the exact pre-#214 path.
            with self._fp8_ctx():
                y = y + sum(_f32(se(xn, cd)) for se in self.shared_experts)
        out = _cast(y, cd)
        if return_aux:
            return out, seq_aux
        return out

    def forward(self, x: Array, seg_ids: Array = None,
                return_aux: bool = False, *, return_delta: bool = False) -> "Array | Tuple[Array, Array]":
        if return_aux:
            y, aux = self._moe(self.norm(x), return_aux=True)
            return (y if return_delta else (x + y)), aux
        delta = self._moe(self.norm(x))                      # pointwise: seg_ids irrelevant
        return delta if return_delta else (x + delta)

    def forward_with_aux(self, x: Array, seg_ids: Array = None) -> Tuple[Array, Array]:
        return self(x, seg_ids, True)

    def forward_delta(self, x: Array, seg_ids: Array = None) -> Array:
        return self.forward(x, seg_ids, False, return_delta=True)

    def forward_delta_with_aux(self, x: Array, seg_ids: Array = None) -> Tuple[Array, Array]:
        return self.forward(x, seg_ids, True, return_delta=True)

    forward_seq = forward

    def forward_prefill(self, x: Array, seg_ids: Array = None, *,
                        state: Optional[State] = None, return_delta: bool = False) -> Tuple[Array, State]:
        # Stateless: emit the SAME placeholder pair `init_state` builds for a MoE layer.
        B_ = x.shape[0]
        z = x.new_zeros((B_, 0))
        delta = self._moe(self.norm(x))
        return (delta if return_delta else (x + delta)), (z, z)

    def step(self, x: Array, state: State, *, return_delta: bool = False) -> Tuple[Array, State]:
        delta = self._moe(self.norm(x))
        return (delta if return_delta else (x + delta)), state            # stateless: pass state through


class PairedBlock(nn.Module):
    """Paired [Mixer + MoE] block (#489): runs a sequence mixer (MambaBlock, GDN2Block,
    or AttentionBlock) followed by a trailing MoEBlock on every layer (1:1 mixer:FFN).

    Mirror of `mlx_backend.PairedBlock`: identical submodule names (`mixer`, `moe`) so
    portable weights round-trip MLX<->torch. Inference state is simply the mixer's state.
    """

    def __init__(self, mixer: nn.Module, moe: MoEBlock):
        super().__init__()
        self.mixer = mixer
        self.moe = moe

    def forward(self, x: Array, seg_ids: Array = None,
                return_aux: bool = False, *, return_delta: bool = False) -> "Array | Tuple[Array, Array]":
        if return_delta:
            # Call through `__call__` (not `.forward_delta`) so FSDP2 pre/post-forward
            # hooks fire cleanly on individually wrapped `mixer` and `moe` submodules.
            d_mix = (
                self.mixer(x, seg_ids, return_delta=True)
                if seg_ids is not None
                else self.mixer(x, return_delta=True)
            )
            if return_aux:
                d_moe, aux = self.moe(x + d_mix, seg_ids, True, return_delta=True)
                return d_mix + d_moe, aux
            d_moe = (
                self.moe(x + d_mix, seg_ids, return_delta=True)
                if seg_ids is not None
                else self.moe(x + d_mix, return_delta=True)
            )
            return d_mix + d_moe
        h = self.mixer(x, seg_ids) if seg_ids is not None else self.mixer(x)
        if return_aux:
            return self.moe(h, seg_ids, True)
        return self.moe(h, seg_ids) if seg_ids is not None else self.moe(h)

    def forward_with_aux(self, x: Array, seg_ids: Array = None) -> Tuple[Array, Array]:
        return self(x, seg_ids, True)

    def forward_delta(self, x: Array, seg_ids: Array = None) -> Array:
        return self.forward(x, seg_ids, False, return_delta=True)

    def forward_delta_with_aux(self, x: Array, seg_ids: Array = None) -> Tuple[Array, Array]:
        return self.forward(x, seg_ids, True, return_delta=True)

    forward_seq = forward

    def forward_prefill(self, x: Array, seg_ids: Array = None, *,
                        state: Optional[State] = None, return_delta: bool = False) -> Tuple[Array, State]:
        if return_delta:
            d_mix, mixer_state = self.mixer.forward_prefill(x, seg_ids, state=state, return_delta=True)
            d_moe, _ = self.moe.forward_prefill(x + d_mix, seg_ids, return_delta=True)
            return d_mix + d_moe, mixer_state
        h, mixer_state = self.mixer.forward_prefill(x, seg_ids, state=state)
        h, _ = self.moe.forward_prefill(h, seg_ids)
        return h, mixer_state

    def step(self, x: Array, state: State, *, reset_mask: Array = None, return_delta: bool = False) -> Tuple[Array, State]:
        if return_delta:
            if isinstance(self.mixer, GDN2Block):
                d_mix, mixer_state = self.mixer.step(x, state, reset_mask=reset_mask, return_delta=True)
            else:
                d_mix, mixer_state = self.mixer.step(x, state, return_delta=True)
            d_moe, _ = self.moe.step(x + d_mix, None, return_delta=True)
            return d_mix + d_moe, mixer_state
        if isinstance(self.mixer, GDN2Block):
            h, mixer_state = self.mixer.step(x, state, reset_mask=reset_mask)
        else:
            h, mixer_state = self.mixer.step(x, state)
        h, _ = self.moe.step(h, None)
        return h, mixer_state


def _torch_ge_21() -> bool:
    # "2.3.1+cu121" -> (2, 3); robust to the +cuXXX / +cpu local suffix.
    parts = torch.__version__.split("+")[0].split(".")
    major, minor = int(parts[0]), int(parts[1])
    return (major, minor) >= (2, 1)


# --------------------------------------------------------------------------- #
# Auxiliary Decision Critic Head (#386)
# --------------------------------------------------------------------------- #
class DecisionCriticHead(nn.Module):
    """Auxiliary Decision Critic Head in CUDA / PyTorch.

    Architecture:
      h (..., d_model)
        -> RMSNorm (unweighted, eps=1e-6)
        -> Linear(d_model, hidden_dim) + Bias
        -> GELU (tanh approximation)
        -> Linear(hidden_dim, n_classes) + Bias
        -> Raw Logits
    """

    def __init__(self, config: CriticConfig):
        super().__init__()
        self.config = config
        self.eps = 1e-6
        self.l1 = nn.Linear(config.d_model, config.hidden_dim)
        self.l2 = nn.Linear(config.hidden_dim, config.n_classes)
        self.temperature = float(config.temperature)

        bound1 = 1.0 / math.sqrt(config.d_model)
        bound2 = 1.0 / math.sqrt(config.hidden_dim)
        with torch.no_grad():
            nn.init.uniform_(self.l1.weight, -bound1, bound1)
            nn.init.zeros_(self.l1.bias)
            nn.init.uniform_(self.l2.weight, -bound2, bound2)
            nn.init.zeros_(self.l2.bias)

    @property
    def param_count(self) -> int:
        return (
            self.config.d_model * self.config.hidden_dim
            + self.config.hidden_dim
            + self.config.hidden_dim * self.config.n_classes
            + self.config.n_classes
            + 1  # temperature
        )

    def _rmsnorm(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        return x * rms

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.forward_logits(h)

    def forward_logits(self, h: torch.Tensor) -> torch.Tensor:
        if not isinstance(h, torch.Tensor):
            h = torch.as_tensor(h, dtype=torch.float32, device=self.l1.weight.device)
        normed = self._rmsnorm(h)
        hidden = F.gelu(self.l1(normed), approximate="tanh")
        return self.l2(hidden)

    def copy_from_reference(self, ref: Any) -> None:
        """Copy weights from a portable critic.DecisionCriticHead instance."""
        with torch.no_grad():
            self.l1.weight.copy_(torch.as_tensor(ref.w1.T, dtype=self.l1.weight.dtype, device=self.l1.weight.device))
            self.l1.bias.copy_(torch.as_tensor(ref.b1, dtype=self.l1.bias.dtype, device=self.l1.bias.device))
            self.l2.weight.copy_(torch.as_tensor(ref.w2.T, dtype=self.l2.weight.dtype, device=self.l2.weight.device))
            self.l2.bias.copy_(torch.as_tensor(ref.b2, dtype=self.l2.bias.dtype, device=self.l2.bias.device))
        self.temperature = float(ref.temperature)

    def predict_noul(self, h: torch.Tensor) -> Dict[str, Any]:
        if self.config.primitive != "noul":
            raise ValueError(f"Head configured for {self.config.primitive}, not 'noul'")
        if not isinstance(h, torch.Tensor):
            h = torch.as_tensor(h, dtype=torch.float32, device=self.l1.weight.device)
        seq_logits = None
        if h.ndim == 3:
            seq_logits = self.forward_logits(h)
            h = h[:, -1, :]
        logits = self.forward_logits(h)
        scaled = logits[..., 0] / max(self.temperature, 1e-6)
        sig = torch.sigmoid(scaled)
        prob_arr = sig.detach().cpu().numpy()
        prob_sq = np.squeeze(prob_arr)
        if prob_sq.ndim == 0:
            prob = float(prob_sq)
            decision = bool(prob >= 0.5)
            confidence = prob if decision else (1.0 - prob)
        else:
            prob = prob_sq.tolist()
            decision = (prob_sq >= 0.5).tolist()
            conf_arr = np.where(prob_sq >= 0.5, prob_sq, 1.0 - prob_sq)
            confidence = conf_arr.tolist()
        out = {
            "prob": prob,
            "decision": decision,
            "confidence": confidence,
            "logits": logits,
        }
        if seq_logits is not None:
            out["sequence_logits"] = seq_logits
        return out

    def predict_score(self, h: torch.Tensor, rubric_values: Optional[Sequence[float]] = None) -> Dict[str, Any]:
        if self.config.primitive != "score":
            raise ValueError(f"Head configured for {self.config.primitive}, not 'score'")
        if not isinstance(h, torch.Tensor):
            h = torch.as_tensor(h, dtype=torch.float32, device=self.l1.weight.device)
        seq_logits = None
        if h.ndim == 3:
            seq_logits = self.forward_logits(h)
            h = h[:, -1, :]
        logits = self.forward_logits(h)
        scaled = logits / max(self.temperature, 1e-6)
        probs_th = F.softmax(scaled, dim=-1)
        probs_np = np.squeeze(probs_th.detach().cpu().numpy())

        K = self.config.n_classes
        if rubric_values is None:
            values = np.arange(K, dtype=np.float32)
        else:
            values = np.asarray(rubric_values, dtype=np.float32)

        if probs_np.ndim == 1:
            expected_score = float(np.sum(probs_np * values))
            best_level = int(np.argmax(probs_np))
            confidence = float(probs_np[best_level])
            probs_out = probs_np.tolist()
        else:
            expected_score = np.sum(probs_np * values, axis=-1).tolist()
            best_level = np.argmax(probs_np, axis=-1).tolist()
            confidence = np.max(probs_np, axis=-1).tolist()
            probs_out = probs_np.tolist()

        out = {
            "score": expected_score,
            "best_level": best_level,
            "probs": probs_out,
            "confidence": confidence,
            "logits": logits,
        }
        if seq_logits is not None:
            out["sequence_logits"] = seq_logits
        return out

    def predict_choice(self, h: torch.Tensor) -> Dict[str, Any]:
        if self.config.primitive != "choice":
            raise ValueError(f"Head configured for {self.config.primitive}, not 'choice'")
        if not isinstance(h, torch.Tensor):
            h = torch.as_tensor(h, dtype=torch.float32, device=self.l1.weight.device)
        seq_logits = None
        if h.ndim == 3:
            seq_logits = self.forward_logits(h)
            h = h[:, -1, :]
        logits = self.forward_logits(h)
        scaled = logits / max(self.temperature, 1e-6)
        probs_th = F.softmax(scaled, dim=-1)
        probs_np = np.squeeze(probs_th.detach().cpu().numpy())

        if probs_np.ndim == 1:
            best_idx = int(np.argmax(probs_np))
            confidence = float(probs_np[best_idx])
            choice_name = (
                self.config.choice_names[best_idx]
                if self.config.choice_names and best_idx < len(self.config.choice_names)
                else best_idx
            )
            probs_out = probs_np.tolist()
        else:
            best_idx = np.argmax(probs_np, axis=-1).tolist()
            confidence = np.max(probs_np, axis=-1).tolist()
            if self.config.choice_names:
                choice_name = [
                    self.config.choice_names[i] if i < len(self.config.choice_names) else i
                    for i in best_idx
                ]
            else:
                choice_name = best_idx
            probs_out = probs_np.tolist()

        out = {
            "choice": choice_name,
            "choice_idx": best_idx,
            "probs": probs_out,
            "confidence": confidence,
            "logits": logits,
        }
        if seq_logits is not None:
            out["sequence_logits"] = seq_logits
        return out

    def predict(self, h: torch.Tensor, **kwargs) -> Dict[str, Any]:
        if self.config.primitive == "noul":
            return self.predict_noul(h)
        elif self.config.primitive == "score":
            return self.predict_score(h, **kwargs)
        elif self.config.primitive == "choice":
            return self.predict_choice(h)
        else:
            raise ValueError(f"Unknown primitive: {self.config.primitive}")


# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Sequential Multi-Token Prediction (MTP) layer (#356)
# --------------------------------------------------------------------------- #
class MTPBlock(nn.Module):
    """Sequential Multi-Token Prediction (MTP) layer in PyTorch / CUDA (#356).

    Combines trunk hidden state h_t and token embedding through a linear projection,
    applies a lightweight hybrid layer (MambaBlock), and projects to logits using
    the shared trunk embedding matrix.
    """

    def __init__(self, config: MambaConfig, depth: int = 1):
        super().__init__()
        self.config = config
        self.depth = depth
        self.norm_h = RMSNorm(config.d_model)
        self.norm_e = RMSNorm(config.d_model)
        self.proj = nn.Linear(2 * config.d_model, config.d_model, bias=False)
        self.layer = MambaBlock(config)
        self.norm_f = RMSNorm(config.d_model)

    def forward(
        self,
        h: torch.Tensor,
        embed: torch.Tensor,
        shared_embedding_weight: Optional[torch.Tensor] = None,
        seg_ids: Optional[torch.Tensor] = None,
        *,
        return_hidden: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        cd = _DTYPES[self.config.precision]
        h_n = self.norm_h(h)
        e_n = self.norm_e(embed)
        he = torch.cat([h_n, e_n], dim=-1)
        x = _linear(self.proj, _cast(he, cd), cd)
        out = self.layer(x, seg_ids=seg_ids)
        h_out = self.norm_f(out)
        logits = None
        if shared_embedding_weight is not None:
            h_f32 = _f32(h_out)
            logits = h_f32 @ shared_embedding_weight.t()
        if return_hidden:
            return logits, h_out
        return logits if logits is not None else h_out

    def step(
        self,
        h: torch.Tensor,
        embed: torch.Tensor,
        state: State,
        shared_embedding_weight: Optional[torch.Tensor] = None,
        *,
        return_hidden: bool = False,
    ) -> Union[Tuple[torch.Tensor, State], Tuple[torch.Tensor, State, torch.Tensor]]:
        cd = _DTYPES[self.config.precision]
        if h.ndim == 1:
            h = h.unsqueeze(0)
        if embed.ndim == 1:
            embed = embed.unsqueeze(0)
        h_n = self.norm_h(h)
        e_n = self.norm_e(embed)
        he = torch.cat([h_n, e_n], dim=-1)
        x = _linear(self.proj, _cast(he, cd), cd)
        out, new_state = self.layer.step(x, state)
        h_out = self.norm_f(out)
        logits = None
        if shared_embedding_weight is not None:
            h_f32 = _f32(h_out)
            logits = h_f32 @ shared_embedding_weight.t()
        if return_hidden:
            return (logits if logits is not None else h_out), new_state, h_out
        return (logits if logits is not None else h_out), new_state

# Top-level model implementing the seam
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# Engram conditional N-gram memory (#461, arXiv:2601.07372)
# --------------------------------------------------------------------------- #
def _uint64_mod_i64(h: torch.Tensor, prime: int) -> torch.Tensor:
    """Exact unsigned `uint64(h) % prime` using only signed `torch.int64` ops.

    Two's-complement multiply and bitwise_xor on `int64` are bit-identical to `uint64`.
    Splitting the 64-bit word into unsigned 32-bit halves computes the exact `uint64`
    remainder for all `1 <= prime < 2**31` without signed overflow or uint64 kernel gaps.
    """
    hi = torch.bitwise_and(torch.bitwise_right_shift(h, 32), 0xFFFFFFFF)
    lo = torch.bitwise_and(h, 0xFFFFFFFF)
    pow32_mod_p = (1 << 32) % prime
    return ((hi % prime) * pow32_mod_p + (lo % prime)) % prime


class EngramBlock(nn.Module):
    """Pre-block Engram conditional N-gram memory module (CUDA / PyTorch).

    Exact port of `mlx_backend.EngramBlock` with matching parameter names and
    zero-init `w_v` + `conv.bias` so step-0 output is an exact identity.
    """

    def __init__(self, config: MambaConfig):
        super().__init__()
        self.config = config
        self.n_tables = len(config.engram_orders) * config.engram_n_heads
        self.d_engram = config.engram_d_engram
        self.conv_width = config.engram_conv_width
        self._inv_sqrt_d = 1.0 / math.sqrt(config.d_model)

        self.engram_tables = nn.ModuleList([
            nn.Embedding(config.engram_table_size, config.engram_head_dim)
            for _ in range(self.n_tables)
        ])
        for tbl in self.engram_tables:
            nn.init.normal_(tbl.weight, mean=0.0, std=0.02)

        self.w_k = nn.Linear(self.d_engram, config.d_model, bias=False)
        self.w_v = nn.Linear(self.d_engram, config.d_model, bias=False)
        nn.init.zeros_(self.w_v.weight)

        self.norm_h = RMSNorm(config.d_model)
        self.norm_k = RMSNorm(config.d_model)
        if self.conv_width > 0:
            self.norm_u = RMSNorm(config.d_model)
            self.conv = nn.Conv1d(
                config.d_model,
                config.d_model,
                self.conv_width,
                groups=config.d_model,
                padding=self.conv_width - 1,
            )
            nn.init.zeros_(self.conv.bias)
        self._use_int8_tables: bool = False
        for t in range(self.n_tables):
            self.register_buffer(f"_int8_w_{t}", None, persistent=False)
            self.register_buffer(f"_int8_s_{t}", None, persistent=False)

    def load_int8_tables(self, int8_weights: Sequence[Any], scales: Sequence[Any]) -> None:
        """Load per-row symmetric INT8 Engram tables + per-row scales for serving (#550)."""
        if len(int8_weights) != self.n_tables or len(scales) != self.n_tables:
            raise ValueError(
                f"expected {self.n_tables} INT8 tables and scales, "
                f"got {len(int8_weights)} and {len(scales)}"
            )
        device = self.w_k.weight.device
        for t, (w, s) in enumerate(zip(int8_weights, scales)):
            w_t = torch.as_tensor(np.asarray(w, dtype=np.int8), dtype=torch.int8, device=device)
            s_t = torch.as_tensor(np.asarray(s), device=device)
            self.register_buffer(f"_int8_w_{t}", w_t, persistent=False)
            self.register_buffer(f"_int8_s_{t}", s_t, persistent=False)
        self._use_int8_tables = True

    def clear_int8_tables(self) -> None:
        """Disable INT8 table serving and revert to float `engram_tables`."""
        self._use_int8_tables = False
        for t in range(self.n_tables):
            self.register_buffer(f"_int8_w_{t}", None, persistent=False)
            self.register_buffer(f"_int8_s_{t}", None, persistent=False)

    def _gather(self, indices: Array, cd) -> Array:
        if self._use_int8_tables:
            parts = []
            for t in range(self.n_tables):
                idx_t = indices[t]
                w_t = getattr(self, f"_int8_w_{t}")
                s_t = getattr(self, f"_int8_s_{t}")
                q = w_t[idx_t].to(torch.float32)
                s = s_t[idx_t].to(torch.float32).unsqueeze(-1)
                parts.append(q * s)
            return _cast(torch.cat(parts, dim=-1), cd)
        parts = [tbl(indices[t]) for t, tbl in enumerate(self.engram_tables)]
        return _cast(torch.cat(parts, dim=-1), cd)

    def _gate_and_mul(self, h: Array, e: Array, cd) -> Array:
        k = _linear(self.w_k, e, cd)
        v = _linear(self.w_v, e, cd)
        nh = self.norm_h(h)
        nk = self.norm_k(k)
        dot = torch.sum(_f32(nh) * _f32(nk), dim=-1, keepdim=True) * self._inv_sqrt_d
        alpha = _cast(torch.sigmoid(dot), cd)
        return alpha * v

    def _conv_seq(self, x_in: Array, cd) -> Array:
        c = self.conv
        if _CAUSAL_CONV1D is not None and x_in.device.type == "cuda" and self.conv_width in (2, 3, 4):
            w = c.weight.to(cd).squeeze(1)
            y = _call_causal_conv1d(x_in.transpose(1, 2).to(cd), w, c.bias.to(cd))
            return y.transpose(1, 2)
        y = F.conv1d(x_in.transpose(1, 2).to(cd), c.weight.to(cd), c.bias.to(cd),
                     c.stride, c.padding, c.dilation, c.groups)
        return y.transpose(1, 2)

    def _conv_seq_seg(self, x_in: Array, cd, seg: Array) -> Array:
        c = self.conv
        K = self.conv_width
        if (
            _CAUSAL_CONV1D is not None
            and _causal_conv1d_supports_seq_idx()
            and x_in.device.type == "cuda"
            and K in (2, 3, 4)
        ):
            _, _, seq_idx = _build_varlen_metadata(seg)
            w = c.weight.to(cd).squeeze(1)
            y = _call_causal_conv1d(x_in.transpose(1, 2).to(cd), w, c.bias.to(cd), seq_idx=seq_idx)
            return y.transpose(1, 2)
        B_, L, _ = x_in.shape
        x = x_in.to(cd)
        w = c.weight.to(cd)
        acc = None
        for k in range(K):
            shift = K - 1 - k
            wk = w[:, 0, k]
            if shift == 0:
                xs = x
            elif shift >= L:
                continue
            else:
                xs = F.pad(x[:, :L - shift], (0, 0, shift, 0))
                same = seg[:, shift:] == seg[:, :-shift]
                valid = F.pad(same, (shift, 0)).to(cd)
                xs = xs * valid[..., None]
            term = xs * wk
            acc = term if acc is None else acc + term
        if acc is None:
            acc = torch.zeros((B_, L, x.shape[-1]), dtype=cd, device=x.device)
        return acc + c.bias.to(cd)

    def forward(self, h: Array, indices: Array, seg_ids: Array = None, *, return_delta: bool = False) -> Array:
        cd = _DTYPES[self.config.precision]
        e = self._gather(indices, cd)
        u = self._gate_and_mul(h, e, cd)
        if self.conv_width == 0:
            return u if return_delta else (h + u)
        L = h.shape[1]
        un = self.norm_u(u)
        if seg_ids is None:
            uc = self._conv_seq(un, cd)[:, :L]
        else:
            uc = self._conv_seq_seg(un, cd, seg_ids)
        delta = u + _silu(uc)
        return delta if return_delta else (h + delta)

    forward_seq = forward

    def forward_delta(self, h: Array, indices: Array, seg_ids: Array = None) -> Array:
        return self.forward(h, indices, seg_ids, return_delta=True)

    def forward_prefill(self, h: Array, indices: Array, *,
                        conv_state: Optional[Array] = None, return_delta: bool = False) -> Tuple[Array, Array]:
        cd = _DTYPES[self.config.precision]
        e = self._gather(indices, cd)
        u = self._gate_and_mul(h, e, cd)
        if self.conv_width == 0:
            return (u if return_delta else (h + u)), torch.zeros((h.shape[0], 0), dtype=torch.float32, device=h.device)
        L = h.shape[1]
        un = self.norm_u(u)
        if conv_state is not None and self.conv_width > 1:
            un_ext = torch.cat([conv_state.to(cd), un.to(cd)], dim=1)
            c = self.conv
            uc = F.conv1d(
                un_ext.transpose(1, 2), c.weight.to(cd), c.bias.to(cd),
                c.stride, 0, c.dilation, c.groups
            ).transpose(1, 2)
            new_conv = _f32(un_ext[:, -(self.conv_width - 1):])
        else:
            uc = self._conv_seq(un, cd)[:, :L]
            new_conv = _conv_window(un, self.conv_width)
        delta = u + _silu(uc)
        return (delta if return_delta else (h + delta)), new_conv

    def step(
        self,
        h: Array,
        indices: Array,
        conv_state: Array,
        *,
        reset_mask: Array = None,
        return_delta: bool = False,
    ) -> Tuple[Array, Array]:
        cd = _DTYPES[self.config.precision]
        e = self._gather(indices, cd)
        u = self._gate_and_mul(h, e, cd)
        if self.conv_width == 0:
            return (u if return_delta else (h + u)), conv_state
        if reset_mask is not None:
            rm = torch.as_tensor(reset_mask, dtype=torch.bool, device=conv_state.device).reshape(-1, 1, 1)
            conv_state = torch.where(rm, torch.zeros_like(conv_state), conv_state)
        un = self.norm_u(u)
        window = torch.cat([conv_state, _f32(un)[:, None, :]], dim=1)
        wk = self.conv.weight[:, 0, :].t()
        conv_out = (
            torch.sum(window.to(cd) * wk.to(cd)[None], dim=1)
            + self.conv.bias.to(cd)
        )
        delta = u + _silu(conv_out)
        return (delta if return_delta else (h + delta)), window[:, 1:]


# --------------------------------------------------------------------------- #
# Block Attention Residuals (#547, Moonshot Block AttnRes)
# --------------------------------------------------------------------------- #
class _AttnResQuery(nn.Module):
    """Single 1D zero-initialized pseudo-query vector w_l ∈ R^d for Block AttnRes (#547)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(d_model, dtype=torch.float32))


class BlockAttnRes(nn.Module):
    """Block Attention Residuals (#547): fp32 depth-wise softmax attention over an O(N * d)
    residual bank of completed block summaries plus the intra-block partial sum."""

    def __init__(self, config: MambaConfig):
        super().__init__()
        self.key_norm = RMSNorm(config.d_model)
        self.queries = nn.ModuleList([_AttnResQuery(config.d_model) for _ in range(config.attn_res_n_reads)])

    def norm_entry(self, entry: Array, cd) -> Array:
        """Normalize one residual entry for `bank_keys` caching."""
        if cd != torch.float32 and entry.is_cuda:
            return self.key_norm(_cast(entry, cd))
        return _f32(self.key_norm(_f32(entry)))

    def read(
        self,
        read_idx: int,
        bank: List[Array],
        partial: Optional[Array],
        cd,
        *,
        bank_keys: Optional[List[Array]] = None,
    ) -> Array:
        entries = bank if partial is None else [*bank, partial]
        if cd != torch.float32 and entries[0].is_cuda:
            # Keep V and key_norm in compute dtype (hits LigerRMSNorm, 2x less HBM traffic);
            # keep only the compact (M, B, L) logits and depth-wise softmax in fp32.
            V = torch.stack([_cast(e, cd) for e in entries], dim=0)     # (M, ..., d_model) cd
            if bank_keys is not None and len(bank_keys) == len(bank):
                k_list = bank_keys if partial is None else [*bank_keys, self.key_norm(_cast(partial, cd))]
                K = torch.stack(k_list, dim=0)
            else:
                K = self.key_norm(V)                                    # (M, ..., d_model) cd
            w = _cast(self.queries[read_idx].weight, cd).unsqueeze(0)   # (1, d_model) cd
            logits = F.linear(K, w).squeeze(-1).float()                 # (M, ...) fp32
            alpha = F.softmax(logits, dim=0).to(cd)                     # (M, ...) cd
            return torch.sum(alpha.unsqueeze(-1) * V, dim=0)            # (..., d_model) cd
        V = torch.stack([_f32(e) for e in entries], dim=0)          # (M, ..., d_model) fp32
        if bank_keys is not None and len(bank_keys) == len(bank):
            k_list = bank_keys if partial is None else [*bank_keys, _f32(self.key_norm(_f32(partial)))]
            K = torch.stack(k_list, dim=0)
        else:
            K = _f32(self.key_norm(V))                              # (M, ..., d_model) fp32
        w = _f32(self.queries[read_idx].weight)                     # (d_model,) fp32
        logits = torch.sum(K * w, dim=-1)                           # (M, ...) fp32
        alpha = F.softmax(logits, dim=0)                            # (M, ...) fp32
        out = torch.sum(alpha.unsqueeze(-1) * V, dim=0)             # (..., d_model) fp32
        return _cast(out, cd)


class CUDAMambaModel(ModelInterface, nn.Module):
    # `moe_route_bias.{layer_index}` — the MoE route bias's key prefix in the portable
    # weights (#213 D3). Not a parameter (see MoEBlock.__init__), so it is added/popped
    # explicitly around the state_dict path rather than riding it.
    _MOE_BIAS_PREFIX = "moe_route_bias."

    def __init__(self, config: MambaConfig, device: str = "cpu",
                ep_size: int = 1, ep_rank: int = 0):
        nn.Module.__init__(self)
        config.validate()
        self.config = config
        self._cd = _DTYPES[config.precision]         # compute dtype for the heavy GEMMs
        self._device = torch.device(device)
        # Expert parallel (#271): threaded into every MoEBlock via `_make_layer`. Not a
        # `ModelInterface`/config concept — `scripts/train_dist.py` constructs the model
        # directly with these, bypassing `src.model.backend.get_backend`'s single-rank
        # factory closures (which have no notion of a process group).
        self._ep_size = int(ep_size)
        self._ep_rank = int(ep_rank)
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        # Match MLX nn.Embedding's N(0, 1/sqrt(d_model)) init (#483): PyTorch's default
        # N(0, 1) blows up tied-embedding logits by O(d_model) at step 0 (loss_0 >> ln(V)).
        nn.init.normal_(self.embedding.weight, mean=0.0, std=1.0 / math.sqrt(config.d_model))
        # Hybrid (#67): attention blocks replace Mamba blocks at the gated positions;
        # MoE (#53/#214): sparse-FFN blocks replace Mamba blocks at their gated positions
        # (attention takes precedence on a collision, matching `is_moe_layer`).
        self.layers = nn.ModuleList([self._make_layer(i) for i in range(config.n_layers)])
        self.norm_f = RMSNorm(config.d_model)
        self._tie_embeddings = config.tie_embeddings
        if not config.tie_embeddings:
            self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.critic_heads = nn.ModuleDict()
        if config.critic_heads:
            for name, head_cfg in config.critic_heads.items():
                self.critic_heads[name] = DecisionCriticHead(head_cfg)
        self.mtp_blocks = nn.ModuleList()
        if getattr(config, "mtp_depth", 0) > 0:
            self.mtp_blocks = nn.ModuleList([MTPBlock(config, depth=k) for k in range(1, config.mtp_depth + 1)])
        self._use_engram = bool(config.use_engram)
        if self._use_engram:
            self.engram_blocks = nn.ModuleList([EngramBlock(config) for _ in config.engram_layers])
            mult_i64 = engram_hash_multipliers(
                config.engram_n_heads, config.engram_max_order
            ).view(np.int64)
            self.register_buffer(
                "_engram_mult",
                torch.as_tensor(mult_i64.copy(), dtype=torch.int64),
                persistent=False,
            )
            self._engram_layer_map = {
                layer_idx: e_idx for e_idx, layer_idx in enumerate(config.engram_layers)
            }
        self._use_block_attn_res = bool(config.use_block_attn_res)
        if self._use_block_attn_res:
            self.attn_res = BlockAttnRes(config)
        self._state = None
        self._last_seq_aux_loss: Optional[Array] = None
        self.to(self._device)
        if self._device.type == "cuda":
            torch.set_float32_matmul_precision("high")
        _report_fast_path_once(self._device)
        _report_fla_status_once(self._device, getattr(config, "recurrent_mixer", "mamba2"))
        if config.fp8_experts and config.n_moe_layers:
            _report_fp8_status_once(self._device)
        # torch.compile (#145, #239): fuse the pure-tensor forward (layer loop + head) via
        # inductor. Tri-state config.torch_compile: None = AUTO (compile only on a real CUDA
        # device with torch>=2.1 — the real-run path), True/False = explicit override honored
        # on any device. NEVER auto-compile on CPU: CPU is the fp32 parity/conformance surface
        # (tests/test_cuda_parity.py builds on CPU) and must stay eager. We compile the inner
        # `_forward_compute` (not `forward`, which opens with an untraceable numpy->tensor
        # boundary). Bare torch.compile — no max-autotune (long autotune + fragile capture);
        # inductor's automatic dynamic-shape promotion handles varying (B, L). The optional
        # mamba-ssm/causal-conv1d kernels graph-break inductor around them (safe).
        # CUDA graphs: DEFERRED (out of scope) — follow-up is to profile launch-overhead at
        # the small M12 rung and add mode="reduce-overhead" only if a stall shows.
        self._compiled_regional = False
        compile_mode = getattr(config, "torch_compile_mode", "default") or "default"
        compile_kw = {} if compile_mode == "default" else {"mode": compile_mode}
        if bool(getattr(config, "torch_compile_regional", False)) and config.torch_compile is not False and _torch_ge_21():
            # Regional per-block compile (#576): compile each layer independently so repeated
            # blocks share compiled kernels and spot-instance JIT cold starts are ~10x faster.
            # Mutually exclusive with full-model `_forward_compute` compile.
            moe_only_ckpt = (
                bool(config.grad_checkpoint)
                and getattr(config, "grad_checkpoint_mode", "full") == "moe_only"
            )
            for layer in self.layers:
                if moe_only_ckpt and isinstance(layer, PairedBlock):
                    layer.mixer.compile(**compile_kw)
                    layer.moe.compile(**compile_kw)
                else:
                    layer.compile(**compile_kw)
            self._compiled = True
            self._compiled_regional = True
        else:
            if config.torch_compile is None:
                self._compiled = self._device.type == "cuda" and _torch_ge_21()
            else:
                self._compiled = bool(config.torch_compile)
            if self._compiled:
                self._forward_compute = torch.compile(self._forward_compute, **compile_kw)

    def _make_layer(self, i: int):
        """Attention -> MoE -> recurrent mixer precedence, mirroring `mlx_backend.MLXMambaModel.
        _make_layer` (and `MambaConfig.is_moe_layer`'s own attention-takes-precedence
        rule), or `PairedBlock(mixer, moe)` when `block_mode == "paired"` (#489)."""
        if self.config.block_mode == "paired":
            if self.config.is_attention_layer(i):
                mixer = AttentionBlock(self.config)
            elif self.config.recurrent_mixer == "gdn2":
                mixer = GDN2Block(self.config)
            else:
                mixer = MambaBlock(self.config)
            moe = MoEBlock(self.config, self._device,
                           ep_size=self._ep_size, ep_rank=self._ep_rank)
            return PairedBlock(mixer, moe)
        if self.config.is_attention_layer(i):
            return AttentionBlock(self.config)
        if self.config.is_moe_layer(i):
            return MoEBlock(self.config, self._device,
                            ep_size=self._ep_size, ep_rank=self._ep_rank)
        if self.config.recurrent_mixer == "gdn2":
            return GDN2Block(self.config)
        return MambaBlock(self.config)

    @staticmethod
    def _fsdp_unshard(module) -> None:
        """FSDP2 (#271/#288) helper: `fully_shard` unshards a wrapped module's params via
        forward pre-hooks registered on `nn.Module.__call__`. Under #288, the model's block
        sequence passes through standard `forward()` / `__call__` invocations (both in eager
        execution and under `torch.utils.checkpoint`), allowing FSDP2's auto-unshard and
        auto-reshard hooks to cycle per-layer parameters automatically.

        For direct non-`__call__` access to `fully_shard`-wrapped parameters outside the
        standard block sequence — specifically `_head`'s tied-embedding weight transpose
        matmul (`h @ self.embedding.weight.t()`), and the stateful inference methods
        `prefill` and `step` which bypass `__call__` — explicit `.unshard()` is still
        required to materialize sharded DTensors into full tensors. A plain (non-FSDP) module
        has no `.unshard` attribute, so this is a strict no-op at world_size == 1.
        """
        unshard = getattr(module, "unshard", None)
        if unshard is not None:
            unshard()
        if isinstance(module, PairedBlock):
            CUDAMambaModel._fsdp_unshard(module.mixer)
            CUDAMambaModel._fsdp_unshard(module.moe)

    def lm_head_weight(self) -> Tuple[Array, Optional[Array]]:
        """Return `(weight, bias)` for the LM head, unsharding under FSDP2 (#576)."""
        if self._tie_embeddings:
            self._fsdp_unshard(self.embedding)
            return self.embedding.weight, None
        self._fsdp_unshard(self.lm_head)
        return self.lm_head.weight, getattr(self.lm_head, "bias", None)

    def _head(self, h: Array) -> Array:
        # Logits + cross-entropy run in fp32 (wide-vocab softmax stability); h is upcast
        # so the head matmul is fp32 regardless of compute dtype.
        h = _f32(h)
        if self._tie_embeddings:
            # `self.embedding(ids)` (the LOOKUP, in `forward`/`prefill`/`step` below) goes
            # through `__call__` and unshards itself fine; THIS raw `.weight` access does
            # not — see `_fsdp_unshard`'s docstring.
            self._fsdp_unshard(self.embedding)
            return h @ self.embedding.weight.t()
        return self.lm_head(h)

    def _ckpt_mode(self) -> str:
        if not (self.config.grad_checkpoint and torch.is_grad_enabled()):
            return "none"
        return getattr(self.config, "grad_checkpoint_mode", "full")

    def _should_ckpt_layer(self, layer_idx: int) -> bool:
        mode = self._ckpt_mode()
        if mode == "none":
            return False
        k = getattr(self.config, "grad_checkpoint_layers", None)
        if k is not None and layer_idx >= int(k):
            return False
        if mode == "every_2":
            return (layer_idx % 2) == 0
        return True

    def _ckpt_kwargs(self) -> dict[str, Any]:
        kw: dict[str, Any] = {"use_reentrant": False}
        if self._ckpt_mode() == "sac":
            kw["context_fn"] = _sac_context_fn()
        return kw

    def _layer_forward(self, layer: "MambaBlock | AttentionBlock | MoEBlock", h: Array,
                       seg_ids: Array = None, *, layer_idx: int = 0) -> Array:
        # Gradient checkpointing: recompute the layer's forward in backward instead of
        # retaining its activations. Only meaningful under autograd; use_reentrant=False
        # runs normally in no-grad (eval/parity) contexts.
        # Calling layer through __call__ (rather than .forward_seq) triggers FSDP2's (#271/#288)
        # pre-forward and post-forward hooks automatically, cleanly cycling unshard and
        # reshard states per block during both forward and backward recomputation.
        if self._should_ckpt_layer(layer_idx):
            mode = self._ckpt_mode()
            ck_kw = self._ckpt_kwargs()
            if mode == "moe_only" and isinstance(layer, PairedBlock):
                h = layer.mixer(h) if seg_ids is None else layer.mixer(h, seg_ids)
                if self.config.fp8_experts and fp8_status():
                    import transformer_engine.pytorch as te
                    with layer.moe._fp8_ctx():
                        return te.checkpoint(layer.moe, h) if seg_ids is None else te.checkpoint(layer.moe, h, seg_ids)
                return _checkpoint(layer.moe, h, **ck_kw) if seg_ids is None else _checkpoint(layer.moe, h, seg_ids, **ck_kw)
            if mode == "moe_only" and not isinstance(layer, MoEBlock):
                return layer(h) if seg_ids is None else layer(h, seg_ids)
            if self.config.fp8_experts and fp8_status() and isinstance(layer, PairedBlock):
                import transformer_engine.pytorch as te
                if seg_ids is None:
                    h = _checkpoint(layer.mixer, h, **ck_kw)
                else:
                    h = _checkpoint(layer.mixer, h, seg_ids, **ck_kw)
                with layer.moe._fp8_ctx():
                    if seg_ids is None:
                        return te.checkpoint(layer.moe, h)
                    return te.checkpoint(layer.moe, h, seg_ids)
            if self.config.fp8_experts and fp8_status() and isinstance(layer, MoEBlock):
                import transformer_engine.pytorch as te
                with layer._fp8_ctx():
                    if seg_ids is None:
                        return te.checkpoint(layer, h)
                    return te.checkpoint(layer, h, seg_ids)
            if seg_ids is None:
                return _checkpoint(layer, h, **ck_kw)
            return _checkpoint(layer, h, seg_ids, **ck_kw)
        if seg_ids is None:
            return layer(h)
        return layer(h, seg_ids)

    def _layer_forward_with_aux(self, layer: "MoEBlock | PairedBlock", h: Array,
                                seg_ids: Array = None, *, layer_idx: int = 0) -> Tuple[Array, Array]:
        """Checkpoint-safe forward returning `(h, seq_aux_loss)` for MoE/Paired layers (#491)."""
        if self._should_ckpt_layer(layer_idx):
            mode = self._ckpt_mode()
            if mode == "moe_only" and isinstance(layer, PairedBlock):
                h = layer.mixer(h) if seg_ids is None else layer.mixer(h, seg_ids)
                if self.config.fp8_experts and fp8_status():
                    import transformer_engine.pytorch as te
                    with layer.moe._fp8_ctx():
                        return te.checkpoint(layer.moe, h, seg_ids, True)
                return _checkpoint(layer.moe, h, seg_ids, True, use_reentrant=False)
            if self.config.fp8_experts and fp8_status() and isinstance(layer, PairedBlock):
                import transformer_engine.pytorch as te
                if seg_ids is None:
                    h = _checkpoint(layer.mixer, h, use_reentrant=False)
                else:
                    h = _checkpoint(layer.mixer, h, seg_ids, use_reentrant=False)
                with layer.moe._fp8_ctx():
                    return te.checkpoint(layer.moe, h, seg_ids, True)
            if self.config.fp8_experts and fp8_status() and isinstance(layer, MoEBlock):
                import transformer_engine.pytorch as te
                with layer._fp8_ctx():
                    return te.checkpoint(layer, h, seg_ids, True)
            return _checkpoint(layer, h, seg_ids, True, use_reentrant=False)
        return layer(h, seg_ids, True)

    def _engram_indices_seq(self, ids: Array, seg: Array = None, *, history: Optional[Array] = None) -> Array:
        """Compute boundary-safe uint64 multi-head hash indices `(n_tables, B, L)` in int64."""
        B_, L = ids.shape
        toks = ids.to(torch.int64)
        max_order = self.config.engram_max_order
        if history is not None:
            hist = history.to(torch.int64)
            full_toks = torch.cat([hist, toks], dim=1)                   # (B, M - 1 + L)
            lags = [
                full_toks[:, (max_order - 1 - m):(max_order - 1 - m + L)]
                for m in range(max_order)
            ]
        else:
            lags = [toks]
            zero = torch.zeros((), dtype=torch.int64, device=ids.device)
            for m in range(1, max_order):
                if m >= L:
                    lags.append(torch.zeros((B_, L), dtype=torch.int64, device=ids.device))
                else:
                    shifted = F.pad(toks[:, :L - m], (m, 0))
                    if seg is not None:
                        same = seg[:, m:] == seg[:, :-m]
                        valid = F.pad(same, (m, 0))
                        shifted = torch.where(valid, shifted, zero)
                    lags.append(shifted)
        lags_t = torch.stack(lags, dim=0)                                # (M, B, L)
        prod = lags_t[None, :, :, :] * self._engram_mult[:, :, None, None]  # (K, M, B, L)
        order_hashes = []
        for order in self.config.engram_orders:
            acc = prod[:, 0]
            for m in range(1, order):
                acc = torch.bitwise_xor(acc, prod[:, m])
            order_hashes.append(acc)                                     # (K, B, L)
        stacked = torch.cat(order_hashes, dim=0)                         # (n_tables, B, L)
        return _uint64_mod_i64(stacked, self.config.engram_table_size)

    def _engram_indices_step(
        self, token: Array, history: Array, *, reset_mask: Array = None
    ) -> Tuple[Array, Array]:
        """Compute single-step uint64 hash indices `(n_tables, B)` and updated history."""
        tok = token.reshape(-1).to(torch.int64)
        if reset_mask is not None:
            rm = torch.as_tensor(reset_mask, dtype=torch.bool, device=history.device).reshape(-1, 1)
            history = torch.where(rm, torch.zeros_like(history), history)
        window = torch.cat([history, tok[:, None]], dim=1)               # (B, M)
        lag_toks = torch.flip(window, dims=[1])                          # (B, M): col m is x_{t-m}
        prod = lag_toks.t()[None, :, :] * self._engram_mult[:, :, None]  # (K, M, B)
        order_hashes = []
        for order in self.config.engram_orders:
            acc = prod[:, 0]
            for m in range(1, order):
                acc = torch.bitwise_xor(acc, prod[:, m])
            order_hashes.append(acc)                                     # (K, B)
        stacked = torch.cat(order_hashes, dim=0)                         # (n_tables, B)
        return _uint64_mod_i64(stacked, self.config.engram_table_size), window[:, 1:]

    def _engram_forward(self, block: EngramBlock, h: Array, indices: Array, seg_ids: Array = None) -> Array:
        if self._ckpt_mode() in ("full", "every_2", "sac"):
            if seg_ids is None:
                return _checkpoint(block, h, indices, use_reentrant=False)
            return _checkpoint(block, h, indices, seg_ids, use_reentrant=False)
        if seg_ids is None:
            return block(h, indices)
        return block(h, indices, seg_ids)

    def _engram_forward_delta(self, block: EngramBlock, h: Array, indices: Array, seg_ids: Array = None) -> Array:
        # Call through `__call__` (not `.forward_delta`) so FSDP2 hooks fire cleanly.
        if self._ckpt_mode() in ("full", "every_2", "sac"):
            if seg_ids is None:
                return _checkpoint(block, h, indices, use_reentrant=False, return_delta=True)
            return _checkpoint(block, h, indices, seg_ids, use_reentrant=False, return_delta=True)
        if seg_ids is None:
            return block(h, indices, return_delta=True)
        return block(h, indices, seg_ids, return_delta=True)

    def _attn_res_read(
        self,
        read_idx: int,
        bank: List[Array],
        partial: Optional[Array],
        *,
        bank_keys: Optional[List[Array]] = None,
    ) -> Array:
        if (
            self._ckpt_mode() != "none"
            and torch.is_grad_enabled()
            and bank
            and bank[0].is_cuda
        ):
            n_bank = len(bank)
            has_partial = partial is not None
            has_keys = bank_keys is not None and len(bank_keys) == n_bank
            flat_args: List[Array] = list(bank)
            if has_partial:
                flat_args.append(partial)
            if has_keys:
                flat_args.extend(bank_keys)

            def _fn(*tensors: Array) -> Array:
                b = list(tensors[:n_bank])
                off = n_bank
                p = tensors[off] if has_partial else None
                if has_partial:
                    off += 1
                bk = list(tensors[off:]) if has_keys else None
                return self.attn_res.read(read_idx, b, p, self._cd, bank_keys=bk)

            return _checkpoint(_fn, *flat_args, use_reentrant=False)
        return self.attn_res.read(read_idx, bank, partial, self._cd, bank_keys=bank_keys)

    def _layer_forward_delta(self, layer: nn.Module, h: Array, seg_ids: Array = None, *, layer_idx: int = 0) -> Array:
        # Call through `__call__` (not `.forward_delta`) so FSDP2 pre/post-forward hooks
        # fire cleanly during both forward and backward recomputation.
        if self._should_ckpt_layer(layer_idx):
            mode = self._ckpt_mode()
            if mode == "moe_only" and isinstance(layer, PairedBlock):
                d_mix = layer.mixer(h, return_delta=True) if seg_ids is None else layer.mixer(h, seg_ids, return_delta=True)
                if self.config.fp8_experts and fp8_status():
                    import transformer_engine.pytorch as te
                    with layer.moe._fp8_ctx():
                        d_moe = te.checkpoint(
                            lambda x_, s_=None: layer.moe(x_, s_, return_delta=True),
                            h + d_mix,
                            seg_ids,
                        )
                elif seg_ids is None:
                    d_moe = _checkpoint(layer.moe, h + d_mix, use_reentrant=False, return_delta=True)
                else:
                    d_moe = _checkpoint(layer.moe, h + d_mix, seg_ids, use_reentrant=False, return_delta=True)
                return d_mix + d_moe
            if mode == "moe_only" and not isinstance(layer, MoEBlock):
                return layer(h, return_delta=True) if seg_ids is None else layer(h, seg_ids, return_delta=True)
            if self.config.fp8_experts and fp8_status() and isinstance(layer, PairedBlock):
                import transformer_engine.pytorch as te
                if seg_ids is None:
                    d_mix = _checkpoint(layer.mixer, h, use_reentrant=False, return_delta=True)
                else:
                    d_mix = _checkpoint(layer.mixer, h, seg_ids, use_reentrant=False, return_delta=True)
                with layer.moe._fp8_ctx():
                    d_moe = te.checkpoint(
                        lambda x_, s_=None: layer.moe(x_, s_, return_delta=True),
                        h + d_mix,
                        seg_ids,
                    )
                return d_mix + d_moe
            if self.config.fp8_experts and fp8_status() and isinstance(layer, MoEBlock):
                import transformer_engine.pytorch as te
                with layer._fp8_ctx():
                    return te.checkpoint(
                        lambda x_, s_=None: layer(x_, s_, return_delta=True),
                        h,
                        seg_ids,
                    )
            if seg_ids is None:
                return _checkpoint(layer, h, return_delta=True, **self._ckpt_kwargs())
            return _checkpoint(layer, h, seg_ids, return_delta=True, **self._ckpt_kwargs())
        if seg_ids is None:
            return layer(h, return_delta=True)
        return layer(h, seg_ids, return_delta=True)

    def _layer_forward_delta_with_aux(self, layer: nn.Module, h: Array, seg_ids: Array = None, *, layer_idx: int = 0) -> Tuple[Array, Array]:
        # Call through `__call__` (not `.forward_delta_with_aux`) so FSDP2 hooks fire cleanly.
        if self._should_ckpt_layer(layer_idx):
            mode = self._ckpt_mode()
            if mode == "moe_only" and isinstance(layer, PairedBlock):
                d_mix = layer.mixer(h, return_delta=True) if seg_ids is None else layer.mixer(h, seg_ids, return_delta=True)
                if self.config.fp8_experts and fp8_status():
                    import transformer_engine.pytorch as te
                    with layer.moe._fp8_ctx():
                        d_moe, aux = te.checkpoint(
                            lambda x_, s_=None: layer.moe(x_, s_, True, return_delta=True),
                            h + d_mix,
                            seg_ids,
                        )
                else:
                    d_moe, aux = _checkpoint(layer.moe, h + d_mix, seg_ids, True, use_reentrant=False, return_delta=True)
                return d_mix + d_moe, aux
            if self.config.fp8_experts and fp8_status() and isinstance(layer, PairedBlock):
                import transformer_engine.pytorch as te
                if seg_ids is None:
                    d_mix = _checkpoint(layer.mixer, h, use_reentrant=False, return_delta=True)
                else:
                    d_mix = _checkpoint(layer.mixer, h, seg_ids, use_reentrant=False, return_delta=True)
                with layer.moe._fp8_ctx():
                    d_moe, aux = te.checkpoint(
                        lambda x_, s_=None: layer.moe(x_, s_, True, return_delta=True),
                        h + d_mix,
                        seg_ids,
                    )
                return d_mix + d_moe, aux
            if self.config.fp8_experts and fp8_status() and isinstance(layer, MoEBlock):
                import transformer_engine.pytorch as te
                with layer._fp8_ctx():
                    return te.checkpoint(
                        lambda x_, s_=None: layer(x_, s_, True, return_delta=True),
                        h,
                        seg_ids,
                    )
            return _checkpoint(layer, h, seg_ids, True, return_delta=True, **self._ckpt_kwargs())
        return layer(h, seg_ids, True, return_delta=True)

    def _run_layers_attn_res(self, ids: Array, h: Array, seg: Array = None) -> Array:
        want_aux = (
            float(getattr(self.config, "moe_seq_aux_loss_alpha", 0.0)) > 0.0
            and torch.is_grad_enabled()
        )
        bank: List[Array] = [h]
        bank_keys: List[Array] = [self.attn_res.norm_entry(h, self._cd)]
        partial: Optional[Array] = None
        block_size = self.config.attn_res_block_size
        engram_indices = self._engram_indices_seq(ids, seg) if self._use_engram else None
        aux_losses: list[Array] = []
        n_layers = len(self.layers)

        if self.config.attn_res_granularity == "sublayer":
            for i, layer in enumerate(self.layers):
                h_mix = self.attn_res.read(2 * i, bank, partial, self._cd, bank_keys=bank_keys)
                e_delta = None
                if engram_indices is not None:
                    e_idx = self._engram_layer_map.get(i)
                    if e_idx is not None:
                        e_delta = self._engram_forward_delta(self.engram_blocks[e_idx], h_mix, engram_indices, seg)
                        h_mix = h_mix + e_delta
                d_mix = self._layer_forward_delta(layer.mixer, h_mix, seg, layer_idx=i)
                if e_delta is not None:
                    d_mix = e_delta + d_mix
                partial = d_mix if partial is None else (partial + d_mix)

                h_moe = self.attn_res.read(2 * i + 1, bank, partial, self._cd, bank_keys=bank_keys)
                if want_aux:
                    d_moe, aux = self._layer_forward_delta_with_aux(layer.moe, h_moe, seg, layer_idx=i)
                    aux_losses.append(aux)
                else:
                    d_moe = self._layer_forward_delta(layer.moe, h_moe, seg, layer_idx=i)
                partial = partial + d_moe

                if (i + 1) % block_size == 0:
                    bank.append(partial)
                    bank_keys.append(self.attn_res.norm_entry(partial, self._cd))
                    partial = None

            self._last_seq_aux_loss = torch.stack(aux_losses).mean() if aux_losses else None
            return self._attn_res_read(2 * n_layers, bank, partial, bank_keys=bank_keys)

        for i, layer in enumerate(self.layers):
            h_in = self._attn_res_read(i, bank, partial, bank_keys=bank_keys)
            e_delta = None
            if engram_indices is not None:
                e_idx = self._engram_layer_map.get(i)
                if e_idx is not None:
                    e_delta = self._engram_forward_delta(self.engram_blocks[e_idx], h_in, engram_indices, seg)
                    h_in = h_in + e_delta
            if want_aux and isinstance(layer, (MoEBlock, PairedBlock)):
                delta, aux = self._layer_forward_delta_with_aux(layer, h_in, seg, layer_idx=i)
                aux_losses.append(aux)
            else:
                delta = self._layer_forward_delta(layer, h_in, seg, layer_idx=i)
            if e_delta is not None:
                delta = e_delta + delta
            partial = delta if partial is None else (partial + delta)
            if (i + 1) % block_size == 0:
                bank.append(partial)
                bank_keys.append(self.attn_res.norm_entry(partial, self._cd))
                partial = None

        self._last_seq_aux_loss = torch.stack(aux_losses).mean() if aux_losses else None
        return self._attn_res_read(n_layers, bank, partial, bank_keys=bank_keys)

    def _run_layers(self, ids: Array, h: Array, seg: Array = None) -> Array:
        if self._use_block_attn_res:
            return self._run_layers_attn_res(ids, h, seg)
        want_aux = (
            float(getattr(self.config, "moe_seq_aux_loss_alpha", 0.0)) > 0.0
            and torch.is_grad_enabled()
        )
        if not want_aux:
            self._last_seq_aux_loss = None
            if not self._use_engram:
                for i, layer in enumerate(self.layers):
                    h = self._layer_forward(layer, h, seg, layer_idx=i)
                return h
            engram_indices = self._engram_indices_seq(ids, seg)
            for i, layer in enumerate(self.layers):
                e_idx = self._engram_layer_map.get(i)
                if e_idx is not None:
                    h = self._engram_forward(self.engram_blocks[e_idx], h, engram_indices, seg)
                h = self._layer_forward(layer, h, seg, layer_idx=i)
            return h

        aux_losses: list[Array] = []
        engram_indices = self._engram_indices_seq(ids, seg) if self._use_engram else None
        for i, layer in enumerate(self.layers):
            if engram_indices is not None:
                e_idx = self._engram_layer_map.get(i)
                if e_idx is not None:
                    h = self._engram_forward(self.engram_blocks[e_idx], h, engram_indices, seg)
            if isinstance(layer, (MoEBlock, PairedBlock)):
                h, aux = self._layer_forward_with_aux(layer, h, seg, layer_idx=i)
                aux_losses.append(aux)
            else:
                h = self._layer_forward(layer, h, seg, layer_idx=i)
        self._last_seq_aux_loss = torch.stack(aux_losses).mean() if aux_losses else None
        return h

    def _forward_compute(self, h: Array, seg: Array = None, ids: Array = None) -> Array:
        """Pure-tensor forward (layer loop + final norm + head) — the region torch.compile
        wraps (#145). Split out of `forward` so the numpy->tensor boundary stays eager."""
        if (
            self._use_engram
            or self._use_block_attn_res
            or float(getattr(self.config, "moe_seq_aux_loss_alpha", 0.0)) > 0.0
        ):
            h = self._run_layers(ids, h, seg)
        else:
            for i, layer in enumerate(self.layers):
                h = self._layer_forward(layer, h, seg, layer_idx=i)
        return self._head(self.norm_f(h))

    # --- ModelInterface ---
    def forward(self, token_batch: Array, seg_ids: Array = None, *, return_mtp: bool = False) -> Union[Array, Tuple[Array, list[Array]]]:
        if return_mtp:
            return self.forward_with_mtp(token_batch, seg_ids)
        ids = _to_tensor(token_batch, torch.long, self._device)
        h = _cast(self.embedding(ids), self._cd)     # activation stream in cd
        seg = None
        if seg_ids is not None:                      # (B, L) document ids -> boundary-aware (#68)
            seg = _to_tensor(seg_ids, torch.long, self._device)
        if self._use_engram:
            return self._forward_compute(h, seg, ids)
        return self._forward_compute(h, seg)

    def forward_mtp(self, token_batch: Array, seg_ids: Array = None) -> list[Array]:
        """Full-sequence forward pass returning auxiliary MTP logits for each depth k (#356)."""
        _, aux_logits = self.forward_with_mtp(token_batch, seg_ids)
        return aux_logits

    def forward_with_mtp(
        self,
        token_batch: Array,
        seg_ids: Array = None,
        *,
        soft_kl_scales: Optional[Sequence[float]] = None,
        detach_trunk: bool = False,
    ) -> Tuple[Array, list[Array]]:
        """Full-sequence forward pass returning (logits, aux_mtp_logits) (#356, #463, #595)."""
        ids = _to_tensor(token_batch, torch.long, self._device)
        seg = None
        if seg_ids is not None:
            seg = _to_tensor(seg_ids, torch.long, self._device)
        if detach_trunk:
            with torch.no_grad():
                embed = _cast(self.embedding(ids), self._cd)
                h = self._run_layers(ids, embed, seg)
                h_trunk = self.norm_f(h)
            embed = embed.detach()
            h_trunk = h_trunk.detach()
        else:
            embed = _cast(self.embedding(ids), self._cd)
            h = self._run_layers(ids, embed, seg)
            h_trunk = self.norm_f(h)

        aux_logits = []
        h_ntp = h_trunk
        if getattr(self.config, "mtp_depth", 0) > 0 and len(self.mtp_blocks) > 0:
            curr_h = h_trunk
            L = ids.shape[1]
            shared_weight, _ = self.lm_head_weight()
            if detach_trunk:
                shared_weight = shared_weight.detach()
            alpha = float(getattr(self.config, "mtp_soft_kl_weight", 0.0))
            lam = float(getattr(self.config, "mtp_loss_weight", 0.3))
            use_soft_kl = soft_kl_scales is not None or alpha > 0.0
            kl_shift = None
            for k, mtp_block in enumerate(self.mtp_blocks, start=1):
                if L <= k:
                    break
                h_in = curr_h[:, : L - k, :]
                e_in = embed[:, k:, :]
                seg_in = seg[:, : L - k] if seg is not None else None
                mtp_logit, next_h = mtp_block(
                    h_in, e_in, shared_embedding_weight=shared_weight, seg_ids=seg_in, return_hidden=True
                )
                aux_logits.append(mtp_logit)
                if use_soft_kl:
                    if soft_kl_scales is not None:
                        c_k = float(soft_kl_scales[k - 1]) if (k - 1) < len(soft_kl_scales) else 0.0
                    else:
                        c_k = alpha * lam * (L / (L - k))
                    if c_k != 0.0:
                        next_h_f32 = _f32(next_h)
                        delta = c_k * (next_h_f32.detach() - next_h_f32)
                        padded = F.pad(delta, (0, 0, k, 0))
                        kl_shift = padded if kl_shift is None else (kl_shift + padded)
                curr_h = next_h
            if kl_shift is not None:
                h_ntp = _f32(h_trunk) + kl_shift
        if detach_trunk:
            head_w, head_b = self.lm_head_weight()
            logits = _f32(h_ntp) @ _f32(head_w.detach()).t()
            if head_b is not None:
                logits = logits + _f32(head_b.detach())
        else:
            logits = self._head(h_ntp)
        return logits, aux_logits

    def forward_hidden(self, token_batch: Array, seg_ids: Array = None) -> Array:
        """Full-sequence forward pass returning post-norm hidden states (batch, seq_len, d_model) (#387)."""
        ids = _to_tensor(token_batch, torch.long, self._device)
        h = _cast(self.embedding(ids), self._cd)
        seg = None
        if seg_ids is not None:
            seg = _to_tensor(seg_ids, torch.long, self._device)
        h = self._run_layers(ids, h, seg)
        return self.norm_f(h)

    def forward_with_critics(
        self,
        token_batch: Array = None,
        critic_names: Optional[Sequence[str]] = None,
        seg_ids: Array = None,
        **kwargs,
    ) -> Tuple[Array, Dict[str, Any]]:
        if token_batch is None and "input_ids" in kwargs:
            token_batch = kwargs.pop("input_ids")
        ids = torch.as_tensor(np.asarray(token_batch), dtype=torch.long, device=self._device)
        h = _cast(self.embedding(ids), self._cd)
        seg = None
        if seg_ids is not None:
            seg = torch.as_tensor(np.asarray(seg_ids), dtype=torch.long, device=self._device)
        h = self._run_layers(ids, h, seg)
        h_post_norm = self.norm_f(h)
        logits = self._head(h_post_norm)

        critic_outputs = {}
        if len(self.critic_heads) > 0:
            names = critic_names if critic_names is not None else list(self.critic_heads.keys())
            for name in names:
                if name not in self.critic_heads:
                    raise KeyError(f"Critic head {name!r} not found in model critic_heads")
                head = self.critic_heads[name]
                self._fsdp_unshard(head)
                critic_outputs[name] = head.predict(h_post_norm)
        return logits, critic_outputs

    def prefill(self, token_batch: Array, seg_ids: Array = None, *,
                last_only: bool = False) -> Tuple[Array, State]:
        """One parallel scan over the whole prompt -> (logits, state). See
        `ModelInterface.prefill` (fresh-session only, no seg_ids)."""
        if seg_ids is not None:
            raise NotImplementedError(
                "prefill does not support seg_ids (#165): the SSD carry-out row is masked "
                "to zeros under the packing-aware scan, the conv window can straddle a "
                "document boundary, and AttentionBlock.step has no per-document masking. "
                "Use forward(token_batch, seg_ids) for packed training sequences.")
        return self._prefill_impl(token_batch, state=None, last_only=last_only)

    def prefill_with_state(
        self,
        token_batch: Array,
        state: State,
        *,
        last_only: bool = False,
    ) -> Tuple[Array, State]:
        """Consume a multi-token suffix in one parallel scan starting from `state` (#555)."""
        return self._prefill_impl(token_batch, state=state, last_only=last_only)

    def _prefill_impl(
        self,
        token_batch: Array,
        *,
        state: Optional[State],
        last_only: bool = False,
    ) -> Tuple[Array, State]:
        ids = torch.as_tensor(np.asarray(token_batch), dtype=torch.long, device=self._device)
        if ids.shape[1] < 1:
            raise ValueError("prefill requires seq_len >= 1 (got 0)")
        h = _cast(self.embedding(ids), self._cd)
        if self._use_block_attn_res:
            return self._prefill_attn_res(ids, h, state=state, last_only=last_only)
        new_state = []
        if not self._use_engram:
            # Raw layers, NOT _forward_compute: that is the torch.compile region and returns
            # logits only; compiling a state-returning traversal is deliberate follow-up work.
            # Grad checkpointing is skipped too — prefill is inference.
            layer_states = state if state is not None else [None] * len(self.layers)
            for layer, st_in in zip(self.layers, layer_states):
                self._fsdp_unshard(layer)     # see _fsdp_unshard's docstring (#271)
                h, st = layer.forward_prefill(h, state=st_in)
                new_state.append(st)
            h = self.norm_f(h)
            if last_only:
                h = h[:, -1]                                 # (B, d_model) -> logits (B, V)
            return self._head(h), new_state

        if state is not None:
            layer_states, engram_hist_in, engram_convs_in = state
        else:
            layer_states = [None] * len(self.layers)
            engram_hist_in = None
            engram_convs_in = None
        engram_indices = self._engram_indices_seq(ids, None, history=engram_hist_in)
        engram_conv_states = []
        for i, (layer, st_in) in enumerate(zip(self.layers, layer_states)):
            e_idx = self._engram_layer_map.get(i)
            if e_idx is not None:
                eblk = self.engram_blocks[e_idx]
                self._fsdp_unshard(eblk)
                est_in = engram_convs_in[e_idx] if engram_convs_in is not None else None
                h, est = eblk.forward_prefill(h, engram_indices, conv_state=est_in)
                engram_conv_states.append(est)
            self._fsdp_unshard(layer)
            h, st = layer.forward_prefill(h, state=st_in)
            new_state.append(st)
        B_, L = ids.shape
        hist_len = self.config.engram_max_order - 1
        if engram_hist_in is not None:
            if hist_len > 0:
                engram_hist = torch.cat(
                    [engram_hist_in.to(torch.int64), ids.to(torch.int64)], dim=1
                )[:, -hist_len:]
            else:
                engram_hist = ids.new_zeros((B_, 0), dtype=torch.int64)
        elif L >= hist_len:
            engram_hist = ids[:, -hist_len:].to(torch.int64)
        else:
            engram_hist = F.pad(ids.to(torch.int64), (hist_len - L, 0))
        h = self.norm_f(h)
        if last_only:
            h = h[:, -1]
        return self._head(h), (new_state, engram_hist, engram_conv_states)

    def _prefill_attn_res(
        self,
        ids: Array,
        h0: Array,
        *,
        state: Optional[State] = None,
        last_only: bool = False,
    ) -> Tuple[Array, State]:
        self._fsdp_unshard(self.attn_res)
        bank: List[Array] = [h0]
        partial: Optional[Array] = None
        block_size = self.config.attn_res_block_size
        n_layers = len(self.layers)
        new_state = []
        if self._use_engram:
            if state is not None:
                layer_states, engram_hist_in, engram_convs_in = state
            else:
                layer_states = [None] * n_layers
                engram_hist_in = None
                engram_convs_in = None
            engram_indices = self._engram_indices_seq(ids, None, history=engram_hist_in)
        else:
            layer_states = state if state is not None else [None] * n_layers
            engram_hist_in = None
            engram_convs_in = None
            engram_indices = None
        engram_conv_states = []

        if self.config.attn_res_granularity == "sublayer":
            for i, (layer, st_in) in enumerate(zip(self.layers, layer_states)):
                h_mix = self.attn_res.read(2 * i, bank, partial, self._cd)
                e_delta = None
                if engram_indices is not None:
                    e_idx = self._engram_layer_map.get(i)
                    if e_idx is not None:
                        eblk = self.engram_blocks[e_idx]
                        self._fsdp_unshard(eblk)
                        est_in = engram_convs_in[e_idx] if engram_convs_in is not None else None
                        e_delta, est = eblk.forward_prefill(
                            h_mix, engram_indices, conv_state=est_in, return_delta=True
                        )
                        engram_conv_states.append(est)
                        h_mix = h_mix + e_delta
                self._fsdp_unshard(layer)
                d_mix, st = layer.mixer.forward_prefill(h_mix, state=st_in, return_delta=True)
                new_state.append(st)
                if e_delta is not None:
                    d_mix = e_delta + d_mix
                partial = d_mix if partial is None else (partial + d_mix)

                h_moe = self.attn_res.read(2 * i + 1, bank, partial, self._cd)
                d_moe, _ = layer.moe.forward_prefill(h_moe, return_delta=True)
                partial = partial + d_moe

                if (i + 1) % block_size == 0:
                    bank.append(partial)
                    partial = None
            h_out = self.attn_res.read(2 * n_layers, bank, partial, self._cd)
        else:
            for i, (layer, st_in) in enumerate(zip(self.layers, layer_states)):
                h_in = self.attn_res.read(i, bank, partial, self._cd)
                e_delta = None
                if engram_indices is not None:
                    e_idx = self._engram_layer_map.get(i)
                    if e_idx is not None:
                        eblk = self.engram_blocks[e_idx]
                        self._fsdp_unshard(eblk)
                        est_in = engram_convs_in[e_idx] if engram_convs_in is not None else None
                        e_delta, est = eblk.forward_prefill(
                            h_in, engram_indices, conv_state=est_in, return_delta=True
                        )
                        engram_conv_states.append(est)
                        h_in = h_in + e_delta
                self._fsdp_unshard(layer)
                delta, st = layer.forward_prefill(h_in, state=st_in, return_delta=True)
                new_state.append(st)
                if e_delta is not None:
                    delta = e_delta + delta
                partial = delta if partial is None else (partial + delta)
                if (i + 1) % block_size == 0:
                    bank.append(partial)
                    partial = None
            h_out = self.attn_res.read(n_layers, bank, partial, self._cd)

        h_out = self.norm_f(h_out)
        if last_only:
            h_out = h_out[:, -1]
        if not self._use_engram:
            return self._head(h_out), new_state
        B_, L = ids.shape
        hist_len = self.config.engram_max_order - 1
        if engram_hist_in is not None:
            if hist_len > 0:
                engram_hist = torch.cat(
                    [engram_hist_in.to(torch.int64), ids.to(torch.int64)], dim=1
                )[:, -hist_len:]
            else:
                engram_hist = ids.new_zeros((B_, 0), dtype=torch.int64)
        elif L >= hist_len:
            engram_hist = ids[:, -hist_len:].to(torch.int64)
        else:
            engram_hist = F.pad(ids.to(torch.int64), (hist_len - L, 0))
        return self._head(h_out), (new_state, engram_hist, engram_conv_states)

    def _step_attn_res(
        self, ids: Array, h0: Array, state: State, *, return_hidden: bool = False, reset_mask: Array = None
    ) -> Union[Tuple[Array, State], Tuple[Array, State, Array]]:
        self._fsdp_unshard(self.attn_res)
        bank: List[Array] = [h0]
        partial: Optional[Array] = None
        block_size = self.config.attn_res_block_size
        n_layers = len(self.layers)

        if self._use_engram:
            layer_states, engram_hist, engram_convs = state
            engram_indices, new_hist = self._engram_indices_step(ids, engram_hist, reset_mask=reset_mask)
            new_engram_convs = []
        else:
            layer_states = state
            engram_indices = None
            new_hist = None
            new_engram_convs = None
        new_layer_states = []

        if self.config.attn_res_granularity == "sublayer":
            for i, (layer, st) in enumerate(zip(self.layers, layer_states)):
                h_mix = self.attn_res.read(2 * i, bank, partial, self._cd)
                e_delta = None
                if self._use_engram:
                    e_idx = self._engram_layer_map.get(i)
                    if e_idx is not None:
                        eblk = self.engram_blocks[e_idx]
                        self._fsdp_unshard(eblk)
                        e_delta, est = eblk.step(
                            h_mix, engram_indices, engram_convs[e_idx],
                            reset_mask=reset_mask, return_delta=True
                        )
                        new_engram_convs.append(est)
                        h_mix = h_mix + e_delta
                self._fsdp_unshard(layer)
                if isinstance(layer.mixer, GDN2Block):
                    d_mix, st2 = layer.mixer.step(h_mix, st, reset_mask=reset_mask, return_delta=True)
                else:
                    d_mix, st2 = layer.mixer.step(h_mix, st, return_delta=True)
                new_layer_states.append(st2)
                if e_delta is not None:
                    d_mix = e_delta + d_mix
                partial = d_mix if partial is None else (partial + d_mix)

                h_moe = self.attn_res.read(2 * i + 1, bank, partial, self._cd)
                d_moe, _ = layer.moe.step(h_moe, None, return_delta=True)
                partial = partial + d_moe

                if (i + 1) % block_size == 0:
                    bank.append(partial)
                    partial = None
            h_out = self.attn_res.read(2 * n_layers, bank, partial, self._cd)
        else:
            for i, (layer, st) in enumerate(zip(self.layers, layer_states)):
                h_in = self.attn_res.read(i, bank, partial, self._cd)
                e_delta = None
                if self._use_engram:
                    e_idx = self._engram_layer_map.get(i)
                    if e_idx is not None:
                        eblk = self.engram_blocks[e_idx]
                        self._fsdp_unshard(eblk)
                        e_delta, est = eblk.step(
                            h_in, engram_indices, engram_convs[e_idx],
                            reset_mask=reset_mask, return_delta=True
                        )
                        new_engram_convs.append(est)
                        h_in = h_in + e_delta
                self._fsdp_unshard(layer)
                if isinstance(layer, (GDN2Block, PairedBlock)):
                    delta, st2 = layer.step(h_in, st, reset_mask=reset_mask, return_delta=True)
                else:
                    delta, st2 = layer.step(h_in, st, return_delta=True)
                new_layer_states.append(st2)
                if e_delta is not None:
                    delta = e_delta + delta
                partial = delta if partial is None else (partial + delta)
                if (i + 1) % block_size == 0:
                    bank.append(partial)
                    partial = None
            h_out = self.attn_res.read(n_layers, bank, partial, self._cd)

        h_norm = self.norm_f(h_out)
        logits = self._head(h_norm)
        new_state = (new_layer_states, new_hist, new_engram_convs) if self._use_engram else new_layer_states
        if return_hidden:
            return logits, new_state, h_norm
        return logits, new_state

    def step(self, token: Array, state: State, *, return_hidden: bool = False,
             reset_mask: Array = None) -> Union[Tuple[Array, State], Tuple[Array, State, Array]]:
        ids = torch.as_tensor(np.asarray(token), dtype=torch.long, device=self._device)
        h = _cast(self.embedding(ids), self._cd)
        if self._use_block_attn_res:
            return self._step_attn_res(ids, h, state, return_hidden=return_hidden, reset_mask=reset_mask)
        if not self._use_engram:
            new_state = []
            for layer, st in zip(self.layers, state):
                self._fsdp_unshard(layer)     # see _fsdp_unshard's docstring (#271)
                if isinstance(layer, (GDN2Block, PairedBlock)):
                    h, st2 = layer.step(h, st, reset_mask=reset_mask)
                else:
                    h, st2 = layer.step(h, st)
                new_state.append(st2)
            h_norm = self.norm_f(h)
            logits = self._head(h_norm)
            if return_hidden:
                return logits, new_state, h_norm
            return logits, new_state

        layer_states, engram_hist, engram_convs = state
        engram_indices, new_hist = self._engram_indices_step(ids, engram_hist, reset_mask=reset_mask)
        new_layer_states = []
        new_engram_convs = []
        for i, (layer, st) in enumerate(zip(self.layers, layer_states)):
            e_idx = self._engram_layer_map.get(i)
            if e_idx is not None:
                eblk = self.engram_blocks[e_idx]
                self._fsdp_unshard(eblk)
                h, est = eblk.step(h, engram_indices, engram_convs[e_idx], reset_mask=reset_mask)
                new_engram_convs.append(est)
            self._fsdp_unshard(layer)
            if isinstance(layer, (GDN2Block, PairedBlock)):
                h, st2 = layer.step(h, st, reset_mask=reset_mask)
            else:
                h, st2 = layer.step(h, st)
            new_layer_states.append(st2)
        h_norm = self.norm_f(h)
        logits = self._head(h_norm)
        new_state = (new_layer_states, new_hist, new_engram_convs)
        if return_hidden:
            return logits, new_state, h_norm
        return logits, new_state

    def step_mtp(
        self, h_last: Array, token_pred: Array, state: Optional[State] = None, depth: int = 1
    ) -> Tuple[Array, State]:
        if not (1 <= depth <= len(self.mtp_blocks)):
            raise ValueError(f"depth={depth} invalid for mtp_blocks of length {len(self.mtp_blocks)}")
        h_t = (
            h_last.detach().to(device=self._device, dtype=torch.float32)
            if isinstance(h_last, torch.Tensor)
            else torch.as_tensor(np.asarray(h_last), dtype=torch.float32, device=self._device)
        )
        if state is None:
            state = self.init_mtp_state(h_t.shape[0], depth=depth)
        pred_tok = (
            token_pred.detach().to(device=self._device, dtype=torch.long)
            if isinstance(token_pred, torch.Tensor)
            else torch.as_tensor(np.asarray(token_pred), dtype=torch.long, device=self._device)
        )
        if pred_tok.ndim == 0:
            pred_tok = pred_tok.unsqueeze(0)
        embed = _cast(self.embedding(pred_tok), self._cd)
        self._fsdp_unshard(self.embedding)
        shared_weight = self.embedding.weight if self._tie_embeddings else self.lm_head.weight
        return self.mtp_blocks[depth - 1].step(h_t, embed, state, shared_embedding_weight=shared_weight)

    def init_mtp_state(self, batch_size: int, depth: int = 1) -> State:
        """Fresh recurrent state for the MTP block at specified depth."""
        c = self.config
        di, k = c.d_inner, c.d_conv
        H, P, N = c.n_heads, c.head_dim, c.d_state
        dev = self._device
        return (torch.zeros((batch_size, k - 1, di), device=dev),
                torch.zeros((batch_size, H, P, N), device=dev))

    def verify_block(self, tokens: Sequence[int], state: State):
        """Speculative-decoding verify pass: consume tokens through the step recurrence."""
        toks = [int(t) for t in tokens]
        logits_list, state_list = [], []
        h_state = state
        for tok in toks:
            logit, h_state = self.step(torch.as_tensor([tok], device=self._device), h_state)
            logits_list.append(logit)
            state_list.append(h_state)
        return logits_list, state_list

    def eval_batch_ce(self, inputs: Array, targets: Array) -> float:
        """Fast on-device cross-entropy evaluation: avoids transferring full (B, L, V) logits to host."""
        with torch.no_grad():
            logits = self.forward(inputs)
            V = logits.shape[-1]
            t = torch.as_tensor(np.asarray(targets), dtype=torch.long, device=logits.device).reshape(-1)
            ce = F.cross_entropy(logits.reshape(-1, V).float(), t, reduction="mean")
            return float(ce.item())

    def eval_token_ce(
        self, token_batch: Array, targets: Array, seg_ids: Array = None
    ) -> np.ndarray:
        """No-grad per-token fp32 cross-entropy returning `(B, L)` `float32` NumPy (#549)."""
        with torch.no_grad():
            logits = self.forward(token_batch, seg_ids)
            # Drain transient forward-pass stats so scoring never pollutes a subsequent train step.
            self.pop_moe_routing_stats()
            self.pop_moe_seq_aux_loss()
            self.pop_attention_max_logits()
            B, L, V = logits.shape
            t = torch.as_tensor(
                np.asarray(targets), dtype=torch.long, device=logits.device
            ).reshape(-1)
            ce = F.cross_entropy(
                logits.reshape(-1, V).float(), t, reduction="none"
            ).reshape(B, L)
            return ce.detach().cpu().numpy().astype(np.float32, copy=False)

    def eval_masked_batch_ce(self, inputs: Array, targets: Array, mask: Array) -> Tuple[float, float]:
        """Fast on-device masked cross-entropy evaluation: returns (total_weighted_ce, total_mask_weight)."""
        with torch.no_grad():
            logits = self.forward(inputs)
            V = logits.shape[-1]
            device = logits.device
            t = torch.as_tensor(np.asarray(targets), dtype=torch.long, device=device).reshape(-1)
            ce = F.cross_entropy(logits.reshape(-1, V).float(), t, reduction="none")
            m = torch.as_tensor(np.asarray(mask), dtype=torch.float32, device=device).reshape(-1)
            wsum = float(m.sum().item())
            if wsum == 0.0:
                return 0.0, 0.0
            tot = float((ce * m).sum().item())
            return tot, wsum


    # --- distillation matching accessors (#100) ------------------------------
    def hidden_states(self, token_batch: Array) -> Tuple[Array, ...]:
        """Per-layer hidden states for the `hidden-align` stage: the embedding output followed
        by each layer's output (length n_layers + 1) — the HF/teacher convention. Uses
        `_layer_forward` so grad_checkpoint is respected (torch port of
        `mlx_backend.MLXMambaModel.hidden_states`)."""
        ids = torch.as_tensor(np.asarray(token_batch), dtype=torch.long, device=self._device)
        h = _cast(self.embedding(ids), self._cd)
        hs = [h]
        engram_indices = self._engram_indices_seq(ids, None) if self._use_engram else None
        for i, layer in enumerate(self.layers):
            if self._use_engram:
                e_idx = self._engram_layer_map.get(i)
                if e_idx is not None:
                    h = self._engram_forward(self.engram_blocks[e_idx], h, engram_indices)
            h = self._layer_forward(layer, h)
            hs.append(h)
        return tuple(hs)

    def mixing_matrices(self, token_batch: Array) -> List[Tuple[int, Array]]:
        """For the `mixing-match` stage: each Mamba layer's head-averaged mixing matrix
        `(B, L, L)` paired with its layer index. Attention AND MoE layers are skipped
        (`MoEBlock` has no `mixing_matrix` — it is pointwise, not a mixer). Torch port of
        `mlx_backend.MLXMambaModel.mixing_matrices`."""
        ids = torch.as_tensor(np.asarray(token_batch), dtype=torch.long, device=self._device)
        h = _cast(self.embedding(ids), self._cd)
        engram_indices = self._engram_indices_seq(ids, None) if self._use_engram else None
        out: List[Tuple[int, Array]] = []
        for i, layer in enumerate(self.layers):
            if self._use_engram:
                e_idx = self._engram_layer_map.get(i)
                if e_idx is not None:
                    h = self._engram_forward(self.engram_blocks[e_idx], h, engram_indices)
            mixer = layer.mixer if isinstance(layer, PairedBlock) else layer
            if isinstance(mixer, MambaBlock):
                out.append((i, mixer.mixing_matrix(h).mean(dim=1)))     # head-average -> (B,L,L)
            h = self._layer_forward(layer, h)
        return out

    # --- Loss-Free-Balancing accessors (#213/#214), torch mirrors of the MLX ones ----
    def moe_blocks(self) -> List["MoEBlock"]:
        return [
            l.moe if isinstance(l, PairedBlock) else l
            for l in self.layers
            if isinstance(l, (MoEBlock, PairedBlock))
        ]

    def set_moe_biases(self, biases: List[List[float]]) -> None:
        blocks = self.moe_blocks()
        if len(biases) != len(blocks):
            raise ValueError(
                f"got {len(biases)} bias vectors for {len(blocks)} MoE layers."
            )
        for block, vec in zip(blocks, biases):
            block.set_route_bias(vec)

    def moe_biases(self) -> List[List[float]]:
        return [block.route_bias() for block in self.moe_blocks()]

    def set_moe_load_counting(self, flag: bool) -> None:
        for block in self.moe_blocks():
            block.set_load_counting(flag)

    def pop_moe_load(self) -> List[List[float]]:
        return [block.pop_load() for block in self.moe_blocks()]

    def pop_moe_routing_stats(self) -> List[dict]:
        """Per-MoE-layer routing diagnostics since the last pop, in layer order (#217).
        Torch mirror of `MLXMambaModel.pop_moe_routing_stats` — see there for the
        contract. Batches device->host transfers across all MoE layers (at most 2 syncs
        total instead of 2 per layer)."""
        blocks = self.moe_blocks()
        if not blocks:
            return []
        raw = [block.pop_routing_stats_tensors() for block in blocks]
        counts_list = torch.stack([r[0] for r in raw], dim=0).tolist()
        meta_list = torch.stack(
            [torch.stack([r[1].to(torch.float64), r[2].to(torch.float64)]) for r in raw],
            dim=0,
        ).tolist()
        out: List[dict] = []
        for idx, (ent_sum, n_f) in enumerate(meta_list):
            n = int(round(n_f))
            total = float(ent_sum) if n else 0.0
            out.append({
                "load": counts_list[idx],
                "entropy": (total / n) if n else None,
                "n_tokens": n,
            })
        return out

    def pop_moe_seq_aux_loss(self) -> Optional[Array]:
        """Return and clear the differentiable sequence-wise MoE balance loss from the
        most recent forward pass (#491), or `None` when inactive."""
        aux = self._last_seq_aux_loss
        self._last_seq_aux_loss = None
        return aux

    def set_moe_routing_record(self, flag: bool) -> None:
        """Enable/disable rollout top_k routing recording on every MoE block (#488 R3)."""
        for block in self.moe_blocks():
            block.set_routing_record(flag)

    def pop_moe_recorded_routing(self) -> List[List[np.ndarray]]:
        """Return and clear recorded rollout top_k routing per MoE layer (#488 R3)."""
        return [block.pop_recorded_routing() for block in self.moe_blocks()]

    def set_moe_replay_routing(
        self, routing: Optional[Sequence[Optional[np.ndarray]]]
    ) -> None:
        """Set or clear per-layer replay top_k routing on every MoE block (#488 R3)."""
        blocks = self.moe_blocks()
        if routing is None:
            for block in blocks:
                block.set_replay_routing(None)
            return
        if len(routing) != len(blocks):
            raise ValueError(
                f"got {len(routing)} replay routing arrays for {len(blocks)} MoE layers."
            )
        for block, layer_ids in zip(blocks, routing):
            block.set_replay_routing(layer_ids)

    def attention_blocks(self) -> List[AttentionBlock]:
        """Hybrid attention blocks in layer order (for MuonClip QK-clip, #457)."""
        out: List[AttentionBlock] = []
        for layer in self.layers:
            mixer = layer.mixer if isinstance(layer, PairedBlock) else layer
            if isinstance(mixer, AttentionBlock):
                out.append(mixer)
        return out

    def set_qk_clip_tracking(self, flag: bool) -> None:
        for block in self.attention_blocks():
            block.set_qk_clip_tracking(flag)

    def pop_attention_max_logits(self) -> List[Optional[torch.Tensor]]:
        return [block.pop_qk_max_logits() for block in self.attention_blocks()]

    def set_ep_group(self, group) -> None:
        """Give every MoE block the expert-parallel process group its all-to-all
        dispatch (`MoEBlock._moe_gather_ep`, #271) uses. Called once by
        `cuda_distributed`/`scripts/train_dist.py` after the process group exists —
        model construction happens before that, so this can't be a constructor arg."""
        for block in self.moe_blocks():
            block.ep_group = group

    def init_state(self, batch_size: int) -> State:
        c = self.config
        di, k = c.d_inner, c.d_conv
        H, P, N = c.n_heads, c.head_dim, c.d_state
        Ha_kv, Dh = c.n_kv_heads_resolved, c.attn_head_dim
        dev = self._device
        # Per Mamba layer: (conv window (B,k-1,di), SSM state (B,H,P,N)), fp32.
        # Per attention layer: a zero-length KV cache (k,v), each (B,Ha_kv,0,Dh), grown by step.
        # Per MoE layer (sequential mode): a zero-length placeholder pair (stateless FFN).
        def layer_state(i):
            if c.is_attention_layer(i):
                if c.use_mla:
                    dc = c.mla_latent_dim_resolved
                    dr = c.mla_rope_dim_resolved
                    return (torch.zeros((batch_size, 1, 0, dc), device=dev),
                            torch.zeros((batch_size, 1, 0, dr), device=dev))
                z = torch.zeros((batch_size, Ha_kv, 0, Dh), device=dev)
                return (z, z)
            if c.block_mode != "paired" and c.is_moe_layer(i):
                z = torch.zeros((batch_size, 0), device=dev)
                return (z, z)                     # keeps tuple structure valid
            if c.recurrent_mixer == "gdn2":
                Hg, Dg, dg = c.gdn_n_heads_resolved, c.gdn_head_dim, c.gdn_d_inner
                conv_s = torch.zeros((batch_size, c.gdn_conv_width - 1, 3 * dg), dtype=torch.float32, device=dev)
                S_s = torch.zeros((batch_size, Hg, Dg, Dg), dtype=torch.float32, device=dev)
                prev_v = (
                    torch.zeros((batch_size, Hg, Dg), dtype=torch.float32, device=dev)
                    if c.gdn_use_trapezoidal
                    else torch.zeros((batch_size, 0), dtype=torch.float32, device=dev)
                )
                pos_s = torch.zeros((batch_size,), dtype=torch.int32, device=dev)
                return (conv_s, S_s, prev_v, pos_s)
            return (torch.zeros((batch_size, k - 1, di), device=dev),
                    torch.zeros((batch_size, H, P, N), device=dev))
        layer_states = [layer_state(i) for i in range(self.config.n_layers)]
        if not self._use_engram:
            return layer_states
        engram_hist = torch.zeros((batch_size, c.engram_max_order - 1), dtype=torch.int64, device=dev)
        engram_convs = [
            torch.zeros((batch_size, c.engram_conv_width - 1, c.d_model), dtype=torch.float32, device=dev)
            if c.engram_conv_width > 0
            else torch.zeros((batch_size, 0), dtype=torch.float32, device=dev)
            for _ in c.engram_layers
        ]
        return (layer_states, engram_hist, engram_convs)

    def get_state(self) -> State:
        return self._state

    def set_state(self, state: State) -> None:
        self._state = state

    def clone_state(self, state: State) -> State:
        # torch `step` is not immutable, so deep-copy the buffers: the snapshot must not
        # be aliased by later steps.
        if self._use_engram:
            layer_states, engram_hist, engram_convs = state
            return (
                [tuple(t.clone() for t in st) for st in layer_states],
                engram_hist.clone(),
                [c.clone() for c in engram_convs],
            )
        return [tuple(t.clone() for t in st) for st in state]

    def save(self, path: str) -> None:
        from ..train.checkpoint import save_weights
        save_weights(self._portable_state_dict(), path, config=self.config)

    def load(self, path: str) -> None:
        from ..train.checkpoint import load_weights
        load_weights(self, path)

    # --- portable bridge: keep the MLX-canonical layout so MLX<->torch round-trips. ---
    def _portable_state_dict(self) -> dict:
        # {name: numpy}. The only layout difference vs MLX is the depthwise conv weight:
        # torch is (out, in/groups, k); MLX is (out, k, in/groups). Emit MLX layout.
        #
        # Under FSDP2 (#271) `v` is a DTensor (a per-rank SHARD, global shape). Calling
        # `.full_tensor()` is a COLLECTIVE gather back to the full tensor — EVERY rank
        # must reach this line (see `cuda_distributed.gather_portable_state_dict`'s
        # docstring); a rank-0-only call here would deadlock the others. Plain
        # `nn.Parameter`s (the non-distributed / world_size==1 path) have no
        # `full_tensor` attribute and are untouched, so this is a strict no-op there.
        out = {}
        fused_id_map: dict[str, tuple[list[int], int]] = {}
        for i, layer in enumerate(self.layers):
            if isinstance(layer, PairedBlock) and layer.moe._use_fused_3d:
                fused_id_map[f"layers.{i}.moe"] = (layer.moe._local_expert_ids, layer.moe.experts.d_ff)
            elif isinstance(layer, MoEBlock) and layer._use_fused_3d:
                fused_id_map[f"layers.{i}"] = (layer._local_expert_ids, layer.experts.d_ff)
        for k, v in self.named_parameters():
            arr = v.detach()
            if hasattr(arr, "full_tensor"):
                arr = arr.full_tensor()
            arr = arr.to("cpu")
            if k.endswith(".experts.w_gate_up"):
                prefix = k[: -len(".experts.w_gate_up")]
                local_ids, d_ff = fused_id_map[prefix]
                for idx, gid in enumerate(local_ids):
                    out[f"{prefix}.experts.{gid}.gate.weight"] = arr[idx, :, :d_ff].t().contiguous().numpy()
                    out[f"{prefix}.experts.{gid}.up.weight"] = arr[idx, :, d_ff:].t().contiguous().numpy()
                continue
            if k.endswith(".experts.w_down"):
                prefix = k[: -len(".experts.w_down")]
                local_ids, _ = fused_id_map[prefix]
                for idx, gid in enumerate(local_ids):
                    out[f"{prefix}.experts.{gid}.down.weight"] = arr[idx].t().contiguous().numpy()
                continue
            if k.endswith(".conv.weight"):
                arr = arr.transpose(1, 2)            # (out,1,k) -> (out,k,1)
            out[k] = arr.numpy()
        # Expert parallel (#271): this rank's `named_parameters()` above only yields ITS
        # OWN local expert shard (see MoEBlock.__init__'s ModuleDict). Merging every
        # rank's shard into one unsharded dict is `cuda_distributed.
        # gather_portable_state_dict`'s job (a `gather_object` to the EP group's rank 0,
        # called from the checkpoint-save path) — NOT this method's, so a plain
        # single-rank call here still returns exactly this rank's params, matching
        # every pre-#271 caller (sizing tests, `--init`, non-distributed saves).
        # Loss-Free-Balancing bias (#213 D3): rides in the PORTABLE weights, not the
        # resume bundle — it is routing state that changes the model's function at
        # inference. `_route_bias` is a non-persistent buffer (see MoEBlock.__init__),
        # so it never appears in `named_parameters()` above; emitted explicitly, and only
        # for a block whose bias is ACTIVE — an unconditional key would break
        # `sum(v.size) == cfg.num_parameters()` (tests/test_moe.py / test_sizing.py), and
        # the bias genuinely is not a parameter, so it does not belong in
        # `num_parameters()` either way. Mirrors `mlx_backend.py:986-1003`.
        for i, layer in enumerate(self.layers):
            moe_blk = layer.moe if isinstance(layer, PairedBlock) else layer
            if isinstance(moe_blk, MoEBlock) and moe_blk._bias_active:
                out[f"{self._MOE_BIAS_PREFIX}{i}"] = moe_blk._route_bias.detach().cpu().numpy()
        return out

    def _load_portable(
        self,
        weights: dict,
        *,
        skip_keys: Optional[set] = None,
        allow_missing_mtp: bool = False,
    ) -> None:
        # Pop the non-parameter route-bias keys FIRST — they must never reach
        # `load_state_dict`, which only knows about the real parameter/buffer tree and
        # would raise (strict=True) on an unexpected key. Absent keys (an old checkpoint,
        # balancing off, a dense model) simply leave every block inactive. Mirrors
        # `mlx_backend.py:1005-1028`.
        if not skip_keys and getattr(self, "engram_blocks", None):
            for blk in self.engram_blocks:
                blk.clear_int8_tables()
        biases, tensors = {}, {}
        for k, v in weights.items():
            if skip_keys and k in skip_keys:
                continue
            if k.startswith(self._MOE_BIAS_PREFIX):
                biases[int(k[len(self._MOE_BIAS_PREFIX):])] = v
                continue
            t = torch.as_tensor(np.asarray(v))
            if k.endswith(".conv.weight"):
                t = t.transpose(1, 2)                # (out,k,1) -> (out,1,k)
            tensors[k] = t
        for i, layer in enumerate(self.layers):
            moe_blk = layer.moe if isinstance(layer, PairedBlock) else layer
            prefix = f"layers.{i}.moe" if isinstance(layer, PairedBlock) else f"layers.{i}"
            if isinstance(moe_blk, MoEBlock) and moe_blk._use_fused_3d:
                if f"{prefix}.experts.w_gate_up" not in tensors:
                    gu_list, dn_list = [], []
                    for gid in moe_blk._local_expert_ids:
                        gk = f"{prefix}.experts.{gid}.gate.weight"
                        uk = f"{prefix}.experts.{gid}.up.weight"
                        dk = f"{prefix}.experts.{gid}.down.weight"
                        if gk in tensors and uk in tensors and dk in tensors:
                            g_w = tensors.pop(gk)
                            u_w = tensors.pop(uk)
                            d_w = tensors.pop(dk)
                            gu_list.append(torch.cat([g_w, u_w], dim=0).t().contiguous())
                            dn_list.append(d_w.t().contiguous())
                    if len(gu_list) == len(moe_blk._local_expert_ids):
                        tensors[f"{prefix}.experts.w_gate_up"] = torch.stack(gu_list, dim=0)
                        tensors[f"{prefix}.experts.w_down"] = torch.stack(dn_list, dim=0)
        if self._ep_size > 1:
            # Expert parallel (#271): a merged checkpoint carries EVERY rank's experts,
            # but this rank's module only declares its own shard (see
            # MoEBlock.__init__'s ModuleDict). Keep only the keys this rank's
            # state_dict actually has — silently dropping the rest is safe (every OTHER
            # rank keeps the keys IT needs); a genuinely missing local key still raises
            # via strict=True below, so this can't hide a real problem.
            local_keys = set(self.state_dict().keys())
            tensors = {k: v for k, v in tensors.items() if k in local_keys}
        # FSDP2 (#271): a DTensor parameter can't accept a plain full tensor via the
        # ordinary in-place copy `load_state_dict` does — reshard the incoming full
        # tensor to match each param's mesh/placement first, the inverse of
        # `_portable_state_dict`'s `.full_tensor()` gather. Plain (non-distributed)
        # params have no `device_mesh` and are untouched.
        current = dict(self.named_parameters())
        for k, t in list(tensors.items()):
            p = current.get(k)
            if p is not None and hasattr(p, "device_mesh"):
                from torch.distributed.tensor import distribute_tensor
                tensors[k] = distribute_tensor(t.to(p.dtype), p.device_mesh, p.placements)
        if skip_keys or allow_missing_mtp:
            incompatible = self.load_state_dict(tensors, strict=False)
            allowed_skip = set(skip_keys) if skip_keys else set()
            extra_missing = [
                k for k in incompatible.missing_keys
                if k not in allowed_skip and not (allow_missing_mtp and k.startswith("mtp_blocks."))
            ]
            if extra_missing or incompatible.unexpected_keys:
                raise RuntimeError(
                    f"load_state_dict mismatch (skip_keys={sorted(allowed_skip)}, "
                    f"allow_missing_mtp={allow_missing_mtp}): "
                    f"missing={sorted(extra_missing)}, unexpected={sorted(incompatible.unexpected_keys)}"
                )
        else:
            self.load_state_dict(tensors, strict=True)
        if not any(hasattr(p, "device_mesh") for p in self.parameters()):
            self.to(self._device)   # FSDP2 params already live on their mesh's device
        for i, vec in biases.items():
            # Check the key names a real MoE layer before indexing: a balanced checkpoint
            # loaded into a dense or differently-interleaved config would otherwise die on
            # an IndexError deep in the load, with nothing pointing at the real mismatch.
            moe_blk = None
            if 0 <= i < len(self.layers):
                moe_blk = self.layers[i].moe if isinstance(self.layers[i], PairedBlock) else self.layers[i]
            if not isinstance(moe_blk, MoEBlock):
                raise ValueError(
                    f"checkpoint has {self._MOE_BIAS_PREFIX}{i}, but layer {i} of this "
                    "config is not an MoE layer — the weights and the config disagree "
                    "about the MoE interleave."
                )
            moe_blk.set_route_bias(np.asarray(vec).reshape(-1).tolist())

    def _load_engram_int8_tables(self, engram_int8_map: dict) -> None:
        """Install per-row symmetric INT8 Engram tables on each `EngramBlock` (#550)."""
        engram_blocks = getattr(self, "engram_blocks", None) or []
        for e_idx, blk in enumerate(engram_blocks):
            q_list, s_list = [], []
            for t in range(blk.n_tables):
                key = f"engram_blocks.{e_idx}.engram_tables.{t}"
                if key not in engram_int8_map:
                    raise ValueError(f"missing INT8 Engram table key {key!r}")
                q, s = engram_int8_map[key]
                q_list.append(q)
                s_list.append(s)
            blk.load_int8_tables(q_list, s_list)

# Design

## Context

See `proposal.md` for motivation. All CUDA hardware kernels live inside the 8 permitted backend modules in `src/model/` (`tests/test_import_guard.py`). Placing the Triton grouped-GEMM kernels inside `src/model/cuda_backend.py` keeps the hardware-seam module list unchanged and requires zero new external dependencies (`triton` is bundled with PyTorch 2.8+).

```mermaid
flowchart TD
    G["_grouped_mm_fn()"] -->|GORGON_DISABLE_GROUPED_MM=1| NONE["None (unbind/split loop)"]
    G -->|GORGON_FORCE_TRITON_GROUPED_MM=1| TRITON["_triton_grouped_mm (SM 8.0 / 9.0 / 12.0)"]
    G -->|SM 9.0 probe OK| NATIVE["torch._grouped_mm (Hopper CUTLASS)"]
    G -->|SM 8.0 / 12.0 probe fail + triton OK| TRITON
    TRITON --> FWD["1-launch persistent fwd kernel<br/>Y[s:e] = A[s:e] @ B[e]"]
    TRITON --> DA["1-launch persistent dA kernel<br/>dA[s:e] = dY[s:e] @ B[e]^T"]
    TRITON --> DB["1-launch wgrad dB kernel<br/>dB[e] = A[s:e]^T @ dY[s:e]"]
```

## Goals / Non-Goals

**Goals:**
- Execute MoE routed expert GEMMs (`fwd`, `dA`, `dB`) in 1 CUDA kernel launch each on SM 8.0 (A100), SM 9.0 (H100/H200), and SM 12.0 (RTX 5090 / RTX PRO 5000 / RTX PRO 6000) with zero host sync.
- Handle empty experts (`offs[e] == offs[e-1]`) natively without hangs, NaNs, or `None` gradients.
- Eliminate the NCCL unknown-device warning in `src/model/cuda_distributed.py::init_distributed`.
- Prevent `--profile-steps` from exhausting container disks by gating `export_chrome_trace` behind `--profile-trace`.

**Non-Goals:**
- Fusing SwiGLU inside the grouped-GEMM epilogue (keep exact `grouped_mm(a, b, offs)` drop-in signature so `_run_grouped_mm_3d` and `_run_grouped_mm_experts` share one clean abstraction).
- Changing `torch._grouped_mm` priority on Hopper SM 9.0 where CUTLASS WGMMA is already native.

## Decisions

1. **Persistent tiled Triton kernel for `fwd` and `dA`** (`src/model/cuda_backend.py`):
   - *Decision:* Launch a persistent grid of `(NUM_SMS,)` (where `NUM_SMS = get_device_properties(device).multi_processor_count`) that iterates across `e = 0 .. E-1`, reads `[start, end)` from device `offs`, and claims `(pid_m, pid_n)` output tiles with stride `NUM_SMS`. Both `fwd` (`A @ B`) and `dA` (`dY @ B^T`) reuse the exact same kernel by passing `B`'s strides transposed (`stride_bk <-> stride_bn`).
   - *Alternative considered:* 3D grid `(max_m_tiles, n_tiles, E)`. Rejected because computing `max_m_tiles` requires a host-device sync (`counts.max().item()`).

2. **1-launch 2D-grid Triton kernel for `dB` (`wgrad`)** (`src/model/cuda_backend.py`):
   - *Decision:* Launch grid `(cdiv(K, BLOCK_K) * cdiv(N, BLOCK_N), E)` where each program computes one `(BLOCK_K, BLOCK_N)` tile of `dB[e] = A[start:end]^T @ dY[start:end]` by looping over `m ∈ [start, end)` in steps of `BLOCK_M` with FP32 accumulation. For empty experts (`start >= end`), the program writes `0.0` directly so `b.grad` is strictly finite and zero.
   - *Alternative considered:* Atomic `tl.atomic_add` across split-M CTAs. Rejected for BF16 determinism and simplicity; for `K=1536, N=2048, E=32` with `64×128` tiles, the grid already has `24 × 16 × 32 = 12,288` CTAs, saturating every SM on A100/H200/RTX 5090/RTX PRO 6000.

3. **Empty-expert guard compatibility** (`src/model/cuda_backend.py`):
   - *Decision:* Because `_triton_grouped_mm` handles empty experts natively in both forward and backward with zero host sync, `_should_guard_empty_experts` only needs to filter empty experts when `gmm_fn` is native `torch._grouped_mm` (not `_triton_grouped_mm`).

4. **NCCL `device_id` & `--profile-trace`** (`src/model/cuda_distributed.py`, `scripts/train_dist.py`):
   - *Decision:* Inspect `dist.init_process_group` signature once (via `inspect.signature`) and pass `device_id=torch.device(f"cuda:{local_rank}")` on CUDA when supported. Gate `prof.export_chrome_trace(...)` behind `--profile-trace` (`export_trace: bool = False` default in `_wrap_profiled_train_step`).

## Risks / Trade-offs

- [Triton JIT compile time on first step] → Two small kernels (`fwd/dA` + `dB`) compile once in ~1–2s and are cached in `/tmp/triton`.
- [Shared memory / register pressure on SM 8.0 vs SM 12.0] → Use conservative, well-balanced tile sizes (`BLOCK_M=64, BLOCK_N=64, BLOCK_K=64, num_warps=4, num_stages=3`) that fit cleanly within 48 KB–99 KB shared memory across SM 8.0, SM 9.0, and SM 12.0.

# Proposal

## Why

The low-cost GPU shootout (`6298c45`) revealed that PyTorch 2.8's `torch._grouped_mm` is restricted strictly to CUDA SM 9.0 (Hopper), raising `RuntimeError` on Ampere (A100 SM 8.0) and Blackwell workstation/consumer GPUs (RTX 5090 / RTX PRO 5000 / RTX PRO 6000 SM 12.0). Falling back to the 32-expert Python loop launches 59,212 `aten::mm` calls/step, leaving RTX PRO 6000 69% GPU-idle (`22.8s` CPU vs `7.1s` CUDA, `3,233 tok/s`) and making low-cost GPUs 2.4×–3.5× worse in `tok/s/$` than H200. Adding a persistent Triton grouped-GEMM kernel (forward, `dA`, and `dB` in 1 kernel launch each, zero host sync) unlocks SM 8.0 and SM 12.0 MoE training at full Tensor Core speed—targeting `3×–4×` lower `$/token` for Gorgon 0.1.0 Stage 1 (#573)—while also fixing two operational issues observed in shootout logs (NCCL `device_id` warning and `--profile-steps` Chrome trace disk exhaustion).

## What Changes

- **Persistent Triton grouped-GEMM kernel (`src/model/cuda_backend.py`)**:
  - Implement `_triton_grouped_mm(a, b, *, offs)` backed by a custom `torch.autograd.Function` with two 1-launch Triton kernels: a persistent tiled forward/`dA` kernel (zero host sync, arbitrary `m_e` including empty experts) and a 1-launch `dB` (`wgrad`) kernel (zeroing inactive expert slices to preserve Muon/FSDP2 zero-grad invariants).
  - Update `_grouped_mm_fn()` to select native `torch._grouped_mm` first when supported (SM 9.0), fall back automatically to `_triton_grouped_mm` on SM 8.0 / SM 12.0 when `triton` is available, and support `GORGON_FORCE_TRITON_GROUPED_MM=1` (for head-to-head benchmarking) and `GORGON_DISABLE_GROUPED_MM=1`.
- **NCCL `device_id` warning fix (`src/model/cuda_distributed.py`)**:
  - Pass `device_id=torch.device(f"cuda:{local_rank}")` to `dist.init_process_group(...)` on CUDA when supported by the active PyTorch version, eliminating the `ProcessGroupNCCL` unknown-device hang warning.
- **Profiler Chrome trace opt-in (`scripts/train_dist.py`)**:
  - Add `--profile-trace` (default `False`) so `--profile-steps` prints the top-25 operator table without writing a multi-GB `profiler_trace.json` unless explicitly requested, preventing container disk exhaustion (`Errno 28`).

### Non-Goals

- Adding third-party MoE libraries (`sonic-moe`, `scattermoe`) or changing `config/gorgon-0.1.0.yaml` or portable `safetensors` weight formats.
- Changing FP32 CPU/MLX parity paths (CPU/FP32 remains eager pure PyTorch).

### Affected GitHub Issues

- `#573` (Gorgon 0.1.0 Stage 1 Pretraining)

## Capabilities

### New Capabilities

*(None — extends `training/cuda-bf16-hotpath`.)*

### Modified Capabilities

- `training/cuda-bf16-hotpath`: Add requirements for portable Triton grouped-GEMM fallback across SM 8.0 / SM 9.0 / SM 12.0, NCCL `device_id` binding, and opt-in `--profile-trace` export.

## Impact

- **Code:** `src/model/cuda_backend.py`, `src/model/cuda_distributed.py`, `scripts/train_dist.py`.
- **Tests:** `tests/test_cuda_moe.py`, `tests/test_import_guard.py`.
- **Docs:** `docs/usage.md` (documenting `--profile-trace` and `GORGON_FORCE_TRITON_GROUPED_MM=1`).

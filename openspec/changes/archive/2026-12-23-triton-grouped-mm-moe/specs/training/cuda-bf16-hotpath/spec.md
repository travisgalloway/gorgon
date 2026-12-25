## ADDED Requirements

### Requirement: Portable Triton Grouped-GEMM Fallback Across SM 8.0, SM 9.0, and SM 12.0
When native `torch._grouped_mm` is unsupported on the active CUDA device (e.g., Ampere SM 8.0 or Blackwell SM 12.0 on PyTorch 2.8) or when `GORGON_FORCE_TRITON_GROUPED_MM=1` is set, `_grouped_mm_fn()` MUST return a differentiable Triton grouped-GEMM implementation executing forward, `dA`, and `dB` in one kernel launch each with zero host sync and exact zero gradients for empty experts, unless `GORGON_DISABLE_GROUPED_MM=1` is set.

#### Scenario: Triton grouped-GEMM activates when native grouped_mm probe fails
- **WHEN** `_grouped_mm_fn()` runs on CUDA SM >= 8 where native `torch._grouped_mm` raises `RuntimeError` and `triton` is available
- **THEN** `_grouped_mm_fn()` returns `_triton_grouped_mm` instead of `None`, avoiding the 32-expert Python matmul loop.

#### Scenario: Triton grouped-GEMM forward and backward match loop reference including empty experts
- **WHEN** `_triton_grouped_mm(a, b, offs=offs)` runs forward and backward on `(TotalM, K) x (E, K, N)` with one or more zero-token experts
- **THEN** outputs `y` and gradients `a.grad`, `b.grad` match the explicit loop reference within BF16/FP32 tolerance and empty experts receive exact zero gradients.

### Requirement: Explicit NCCL Device Binding in Distributed Init
`init_distributed()` in `src/model/cuda_distributed.py` MUST bind `torch.cuda.set_device(local_rank)` and pass `device_id=torch.device(f"cuda:{local_rank}")` to `dist.init_process_group` on CUDA when supported by the installed PyTorch build so NCCL does not emit unknown-device hang warnings.

#### Scenario: CUDA init_distributed passes device_id to init_process_group
- **WHEN** `init_distributed(backend="nccl")` runs on a CUDA host with `LOCAL_RANK=0`
- **THEN** `dist.init_process_group` receives `device_id=torch.device("cuda:0")`.

### Requirement: Opt-In Chrome Trace Export for Distributed Profiler
`scripts/train_dist.py --profile-steps` MUST print the rank-0 operator summary table without writing `profiler_trace.json` unless `--profile-trace` is explicitly passed, preventing container disk exhaustion during multi-step sweeps.

#### Scenario: Profile steps without --profile-trace skips JSON trace write
- **WHEN** `_wrap_profiled_train_step` runs with `export_trace=False` (default)
- **THEN** the profiler prints the operator summary table and does not create `profiler_trace.json`.

#### Scenario: Profile steps with --profile-trace exports Chrome trace
- **WHEN** `_wrap_profiled_train_step` runs with `export_trace=True`
- **THEN** `<out>/profiler_trace.json` is written on profiler finalization.

## ADDED Requirements

### Requirement: Zero-Graph-Break Compiled RMSNorm
Under `torch.compile` tracing (`torch.compiler.is_compiling() == True`), `RMSNorm` on CUDA MUST bypass the `@_dynamo_disable` Liger kernel wrapper and execute the pure-PyTorch FP32-reduced RMSNorm expression so TorchInductor fuses normalization with adjacent residual additions without Dynamo graph breaks, unless `GORGON_LIGER_IN_COMPILE=1` is set. Eager CUDA execution MUST continue using `LigerRMSNormFunction`, and FP32 execution MUST remain bit-identical.

#### Scenario: Compiled CUDA forward avoids Liger Dynamo graph break
- **WHEN** `RMSNorm.forward` runs on a non-FP32 CUDA tensor while `torch.compiler.is_compiling()` is `True` and `GORGON_LIGER_IN_COMPILE` is unset
- **THEN** `_call_liger_rms_norm` is NOT invoked and the pure-PyTorch FP32-reduced RMSNorm path executes and returns the input dtype.

#### Scenario: Eager CUDA forward retains Liger RMSNorm
- **WHEN** `RMSNorm.forward` runs on a non-FP32 CUDA tensor while `torch.compiler.is_compiling()` is `False`
- **THEN** `_call_liger_rms_norm` is invoked when Liger is available and not disabled via `GORGON_DISABLE_LIGER=1`.

### Requirement: Fused Causal Conv1D and SiLU in MambaBlock
On CUDA without document-boundary `seg_ids` when `causal_conv1d_fn` is available, `MambaBlock.forward` MUST invoke `causal_conv1d_fn` with `activation="silu"` and skip the separate post-conv `_silu` pass. When `seg_ids` is provided, on CPU, or when `causal_conv1d_fn` is unavailable, `MambaBlock` MUST preserve the existing unfused conv + `_silu` behavior.

#### Scenario: CUDA MambaBlock fuses conv1d and SiLU when seg_ids is None
- **WHEN** `MambaBlock.forward` runs on CUDA with `seg_ids=None` and `causal_conv1d_fn` available
- **THEN** `causal_conv1d_fn` is called with `activation="silu"`, no redundant post-conv `_silu` is applied, and outputs match the unfused reference within `1e-4` rel in FP32.

#### Scenario: Packed seg_ids preserves boundary-aware conv and separate SiLU
- **WHEN** `MambaBlock.forward` runs with non-None `seg_ids`
- **THEN** `_conv_seq_seg` followed by `_silu` executes so conv taps never bleed across packed document boundaries.

### Requirement: Zero-Token Expert Guard for Grouped Matmul
`_run_grouped_mm_3d` and `_run_grouped_mm_experts` MUST guard against zero-length expert slices in `offs` (PyTorch `#152668` / `#172439`) by filtering to active experts (`counts > 0`) whenever empty experts can occur (microbatch dispatch tokens `< E * 16`, Blackwell SM `>= 10`, or `GORGON_GUARD_EMPTY_EXPERTS=1`), without introducing a host sync on large Hopper/Ampere microbatches.

#### Scenario: Empty experts are filtered before grouped_mm dispatch
- **WHEN** `_run_grouped_mm_3d` or `_run_grouped_mm_experts` receives a `counts` vector containing one or more zeros under the active guard condition
- **THEN** `gmm_fn` receives strictly positive, monotonically increasing `offs` and only the corresponding active expert weight slices, and returns the exact output tensor matching the loop reference.

### Requirement: Distributed Training Throughput Sweep and Profiling CLI Controls
`MambaConfig` MUST support a validated `torch_compile_mode` field (`"default"`, `"reduce-overhead"`, `"max-autotune"`, `"max-autotune-no-cudagraphs"`; default `"default"`) wired into regional and full-model `torch.compile`. `scripts/train_dist.py` MUST expose `--chunk-size`, `--compile-mode`, and `--profile-steps` (rank-0 `torch.profiler` summary table and `<out>/profiler_trace.json` export).

#### Scenario: Invalid compile mode is rejected at config validation
- **WHEN** `MambaConfig(torch_compile_mode="invalid")` is constructed
- **THEN** a `ValueError` is raised listing the allowed compile modes.

#### Scenario: train_dist.py overrides chunk_size and compile_mode from CLI
- **WHEN** `scripts/train_dist.py` is invoked with `--chunk-size 128 --compile-mode max-autotune-no-cudagraphs --profile-steps 2`
- **THEN** `cfg.chunk_size` is set to `128`, `cfg.torch_compile_mode` is set to `"max-autotune-no-cudagraphs"`, and `args.profile_steps` is validated as `>= 0`.

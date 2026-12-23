# training/cuda-bf16-hotpath Specification

## Purpose

Define precision-safe BF16 CUDA execution invariants across Mamba-2 SSD scans, Liger fused linear cross-entropy, MoE token routing/dispatch, `BlockAttnRes`, FSDP2 mixed-precision wrapping, and 3D fused expert Muon updates so multi-GPU training achieves high Hopper Tensor Core MFU without violating FP32 parity or numerical stability contracts.

## Requirements

### Requirement: Precision-Safe FSDP2 MixedPrecisionPolicy Scoping
`wrap_backbone` in `src/model/cuda_distributed.py` MUST NOT apply `MixedPrecisionPolicy(param_dtype=torch.bfloat16)` to modules containing FP32-sensitive parameters (`MambaBlock`, `MoEBlock.router`, `MTPBlock`, `embedding`, `lm_head`). `SelectiveSSM._project` MUST defensively cast `dt_proj` weights/bias, `A_log`, and `D` to FP32 before projection and decay computation.

#### Scenario: FSDP2 BF16 wrapping preserves FP32 router and SSM parameters
- **WHEN** `wrap_backbone` wraps a BF16 paired `[Mamba-2 + MoE]` model on CUDA
- **THEN** `MambaBlock` and `MoEBlock.router` stay FP32-unsharded without dtype mismatch crashes, while `MoEBlock.experts`, `shared_experts`, and `AttentionBlock` use BF16 `param_dtype` with FP32 `reduce_dtype`.

### Requirement: 3D Fused Expert Muon Update Parity
`Muon.step()` in `src/model/cuda_muon.py` MUST orthogonalize `w_gate_up` (`(E, D, 2*d_ff)`) as independent `(D, d_ff)` gate and up matrices with `(d_ff, D)` update-norm scaling, and scale `w_down` (`(E, d_ff, D)`) using transposed `(D, d_ff)` dimensions so post-step weights match `nn.ModuleDict` experts within `<= 1e-4` rel in FP32.

#### Scenario: Post-step weights match between fused 3D and ModuleDict experts under Muon
- **WHEN** two identical models (`moe_fused_3d=True` vs `moe_fused_3d=False`) run one `Muon` optimizer step on identical FP32 inputs
- **THEN** their exported portable `safetensors` weights match within `1e-4` relative tolerance across all routed expert matrices.

### Requirement: BF16 Mamba-2 SSD Scan and Liger Fused CE Hot Paths
On CUDA BF16 training (`config.precision == "bf16"`), `SelectiveSSM._parallel_fused_cuda` MUST pass compute-dtype `X`, `B`, and `C` into `mamba_chunk_scan_combined` while keeping `delta`, `a`, and `D` in FP32, and `fused_linear_cross_entropy` MUST pass `flat_h.dtype` weights and activations into `LigerFusedLinearCrossEntropyLoss`. FP32 runs (`config.precision == "fp32"`) MUST remain bit-faithful to FP32 reference paths.

#### Scenario: FP32 numerical parity preserved while BF16 executes on Tensor Cores
- **WHEN** `config.precision == "fp32"`
- **THEN** `SelectiveSSM._parallel_fused_cuda` and `fused_linear_cross_entropy` execute in FP32 and match all existing conformance tests.
- **WHEN** `config.precision == "bf16"` on CUDA
- **THEN** `mamba_chunk_scan_combined` receives BF16 `X, B, C` with FP32 `dt, A, D`, and Liger FLCE receives BF16 hidden states and LM head weights with finite loss and gradients.

### Requirement: Fast MoE Dispatch, Safe QK-Max, and Compute-Dtype BlockAttnRes
- `MoEBlock._moe_gather` and `_moe_gather_ep` MUST invert `perm` in `O(N)` via `scatter_` instead of `O(N log N)` `argsort(perm)`, guard `torch._grouped_mm` with `% 8 == 0` alignment on `d_in` and `d_ff`, and on CUDA BF16 training use `torch.topk` and `flat_x.index_select(0, perm // k)` while keeping `argsort(..., stable=True)` and expand-gather on FP32/CPU.
- `AttentionBlock._record_qk_max` MUST avoid `fp16` pre-scale overflow by upcasting `fp16` inputs to FP32 and pre-scaling `q` before `matmul`.
- `BlockAttnRes.read()` MUST compute `V` and `key_norm` in compute dtype `cd` while keeping `(M, B, L)` logits and softmax in FP32.
- `scripts/train_dist.py --grad-checkpoint-mode` MUST set `cfg.grad_checkpoint = (mode != "none")` so CLI overrides work even when the YAML sets `grad_checkpoint: false`.

#### Scenario: FP16 QK-max tracking stays finite on large dot products
- **WHEN** `AttentionBlock._record_qk_max` runs on `fp16` inputs whose unscaled dot product exceeds `65504`
- **THEN** `_qk_max_logits` remains finite (no `inf` overflow).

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

### Requirement: FSDP2 ZeRO-2 Reshard Deferral Across Gradient Accumulation
When `wrap_backbone` wraps a model in ZeRO-2 mode (`reshard_after_forward=False`), `_accumulate_and_step` with `len(micro_batches) > 1` MUST call `set_reshard_after_backward(is_last)` on every FSDP2 module supporting it (restoring `True` in `finally:`) so unsharded weights stay resident across microbatches `0..n-2` instead of re-running `all_gather` on every microbatch. Under ZeRO-3 (`reshard_after_forward=True`), `set_reshard_after_backward` MUST NOT be disabled.

#### Scenario: ZeRO-2 grad_accum defers reshard until final microbatch
- **WHEN** `_accumulate_and_step` runs `n=3` microbatches on a ZeRO-2 FSDP2 model (`_fsdp_reshard_after_forward == False`)
- **THEN** `set_reshard_after_backward` is called with `[False, False, True]` (and restored to `True` in `finally:`), matching `set_requires_gradient_sync`.

#### Scenario: ZeRO-3 grad_accum preserves per-microbatch reshard
- **WHEN** `_accumulate_and_step` runs `n=3` microbatches on a ZeRO-3 FSDP2 model (`_fsdp_reshard_after_forward == True`)
- **THEN** `set_reshard_after_backward` is NOT called with `False`.

### Requirement: Opt-In Replicated DDP Mode with Coalesced Bucketed Gradient Sync
`wrap_backbone` MUST accept `dp_mode: str = "fsdp2"` (`"fsdp2"` or `"ddp"`) and `scripts/train_dist.py` MUST expose `--dp-mode {fsdp2,ddp}` (default `"fsdp2"`). Under `dp_mode="ddp"`, `wrap_backbone` MUST skip `fully_shard` and register all trainable parameters for deferred coalesced bucketed `all_reduce` averaging in `sync_unsharded_dp_grads` once per optimizer step.

#### Scenario: DDP mode skips FSDP2 wrapping and averages gradients in buckets
- **WHEN** `wrap_backbone(model, mesh, dp_mode="ddp")` runs with `mesh.size() > 1`
- **THEN** no parameter is converted to `DTensor`, all trainable parameters are registered in `model._unsharded_dp_sync`, and `sync_unsharded_dp_grads(model)` averages gradients across DP ranks via bucketed flat `all_reduce`.

#### Scenario: Invalid dp_mode raises ValueError
- **WHEN** `wrap_backbone(model, mesh, dp_mode="invalid")` is called
- **THEN** a `ValueError` is raised listing the supported modes (`"fsdp2"`, `"ddp"`).

### Requirement: Coarsened FSDP2 Wrapping and Explicit Prefetch
`wrap_backbone` in `src/model/cuda_distributed.py` MUST collapse per-`MoEBlock` FSDP2 wrapping into a single BF16 `fully_shard` unit when `ep_size == 1` and `ignored_params` is supported, keeping FP32 `moe.router` and `moe.norm` unsharded and synchronized via `sync_unsharded_dp_grads`. `wrap_backbone` MUST configure explicit forward and backward prefetching (`set_modules_to_forward_prefetch` and `set_modules_to_backward_prefetch`) across the ordered FSDP2 units when supported.

#### Scenario: Paired MoE layer wraps as one BF16 FSDP2 unit with FP32 router preserved
- **WHEN** `wrap_backbone` wraps a BF16 paired `[Mamba-2 + MoE]` model on CUDA with `ep_size == 1`
- **THEN** each `MoEBlock` is wrapped by a single `fully_shard` unit rather than separate `router`, `experts`, and `shared_experts` units, while `moe.router` stays FP32 and synchronized across DP ranks.

#### Scenario: Explicit forward and backward prefetch links consecutive FSDP2 modules
- **WHEN** `wrap_backbone` completes FSDP2 wrapping on a multi-layer model where modules expose `set_modules_to_forward_prefetch` and `set_modules_to_backward_prefetch`
- **THEN** each wrapped unit (except the tail/head boundary) registers up to 2 lookahead modules for forward and backward prefetching.

### Requirement: Foreach Optimizer, Foreach Grad Norm, and Fused CUDA AdamW
`Muon.step()` in `src/model/cuda_muon.py` and `_global_grad_norm` / grad clipping in `src/model/cuda_train_step.py` MUST vectorize same-device/same-dtype tensor updates using `torch._foreach_*` ops rather than per-parameter scalar Python loops, while preserving exact FP32 update parity. `scripts/train_dist.py` MUST construct `torch.optim.AdamW` with `fused=True` on CUDA when supported.

#### Scenario: Foreach Muon and grad-norm match scalar FP32 reference
- **WHEN** `Muon.step()` and `_global_grad_norm()` execute on FP32 parameters with gradients
- **THEN** the computed global norm and post-step weights match the scalar reference within `1e-5` relative tolerance.

#### Scenario: CUDA AdamW enables fused kernel when available
- **WHEN** `scripts/train_dist.py` creates `AdamW` on a CUDA device where `torch.optim.AdamW` accepts `fused=True`
- **THEN** `fused=True` is passed to `AdamW`.

### Requirement: Batched MoE Routing Stats Host Transfer
`CUDAMambaModel.pop_moe_routing_stats()` MUST aggregate per-layer routing load counts and entropy sums on device before transferring to Python host lists/floats, issuing at most two host synchronizations across all MoE layers rather than two per layer.

#### Scenario: Multi-layer MoE stats pop preserves exact per-layer load and entropy values
- **WHEN** `pop_moe_routing_stats()` is called after a forward pass on a multi-layer MoE model
- **THEN** each layer's returned `load` counts and `entropy` match individual `pop_routing_stats()` values and all layer counters are reset.

### Requirement: Fused Mamba-2 Gate, Native SDPA GQA, and Cached BlockAttnRes Norms
On BF16 CUDA runs, `SelectiveSSM._project` MUST avoid unnecessary BF16-to-FP32-to-BF16 round-trips for `B` and `C` when the fused CUDA scan path runs, and `MambaBlock.forward` MUST pass `z=z` directly into `mamba_chunk_scan_combined` when supported instead of a separate `y * silu(z)` pass. `AttentionBlock.forward` MUST use `scaled_dot_product_attention(..., enable_gqa=True)` when `seg_ids is None` and `n_rep > 1` without materializing `repeat_interleave` KV copies. `BlockAttnRes` MUST cache `key_norm` outputs for completed blocks across layer reads so only the active partial sum is normalized per read.

#### Scenario: Mamba-2 fused z-gating matches unfused reference in FP32
- **WHEN** `MambaBlock.forward` runs with fused `z=z` passed to `mamba_chunk_scan_combined`
- **THEN** outputs match the unfused `y * silu(z)` path within `1e-4` relative tolerance in FP32.

#### Scenario: Cached BlockAttnRes key_norm matches uncached read
- **WHEN** `_run_layers_attn_res` executes across multiple completed residual blocks with cached `key_norm` entries
- **THEN** outputs match uncached `BlockAttnRes.read()` within `1e-5` relative tolerance.

#### Scenario: SDPA native GQA matches repeat_interleave attention
- **WHEN** `AttentionBlock.forward` runs with `n_kv_heads < n_attn_heads` and `seg_ids is None`
- **THEN** outputs match explicit `repeat_interleave` attention within `1e-4` relative tolerance in FP32.

### Requirement: Custom-Op Registered Triton Grouped GEMM
`_triton_grouped_mm` in `src/model/cuda_backend.py` MUST be exposed through `torch.library.custom_op` (`gorgon::triton_grouped_mm` with `register_fake` and `register_autograd`) so TorchDynamo and TorchInductor trace `_triton_grouped_mm` without graph breaks while preserving exact forward, `dA`, `dB`, and empty-expert zero-gradient semantics.

#### Scenario: Triton grouped GEMM custom op registers fake and autograd metadata
- **WHEN** `torch.ops.gorgon.triton_grouped_mm` is inspected after importing `src/model/cuda_backend.py`
- **THEN** the custom op exists with a fake tensor implementation returning shape `(a.shape[0], b.shape[2])` and dtype `a.dtype`.

### Requirement: Unbroken Regional Compilation of MoEBlock Fast Path
`MoEBlock.forward` and `_run_grouped_mm_3d` MUST NOT be unconditionally decorated with `@_dynamo_disable`. Routing token counts MUST be accumulated in a non-persistent tensor buffer (`_n_routed_t`) rather than mutating a Python `int` attribute inside `forward`, so `torch.compile` traces `MoEBlock` (router, top-k, permute, grouped GEMM, SwiGLU, unpermute, shared experts, residual) without graph breaks on the `_Fused3DExperts` grouped-GEMM path.

#### Scenario: MoEBlock forward compiles cleanly under torch.compile without Dynamo errors
- **WHEN** a `MoEBlock` with `moe_fused_3d=True` is compiled with `torch.compile` and executed on forward + backward
- **THEN** outputs and gradients match eager execution within FP32 tolerance and routing stats (`load`, `entropy`, `n_tokens`) remain exact.

### Requirement: Opt-In Hopper FP8 Training Configuration and CLI
`MambaConfig` MUST expose `fp8_training: bool = False` (validated to require `precision == "bf16"` when `True`), and `scripts/train_dist.py` MUST expose `--fp8` to enable `cfg.fp8_training = True` without affecting default BF16 or FP32 runs.

#### Scenario: fp8_training with non-BF16 precision raises ValueError
- **WHEN** `MambaConfig(precision="fp32", fp8_training=True)` is constructed
- **THEN** a `ValueError` is raised requiring `precision="bf16"`.

### Requirement: Precision-Safe Dense FP8 Conversion with FSDP2 FP8 All-Gather
`apply_fp8_training(model, *, enable_fsdp_all_gather: bool = True)` in `src/model/cuda_distributed.py` MUST convert only 16-aligned dense `nn.Linear` layers outside `MambaBlock`, `MoEBlock.router`, `embedding`, `lm_head`, `mtp_blocks`, `critic_heads`, and `attn_res` via `torchao.float8.convert_to_float8_training` on Hopper+ CUDA (SM >= 9.0), and MUST gracefully return `0` without raising when `torchao` is absent or the device is pre-SM 9.0.

#### Scenario: FP8 module filter excludes MambaBlock, router, and embeddings
- **WHEN** the FP8 linear filter evaluates FQNs from a paired `[Mamba-2 + MoE]` model
- **THEN** `MambaBlock` linears, `moe.router`, `embedding`, and unaligned linears return `False`, while 16-aligned `AttentionBlock` and `shared_experts` linears return `True`.

#### Scenario: Missing torchao or non-Hopper GPU degrades gracefully
- **WHEN** `apply_fp8_training(model)` runs on CPU or without `torchao` installed
- **THEN** it returns `0` without modifying model layers or raising an exception.

### Requirement: Rowwise FP8 Scaled Grouped GEMM with BF16 Fallback
When `config.fp8_training` is `True` on SM 9.0+ CUDA with 16-aligned expert dimensions and a verified `torch._scaled_grouped_mm` probe, `_Fused3DExperts.forward` MUST execute routed expert GEMMs in FP8 via `_fp8_rowwise_grouped_mm`; when unsupported, unaligned, or disabled via `GORGON_DISABLE_FP8_GROUPED_MM=1`, it MUST fall back transparently to BF16 grouped GEMM.

#### Scenario: Disabled FP8 grouped GEMM falls back to BF16 grouped GEMM
- **WHEN** `GORGON_DISABLE_FP8_GROUPED_MM=1` is set
- **THEN** `_scaled_grouped_mm_fn()` returns `None` and `_Fused3DExperts.forward` executes on the BF16 grouped-GEMM path.

### Requirement: Dynamo-Isolated Last-Microbatch QK-Max Tracking
`AttentionBlock._record_qk_max` MUST be isolated with `@_dynamo_disable` so O(L²) chunk buffers are not retained in TorchInductor's static memory pool. During multi-microbatch `_accumulate_and_step`, QK-max tracking MUST run only on the final microbatch (`is_last`), while remaining enabled by default for single-batch calls.

#### Scenario: Multi-microbatch accumulation skips QK-max on non-final microbatches
- **WHEN** `_accumulate_and_step` runs `n=3` microbatches on a model with `qk_clip_threshold` enabled
- **THEN** `model._track_qk_max_now` is `[False, False, True]` across microbatches and restored to `True` in `finally:`.

### Requirement: Zero-Atomic Triton MoE Gather and Fused Weighted-Unpermute Custom Ops
`src/model/cuda_backend.py` MUST expose `gorgon::triton_moe_gather` and `gorgon::triton_moe_weighted_unpermute` via `torch.library.custom_op` (`register_fake` + `register_autograd`) performing zero-atomic deterministic gather/unpermute+weighted-sum in BF16/FP32. On CUDA BF16 training with Triton available, `MoEBlock._moe_gather` MUST use these custom ops unless `GORGON_DISABLE_TRITON_MOE_PERMUTE=1` is set.

#### Scenario: Triton MoE gather and weighted-unpermute custom ops register fake shapes
- **WHEN** `torch.ops.gorgon.triton_moe_gather` and `torch.ops.gorgon.triton_moe_weighted_unpermute` are traced under `FakeTensorMode`
- **THEN** `triton_moe_gather` returns `(N*k, D)` in `flat_x.dtype` and `triton_moe_weighted_unpermute` returns `(N, D)` in `torch.float32`.

#### Scenario: Triton MoE gather and weighted-unpermute match eager reference on CUDA
- **WHEN** `_triton_moe_gather` and `_triton_moe_weighted_unpermute` execute forward and backward on CUDA BF16/FP32 tensors
- **THEN** outputs and input/gate gradients match eager `index_select` + FP32 weighted sum within dtype tolerance.

### Requirement: Op-Level Selective Activation Checkpointing Mode (`sac`)
`MambaConfig.grad_checkpoint_mode` and `scripts/train_dist.py --grad-checkpoint-mode` MUST accept `"sac"` alongside `"full"`, `"every_2"`, `"moe_only"`, and `"none"`. Under `"sac"`, `_checkpoint` MUST pass `context_fn` built via `create_selective_checkpoint_contexts` that saves heavy matmul ops (`aten.mm`, `aten.bmm`, `aten.addmm`, `aten._grouped_mm`, `gorgon.triton_grouped_mm`) while recomputing memory-heavy pointwise/norm/gather ops.

#### Scenario: Config and CLI accept grad_checkpoint_mode='sac'
- **WHEN** `MambaConfig(grad_checkpoint=True, grad_checkpoint_mode="sac")` is constructed and validated
- **THEN** validation succeeds and `_sac_context_fn()` returns a valid checkpoint context factory.

## ADDED Requirements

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

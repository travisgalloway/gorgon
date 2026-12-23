## ADDED Requirements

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

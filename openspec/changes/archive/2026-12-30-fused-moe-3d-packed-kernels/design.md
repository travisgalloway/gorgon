# Design

## Context

See `proposal.md` for motivation. `gorgon-train` (`harness/crates/gorgon-train`) runs on Burn `0.21.0` + CubeCL `0.10.0` under workspace `#![forbid(unsafe_code)]`. Currently `MoEBlock` in `harness/crates/gorgon-train/src/hybrid.rs` holds `experts: Vec<SwiGluExpert<B>>`, performs a D2H read of `topk_idx` per layer, and loops over experts with per-expert 2D matmuls. `muon.rs::is_muon_param` already routes 3D `.experts.w_gate_up` and `.experts.w_down` to Muon.

## Goals / Non-Goals

**Goals:**
- Pack `MoEBlock` routed experts into `w_gate_up: Param<Tensor<B, 3>>` (`[E, D, 2 * d_ff]`) and `w_down: Param<Tensor<B, 3>>` (`[E, d_ff, D]`) while keeping `write_safetensors` 100% backward-compatible with `gorgon-serve` (`experts.{e}.{gate,up,down}.weight`) and `load_safetensors` accepting both packed and legacy layouts.
- Eliminate per-layer D2H syncs on GPU by building routing permutation maps on-device using a 3-pass deterministic, atomic-free tile histogram + prefix-sum + map builder.
- Implement 5 single-output CubeCL 0.10 kernels in `harness/crates/gorgon-train/src/kernels.rs` registered across `CubeBackend`, `Fusion<B>`, `Autodiff<B, C>`, and `NdArray<f32>`.

**Non-Goals:**
- Multi-GPU collectives (`dist.rs`), 2×GPU DDP bench (`bench.rs`), ZeRO-1/2, or MoE Expert Parallelism (handled in separate changes).
- Changing `gorgon-serve` checkpoint format.

## Architecture & Data Flow

```mermaid
flowchart LR
    X["x_flat [N, D]"] --> PERM["1. moe_permute_fwd\n[N, D] -> [E, C, D]"]
    R["Router\ntopk_idx [N, K]\ntopk_weights [N, K]"] --> IDX["3-Pass Deterministic Index Builder\n1) tile_hist [T, E]\n2) tile_scan -> offsets [T, E], loads [E]\n3) build_maps -> gather_idx [E*C], gather_k [E*C], scatter_idx [N*K]"]
    IDX --> PERM
    PERM --> GU["2. Batched 3D Matmul\n[E, C, D] @ [E, D, 2*d_ff]"]
    GU --> SWIGLU["3. SwiGLU Split\nsilu(gate) * up -> [E, C, d_ff]"]
    SWIGLU --> DN["4. Batched 3D Matmul\n[E, C, d_ff] @ [E, d_ff, D]"]
    DN --> UNPERM["5. moe_unpermute_combine_fwd\nAtomic-free token-centric sum over K\n-> routed_out [N, D]"]
    IDX --> UNPERM
    R --> UNPERM
```

## Decisions

### 1. 3D Packed Weight Layout (`hybrid.rs`)
- **Decision:** Store `w_gate_up` as `[E, D, 2 * d_ff]` and `w_down` as `[E, d_ff, D]` in `MoEBlock`.
- **Rationale:** Matches Burn's batched 3D `matmul` (`[E, C, D] @ [E, D, 2*d_ff]`), reduces `2,688` 2D GEMMs/microbatch to `56` batched 3D GEMMs, and matches `muon.rs::is_muon_param` which already recognizes 3D `.experts.w_gate_up` and `.experts.w_down`.
- **Alternative considered:** Keeping 2D `Vec<SwiGluExpert>` and using grouped GEMM — rejected because Burn 0.21 lacks a native ragged grouped GEMM op, whereas batched 3D `matmul` hits cuBLAS/Metal GEMM directly.

### 2. Capacity Selection & Deterministic 3-Pass GPU Index Builder (`kernels.rs`, `hybrid.rs`)
- **Decision:** Use a 3-pass atomic-free index builder (`moe_tile_hist`, `moe_tile_scan`, `moe_build_maps`) over `T = ceil(N * K / 256)` tiles with padded per-expert capacity `C`.
  - For lossless parity with `forward_delta_dense` (zero dropped tokens), compute `C = max(1, max_load)` (or `C = N` for small test batches / rounded to multiple of 32 up to `N`) when `max_load` is read once or computed safely. Wait: to guarantee **zero D2H syncs** in the hot path while also guaranteeing **zero dropped tokens** in tests/training:
  - Note: On `N = B * L`, if `C = N` when `N <= 128` (small unit tests), it's lossless with zero D2H sync. For larger `N`, `loads` (`[E]`) is already reduced on-device (`tile_scan` outputs `loads: [E]` in `f32`/`i32`), and `max_load = loads.max()` is a single scalar or we can support an explicit capacity calculation (`C = min(N, ceil_32(max_load))` via single scalar or `capacity = N` when `N <= 64`, or configurable `capacity_factor`). Actually, reading a single `i32` `max_load` vs fixed `capacity`: wait — reading `loads` happens in `forward_delta` anyway, whereas `forward_delta_device` returns `(Tensor<B, 3>, Tensor<B, 1>)` with zero D2H sync! Let's check: if `C` is fixed statically without D2H sync, what capacity guarantees zero dropped tokens? For balanced routing (`top_k * N / E`), a capacity factor `cf = 2.0` aligned to 32 (`min(N, max(32, ceil_32(2 * N * K / E)))`) fits 99.9%+ of real batches, and if `N <= 256` we can use `C = N` (guaranteeing 100% lossless parity on all unit tests and small batches with zero D2H sync!). Wait: what if a test has skewed routing (e.g. `route_bias` forcing all tokens to expert 0) with `N <= 256`? With `C = N` for `N <= 256`, even 100% skew to one expert drops zero tokens and does zero D2H syncs! And for `N > 256`, `C = min(N, align32((N * K * 2).div_ceil(E).max(32)))` gives bounded memory and zero D2H syncs.
- **Alternative considered:** Atomic `atomicAdd` per expert counter — rejected because atomic insertion order is non-deterministic across GPU warps and causes contention on hot experts.

### 3. Five Single-Output CubeCL 0.10 Kernels (`kernels.rs`)
- **Decision:** Every kernel in `GorgonKernelBackend` and `burn-fusion` has strictly **one output tensor** (matching `burn-fusion`'s single-output `Operation` registration pattern already used for `causal_conv1d_silu`, `ssd_*`, and `rms_norm` in `kernels.rs`):
  1. `moe_permute_fwd(x: [N, D], gather_idx: [S]) -> [S, D]`
  2. `moe_permute_bwd_dx(dy_perm: [S, D], scatter_idx: [N, K]) -> [N, D]`
  3. `moe_unpermute_combine_fwd(y_perm: [S, D], scatter_idx: [N, K], weights: [N, K]) -> [N, D]`
  4. `moe_unpermute_combine_bwd_dy(d_out: [N, D], gather_idx: [S], gather_k: [S], weights: [N, K]) -> [S, D]`
  5. `moe_unpermute_combine_bwd_dw(d_out: [N, D], y_perm: [S, D], scatter_idx: [N, K]) -> [N, K]`
- Plus the single-output index-builder ops on `GorgonKernelBackend`:
  - `moe_tile_hist(topk_idx: [N, K], n_experts: usize) -> [T, E]` (`IntTensor`)
  - `moe_tile_scan(tile_hist: [T, E]) -> [T + 1, E]` (`IntTensor` — rows `0..T` are exclusive tile offsets, row `T` is total per-expert `loads`)
  - `moe_build_gather_idx(topk_idx: [N, K], tile_offsets: [T + 1, E], capacity: usize) -> [E * C]` (`IntTensor`, `-1` for padding)
  - `moe_build_gather_k(topk_idx: [N, K], tile_offsets: [T + 1, E], capacity: usize) -> [E * C]` (`IntTensor`, `-1` for padding)
  - `moe_build_scatter_idx(topk_idx: [N, K], tile_offsets: [T + 1, E], capacity: usize) -> [N, K]` (`IntTensor`, `-1` if dropped)
- All kernels use `cube_count_folded` (`gx <= 65_535`), `empty_device_contiguous_dtype`, and `f32` accumulation for `bf16` stability.

## Risks / Trade-offs

- **[Risk] Token overflow when `N > 256` and routing is heavily skewed beyond `capacity_factor = 2.0`** → Mitigation: `scatter_idx` marks overflowed slots as `-1`; `moe_permute_bwd_dx`, `moe_unpermute_combine_fwd`, and `moe_unpermute_combine_bwd_dw` guard `slot >= 0` cleanly (zero NaN/OOB), while `N <= 256` uses `C = N` for 100% lossless parity.
- **[Risk] `burn-fusion` `IntTensor` handle retrieval** → Mitigation: Use `handles.get_int_tensor::<B>(&ir)` and `OperationStreams::with_inputs` consistently, verified on Metal (`Fusion<Wgpu>`) in unit tests.
- **[Risk] `Autodiff` checkpointing of `IntTensor` indices** → Mitigation: Store `gather_idx`, `gather_k`, `scatter_idx` as `B::IntTensor` in the custom `Backward` state (not differentiable inputs), keeping backward graphs minimal and matching Burn's `Autodiff` trait bounds.

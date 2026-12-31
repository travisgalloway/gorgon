# Design

## Context

See `proposal.md` for empirical Stage 6 profiling motivation (`0.221 tok/s` Metal / `0.122 tok/s` CUDA on `0.1.0` `3.137 GiB` W4A16+KV8+INT8 Engram weights). All edits live inside `harness/crates/gorgon-serve` under `#![forbid(unsafe_code)]` and must compile and pass tests on Linux, macOS, and Windows.

## Architecture & Data Flow

```mermaid
flowchart LR
    CLI["gorgon-serve CLI<br/>--dtype f32|f16|bf16<br/>--materialize-quant"] --> WS["WeightStore (quant.rs)<br/>rayon parallel dequant<br/>+ pre-transposed weight_t"]
    WS --> LIN["LinearLayer::forward<br/>Dense(weight_t, dtype)<br/>or AffineQuant(rayon)"]
    LIN --> MOE["MoEBlock::dispatch_on_device (moe.rs)<br/>unique active expert IDs only<br/>(<= top_k for B=1)"]
    MOE --> MODEL["CandleGorgonEngine (model.rs)<br/>F32 SSM/Norm/Softmax"]
```

## Goals / Non-Goals

**Goals:**
- Cut single-token MoE expert compute by `n_experts / top_k` (`8×` on `0.1.0`'s 32-expert top-4 architecture) via sparse active-expert dispatch in `harness/crates/gorgon-serve/src/engine/moe.rs`.
- Eliminate per-token single-threaded CPU dequantization and per-token `weight.t().contiguous()` copies in `harness/crates/gorgon-serve/src/engine/quant.rs` via pre-transposed `weight_t`, `rayon` row-parallel dequantization, and configurable `--dtype f32|f16|bf16` + `--materialize-quant`.
- Preserve `<= 1e-4` rel fp32 parity (`--parity-fixture` always uses `f32`) and `unsafe_code = "forbid"`.

**Non-Goals:**
- Custom `.metal`/`.cu` PTX kernels requiring `unsafe` FFI (remains tracked in `#578` for `0.4.0`).

## Decisions

1. **Sparse active-expert dispatch (`harness/crates/gorgon-serve/src/engine/moe.rs`):**
   - In `MoEBlock::dispatch_on_device`, read the tiny `(n_tokens, top_k)` `topk_ids` tensor (4 `u32` values for `B=1`!) once per MoE layer to collect the sorted unique active expert IDs `active_eids`.
   - For `n_tokens == 1`, also read the 4 scalar weights `topk_weights` and accumulate `sum_{slot} w * experts[eid].forward(x_routed)` directly without constructing `(1, k)` comparison masks.
   - For `n_tokens > 1`, loop only over `active_eids` (skipping all unrouted experts) using the existing on-device mask multiplication.
   - *Alternative considered:* Keep pure on-device loop over all 32 experts to avoid a 16-byte `topk_ids` host sync. Rejected because synchronizing 16 bytes is ~0.05 ms while evaluating 28 inactive experts wastes ~85% of MoE FLOPs and weight bandwidth.

2. **Pre-transposed `weight_t` and `WeightPrecision` (`harness/crates/gorgon-serve/src/engine/quant.rs`, `model.rs`, `main.rs`):**
   - Add `WeightPrecision { F32, F16, BF16 }` (`--dtype f32|f16|bf16`, default `f32` on CPU, `f16` on Metal when `--dtype` is omitted? Keep explicit default `f32` on CPU and `f16` on Metal / `bf16` on CUDA via `default_for_device(&device)` ONLY when `--dtype` is omitted, while `--parity-fixture` always forces `WeightPrecision::F32`!).
   - Store `weight_t: Tensor` (shape `(in_features, out_features)`, contiguous in `weight_dtype`) in `LinearLayer::Dense` so `forward` runs `x_cast.matmul(&weight_t)` with zero transpose/copy per token, then casts output back to `DType::F32` for SSM/norm stability.
   - Add `rayon` to `harness/crates/gorgon-serve/Cargo.toml` (already in `harness/Cargo.toml` workspace dependencies) and parallelize `dequantize_mlx_affine` across output rows with `par_chunks_mut`.
   - Add `--materialize-quant` / `--no-materialize-quant` (default: `true` when `weight_dtype != F32` on Metal/CUDA, `false` otherwise) so `WeightStore::get_linear` can dequantize W4/W8 weights in parallel once on load into `Dense { weight_t }` (`~10 GiB` in `f16`/`bf16` for 5.11B, fitting cleanly on 32 GB Apple Silicon and 24–94 GB CUDA GPUs) while keeping compact `3.14 GiB` packed storage available via `--no-materialize-quant`.

3. **RLVR `/v1/admin/reload` consistency (`harness/crates/gorgon-serve/src/http/rlvr.rs`):**
   - Store `precision: WeightPrecision` and `materialize_quant: bool` on `RlvrState` so hot-reloading weights during RLVR (`#645`) uses the same `--dtype` (e.g. `bf16`) and materialization policy as startup.

## Risks / Trade-offs

- **[Memory footprint with `--materialize-quant`]** → Materializing 5.11B W4 weights to `f16`/`bf16` uses `~10.2 GiB` vs `~3.14 GiB` packed; mitigated by `--no-materialize-quant` keeping compact packed storage with `rayon`-parallelized dequantization for 8–16 GB hosts.
- **[`f16` range on Metal vs `bf16` on CUDA]** → `f16` has max `65504.0`; mitigated by keeping all RMSNorm, softmax, attention scores, and Mamba-2 recurrent states in `f32` and only running linear projections in `weight_dtype`, plus allowing `--dtype f32` fallback anytime.

# Design

## Context

See `proposal.md` for motivation. Gorgon 0.1.0's CUDA hotpath lives in `src/model/cuda_backend.py`, configuration in `src/model/blocks.py`, and the distributed training entry point in `scripts/train_dist.py`. All portable modules above `src/model/interface.py` must remain free of `torch` imports (`tests/test_import_guard.py`), and FP32 numerical parity (`<= 1e-4` rel) and portable `safetensors` weight keys must remain unchanged.

```mermaid
flowchart TD
    CLI["scripts/train_dist.py<br/>--chunk-size, --compile-mode, --profile-steps"] --> CFG["MambaConfig (src/model/blocks.py)<br/>chunk_size, torch_compile_mode"]
    CFG --> MODEL["CUDAMambaModel (src/model/cuda_backend.py)"]
    MODEL --> COMPILE["Regional / Full torch.compile(mode=...)"]
    COMPILE --> NORM["RMSNorm.forward<br/>Inductor fused when is_compiling()"]
    COMPILE --> MAMBA["MambaBlock.forward<br/>causal_conv1d_fn(activation='silu')"]
    COMPILE --> MOE["_run_grouped_mm_3d / _experts<br/>Active-expert filter when empty-expert guard active"]
```

## Goals / Non-Goals

**Goals:**
- Eliminate 56+ Dynamo graph breaks per forward pass caused by `@_dynamo_disable` on `_call_liger_rms_norm` inside compiled regions.
- Eliminate 24 standalone `_silu` kernel launches / HBM round-trips per microbatch in `MambaBlock` via `causal_conv1d_fn(..., activation="silu")`.
- Protect `torch._grouped_mm` against PyTorch `#152668` (Hopper backward hang) and `#172439` (Blackwell SM100/SM120 backward NaNs) on zero-token experts without adding host syncs on large Ampere/Hopper microbatches.
- Provide first-class CLI flags (`--chunk-size`, `--compile-mode`, `--profile-steps`) in `scripts/train_dist.py` for repeatable low-cost GPU benchmarking (RTX 5090, RTX PRO 5000, A100 SXM4, RTX PRO 6000, H200).

**Non-Goals:**
- Changing model architecture, weight tensors, or `config/gorgon-0.1.0.yaml` defaults.
- Adding new third-party kernel dependencies (`sonic-moe`, `flash-attn`, `torchao`) before hardware profiling confirms the top bottlenecks.

## Decisions

1. **Compiled `RMSNorm` bypass via `torch.compiler.is_compiling()`** (`src/model/cuda_backend.py`):
   - *Decision:* Check `not torch.compiler.is_compiling()` (overridable via `GORGON_LIGER_IN_COMPILE=1`) before calling `_call_liger_rms_norm`.
   - *Alternative considered:* Registering `LigerRMSNormFunction` as a `torch.library.custom_op`. Rejected because Inductor cannot fuse an opaque custom op with adjacent residual additions and dtype casts, whereas the 3-line pure-PyTorch FP32-reduced RMSNorm fuses directly into a single Triton kernel.

2. **Fused `causal_conv1d + SiLU` in `MambaBlock._conv_seq`** (`src/model/cuda_backend.py`):
   - *Decision:* Add `activation: Optional[str] = None` to `_call_causal_conv1d` and `fused_silu: bool = False` to `MambaBlock._conv_seq`. When `seg_ids is None` and `_CAUSAL_CONV1D is not None` on CUDA, `MambaBlock.forward` calls `_conv_seq(x_main, cd, fused_silu=True)` and skips `_silu(xc)`.
   - *Alternative considered:* Switching to `mamba_split_conv1d_scan_combined`. Rejected because Gorgon 0.1.0's locked `MambaBlock` splits `in_proj` into `(x_main, z)` and projects `dt/B/C` inside `SelectiveSSM` post-conv, which does not match `mamba_split_conv1d_scan_combined`'s fused `zxbcdt` input layout.

3. **Zero-token expert guard for `torch._grouped_mm`** (`src/model/cuda_backend.py`):
   - *Decision:* Add a helper `_should_guard_empty_experts(total_tokens, n_experts, device)` that returns `True` when `GORGON_GUARD_EMPTY_EXPERTS=1`, when `total_tokens < n_experts * 16` (pure Python int check, zero host sync on normal `L=8192` microbatches), or on Blackwell (`major >= 10`, where `#172439` triggers backward NaNs). When active and `(counts == 0).any()`, filter `active = counts > 0`, slice `w_gate_up[active]` / `w_down[active]` (or `[expert_ids[i] for i in active]`), and compute `offs = counts[active].cumsum(0, dtype=torch.int32)`.
   - *Alternative considered:* Unconditional `counts.amin().item()` on every layer. Rejected because 28 layers × `ga` microbatches would introduce 100–224 host-device syncs per step on Ampere/Hopper.

4. **Compile mode & profiling CLI knobs** (`src/model/blocks.py`, `src/model/cuda_backend.py`, `scripts/train_dist.py`):
   - *Decision:* Add `torch_compile_mode: str = "default"` to `MambaConfig` (validated in `__post_init__`) and wire `mode=config.torch_compile_mode` into `layer.compile(mode=...)` and `torch.compile(..., mode=...)` when non-default. In `scripts/train_dist.py`, add `--chunk-size`, `--compile-mode`, and `--profile-steps` (profiling steps `[1, 1 + profile_steps)` on rank 0 after step 0 warmup, printing top 25 ops by `cuda_time_total` and exporting `<out>/profiler_trace.json`).

## Risks / Trade-offs

- [Inductor RMSNorm numerical drift vs Liger] → Both reduce variance in FP32 and cast back to compute dtype (`bf16`); FP32 path (`x.dtype == torch.float32`) is completely untouched.
- [Blackwell SM120 empty-expert guard host sync] → `active = counts > 0` followed by `counts[active]` uses a tiny 32-element tensor check only on Blackwell (`major >= 10`) or small batches; can be disabled via `GORGON_GUARD_EMPTY_EXPERTS=0` once PyTorch fixes `#172439`.
- [`max-autotune` compile time / CUDAGraph mutation] → Default remains `"default"`; `max-autotune-no-cudagraphs` is explicitly supported for safe GEMM autotuning alongside dynamic MoE buffers.

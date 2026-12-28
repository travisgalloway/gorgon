# Proposal

## Why

When packed document boundaries (`seg_ids is not None`) are passed to `CUDAMambaModel`, `AttentionBlock.forward` currently materializes a dense `O(B * L^2)` boolean attention mask (`67 MB/sample` at 8k, `1 GB` at 32k, `4 GB` at 64k) and forces SDPA off FlashAttention, while `MambaBlock._conv_seq_seg` and `EngramBlock._conv_seq_seg` fall back to Python tap loops and `_seg_ids_to_cu_seqlens` runs `torch.nonzero` per layer (issue `#617`).

## What Changes

- Add a single-pass varlen metadata builder (`_build_varlen_metadata(seg_ids)`) and per-forward cache so `cu_seqlens`, `max_seqlen`, and `int32` `seq_idx` are computed once per micro-batch instead of running `torch.nonzero` in every layer.
- Upgrade `AttentionBlock.forward` (`seg_ids is not None`) on CUDA to dispatch to `flash_attn_varlen_func` (native GQA, zero `O(B*L^2)` mask) or `torch.nn.attention.flex_attention` (`create_block_mask`), retaining the exact reference dense-mask fallback on CPU or when varlen kernels are unavailable.
- Upgrade `MambaBlock._conv_seq_seg` and `EngramBlock._conv_seq_seg` to dispatch to `causal_conv1d_fn(..., seq_idx=...)` on CUDA when the installed `causal-conv1d` wheel supports `seq_idx`.

## Capabilities

### New Capabilities
- `training/varlen-packed-attention-conv`: Zero-`O(L^2)`-mask varlen packed attention (`flash_attn_varlen_func` / `FlexAttention`), cached single-pass `cu_seqlens`/`seq_idx` metadata, and `seq_idx`-aware `causal_conv1d_fn` dispatch for packed sequences.

### Modified Capabilities
<!-- None -->

## Impact

- **Code:** `src/model/cuda_backend.py`, `tests/test_cuda_parity.py`.
- **Scope / Non-goals:** Preserves fp32 `<= 1e-4` rel document-boundary parity against MLX and dense-mask reference; zero changes above the hardware seam.
- **Issue:** Closes `#617`.

# training/varlen-packed-attention-conv Specification

## Purpose

Eliminate `O(B * L^2)` boolean mask allocations, per-layer `torch.nonzero` host syncs, and Python depthwise-conv tap loops when training with packed document boundaries (`seg_ids`), preserving exact `<= 1e-4` fp32 document-boundary isolation.

## ADDED Requirements

### Requirement: Single-pass varlen metadata (`cu_seqlens`, `max_seqlen`, `seq_idx`)
The CUDA backend SHALL compute packed-sequence metadata (`cu_seqlens` in `int32`/`int64`, `max_seqlen`, and `seq_idx` in `int32`) from `(B, L)` `seg_ids` once per forward pass (never repeating `torch.nonzero` per layer) and support arbitrary mid-chunk and single-token document boundaries.

#### Scenario: Multi-document packed batch produces exact `cu_seqlens` and `max_seqlen`
- **WHEN** `_build_varlen_metadata(seg_ids)` is called on a `(B, L)` batch containing multiple variable-length documents
- **THEN** `cu_seqlens` starts at `0`, ends at `B * L`, marks every row start and document transition strictly in ascending order, and `max_seqlen` equals the longest individual document length

### Requirement: Zero-`O(L^2)`-mask CUDA varlen attention dispatch
When `seg_ids is not None` on a CUDA device, `AttentionBlock.forward` SHALL dispatch to `flash_attn_varlen_func` (when installed) or PyTorch `flex_attention` (`create_block_mask`) without materializing a dense `(B, L, L)` boolean mask, falling back cleanly to the exact dense-mask SDPA reference on CPU or when neither varlen backend is available.

#### Scenario: Varlen attention matches dense-mask document-boundary reference
- **WHEN** `AttentionBlock.forward` executes with packed `seg_ids`
- **THEN** outputs and gradients match the dense block-diagonal causal SDPA reference within `<= 1e-4` rel in fp32 with zero cross-document leakage

### Requirement: `seq_idx`-aware `causal_conv1d_fn` dispatch for packed sequences
When `seg_ids is not None` on CUDA with `2 <= d_conv <= 4` and an installed `causal_conv1d_fn` that accepts `seq_idx`, `MambaBlock._conv_seq_seg` and `EngramBlock._conv_seq_seg` SHALL invoke `causal_conv1d_fn(..., seq_idx=...)` directly instead of the Python tap loop.

#### Scenario: Packed conv fallback matches `seq_idx` contract
- **WHEN** `causal_conv1d_fn` with `seq_idx` is probed or absent
- **THEN** `_causal_conv1d_supports_seq_idx()` accurately reflects the installed wheel signature and falls back seamlessly to the boundary-zeroing tap loop without altering outputs

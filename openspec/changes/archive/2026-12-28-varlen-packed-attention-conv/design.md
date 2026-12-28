# Design: Varlen Packed Attention & Conv (`#617`)

## Architecture

```mermaid
flowchart LR
    Seg["seg_ids (B, L)"] --> Meta["_build_varlen_metadata (cached per seg_ids)"]
    Meta --> FA{"CUDA + flash_attn_varlen_func?"}
    FA -- Yes --> FAVarlen["flash_attn_varlen_func (O(BL), native GQA)"]
    FA -- No --> Flex{"CUDA + flex_attention?"}
    Flex -- Yes --> FlexAttn["flex_attention + create_block_mask"]
    Flex -- No --> Dense["Dense block-diagonal SDPA fallback (CPU/ref)"]
    Meta --> Conv{"CUDA + causal_conv1d(seq_idx)?"}
    Conv -- Yes --> FastConv["causal_conv1d_fn(..., seq_idx=int32)"]
    Conv -- No --> TapLoop["_conv_seq_seg reference tap loop"]
```

## Key File Changes

1. **`src/model/cuda_backend.py`**
   - Add `_causal_conv1d_supports_seq_idx()` (cached signature probe of `_CAUSAL_CONV1D`) and `_flash_attn_varlen_fn()` / `_flex_attention_fns()` lazy probes.
   - Add `_build_varlen_metadata(seg_ids: torch.Tensor) -> tuple[torch.Tensor, int, torch.Tensor]` returning `(cu_seqlens_i32, max_seqlen, seq_idx_i32)` and a lightweight per-tensor cache (`_VARLEN_META_CACHE` keyed by `(id(seg_ids), seg_ids._version, seg_ids.shape, str(seg_ids.device))` with a weakref/size cap) so all 28 layers share one `cu_seqlens` computation per forward pass.
   - Update `_seg_ids_to_cu_seqlens` to reuse `_build_varlen_metadata` (returning `int64` `cu_seqlens` for FLA compatibility).
   - Update `AttentionBlock.forward` (`seg_ids is not None`) to call `_varlen_attention_cuda` on CUDA (`flash_attn_varlen_func` -> `flex_attention`), keeping the dense SDPA path as exact CPU/fallback reference.
   - Update `MambaBlock._conv_seq_seg` and `EngramBlock._conv_seq_seg` to call `_call_causal_conv1d(..., seq_idx=seq_idx)` on CUDA when `_causal_conv1d_supports_seq_idx()` is True.
2. **`tests/test_cuda_parity.py`**
   - Add unit tests verifying `_build_varlen_metadata` (multi-doc, mid-chunk, single-token boundaries, `max_seqlen`, cache hit), `_varlen_attention_cuda` dispatch via mocked `flash_attn_varlen_func` matching dense SDPA reference within `<= 1e-4` rel, and `_causal_conv1d_supports_seq_idx()` + `_conv_seq_seg` `seq_idx` forwarding.

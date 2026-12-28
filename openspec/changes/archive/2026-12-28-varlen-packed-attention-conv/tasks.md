# Tasks: Varlen Packed Attention & Conv (`#617`)

- [x] 1. Implement `_build_varlen_metadata` (with per-forward cache), `_flash_attn_varlen_fn`, `_flex_attention_fns`, and `_causal_conv1d_supports_seq_idx` probes in `src/model/cuda_backend.py`.
- [x] 2. Wire zero-`O(L^2)`-mask varlen attention dispatch in `AttentionBlock.forward` and `seq_idx` `causal_conv1d_fn` dispatch in `MambaBlock._conv_seq_seg` and `EngramBlock._conv_seq_seg`.
- [x] 3. Add unit tests in `tests/test_cuda_parity.py` verifying varlen metadata, `flash_attn_varlen_func` dispatch parity against dense SDPA (`<= 1e-4` rel), and `causal_conv1d` `seq_idx` forwarding.
- [x] 4. Verify `pytest tests/test_import_guard.py tests/test_cuda_parity.py tests/test_backend_parity.py` passes with 0 failures.

# Design: CUDA BF16 Hot-Path Optimizations & Code Review Remediation

## Architecture Flow

```mermaid
flowchart LR
    H["Hidden Stream (BF16)"] --> BAR["BlockAttnRes.read() (V & key_norm in BF16; logits/softmax FP32)"]
    BAR --> MIX["Mamba-2 Mixer (in_proj/conv/X,B,C in BF16; dt,A,D FP32)"]
    MIX --> MOE["MoEBlock (FP32 Router -> topk -> O(N) perm/inv_perm -> 3D grouped_mm BF16)"]
    MOE --> FLCE["LigerFusedLinearCrossEntropyLoss (BF16 inputs, online FP32 softmax)"]
    FLCE --> OPT["Muon.step() (3D w_gate_up split + transposed w_down scale, BF16 Polar Express)"]
```

## Key Technical Decisions

1. **FSDP2 `MixedPrecisionPolicy` Scoping (`src/model/cuda_distributed.py`):**
   - Apply `mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)` ONLY to pure-BF16 compute units: `moe.experts`, `moe.shared_experts`, `moe.latent_down`, `moe.latent_up`, `AttentionBlock`, `GDN2Block`, and `engram_blocks`.
   - Wrap `MambaBlock`, `MoEBlock.router`, `MTPBlock`, `embedding`, and `lm_head` WITHOUT `mp_policy` (FP32 params) so `SelectiveSSM` (`dt_proj`, `A_log`, `D`) and `#488`'s FP32 router guard never experience BF16 truncation or dtype mismatch crashes.
   - When `ep_size == 1` (whole `MoEBlock`), wrap `moe.experts` and `moe.shared_experts` with `mp_policy` and `moe.router` in FP32 (leaving tiny `moe.norm` unsharded/DP-synced like `norm_f`), OR wrap `moe` without `mp_policy` while wrapping `moe.experts` with `mp_policy` so the 90%+ expert weight traffic still all-gathers in BF16!
2. **Exact 3D Fused Expert Muon Parity (`src/model/cuda_muon.py`):**
   - Identify `w_gate_up` vs `w_down` via shape (`p.shape[2] == 2 * d_ff` or explicit param attribute `_muon_split_last_dim = 2` on `w_gate_up` and `_muon_transposed = True` on both `w_gate_up` and `w_down` set by `_Fused3DExperts.__init__`!).
   - Using lightweight tensor attributes (`_muon_transposed = True`, `_muon_split_last_dim = 2`) on the 3D parameters is clean, zero-overhead, and works identically for plain tensors and FSDP2 `Shard(0)` `DTensor`s (check `getattr(p, ...)` with fallback on `p.to_local()`):
     - `w_gate_up` `(E_local, D, 2*d_ff)`: split dim -1 into 2 chunks of `(E_local, D, d_ff)`, concat along dim 0 -> `(2*E_local, D, d_ff)`, run `_polar_express_batched`, split and concat back along dim -1, and scale with `_scale_for((d_ff, D))`.
     - `w_down` `(E_local, d_ff, D)`: run `_polar_express_batched`, scale with `_scale_for((D, d_ff))`.
3. **BF16 Mamba-2 Scan & Liger FLCE (`src/model/cuda_backend.py`, `src/model/cuda_train_step.py`):**
   - In `SelectiveSSM._parallel_fused_cuda`: pass `X = _cast(x, cd).reshape(B_, L, H, P)`, `Bm_in = _cast(Bm, cd)[:, :, None, :]`, `Cm_in = _cast(Cm, cd)[:, :, None, :]` into `mamba_chunk_scan_combined` while keeping `delta`, `a`, and `_f32(self.D)` in FP32.
   - In `fused_linear_cross_entropy`: for Liger backend, cast `weight.to(flat_h.dtype)` and `bias.to(flat_h.dtype)` instead of `.float()`.
4. **MoE Routing & Permutation (`src/model/cuda_backend.py`):**
   - Add helper `_invert_perm(perm)`: `inv = torch.empty_like(perm); inv.scatter_(0, perm, torch.arange(perm.numel(), device=perm.device, dtype=perm.dtype)); return inv` (`O(N)` instead of `O(N log N)` `argsort`).
   - On CUDA BF16 training (`self.training and cd == torch.bfloat16 and xn.is_cuda`), use `torch.topk(sel, k, dim=-1, sorted=False).indices` instead of 32-way `argsort(-sel, stable=True)` + `sort`, and gather `sorted_x = flat_x.index_select(0, perm // k)` instead of expanding `(N, k, D)`.
   - Guard `torch._grouped_mm` with `D % 8 == 0 and self.config.moe_d_ff_resolved % 8 == 0`.
5. **Remaining Review Fixes:**
   - `AttentionBlock._record_qk_max`: pre-scale `q` (`float()` if `fp16`, else `q.detach() * scale`) before `matmul`.
   - `BlockAttnRes.read()`: keep `V` and `key_norm(V)` in `cd`, upcast only `(M, B, L)` dot-product logits and softmax to FP32.
   - `GDN2Block._conv_seq`: call `_call_causal_conv1d`.
   - Remove dead `_call_fused_scan`; pass `device` into `_Fused3DExperts`; fix `--grad-checkpoint-mode` in `scripts/train_dist.py`.

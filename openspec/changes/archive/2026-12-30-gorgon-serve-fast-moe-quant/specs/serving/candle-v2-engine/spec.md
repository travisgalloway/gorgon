## ADDED Requirements

### Requirement: Sparse Active-Expert MoE Dispatch
The Candle inference engine SHALL execute only the routed experts selected by `top_k` routing for the current token batch rather than evaluating inactive experts, while preserving exact numerical equivalence with dense masked aggregation and preserving R3 `top_k` routing capture.

#### Scenario: Batch-1 decode evaluates only top-k active experts
- **WHEN** an MoE block with `n_experts > top_k` executes a single-token decode step (`n_tokens = 1`)
- **THEN** only the `top_k` selected experts are evaluated and the output matches dense all-expert masked aggregation within `1e-5` relative tolerance in `fp32`

#### Scenario: Multi-token prefill evaluates only unique routed experts
- **WHEN** an MoE block executes a multi-token prefill (`n_tokens > 1`) where a subset of experts is routed across the batch
- **THEN** only experts present in the batch's `top_k` routing assignments are evaluated and R3 `top_k` routing indices match the dense reference identically

### Requirement: Configurable Weight Precision and Materialized Quantized Linears
`gorgon-serve` SHALL support configurable weight/matmul precision (`--dtype f32|f16|bf16`) and optional on-load materialization of group-affine quantized linears (`--materialize-quant` / `--no-materialize-quant`), keeping `f32` precision for SSM state, RMSNorm, softmax, and `--parity-fixture` verification while pre-transposing dense weights on load to avoid per-token transpose copies.

#### Scenario: Low-precision serving on Metal or CUDA with materialized W4A16 weights
- **WHEN** `gorgon-serve` is launched with `--dtype f16` (or `--dtype bf16`) on a W4A16 quantized checkpoint with materialization enabled
- **THEN** quantized linears are dequantized in parallel on load into pre-transposed `f16`/`bf16` tensors on the target device, matmuls execute in the configured dtype, and outputs remain finite and coherent

#### Scenario: Compact low-RAM quantized serving without materialization
- **WHEN** `gorgon-serve` is launched with `--no-materialize-quant` on a W4A16 checkpoint
- **THEN** quantized linear weights remain packed in `u32` storage and dequantize in parallel across rows on demand, preserving `fp32` logit parity (`<= 1e-4` rel) against Python reference logits

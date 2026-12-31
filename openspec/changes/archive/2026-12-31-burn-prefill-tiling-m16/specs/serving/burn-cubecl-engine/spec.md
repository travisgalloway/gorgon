## ADDED Requirements

### Requirement: Tiled M<=16 GPU Prefill Projection and MoE Batching
During non-replay prompt and suffix prefill (`capture_replay == false`), `BurnGorgonEngine` on Metal or CUDA SHALL batch up to `M = 16` tokens per chunk across W4A16/W8A16/dense linear projections and deduplicated active-expert MoE blocks (reading each weight matrix and active expert at most once per chunk) while keeping sequential per-token recurrence for `conv1d`, Mamba-2 SSM state updates, and GQA KV-cache decode.

#### Scenario: 20-token prefill across M=16 and M=4 chunks matches Candle fp32 reference
- **WHEN** `BurnGorgonEngine` on Metal or CUDA prefills a 20-token sequence (dispatched as an `M = 16` chunk followed by an `M = 4` chunk) across dense, W4A16, and Block AttnRes configurations
- **THEN** all 20 output logit rows match `CandleGorgonEngine::prefill` within `1e-4` relative tolerance in `fp32`

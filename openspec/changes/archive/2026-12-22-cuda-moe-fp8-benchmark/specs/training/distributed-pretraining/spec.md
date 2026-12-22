## ADDED Requirements

### Requirement: Resident Expert-Parallel sharding without FSDP2 all-gather of sparse experts
When sharding a model over `dp_mesh` with Expert Parallelism active (`ep_size > 1`), sparse routed experts MUST remain resident on their owning EP ranks without FSDP2 wrapping or per-microbatch all-gather. Dense submodules (mixers, Engram, routers, shared experts, latent projections) MUST remain FSDP2-sharded over `dp_mesh`, and when `dp_size > 1` resident expert gradients MUST average across `dp_mesh` to preserve single-rank fp32 parity.

#### Scenario: Single-node EP=4 or EP=8 keeps routed experts resident with zero FSDP2 wrapping
- **WHEN** `wrap_backbone` is called on a `PairedBlock` or `MoEBlock` model with `ep_size > 1` (e.g., `EP=4` or `EP=8`) and default `resident_ep_experts=True`
- **THEN** none of the routed expert parameters under `MoEBlock.experts` are FSDP2 `DTensor`s or wrapped by `fully_shard`
- **AND** dense submodules (`mixer`, `router`, `shared_experts`, `embedding`, and `engram_blocks`) are FSDP2-wrapped over `dp_mesh`

#### Scenario: Combined DP=2 x EP=2 resident-EP training preserves single-rank fp32 parity
- **WHEN** a 4-rank distributed run (`dp_size=2, ep_size=2`) wraps the model with `wrap_backbone(..., resident_ep_experts=True)` and runs multiple steps with the hybrid Muon/AdamW optimizer on deterministic global batches
- **THEN** routed expert parameters remain resident (non-DTensor) on their owning EP ranks, their gradients are averaged across `dp_mesh`, and per-step global loss and final gathered portable weights match the 1-rank reference within fp32 tolerance (`rtol=1e-4, atol=1e-5`)

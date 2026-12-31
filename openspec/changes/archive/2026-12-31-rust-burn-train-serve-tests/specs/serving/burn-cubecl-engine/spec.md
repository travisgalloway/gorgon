# Spec Delta

## ADDED Requirements

### Requirement: Portable CPU Unit Test Coverage Across All `burn_engine` Submodules
Every architectural submodule of `harness/crates/gorgon-serve/src/engine/burn_engine/` (`mamba2.rs`, `gdn2.rs`, `moe.rs`, `attention.rs`, `engram.rs`, `quant.rs`, `mod.rs`) SHALL have unconditional CPU-runnable unit tests executing under default `cargo test --workspace` on Linux, macOS, and Windows.

#### Scenario: `mamba2.rs` ReplaySSM rollback and residual delta parity
- **WHEN** `CpuMambaBlock::step_with_trace` processes a multi-token sequence and `rollback_state` reconstructs state at `accepted = 0`, `accepted = 2`, and `accepted = M`
- **THEN** the reconstructed `(conv_state, ssm_state)` and subsequent step output match sequential execution within `<= 1e-5` relative tolerance, and `return_delta = true` plus the residual input matches `return_delta = false`

#### Scenario: `gdn2.rs` Phase-Rotated Trapezoidal recurrence and rollback parity
- **WHEN** `CpuGdn2Block::step` executes with RoPE phase rotation and trapezoidal updates enabled (and disabled) and `rollback_state` restores `accepted = 0`, `accepted = 2`, and `accepted = M`
- **THEN** `conv_state`, `s_state`, `prev_v`, and `pos_offset` match sequential execution within `<= 1e-5` relative tolerance, and `safe_l2_norm_heads` remains finite on zero and large-magnitude vectors

#### Scenario: `moe.rs` dense, W4-packed, LatentMoE, and budgeted sequence parity
- **WHEN** `CpuMoEBlock::step` and `CpuMoEBlock::forward_seq_with_budget` evaluate dense, W4-packed, and LatentMoE blocks with `route_bias` and `n_shared = 0` or `1`
- **THEN** single-token `step` and unbudgeted `forward_seq_with_budget` match within `<= 1e-4` relative tolerance, captured `u16` expert IDs remain within `0..n_experts`, and setting `moe_budget < n_experts` caps active routed experts to the configured budget

#### Scenario: `attention.rs` CPU Gated GQA KV-cache growth and truncate rollback
- **WHEN** `CpuAttentionBlock` executes sequential steps with QK-Norm, RoPE, and sigmoid output gating and truncates its KV cache back to an earlier position
- **THEN** subsequent step outputs match an unbranched sequential run from that prefix within `<= 1e-5` relative tolerance

### Requirement: Portable CPU and Feature-Gated GPU Coverage for Soft-MTP, `M=16` Prefill Tiling, and Opt-In `f16` State
`harness/crates/gorgon-serve/tests/burn_engine_integration.rs` and `harness/crates/gorgon-serve/src/engine/burn_engine/mod.rs` SHALL exercise Soft-MTP drafting/verification, `M=16` prefill chunk boundaries, opt-in `WeightPrecision::F16` vs `WeightPrecision::F32`, and `<= 1e-4` fp32 parity unconditionally on CPU (default CI) as well as under `#[cfg(feature = "burn-metal")]` and `#[cfg(feature = "burn-cuda")]` when those features are compiled.

#### Scenario: CPU Soft-MTP drafting, `verify_block_greedy`, and `SpeculativeDecoder` equivalence
- **WHEN** `BurnGorgonEngine` on `BurnDevice::Cpu` loads a model with `mtp_depth = 2` (dense and W4A16) and runs `draft_mtp`, `verify_block_greedy`, `commit_verify_block` (`accepted = 0`, `1`, `M`), `snapshot`/`restore`, and `SpeculativeDecoder::decode_round_greedy`
- **THEN** `verify_block_greedy` matches `verify_block` argmax token-for-token, rollback restores `last_trunk_hidden` identically to sequential decode, `SpeculativeDecoder::decode_round_greedy` matches `--spec-max-k 0` greedy decode token-for-token, and edge cases (`max_k = 0`, `max_k > mtp_depth`, uninitialized state, empty block error) behave deterministically

#### Scenario: Boundary `M=16` prefill, suffix prefill, and `M=6` chunked verification parity
- **WHEN** `BurnGorgonEngine` prefills lengths `M in [5, 15, 16, 17, 20]`, runs `prefill_with_state` for suffixes `M in [7, 17]`, and verifies `M = 6` draft tokens with partial rollback
- **THEN** all output logits match `M = 1` token-by-token `step` within `<= 1e-4` relative tolerance in `fp32` on CPU and, when compiled with `burn-metal` or `burn-cuda`, across GPU vs CPU reference

#### Scenario: Opt-in `WeightPrecision::F16` state loading, rollback, and `F32` strict parity
- **WHEN** `BurnGorgonEngine::load_from_store_with_precision` is invoked with `WeightPrecision::F16` and `WeightPrecision::F32`
- **THEN** on `BurnDevice::Cpu`, `WeightPrecision::F16` verifies API acceptance and `fp32` fallback parity (since `CpuGorgonModel` runs in `fp32`), while real `f16` SSM/KV state quantization is verified on Metal (`burn_engine/mod.rs::metal_burn_optin_f16_state_parity_rollback_and_snapshot`) and CUDA (`burn_engine_integration.rs::cuda_burn_soft_mtp_and_f16_state_parity`), producing finite prefill/step/verify/rollback/snapshot outputs matching `WeightPrecision::F32` greedy tokens on well-conditioned prompts while `WeightPrecision::F32` preserves `<= 1e-4` relative `fp32` parity across all engine operations

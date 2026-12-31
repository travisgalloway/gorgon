# Tasks

## 1. Deterministic GPU/CPU MoE Index Builder & Fused Permute/Unpermute Kernels (`kernels.rs`)

- [x] 1.1 Extend `GorgonKernelBackend` in `harness/crates/gorgon-train/src/kernels.rs` with single-output MoE index-builder ops (`moe_tile_hist`, `moe_tile_scan`, `moe_build_gather_idx`, `moe_build_gather_k`, `moe_build_scatter_idx`) and 5 fused permute/unpermute ops (`moe_permute_fwd`, `moe_permute_bwd_dx`, `moe_unpermute_combine_fwd`, `moe_unpermute_combine_bwd_dy`, `moe_unpermute_combine_bwd_dw`), including high-level differentiable wrappers (`moe_build_routing_maps`, `moe_permute`, `moe_unpermute_combine`), `NdArray<f32>` CPU implementations, and `Autodiff<B, C>` backward registration; verify with `(cd harness && cargo test -p gorgon-train kernels::tests::moe_)`.
- [x] 1.2 Implement the CubeCL 0.10 `#[cube(launch)]` GPU kernels (using `cube_count_folded`, `empty_device_contiguous_dtype`, `f32` accumulation, zero atomics) and `burn-fusion` single-output `Operation` registrations in `harness/crates/gorgon-train/src/kernels.rs`; verify CPU and Metal (`--features metal`) kernel unit tests pass with `(cd harness && cargo test -p gorgon-train --features metal kernels::tests::moe_)`.

## 2. 3D-Packed `MoEBlock` & Lossless Checkpoint Compatibility (`hybrid.rs`)

- [x] 2.1 Migrate `MoEBlock` in `harness/crates/gorgon-train/src/hybrid.rs` from `experts: Vec<SwiGluExpert<B>>` to 3D-packed `w_gate_up: Param<Tensor<B, 3>>` (`[E, D, 2*d_ff]`) and `w_down: Param<Tensor<B, 3>>` (`[E, d_ff, D]`), update `param_specs` to emit `.experts.w_gate_up` and `.experts.w_down` with `ndim = 3`, update `load_safetensors` (accepting both 3D packed and legacy per-expert keys) and `write_safetensors` (emitting legacy `experts.{e}.{gate,up,down}.weight` for `gorgon-serve`), and update `forward_delta_device` and `forward_delta_dense` to use compact `[N, K]` routing + fused permute/batched 3D GEMM/unpermute; verify with `(cd harness && cargo test -p gorgon-train hybrid::tests::moe_)`.
- [x] 2.2 Add CPU & Metal (`--features metal`) parity tests (forward + backward `dx`, `d_router`, `d_experts` vs `forward_delta_dense` at `rtol=1e-4, atol=1e-4`), bit-exact determinism test (`0.0` diff across two runs), legacy+packed safetensors round-trip test, and CUDA `bf16` finiteness/grad test (auto-skipped without CUDA); verify with `(cd harness && cargo fmt --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test -p gorgon-train --features metal)`.

## Workflow follow-up

- Run adversarial flow verification and workflow documentation pass.
- Run `/code-review` and remediate all findings.
- Sync delta specs to `openspec/specs/` and archive the change.

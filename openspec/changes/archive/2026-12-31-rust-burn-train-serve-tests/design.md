# Design: Rust `gorgon-train` & Burn/CubeCL `gorgon-serve` Test Suites

## Context

See `proposal.md` for motivation and audit finding IDs (`TRAIN-20`, `HARNESS-9`, `HARNESS-10`).

Current coverage audit of the two Rust crates under `harness/`:
- **`harness/crates/gorgon-train/`**: Contains 18 source files with internal `#[cfg(test)]` unit tests, but **zero** integration tests (`harness/crates/gorgon-train/tests/` does not exist). None of the compiled CLI subcommands (`inspect`, `train`, `smoke`, `soup`) are exercised end to end through `env!("CARGO_BIN_EXE_gorgon-train")`.
- **`harness/crates/gorgon-serve/src/engine/burn_engine/`**:
  - `mod.rs` already contains Metal-gated (`#[cfg(feature = "burn-metal")]`) tests for `M=16` prefill boundaries, GPU Soft-MTP + `verify_block_greedy`, and opt-in `f16` SSM/KV state, plus 4 CPU tests (`cpu_burn_self_consistency_dense_and_w4_and_attn_res`, `cpu_burn_verify_block_with_budget_and_block_attn_res_parity`, `burn_moe_zero_shared_experts_and_routing_capture_parity`, `burn_engine_http_sse_and_rlvr_integration`).
  - **Genuine gaps**:
    1. Under default CPU CI (`cargo test --workspace` on Linux, macOS, Windows), Soft-MTP (`draft_mtp`, `verify_block_greedy`, `SpeculativeDecoder::decode_round_greedy`), `M=16` boundary prefill (`5, 15, 16, 17, 20`) / suffix (`7, 17`) / `M=6` verify chunking, and `WeightPrecision::F16` loading/rollback are **not executed at all** because they are gated behind `#[cfg(feature = "burn-metal")]`.
    2. `burn-cuda` has no feature-gated parity test entrypoints mirroring `burn-metal`.
    3. Four architectural submodules have zero CPU unit tests: `mamba2.rs`, `gdn2.rs`, `moe.rs`, and `attention.rs` (which only has Metal-gated tests).

## Architecture & Test Topology

```mermaid
flowchart TD
    subgraph TrainCrate["harness/crates/gorgon-train"]
        CLI["tests/cli_integration.rs<br/>(CARGO_BIN_EXE_gorgon-train)"]
        RT["tests/train_serve_roundtrip.rs<br/>(gorgon_train + gorgon_serve)"]
        CLI -->|"inspect / train / resume / smoke / soup"| Bin["gorgon-train CLI (CPU, toy cfg)"]
        RT -->|"train + soup + export"| Engine["BurnGorgonEngine (CPU fp32 <= 1e-4)"]
    end

    subgraph ServeCrate["harness/crates/gorgon-serve"]
        IntTest["tests/burn_engine_integration.rs<br/>(CPU unconditional + cuda/metal gated)"]
        SubUnit["src/engine/burn_engine/<br/>mamba2.rs, gdn2.rs, moe.rs, attention.rs<br/>(#[cfg(test)] CPU unit tests)"]
        IntTest -->|"M=5,15,16,17,20 + Soft-MTP + F16"| Engine2["BurnGorgonEngine"]
        SubUnit -->|"step / rollback / budget / KV truncate"| Blocks["CpuMambaBlock, CpuGdn2Block,<br/>CpuMoEBlock, CpuAttentionBlock"]
    end

    Docs["docs/test-plan.md<br/>(TRAIN-20, HARNESS-9, HARNESS-10)"]
    TrainCrate -.-> Docs
    ServeCrate -.-> Docs
```

## Goals / Non-Goals

**Goals:**
- Provide fast, deterministic, hermetic CPU integration tests in `harness/crates/gorgon-train/tests/` that run cleanly on Linux, macOS, and Windows under `cargo test --workspace` without GPUs, network access, or large fixtures.
- Eliminate the CPU CI blind spot for `burn_engine` Soft-MTP, `M=16` prefill boundaries, `WeightPrecision::F16`, and untested architectural submodules (`mamba2.rs`, `gdn2.rs`, `moe.rs`, `attention.rs`), while reusing existing helpers (`build_random_safetensors_for_test`, `BurnWeightStore`, `BurnGorgonEngine`) instead of duplicating fixture builders or existing Metal tests.
- Keep `unsafe_code = "forbid"` intact across all test targets and keep `docs/test-plan.md` synchronized in the same commit.

**Non-Goals:**
- Duplicating existing `#[cfg(feature = "burn-metal")]` tests in `burn_engine/mod.rs` or `attention.rs`.
- Benchmarking live GPU throughput or running multi-GPU NCCL/CUDA pod tests in CPU CI.
- Adding Python training tests (legacy Python harness is deprecated and parity-only).

## Decisions

1. **Tiny deterministic toy configs for `gorgon-train` CLI integration tests (`d_model=32`, `n_layers=2`, `vocab_size=64`, `seq_len=8`, `steps=4`, `batch_size=2`)**:
   - *Rationale*: Running `gorgon-train` via `std::process::Command::new(env!("CARGO_BIN_EXE_gorgon-train"))` in debug mode on CPU must finish in a few seconds across Linux, macOS, and Windows runners. Tiny dimensions preserve every code path (forward, backward, optimizer step, checkpoint save/resume, `smoke`, `soup`, `.config.json` sidecar) without blowing up CI wall-clock time.
   - *Alternative considered*: Using `config/code-small-dense.yaml` or `steps=50` — rejected because debug CPU execution would take minutes per test.
2. **Split `gorgon-train` integration tests into `cli_integration.rs` and `train_serve_roundtrip.rs`**:
   - *Rationale*: `cli_integration.rs` validates the compiled binary interface, argument validation (`--backend cpu --precision bf16` rejection, invalid config/soup inputs), exit codes, and on-disk artifacts (`metrics.jsonl`, `heartbeat.json`, `weights.safetensors`, `.config.json`). `train_serve_roundtrip.rs` validates cross-crate numerical parity (`<= 1e-4` rel fp32) between `gorgon_train` and `gorgon_serve::engine::BurnGorgonEngine` (already in `[dev-dependencies]` of `gorgon-train/Cargo.toml`).
3. **Add `harness/crates/gorgon-serve/tests/burn_engine_integration.rs` for public `Engine` contract tests + submodule `#[cfg(test)]` for internal block invariants**:
   - *Rationale*: `mamba2.rs`, `gdn2.rs`, `moe.rs`, and `attention.rs` expose internal block types (`CpuMambaBlock`, `CpuGdn2Block`, `CpuMoEBlock`, `CpuAttentionBlock`) best tested directly inside each module's `#[cfg(test)]` block. High-level `BurnGorgonEngine` flows (Soft-MTP `draft_mtp`/`verify_block_greedy`/`SpeculativeDecoder::decode_round_greedy`, `M=16` boundary prefill/suffix/`M=6` verify, `WeightPrecision::F16` vs `F32`, and `#[cfg(feature = "burn-cuda")]` parity entrypoints) belong in `tests/burn_engine_integration.rs` (extending `mod.rs` only if a shared helper needs `pub` visibility).
   - *Alternative considered*: Putting all new tests into `burn_engine/mod.rs` — rejected because `mod.rs` is already 1,385 lines and `docs/test-plan.md` specifically tracks integration test files under `tests/` and per-submodule unit tests.
4. **Cross-platform path and process hygiene**:
   - *Rationale*: All temporary directories use `tempfile::tempdir()` and `PathBuf::join` (no hardcoded `/tmp` or Unix-only signals/shells) so Windows CI passes identically to Linux and macOS.

## Risks / Trade-offs

- **[Risk] Debug-mode CPU wall-clock time on Windows/macOS CI runners** → *Mitigation*: Keep toy dimensions minimal (`d_model=32`, `n_layers=2`, `vocab_size=64`, `seq_len=8`, `steps=4` for `gorgon-train`; `d_model=64`, `n_layers=4`, `vocab_size=128` for `burn_engine` matching existing `full_arch_config`) so every test finishes in `< 2s` in debug mode.
- **[Risk] Duplicating existing Metal assertions in `burn_engine/mod.rs`** → *Mitigation*: Leave existing `metal_burn_*` tests untouched in `mod.rs`; focus `tests/burn_engine_integration.rs` on unconditional CPU coverage (Soft-MTP, `M=16` boundaries, `WeightPrecision::F16`) plus `#[cfg(feature = "burn-cuda")]` parity entrypoints.
- **[Risk] `burn-engine` internal helper visibility** → *Mitigation*: `build_random_safetensors_for_test`, `BurnWeightStore`, `BurnGorgonEngine`, `BurnDevice`, and `WeightPrecision` are already `pub` in `gorgon_serve::engine::burn_engine`; keep any additional visibility strictly minimal.

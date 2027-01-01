# Design: Live Multi-Turn Rust `gorgon` Harness E2E Benchmark (`0.1.0`)

## Context
See `proposal.md` for scope and audit provenance (`#663`, `REQ-65307f00`). Previously, `results/harness_benchmark.jsonl` captured a 240s turn-1 stall timeout under the legacy Candle engine (`0.22 tok/s`). With `gorgon-serve` cut over to `BurnGorgonEngine` (`#669`, `78.1 tok/s` decode on Apple M1 Pro Metal), live multi-turn `gorgon benchmark` execution completes within seconds per turn.

## Architecture & Flow

```mermaid
flowchart LR
    R2["R2: s3://gorgon-training/releases/0.1.0/<br/>weights.q4.safetensors (3.14 GiB)"] --> Mac["Local macOS (Apple Silicon Metal)<br/>gorgon-serve --engine burn"]
    R2 --> Linux["RunPod Linux (NVIDIA CUDA)<br/>gorgon-serve --engine burn"]
    Mac --> BenchMac["gorgon benchmark --stage all<br/>--serve-url http://127.0.0.1:8080"]
    Linux --> BenchLinux["gorgon benchmark --stage all<br/>--serve-url http://127.0.0.1:8080"]
    BenchMac --> Artifacts["results/harness_benchmark.jsonl<br/>results/harness_benchmark_macos_metal.json<br/>results/harness_benchmark_linux_cuda.json"]
    BenchLinux --> Artifacts
    Linux --> Teardown["RunPod pod terminate + verify 0 active ($0/hr)"]
    Artifacts --> Docs["docs/benchmarks.md + docs/feature-matrix.md"]
```

## Goals / Non-Goals

**Goals:**
- Run real compiled release binaries (`harness/target/release/gorgon-serve` and `harness/target/release/gorgon`) against the frozen `0.1.0` quantized bundle on macOS (Metal) and Linux (CUDA).
- Replace `results/harness_benchmark.jsonl` with non-timed-out live multi-turn transcripts and check in per-platform JSON summaries (`results/harness_benchmark_macos_metal.json`, `results/harness_benchmark_linux_cuda.json`).
- Guarantee `$0/hr` RunPod teardown immediately after artifact download.

**Non-Goals:**
- Windows live benchmark execution (skipped per user confirmation).
- Modifying `0.1.0` weights or retraining.

## Decisions

1. **Release build flags:**
   - macOS: `cargo build --release -p gorgon-serve --features metal -p gorgon-cli`
   - Linux CUDA (RunPod): `cargo build --release -p gorgon-serve --features cuda -p gorgon-cli`
   - Rationale: Avoids debug-mode slowdown and tests the actual shipping Burn/CubeCL Metal and CUDA kernels.
2. **Ephemeral RunPod execution:**
   - Use an affordable single-GPU CUDA pod (e.g. `NVIDIA GeForce RTX 4090` / `RTX A4000` / `L40S` / `H100` — cheapest available with `>= 16 GB` VRAM and CUDA 12.x) with `EXIT` self-termination trap, download `0.1.0` weights from R2, build/run `gorgon-serve` + `gorgon benchmark`, retrieve artifacts via SSH/stdout/R2, and immediately terminate the pod + verify `0` active pods via RunPod API.
3. **Artifact layout:**
   - `results/harness_benchmark.jsonl`: live macOS Metal multi-turn JSONL transcript (replacing the timed-out file).
   - `results/harness_benchmark_macos_metal.json`: macOS Metal `gorgon benchmark` JSON summary.
   - `results/harness_benchmark_linux_cuda.json` and `results/harness_benchmark_linux_cuda.jsonl`: Linux CUDA `gorgon benchmark` summary & transcript.

## Risks / Trade-offs
- **Risk:** `0.1.0` model may fail some MVP tasks or emit malformed tool calls on certain prompts → **Mitigation:** Record honest observed pass/fail rates and tool-call telemetry verbatim; never fabricate or script results. Ensure `--turn-timeout-secs` and `--max-turns` bound wall time cleanly.
- **Risk:** `burn-cuda` CubeCL compilation or runtime issue on RunPod CUDA host (related to `#657`) → **Mitigation:** Capture exact build/runtime diagnostics if CUDA fails and surface immediately; always terminate the pod in a `finally`/`EXIT` block so billing stops at `$0/hr`.

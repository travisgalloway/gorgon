# Proposal: Run Live Multi-Turn Rust `gorgon` Harness E2E Benchmark on `0.1.0` Weights

- **GitHub Issue:** `#663` (follow-up for closed `#427`, audit finding `REQ-65307f00`)
- **Review Report:** `docs/reviews/2026-12-31-requirements.md`
- **Feature Matrix Row:** `HARNESS-6`

## Scope
Execute and record live multi-turn tool-calling coding benchmarks using the compiled Rust `gorgon` binary (`harness/crates/gorgon-cli`) against live `0.1.0` quantized weights (`s3://gorgon-training/releases/0.1.0/weights.q4.safetensors`) served by `gorgon-serve --engine burn` on:
1. **macOS (Apple Silicon Metal)** — local developer machine (`$0` GPU cost).
2. **Linux (NVIDIA CUDA)** — ephemeral RunPod GPU pod with verified `$0/hr` teardown immediately after collecting artifacts.

Replace the timed-out `results/harness_benchmark.jsonl` (`total_turns=0`, `stall_timeout`) with live multi-turn JSONL transcripts and summary JSON artifacts under `results/`, and update `docs/benchmarks.md` and `docs/feature-matrix.md` (`HARNESS-6`).

## Non-Goals
- **Windows live GPU execution:** Explicitly skipped per user scope confirmation (Windows build/test parity remains covered by 3-OS Rust CI).
- **Model retraining or weight modification:** Uses the frozen `0.1.0` W4A16+KV8+INT8 Engram release bundle verbatim.
- **Test-time scaling (`--tts-candidates`):** Handled in the separate `tts-s-star-010-benchmark` (`#666`) change.

## Capabilities
- `harness/agent-runtime-and-cli`
